import logging
from typing import Annotated, List, Sequence
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from config import settings
from rag import rag_manager

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """LangGraph state schema maintaining conversation history and retrieved context."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: List[str]


async def retrieve_node(state: AgentState) -> dict:
    """Retrieve relevant web chunks based on the latest user message.

    Args:
        state: The current conversation state.

    Returns:
        State dictionary update with retrieved context chunks.
    """
    messages = state["messages"]
    last_user_message = ""
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "human" or getattr(msg, "role", "") == "user":
            last_user_message = msg.content
            break

    if not last_user_message and messages:
        last_user_message = messages[-1].content

    logger.debug("Retrieving context for query: %s", last_user_message)
    try:
        docs = await rag_manager.aretrieve(str(last_user_message), k=settings.retrieval_k)
        context_chunks = [doc.page_content for doc in docs]
    except Exception as exc:
        logger.error("Error retrieving context from RAG manager: %s", exc)
        context_chunks = []

    return {"context": context_chunks}


async def generate_node(state: AgentState) -> dict:
    """Generate grounded answer using Gemini LLM strictly based on context.

    Args:
        state: The current conversation state including messages and context.

    Returns:
        State dictionary update with the new assistant message.
    """
    context_text = "\n\n---\n\n".join(state.get("context", []))
    if not context_text.strip():
        context_text = "[No se encontró información relevante en la fuente para esta consulta]"

    system_prompt = settings.system_prompt_template.format(
        source_url=settings.web_source_url,
        context=context_text,
    )

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.0,
    )

    # Prepend dynamic system message with retrieved context before conversational history
    messages_payload = [SystemMessage(content=system_prompt)] + list(state["messages"])

    try:
        response = await llm.ainvoke(messages_payload)
        return {"messages": [response]}
    except Exception as exc:
        logger.error("Error calling Gemini API in generate_node: %s", exc)
        raise


def build_workflow() -> StateGraph:
    """Construct the LangGraph workflow graph.

    Graph flow:
        START -> retrieve -> generate -> END

    Returns:
        Uncompiled StateGraph instance ready to be compiled with a checkpointer.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    return workflow
