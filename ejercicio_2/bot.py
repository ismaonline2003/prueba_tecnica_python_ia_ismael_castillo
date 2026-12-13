import logging
from typing import Any
from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import settings

logger = logging.getLogger(__name__)


async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command with greeting and instructions."""
    if not update.effective_message:
        return

    welcome_text = (
        "👋 ¡Hola! Soy tu asistente de consulta con contexto web.\n\n"
        f"📖 Mi conocimiento está basado **únicamente** en la siguiente fuente oficial:\n"
        f"🔗 `{settings.web_source_url}`\n\n"
        "✨ **Características**:\n"
        "• Atiendo tus consultas exclusivamente con base en la información disponible en la fuente.\n"
        "• Indico con total claridad cuando un dato no se encuentra documentado.\n"
        "• Mantengo el hilo y memoria de nuestra conversación.\n\n"
        "💡 **Comandos útiles**:\n"
        "/start - Muestra este mensaje de bienvenida\n"
        "/help - Instrucciones de uso y alcance de las consultas\n"
        "/reset - Reinicia tu historial de conversación\n\n"
        "¿Qué deseas consultar hoy?"
    )
    await update.effective_message.reply_text(welcome_text, parse_mode=ParseMode.MARKDOWN)


async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command explaining bot usage and constraints."""
    if not update.effective_message:
        return

    help_text = (
        "ℹ️ **Centro de Ayuda y Consultas**\n\n"
        "Este agente está diseñado para atender consultas informativas y conceptuales basándose "
        "rigurosamente en el contenido web indexado.\n\n"
        "📌 **Reglas del agente**:\n"
        "1. **Estricta fidelidad**: Solo responde datos verificables presentes en la fuente oficial.\n"
        "2. **Memoria conversacional**: Puedes hacer preguntas de seguimiento usando pronombres ("
        "por ejemplo: '¿cuándo nació?', '¿quiénes colaboraron?').\n"
        "3. **Reinicio de sesión**: Si deseas consultar sobre otro tema desde cero o limpiar tu historial, "
        "envía el comando /reset.\n\n"
        f"🌐 **Fuente indexada**: `{settings.web_source_url}`"
    )
    await update.effective_message.reply_text(help_text, parse_mode=ParseMode.MARKDOWN)


async def reset_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /reset command to clear user conversation history in MongoDB."""
    if not update.effective_message or not update.effective_chat:
        return

    chat_id = str(update.effective_chat.id)
    logger.info("User %s requested conversation reset.", chat_id)

    user_epoch = context.user_data.get("thread_epoch", 0)
    current_thread_id = f"{chat_id}_{user_epoch}"

    checkpointer = context.application.bot_data.get("checkpointer")
    if checkpointer and hasattr(checkpointer, "adelete_thread"):
        try:
            await checkpointer.adelete_thread(current_thread_id)
            logger.info("Deleted MongoDB checkpoints for thread_id=%s", current_thread_id)
        except Exception as exc:
            logger.warning("Could not delete MongoDB checkpoints for thread_id=%s: %s", current_thread_id, exc)

    context.user_data["thread_epoch"] = user_epoch + 1

    await update.effective_message.reply_text(
        "🔄 **Historial de conversación reiniciado con éxito**.\n"
        "Se ha limpiado tu sesión en la base de datos. A partir de este momento iniciamos una nueva sesión limpia. ¿Qué deseas consultar?",
        parse_mode=ParseMode.MARKDOWN,
    )


async def message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Process incoming text messages through the LangGraph pipeline."""
    if not update.effective_message or not update.effective_chat:
        return

    user_text = update.effective_message.text
    if not user_text or not user_text.strip():
        return

    chat_id = update.effective_chat.id
    user_epoch = context.user_data.get("thread_epoch", 0)
    # Combine chat_id with user_epoch so /reset effectively generates an isolated thread
    thread_id = f"{chat_id}_{user_epoch}"

    # Visual indicator to the user that the bot is thinking
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # Retrieve compiled LangGraph instance from bot_data
    graph = context.application.bot_data.get("graph")
    if not graph:
        logger.error("LangGraph instance is not loaded in bot_data!")
        await update.effective_message.reply_text(
            "⚠️ Error interno: el motor conversacional no está listo. Por favor intenta más tarde."
        )
        return

    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    input_payload = {"messages": [("user", user_text.strip())]}

    try:
        logger.info("Invoking LangGraph for thread_id=%s, query=%s", thread_id, user_text[:60])
        result = await graph.ainvoke(input_payload, config=config)

        # Extract latest AI message from state
        messages = result.get("messages", [])
        if messages:
            last_message = messages[-1]
            raw_content = getattr(last_message, "content", str(last_message))
            if isinstance(raw_content, list):
                # Handle multimodal / structured content list from modern LLMs
                text_parts = []
                for part in raw_content:
                    if isinstance(part, dict) and "text" in part:
                        text_parts.append(part["text"])
                    elif isinstance(part, str):
                        text_parts.append(part)
                response_text = "\n".join(text_parts).strip() or str(raw_content)
            else:
                response_text = str(raw_content)
        else:
            response_text = "No se pudo generar una respuesta. Por favor intenta reformular tu pregunta."

        # Send response back to user
        await update.effective_message.reply_text(response_text)

    except Exception as exc:
        logger.exception("Error processing message in LangGraph: %s", exc)
        error_message = (
            "⚠️ Ocurrió un error al procesar tu solicitud con el servicio de IA o base de datos.\n"
            "Por favor verifica tu conexión o intenta nuevamente en unos momentos."
        )
        await update.effective_message.reply_text(error_message)


def register_handlers(app: Any) -> None:
    """Register command and message handlers with the Telegram application."""
    app.add_handler(CommandHandler("start", start_handler))
    app.add_handler(CommandHandler("help", help_handler))
    app.add_handler(CommandHandler("reset", reset_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, message_handler))
