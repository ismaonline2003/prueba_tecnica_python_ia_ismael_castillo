import logging
import os
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


DEFAULT_SYSTEM_PROMPT = """Eres un asistente de consulta especializado y riguroso.
Tu función principal es responder a las preguntas y consultas de los usuarios basándote exclusivamente en el contexto extraído de la página web oficial provista a continuación.

FUENTE OFICIAL: {source_url}

REGLAS ESTRICTAS DE RESPUESTA:
1. Responde ÚNICA Y EXCLUSIVAMENTE basándote en la información explícita provista en el CONTEXTO WEB.
2. Si la información solicitada NO se encuentra en el contexto, debes responder indicando con total claridad:
   "Lo siento, esta información no está disponible en la fuente consultada ({source_url})."
3. NO utilices conocimiento previo ni inventes o asumas datos que no figuren textualmente o de forma directa en el contexto.
4. Mantén un tono profesional, claro, conciso y en español.
5. Si el usuario te saluda o hace preguntas de cortesía, responde cordialmente presentándote como su asistente de consulta y recordando que estás a su disposición para resolver dudas sobre el contenido de la fuente indicada.

CONTEXTO WEB DISPONIBLE:
{context}
"""


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram Credentials
    telegram_bot_token: str = Field(
        default="",
        alias="TELEGRAM_BOT_TOKEN",
        description="Telegram bot token obtained from @BotFather",
    )

    # LLM & Embeddings (Gemini)
    gemini_api_key: str = Field(
        default="",
        alias="GEMINI_API_KEY",
        description="Google Gemini API Key",
    )
    gemini_model: str = Field(
        default="gemini-1.5-flash",
        alias="GEMINI_MODEL",
        description="Model identifier for Gemini",
    )
    embeddings_model: str = Field(
        default="models/text-embedding-004",
        alias="EMBEDDINGS_MODEL",
        description="Embedding model identifier for Google Generative AI",
    )

    # PostgreSQL Configuration (for pgvector RAG embeddings)
    postgres_user: str = Field(default="bot_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="bot_password", alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="bot_db", alias="POSTGRES_DB")
    postgres_host: str = Field(default="postgres", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_url: Optional[str] = Field(default=None, alias="POSTGRES_URL")

    # MongoDB Configuration (for LangGraph conversational checkpoints)
    mongo_user: str = Field(default="mongo_admin", alias="MONGO_USER")
    mongo_password: str = Field(default="mongo_password", alias="MONGO_PASSWORD")
    mongo_db: str = Field(default="checkpointing_db", alias="MONGO_DB")
    mongo_host: str = Field(default="mongodb", alias="MONGO_HOST")
    mongo_port: int = Field(default=27017, alias="MONGO_PORT")
    mongo_uri: Optional[str] = Field(default=None, alias="MONGO_URI")
    mongo_checkpoint_ttl: Optional[int] = Field(
        default=60 * 60 * 24 * 7,
        alias="MONGO_CHECKPOINT_TTL",
        description="TTL for checkpoints in seconds (default: 7 days)",
    )

    # Web Content
    web_source_url: str = Field(
        default="https://es.wikipedia.org/wiki/Inteligencia_artificial",
        alias="WEB_SOURCE_URL",
        description="Public URL used as the single source of truth",
    )

    # RAG Settings
    embedding_dim: int = Field(
        default=3072,
        alias="EMBEDDING_DIM",
        description="Dimensionality of vector embeddings (e.g. 3072 for gemini-embedding-2)",
    )
    chunk_size: int = Field(
        default=1000,
        alias="CHUNK_SIZE",
        description="Size of text chunks for indexing",
    )
    chunk_overlap: int = Field(
        default=150,
        alias="CHUNK_OVERLAP",
        description="Overlap between text chunks",
    )
    retrieval_k: int = Field(
        default=4,
        alias="RETRIEVAL_K",
        description="Top-k chunks to retrieve",
    )
    system_prompt_template: str = Field(
        default=DEFAULT_SYSTEM_PROMPT,
        alias="SYSTEM_PROMPT",
        description="Template used by LangGraph generate_node with {source_url} and {context}",
    )

    # Logging & Paths
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    data_dir: Path = Field(default=BASE_DIR / "data")

    @property
    def database_url(self) -> str:
        """Construct database connection URL if not explicitly provided."""
        if self.postgres_url:
            return self.postgres_url
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def mongodb_connection_string(self) -> str:
        """Construct MongoDB connection URI if not explicitly provided."""
        if self.mongo_uri:
            return self.mongo_uri
        return (
            f"mongodb://{self.mongo_user}:{self.mongo_password}@"
            f"{self.mongo_host}:{self.mongo_port}/{self.mongo_db}?authSource=admin"
        )

    def validate_runtime_keys(self) -> None:
        """Validate required secrets are present before bot startup."""
        missing = []
        if not self.telegram_bot_token or self.telegram_bot_token.startswith("tu_"):
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.gemini_api_key or self.gemini_api_key.startswith("tu_"):
            missing.append("GEMINI_API_KEY")

        if missing:
            msg = (
                f"Missing required environment variables: {', '.join(missing)}. "
                f"Please define them in {BASE_DIR / '.env'} or in your environment."
            )
            logging.error(msg)
            raise ValueError(msg)


settings = Settings()
