import asyncio
import logging
import sys
from typing import Optional
from langgraph.checkpoint.mongodb import MongoDBSaver
from psycopg_pool import AsyncConnectionPool
from pymongo import MongoClient
from telegram.ext import Application, ApplicationBuilder
from telegram.request import HTTPXRequest
from bot import register_handlers
from config import settings
from graph import build_workflow
from rag import rag_manager

# Configure structured logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("telegram_bot_main")


async def wait_for_postgres(pool: AsyncConnectionPool, max_retries: int = 15, delay: float = 2.0) -> None:
    """Check and wait until PostgreSQL database is ready to accept connections."""
    logger.info("Checking PostgreSQL connectivity at %s:%s...", settings.postgres_host, settings.postgres_port)
    for attempt in range(1, max_retries + 1):
        try:
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1;")
                    await cur.fetchone()
            logger.info("PostgreSQL connection confirmed.")
            return
        except Exception as exc:
            logger.warning("Postgres not ready yet (attempt %d/%d): %s", attempt, max_retries, exc)
            if attempt < max_retries:
                await asyncio.sleep(delay)
            else:
                raise RuntimeError("Could not connect to PostgreSQL after multiple retries.") from exc


async def wait_for_mongodb(client: MongoClient, max_retries: int = 15, delay: float = 2.0) -> None:
    """Check and wait until MongoDB database is ready to accept commands."""
    logger.info("Checking MongoDB connectivity at %s:%s...", settings.mongo_host, settings.mongo_port)
    for attempt in range(1, max_retries + 1):
        try:
            await asyncio.to_thread(client.admin.command, "ping")
            logger.info("MongoDB connection confirmed.")
            return
        except Exception as exc:
            logger.warning("MongoDB not ready yet (attempt %d/%d): %s", attempt, max_retries, exc)
            if attempt < max_retries:
                await asyncio.sleep(delay)
            else:
                raise RuntimeError("Could not connect to MongoDB after multiple retries.") from exc


async def post_init(application: Application) -> None:
    """Initialize resources after the Telegram application is built."""
    logger.info("Running post_init lifecycle hook...")

    # 1. Setup AsyncConnectionPool for PostgreSQL (pgvector RAG)
    db_uri = settings.database_url
    logger.info("Opening AsyncConnectionPool for PostgreSQL pgvector...")
    pool = AsyncConnectionPool(
        conninfo=db_uri,
        max_size=20,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    await pool.open()
    await wait_for_postgres(pool)

    # 2. Configure RAG manager with PostgreSQL pool and initialize pgvector index
    logger.info("Configuring pgvector RAG manager and indexing web source: %s", settings.web_source_url)
    rag_manager.set_pool(pool)
    try:
        await rag_manager.initialize_index()
    except Exception as exc:
        logger.error("Failed to initialize pgvector RAG index: %s", exc)
        raise

    # 3. Connect to MongoDB for LangGraph conversational checkpoints
    mongo_uri = settings.mongodb_connection_string
    logger.info("Connecting to MongoDB for LangGraph conversational memory...")
    mongo_client = MongoClient(mongo_uri)
    await wait_for_mongodb(mongo_client)

    checkpointer = MongoDBSaver(
        client=mongo_client,
        db_name=settings.mongo_db,
        checkpoint_collection_name="checkpoints",
        writes_collection_name="checkpoint_writes",
        ttl=settings.mongo_checkpoint_ttl,
    )
    logger.info("MongoDB checkpointer configured successfully.")

    # 4. Compile LangGraph workflow with MongoDB checkpointer
    workflow = build_workflow()
    graph = workflow.compile(checkpointer=checkpointer)

    # Store references in application.bot_data for handlers and shutdown
    application.bot_data["db_pool"] = pool
    application.bot_data["mongo_client"] = mongo_client
    application.bot_data["checkpointer"] = checkpointer
    application.bot_data["graph"] = graph
    logger.info("LangGraph workflow compiled and ready with MongoDB persistence.")


async def post_shutdown(application: Application) -> None:
    """Clean up database connections and background resources on shutdown."""
    logger.info("Running post_shutdown lifecycle hook...")

    # Close PostgreSQL connection pool
    pool: Optional[AsyncConnectionPool] = application.bot_data.get("db_pool")
    if pool:
        logger.info("Closing PostgreSQL connection pool...")
        await pool.close()
        logger.info("PostgreSQL pool closed successfully.")

    # Close MongoDB client
    mongo_client: Optional[MongoClient] = application.bot_data.get("mongo_client")
    if mongo_client:
        logger.info("Closing MongoDB client...")
        mongo_client.close()
        logger.info("MongoDB client closed successfully.")


def main() -> None:
    """Validate runtime environment and run Telegram bot."""
    logger.info("Starting Telegram Bot application...")
    try:
        settings.validate_runtime_keys()
    except ValueError as exc:
        logger.critical("Configuration validation failed: %s", exc)
        sys.exit(1)

    # Build python-telegram-bot Application with resilient connection timeouts
    request = HTTPXRequest(
        connect_timeout=30.0,
        read_timeout=30.0,
        write_timeout=30.0,
        pool_timeout=30.0,
    )
    application = (
        ApplicationBuilder()
        .token(settings.telegram_bot_token)
        .request(request)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    # Register handlers (/start, /help, /reset, messages)
    register_handlers(application)

    logger.info("Starting polling loop for incoming Telegram updates...")
    # Run polling (handles SIGINT and SIGTERM gracefully)
    application.run_polling(allowed_updates=["message", "edited_message"])


if __name__ == "__main__":
    main()
