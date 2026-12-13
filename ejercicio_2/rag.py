import hashlib
import json
import logging
from typing import List, Optional
import httpx
import numpy as np
import trafilatura
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from config import settings

logger = logging.getLogger(__name__)


def extract_and_clean_web_content(url: str) -> str:
    """Fetch and clean main text content from a public URL using trafilatura.

    Filters out navigation bars, headers, footers, Wikipedia references, and boilerplate.

    Args:
        url: The web URL to scrape.

    Returns:
        Clean plain text content of the page.

    Raises:
        RuntimeError: If content cannot be downloaded or extracted.
    """
    logger.info("Fetching and extracting web content from %s...", url)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36 BotSoporteTelegram/1.0"
        )
    }

    try:
        with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
            response = client.get(url)
            response.raise_for_status()
            html_content = response.text
    except Exception as exc:
        logger.error("Failed to fetch URL %s: %s", url, exc)
        raise RuntimeError(f"Could not download content from {url}: {exc}") from exc

    # Clean and extract main text using trafilatura
    extracted_text = trafilatura.extract(
        html_content,
        include_links=False,
        include_images=False,
        include_tables=True,
        favor_recall=True,
        deduplicate=True,
    )

    if not extracted_text or len(extracted_text.strip()) < 100:
        logger.error("Extraction yielded empty or negligible content from %s", url)
        raise RuntimeError(f"Extraction failed: no usable text found at {url}")

    logger.info(
        "Successfully extracted %d characters from %s",
        len(extracted_text),
        url,
    )
    return extracted_text


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[str]:
    """Split text into overlapping chunks respecting paragraph and sentence boundaries.

    Args:
        text: Raw text to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


class PGVectorRAGManager:
    """Manages web scraping, Google embeddings generation, and pgvector storage in PostgreSQL."""

    TABLE_NAME = "web_document_embeddings"

    def __init__(self) -> None:
        self._url_hash = hashlib.sha256(settings.web_source_url.encode()).hexdigest()[:12]
        self._pool: Optional[AsyncConnectionPool] = None

    def set_pool(self, pool: AsyncConnectionPool) -> None:
        """Assign the shared PostgreSQL connection pool."""
        self._pool = pool

    def get_embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Initialize Google Generative AI Embeddings with configured API key."""
        return GoogleGenerativeAIEmbeddings(
            model=settings.embeddings_model,
            google_api_key=settings.gemini_api_key,
        )

    async def setup_schema(self, embedding_dim: Optional[int] = None) -> None:
        """Create pgvector extension and table if they do not already exist.

        Args:
            embedding_dim: Dimensionality of vector embeddings (defaults to settings.embedding_dim).
        """
        dim = embedding_dim or settings.embedding_dim
        if self._pool is None:
            raise RuntimeError("Database connection pool is not configured.")

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                logger.info("Ensuring 'vector' extension is created in PostgreSQL...")
                await cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            await register_vector_async(conn)
            async with conn.cursor() as cur:
                logger.info(
                    "Ensuring table '%s' exists with vector(%d) in PostgreSQL...",
                    self.TABLE_NAME,
                    dim,
                )
                await cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.TABLE_NAME} (
                        id BIGSERIAL PRIMARY KEY,
                        url_hash VARCHAR(32) NOT NULL,
                        source_url TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({dim}) NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                await cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS idx_{self.TABLE_NAME}_url_hash
                        ON {self.TABLE_NAME} (url_hash);
                    """
                )
                # Create HNSW index for cosine distance if not exists
                await cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self.TABLE_NAME}_cosine ON {self.TABLE_NAME} USING hnsw ((embedding::halfvec({dim})) halfvec_cosine_ops);"
                )

    async def initialize_index(self, force_refresh: bool = False) -> None:
        """Ensure pgvector table is populated with chunks and embeddings for the current URL.

        Args:
            force_refresh: If True, deletes existing embeddings for this URL and re-indexes.
        """
        if self._pool is None:
            raise RuntimeError("Database connection pool is not configured.")

        # 1. Verify schema with configured embedding dimension
        dim = settings.embedding_dim
        logger.info("Configured vector dimension is %d for model %s", dim, settings.embeddings_model)
        await self.setup_schema(embedding_dim=dim)

        # 2. Check if vectors already exist in PostgreSQL for this URL
        async with self._pool.connection() as conn:
            await register_vector_async(conn)
            async with conn.cursor() as cur:
                if not force_refresh:
                    await cur.execute(
                        f"SELECT COUNT(*) FROM {self.TABLE_NAME} WHERE url_hash = %s;",
                        (self._url_hash,),
                    )
                    row = await cur.fetchone()
                    existing_count = row[0] if row else 0
                    if existing_count > 0:
                        logger.info(
                            "Found %d existing document chunks in PostgreSQL (pgvector) for url_hash=%s. Skipping re-indexing.",
                            existing_count,
                            self._url_hash,
                        )
                        return

                if force_refresh:
                    logger.info("Force refresh: purging existing chunks for url_hash=%s", self._url_hash)
                    await cur.execute(
                        f"DELETE FROM {self.TABLE_NAME} WHERE url_hash = %s;",
                        (self._url_hash,),
                    )

        # 3. Scrape and extract web content
        logger.info("Extracting web content from %s...", settings.web_source_url)
        raw_text = extract_and_clean_web_content(settings.web_source_url)

        # 4. Split into chunks
        chunks = split_text_into_chunks(
            raw_text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        logger.info("Generated %d chunks from %s. Computing embeddings (this may take a few seconds)...", len(chunks), settings.web_source_url)

        embeddings_service = self.get_embeddings()
        vectors = await embeddings_service.aembed_documents(chunks)

        logger.info("Inserting %d embeddings into PostgreSQL table '%s'...", len(chunks), self.TABLE_NAME)
        insert_query = f"""
            INSERT INTO {self.TABLE_NAME} (
                url_hash, source_url, chunk_index, content, metadata, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s);
        """

        async with self._pool.connection() as conn:
            await register_vector_async(conn)
            async with conn.cursor() as cur:
                for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
                    meta = json.dumps({"source": settings.web_source_url, "chunk_id": idx})
                    await cur.execute(
                        insert_query,
                        (
                            self._url_hash,
                            settings.web_source_url,
                            idx,
                            chunk,
                            meta,
                            vector,
                        ),
                    )

        logger.info("Successfully stored all %d document embeddings in PostgreSQL via pgvector.", len(chunks))

    async def aretrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Perform semantic similarity search using pgvector cosine distance.

        Args:
            query: The user query string.
            k: Number of top similar chunks to retrieve.

        Returns:
            List of relevant Document objects.
        """
        if self._pool is None:
            raise RuntimeError("Database connection pool is not configured.")
        
        logger.debug("Generating embedding for search query: %s", query)

        k = k or settings.retrieval_k
        embeddings_service = self.get_embeddings()
        raw_query_vector = await embeddings_service.aembed_query(query)
        
        # Convert list of floats to numpy array so pgvector / psycopg adapters bind it as pgvector rather than double precision[]
        query_vector = np.array(raw_query_vector, dtype=np.float32)

        search_query = f"""
            SELECT content, metadata, 1 - (embedding <=> %s) AS similarity
            FROM {self.TABLE_NAME}
            WHERE url_hash = %s
            ORDER BY embedding <=> %s
            LIMIT %s;
        """

        async with self._pool.connection() as conn:
            await register_vector_async(conn)
            async with conn.cursor() as cur:
                await cur.execute(
                    search_query,
                    (query_vector, self._url_hash, query_vector, k),
                )
                rows = await cur.fetchall()

        documents = []
        for row in rows:
            content, meta, similarity = row
            metadata = meta if isinstance(meta, dict) else json.loads(meta or "{}")
            metadata["similarity"] = float(similarity) if similarity is not None else 0.0
            documents.append(Document(page_content=content, metadata=metadata))

        logger.debug("Retrieved %d chunks via pgvector cosine distance.", len(documents))
        return documents


# Global instance
rag_manager = PGVectorRAGManager()
