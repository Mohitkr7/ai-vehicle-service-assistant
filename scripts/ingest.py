"""
Run this script ONCE to ingest all documents into ChromaDB.

Usage:
    python scripts/ingest.py
"""
import sys
from pathlib import Path

# Add src to path so we can import vehicle_assistant
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import structlog  # type: ignore[import-not-found]
except ImportError:
    import logging
    structlog = logging

from vehicle_assistant.core.embedder import EmbeddingService
from vehicle_assistant.db.vector_store import VectorStore
from vehicle_assistant.ingestion.pipeline import IngestionPipeline
from vehicle_assistant.utils.logger import setup_logging

setup_logging("INFO")
logger = structlog.get_logger(__name__)


def main():
    logger.info("ingest.starting")

    # Step 1 — Load and chunk all documents
    logger.info("ingest.step1", msg="Loading documents...")
    pipeline = IngestionPipeline()
    chunks = pipeline.run("data/documents")
    logger.info("ingest.step1_complete", chunks=len(chunks))

    # Step 2 — Connect to vector store
    vector_store = VectorStore()

    # Skip if already ingested
    if not vector_store.is_empty():
        logger.warning(
            "ingest.already_done",
            existing=vector_store.count(),
            msg="Vector store already has data. Delete data/chroma_db to re-ingest.",
        )
        return

    # Step 3 — Create embeddings
    logger.info("ingest.step2", msg="Creating embeddings... this may take a while")
    embedder = EmbeddingService()
    texts = [chunk.content for chunk in chunks]
    embeddings = embedder.embed_batch(texts)
    logger.info("ingest.step2_complete", embeddings=len(embeddings))

    # Step 4 — Store in ChromaDB
    logger.info("ingest.step3", msg="Storing in ChromaDB...")
    vector_store.add_chunks(chunks, embeddings)
    logger.info(
        "ingest.complete",
        total_stored=vector_store.count(),
    )


if __name__ == "__main__":
    main()