from pathlib import Path

try:
    import structlog  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback for environments without structlog
    structlog = None

from vehicle_assistant.ingestion.chunker import Chunk, DocumentChunker
from vehicle_assistant.ingestion.loader import DocumentLoader


class _FallbackLogger:
    def info(self, message, *args, **kwargs):
        return None

    def warning(self, message, *args, **kwargs):
        return None


logger = structlog.get_logger(__name__) if structlog is not None else _FallbackLogger()


class IngestionPipeline:
    """
    Ties the loader and chunker together.
    
    Usage:
        pipeline = IngestionPipeline()
        chunks = pipeline.run("data/documents")
    """

    def __init__(self):
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker()

    def run(self, documents_dir: str | Path) -> list[Chunk]:
        """
        Run the full ingestion pipeline.
        
        1. Load all files from directory
        2. Chunk all documents
        3. Return chunks ready for embedding
        """
        directory = Path(documents_dir)
        
        if not directory.exists():
            raise FileNotFoundError(
                f"Documents directory not found: {directory}"
            )
        
        logger.info("pipeline.starting", directory=str(directory))
        
        # Step 1 — Load all documents
        documents = self.loader.load_directory(directory)
        
        if not documents:
            logger.warning("pipeline.no_documents_found")
            return []
        
        # Step 2 — Chunk all documents
        chunks = self.chunker.chunk_documents(documents)
        
        logger.info(
            "pipeline.complete",
            documents=len(documents),
            chunks=len(chunks),
        )
        
        return chunks