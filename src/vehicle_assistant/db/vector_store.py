from pathlib import Path
from typing import Any, List

try:
    import chromadb  # type: ignore[import]
except ImportError:  # pragma: no cover - optional dependency
    chromadb = None  # type: ignore[assignment]

try:
    import structlog  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    class _NoOpLogger:
        def info(self, *args: Any, **kwargs: Any) -> None:
            pass

        def warning(self, *args: Any, **kwargs: Any) -> None:
            pass

        def error(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _StructlogFallback:
        @staticmethod
        def get_logger(_name: str) -> _NoOpLogger:
            return _NoOpLogger()

    structlog = _StructlogFallback()  # type: ignore[assignment]

try:
    from chromadb.config import Settings as ChromaSettings  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback for environments without the module
    class ChromaSettings:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

from vehicle_assistant.config import settings
from vehicle_assistant.ingestion.chunker import Chunk

logger = structlog.get_logger(__name__)


class VectorStore:
    """
    Stores and searches document chunks using ChromaDB.
    
    ChromaDB is a local vector database — no server needed.
    It stores vectors on disk and loads them on startup.
    """

    def __init__(self):
        # Create the storage directory if it doesn't exist
        Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        
        # Connect to ChromaDB with persistent storage
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        
        # Get or create our collection
        # A collection is like a table in a database
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )
        
        logger.info(
            "vector_store.ready",
            collection=settings.chroma_collection_name,
            documents=self.collection.count(),
        )

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
    ) -> None:
        """
        Store chunks and their embeddings in ChromaDB.
        
        Each chunk needs:
        - unique id
        - embedding vector
        - original text
        - metadata (source file, page, etc.)
        """
        if not chunks:
            return

        # Process in batches of 500
        batch_size = 500
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i: i + batch_size]
            batch_embeddings = embeddings[i: i + batch_size]
            
            self.collection.add(
                ids=[f"chunk_{i + j}" for j in range(len(batch_chunks))],
                embeddings=batch_embeddings,
                documents=[c.content for c in batch_chunks],
                metadatas=[c.metadata for c in batch_chunks],
            )
            
            logger.info(
                "vector_store.batch_added",
                batch=i // batch_size + 1,
                count=len(batch_chunks),
            )

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[dict]:
        """
        Find the most similar chunks to a query.
        
        Returns the top_k most relevant chunks
        with their text and metadata.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format results into clean dicts
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "content": doc,
                "metadata": meta,
                "score": round(1 - dist, 4),  # Convert distance to similarity
            })
        
        logger.info(
            "vector_store.search_complete",
            results=len(chunks),
            top_score=chunks[0]["score"] if chunks else 0,
        )
        
        return chunks

    def count(self) -> int:
        """Return total number of chunks stored."""
        return self.collection.count()

    def is_empty(self) -> bool:
        """Check if the vector store has any documents."""
        return self.collection.count() == 0