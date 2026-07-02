from typing import List

import structlog
from sentence_transformers import SentenceTransformer

logger = structlog.get_logger(__name__)


class EmbeddingService:
    """
    Converts text into vector embeddings using HuggingFace.

    Model: all-MiniLM-L6-v2
    - Free and runs locally on your computer
    - 384 dimensions
    - Fast and accurate for semantic search
    - Downloads once and caches locally
    """

    def __init__(self):
        logger.info("embedder.loading_model")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.batch_size = 100
        logger.info("embedder.model_ready")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Convert a list of texts into embeddings."""
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
        )
        # Convert numpy array to list of lists
        result = embeddings.tolist()
        logger.info("embeddings.created", count=len(result))
        return result

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed texts in batches to handle large datasets."""
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i: i + self.batch_size]

            logger.info(
                "embeddings.batch",
                **{
                    "batch_num": i // self.batch_size + 1,
                    "total_batches": (len(texts) - 1) // self.batch_size + 1,
                    "batch_size": len(batch),
                }
            )

            embeddings = self.embed_texts(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single user query.
        Used at search time to find similar chunks.
        """
        embedding = self.model.encode([query])
        return embedding[0].tolist()