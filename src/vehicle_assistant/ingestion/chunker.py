from dataclasses import dataclass

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter

from vehicle_assistant.ingestion.loader import Document

logger = structlog.get_logger(__name__)


@dataclass
class Chunk:
    """
    A small piece of a Document ready for embedding.

    content  — the actual text chunk
    metadata — inherited from parent Document plus chunk info
    """
    content: str
    metadata: dict


class DocumentChunker:
    """
    Splits Documents into smaller Chunks.

    Why chunk?
    1. LLMs have token limits
    2. Smaller chunks = more precise retrieval
    3. Embeddings work better on focused text
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single Document into multiple Chunks."""

        if len(document.content.strip()) < 50:
            return []

        texts = self.splitter.split_text(document.content)

        chunks = []
        for idx, text in enumerate(texts):
            chunk_metadata = {
                **document.metadata,
                "chunk_index": idx,
                "total_chunks": len(texts),
            }
            chunks.append(Chunk(
                content=text,
                metadata=chunk_metadata,
            ))

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split a list of Documents into Chunks."""
        all_chunks = []

        for document in documents:
            chunks = self.chunk_document(document)
            all_chunks.extend(chunks)

        # Fixed — use bind instead of keyword arguments
        logger.info(
            "chunker.complete",
            **{
                "input_documents": len(documents),
                "output_chunks": len(all_chunks),
            }
        )

        return all_chunks