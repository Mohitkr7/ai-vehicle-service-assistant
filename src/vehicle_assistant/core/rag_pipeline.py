from dataclasses import dataclass
from typing import List

import structlog

from vehicle_assistant.core.embedder import EmbeddingService
from vehicle_assistant.core.generator import LLMGenerator
from vehicle_assistant.core.memory import ConversationMemory, MemoryManager
from vehicle_assistant.db.vector_store import VectorStore

logger = structlog.get_logger(__name__)


@dataclass
class RAGResponse:
    answer: str
    sources: List[dict]


class RAGPipeline:
    def __init__(self):
        logger.info("rag_pipeline.initializing")
        self.embedder = EmbeddingService()
        self.vector_store = VectorStore()
        self.generator = LLMGenerator()
        self.memory_manager = MemoryManager()
        logger.info("rag_pipeline.ready")

    def query(
        self,
        question: str,
        top_k: int = 5,
        session_id: str = "default",
    ) -> RAGResponse:
        logger.info(
            "rag.query_received",
            **{
                "question": question[:100],
                "session_id": session_id,
            }
        )

        # Get memory for this session
        memory = self.memory_manager.get_or_create(session_id)

        # Embed the question
        query_embedding = self.embedder.embed_query(question)

        # Retrieve relevant chunks
        relevant_chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if not relevant_chunks:
            return RAGResponse(
                answer="I could not find relevant information to answer your question.",
                sources=[],
            )

        # Generate answer with memory
        answer = self.generator.generate(
            question=question,
            context_chunks=relevant_chunks,
            memory=memory,
        )

        # Save to memory
        memory.add_user_message(question)
        memory.add_assistant_message(answer)

        return RAGResponse(
            answer=answer,
            sources=relevant_chunks,
        )

    def clear_memory(self, session_id: str) -> None:
        self.memory_manager.clear_session(session_id)
        logger.info("memory.cleared", session_id=session_id)