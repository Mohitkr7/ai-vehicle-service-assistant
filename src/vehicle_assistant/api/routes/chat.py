import structlog
from fastapi import APIRouter, HTTPException

from vehicle_assistant.models.schemas import (
    ChatRequest,
    ChatResponse,
    ClearMemoryRequest,
    ClearMemoryResponse,
    SourceDocument,
)
from vehicle_assistant.core.rag_pipeline import RAGPipeline

logger = structlog.get_logger(__name__)
router = APIRouter()

_pipeline = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask the Vehicle Service Assistant",
)
async def chat(request: ChatRequest) -> ChatResponse:
    """Main chat endpoint with conversation memory."""
    try:
        pipeline = get_pipeline()
        response = pipeline.query(
            question=request.question,
            top_k=request.top_k,
            session_id=request.session_id,
        )

        sources = []
        for chunk in response.sources:
            sources.append(SourceDocument(
                content=chunk["content"][:500],
                source=chunk["metadata"].get("source", "Unknown"),
                score=chunk["score"],
                page=chunk["metadata"].get("page"),
                sheet=chunk["metadata"].get("sheet"),
            ))

        return ChatResponse(
            question=request.question,
            answer=response.answer,
            sources=sources,
            total_sources=len(sources),
            session_id=request.session_id,
        )

    except Exception as e:
        logger.error("chat.error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/chat/clear",
    response_model=ClearMemoryResponse,
    summary="Clear conversation memory",
)
async def clear_memory(request: ClearMemoryRequest) -> ClearMemoryResponse:
    """Clear conversation history for a session."""
    pipeline = get_pipeline()
    pipeline.clear_memory(request.session_id)
    return ClearMemoryResponse(
        message="Conversation memory cleared successfully",
        session_id=request.session_id,
    )