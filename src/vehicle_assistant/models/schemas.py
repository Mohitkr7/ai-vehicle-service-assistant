from pydantic import BaseModel, Field
from typing import List, Optional


class ChatRequest(BaseModel):
    """Request schema for the chat endpoint."""
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask the vehicle assistant",
        example="What is the recommended oil change interval?",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve",
    )
    session_id: str = Field(
        default="default",
        description="Session ID for conversation memory",
        example="user_123",
    )


class SourceDocument(BaseModel):
    """A single source document used to generate the answer."""
    content: str = Field(description="The text content of the chunk")
    source: str = Field(description="Source file name")
    score: float = Field(description="Relevance score 0-1")
    page: Optional[int] = Field(default=None, description="Page number for PDFs")
    sheet: Optional[str] = Field(default=None, description="Sheet name for Excel")


class ChatResponse(BaseModel):
    """Response schema for the chat endpoint."""
    question: str = Field(description="The original question")
    answer: str = Field(description="The AI generated answer")
    sources: List[SourceDocument] = Field(
        description="Documents used to generate the answer"
    )
    total_sources: int = Field(description="Total number of sources used")
    session_id: str = Field(description="Session ID for this conversation")


class ClearMemoryRequest(BaseModel):
    """Request to clear conversation memory."""
    session_id: str = Field(description="Session ID to clear")


class ClearMemoryResponse(BaseModel):
    """Response after clearing memory."""
    message: str
    session_id: str


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: str