"""
models/schemas.py - Pydantic models for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Any, Optional
from datetime import datetime


# ── Upload ────────────────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    page_count: int
    message: str


# ── Chat / Agent ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    doc_id: str = Field(..., description="ID of the uploaded document")
    message: str = Field(..., description="User's question or extraction command")
    session_id: Optional[str] = Field(None, description="Optional session tracking ID")


class ChatResponse(BaseModel):
    answer: str
    extracted_json: Optional[dict[str, Any]] = None
    session_id: Optional[str] = None
    doc_id: str


# ── Extraction Record ─────────────────────────────────────────────────────────

class ExtractionRecord(BaseModel):
    record_id: str
    doc_id: str
    filename: str
    extracted_at: str  # ISO timestamp
    data: dict[str, Any]


class ExtractionListResponse(BaseModel):
    records: list[ExtractionRecord]
    total: int


class ExtractionUpdateRequest(BaseModel):
    data: dict[str, Any]


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding_provider: str
    vector_store: str
