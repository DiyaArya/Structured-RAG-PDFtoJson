"""
main.py - FastAPI application entry point.

Routes:
  POST   /api/upload            - Upload and index a PDF
  POST   /api/chat              - Chat with the React agent (extract / query)
  GET    /api/records           - List all extracted records
  GET    /api/records/{id}      - Get a single record
  PUT    /api/records/{id}      - Update a record's data
  DELETE /api/records/{id}      - Delete a record
  GET    /api/dataset           - Export full dataset (for downstream LLMs)
  DELETE /api/documents/{doc_id} - Remove a document and its index
  GET    /health                - Health check
"""
import os
import uuid
import asyncio
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import FastAPI, File, HTTPException, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from schemas import (
    ChatRequest, ChatResponse,
    ExtractionListResponse, ExtractionUpdateRequest,
    HealthResponse, UploadResponse,
)
from pdf_processor import extract_pages, pages_to_documents
from vector_store import vector_store_manager
from extraction_agent import run_extraction
from json_store import json_store


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Structured RAG Chatbot API",
    description="PDF form extraction via React Agent + FAISS RAG",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory document registry: doc_id -> {filename, pages}
_doc_registry: dict[str, dict] = {}

os.makedirs(settings.uploads_dir, exist_ok=True)
os.makedirs(settings.extracted_data_dir, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_doc_or_404(doc_id: str) -> dict:
    if doc_id not in _doc_registry:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found. Please upload the PDF first.",
        )
    return _doc_registry[doc_id]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        vector_store="FAISS",
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF, extract text, build FAISS index.
    Returns a doc_id used for all subsequent requests.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    safe_name = f"{doc_id}_{file.filename}"
    upload_path = Path(settings.uploads_dir) / safe_name

    # Save file
    async with aiofiles.open(upload_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    # Extract pages (run in threadpool to avoid blocking event loop)
    loop = asyncio.get_event_loop()
    pages, page_count = await loop.run_in_executor(
        None, extract_pages, str(upload_path)
    )

    # Build vector index
    documents = pages_to_documents(pages, doc_id, file.filename)
    await loop.run_in_executor(
        None, vector_store_manager.create_index, doc_id, documents
    )

    # Store in registry
    _doc_registry[doc_id] = {
        "filename": file.filename,
        "pages": pages,
        "page_count": page_count,
        "upload_path": str(upload_path),
    }

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        page_count=page_count,
        message=f"PDF uploaded and indexed successfully. {page_count} page(s) processed.",
    )


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the React agent for a specific document.
    The agent will extract structured JSON and/or answer questions.
    """
    doc = _get_doc_or_404(request.doc_id)

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        run_extraction,
        request.doc_id,
        doc["pages"],
        request.message,
    )

    # Auto-save if JSON was extracted
    saved_record = None
    if result.get("extracted_json"):
        saved_record = json_store.save(
            doc_id=request.doc_id,
            filename=doc["filename"],
            data=result["extracted_json"],
        )

    return ChatResponse(
        answer=result["answer"],
        extracted_json=result.get("extracted_json"),
        session_id=request.session_id,
        doc_id=request.doc_id,
    )


@app.get("/api/records", response_model=ExtractionListResponse)
async def list_records(doc_id: str | None = None):
    """List all extraction records, optionally filtered by doc_id."""
    if doc_id:
        records = json_store.list_by_doc(doc_id)
    else:
        records = json_store.list_all()
    return ExtractionListResponse(records=records, total=len(records))


@app.get("/api/records/{record_id}")
async def get_record(record_id: str):
    """Retrieve a single extraction record."""
    record = json_store.get(record_id)
    if not record:
        raise HTTPException(status_code=404, detail="Record not found.")
    return record


@app.put("/api/records/{record_id}")
async def update_record(record_id: str, body: ExtractionUpdateRequest):
    """Manually update the data in an extraction record."""
    record = json_store.update(record_id, body.data)
    if not record:
        raise HTTPException(status_code=404, detail="Record not found.")
    return record


@app.delete("/api/records/{record_id}")
async def delete_record(record_id: str):
    """Delete an extraction record."""
    deleted = json_store.delete(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Record not found.")
    return {"deleted": True, "record_id": record_id}


@app.get("/api/dataset")
async def export_dataset():
    """
    Export the full extracted dataset as a JSON array.
    This endpoint is designed for consumption by downstream LLMs.
    """
    data = json_store.export_dataset()
    return JSONResponse(content={"dataset": data, "count": len(data)})


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document, its vector index, and all associated records."""
    if doc_id not in _doc_registry:
        raise HTTPException(status_code=404, detail="Document not found in current session.")

    doc = _doc_registry.pop(doc_id)
    vector_store_manager.delete_index(doc_id)

    # Delete upload file
    upload_path = Path(doc.get("upload_path", ""))
    if upload_path.exists():
        upload_path.unlink()

    return {"deleted": True, "doc_id": doc_id}


# ── Dev Server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
