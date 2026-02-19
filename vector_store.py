"""
rag/vector_store.py - FAISS-based vector store management.

Handles: create, persist, load, query, and per-document namespacing.
"""
import os
import pickle
import shutil
from pathlib import Path
from typing import Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from config import settings


# ── Embedding Factory ─────────────────────────────────────────────────────────

def _get_embeddings():
    """Return the configured embedding model instance."""
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
        )
    else:
        # HuggingFace - runs locally, no API key needed
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


# ── VectorStoreManager ────────────────────────────────────────────────────────

class VectorStoreManager:
    """
    Manages per-document FAISS indices stored under:
        <faiss_index_path>/<doc_id>/
    Each document gets its own isolated vector store.
    """

    def __init__(self):
        self.base_path = Path(settings.faiss_index_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._embeddings = None  # lazy init

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = _get_embeddings()
        return self._embeddings

    def _index_dir(self, doc_id: str) -> Path:
        return self.base_path / doc_id

    # ── Create / Persist ──────────────────────────────────────────────────────

    def create_index(self, doc_id: str, documents: list[Document]) -> FAISS:
        """
        Build a new FAISS index from documents and persist it to disk.
        Overwrites any existing index for the same doc_id.
        """
        index_dir = self._index_dir(doc_id)
        if index_dir.exists():
            shutil.rmtree(index_dir)
        index_dir.mkdir(parents=True)

        store = FAISS.from_documents(documents, self.embeddings)
        store.save_local(str(index_dir))
        return store

    # ── Load ──────────────────────────────────────────────────────────────────

    def load_index(self, doc_id: str) -> Optional[FAISS]:
        """Load an existing FAISS index for doc_id. Returns None if not found."""
        index_dir = self._index_dir(doc_id)
        if not index_dir.exists():
            return None
        try:
            return FAISS.load_local(
                str(index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception:
            return None

    def index_exists(self, doc_id: str) -> bool:
        return self._index_dir(doc_id).exists()

    # ── Query ─────────────────────────────────────────────────────────────────

    def similarity_search(
        self, doc_id: str, query: str, k: int = 6
    ) -> list[Document]:
        """Return top-k chunks most similar to query."""
        store = self.load_index(doc_id)
        if store is None:
            raise FileNotFoundError(f"No vector index found for doc_id={doc_id!r}")
        return store.similarity_search(query, k=k)

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete_index(self, doc_id: str) -> bool:
        index_dir = self._index_dir(doc_id)
        if index_dir.exists():
            shutil.rmtree(index_dir)
            return True
        return False

    # ── List ──────────────────────────────────────────────────────────────────

    def list_doc_ids(self) -> list[str]:
        return [d.name for d in self.base_path.iterdir() if d.is_dir()]


# ── Singleton ─────────────────────────────────────────────────────────────────
vector_store_manager = VectorStoreManager()
