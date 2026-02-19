"""
rag/pdf_processor.py - PDF text extraction and chunking.

Uses pdfplumber for accurate text + layout extraction from forms.
Falls back to pypdf for simple text extraction.
"""
import pdfplumber
import pypdf
import re
from pathlib import Path
from typing import Optional
from langchain.schema import Document


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalise whitespace while preserving meaningful line breaks."""
    # Collapse runs of spaces/tabs but keep newlines
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_with_pdfplumber(path: str) -> tuple[list[str], int]:
    """Return (pages_text_list, page_count) via pdfplumber (form-aware)."""
    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # Extract tables first
            tables = page.extract_tables()
            table_text = ""
            for table in tables:
                for row in table:
                    if row:
                        cells = [str(c).strip() if c else "" for c in row]
                        table_text += " | ".join(cells) + "\n"

            # Plain text
            raw = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            combined = raw + "\n" + table_text if table_text else raw
            pages.append(_clean_text(combined))
    return pages, len(pages)


def _extract_with_pypdf(path: str) -> tuple[list[str], int]:
    """Fallback extraction using pypdf."""
    pages: list[str] = []
    reader = pypdf.PdfReader(path)
    for page in reader.pages:
        raw = page.extract_text() or ""
        pages.append(_clean_text(raw))
    return pages, len(pages)


# ── Public API ────────────────────────────────────────────────────────────────

def extract_pages(pdf_path: str) -> tuple[list[str], int]:
    """
    Extract text from all pages of a PDF.

    Returns:
        (pages, page_count): list of page text strings and total count.
    """
    try:
        pages, count = _extract_with_pdfplumber(pdf_path)
        # If pdfplumber gave mostly empty pages, fall back
        non_empty = sum(1 for p in pages if len(p) > 20)
        if non_empty < max(1, count // 2):
            raise ValueError("pdfplumber returned too few non-empty pages")
        return pages, count
    except Exception:
        return _extract_with_pypdf(pdf_path)


def pages_to_documents(
    pages: list[str],
    doc_id: str,
    filename: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Convert pages into LangChain Documents with metadata.
    Each page is kept as a single document plus optionally split into chunks.
    """
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    docs: list[Document] = []
    for page_num, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        # Page-level metadata
        meta = {
            "doc_id": doc_id,
            "filename": filename,
            "page": page_num,
            "total_pages": len(pages),
        }
        chunks = splitter.split_text(text)
        for chunk_idx, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={**meta, "chunk": chunk_idx},
            ))

    return docs


def full_text(pages: list[str]) -> str:
    """Join all pages into a single string (for whole-document prompting)."""
    return "\n\n".join(f"[Page {i+1}]\n{p}" for i, p in enumerate(pages) if p.strip())
