"""
storage/json_store.py - Persistent JSON storage for extracted form data.

Records are stored as individual JSON files:
    <extracted_data_dir>/<record_id>.json

A manifest file (manifest.json) tracks all records for fast listing.
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import settings
from schemas import ExtractionRecord


class JSONStore:
    """
    Simple file-based JSON storage for extraction records.
    Each record is an ExtractionRecord written to its own .json file.
    Thread-safety note: no locking – suitable for single-process dev use.
    For production, swap with a proper DB (PostgreSQL, MongoDB, etc.).
    """

    def __init__(self):
        self.base = Path(settings.extracted_data_dir)
        self.base.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.base / "manifest.json"

    # ── Manifest helpers ──────────────────────────────────────────────────────

    def _load_manifest(self) -> dict[str, dict]:
        if self._manifest_path.exists():
            try:
                return json.loads(self._manifest_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_manifest(self, manifest: dict[str, dict]) -> None:
        self._manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False)
        )

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def save(
        self, doc_id: str, filename: str, data: dict[str, Any]
    ) -> ExtractionRecord:
        """
        Persist an extraction result. Returns the saved record.
        Each call creates a NEW record (multiple extractions per document allowed).
        """
        record_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        record = ExtractionRecord(
            record_id=record_id,
            doc_id=doc_id,
            filename=filename,
            extracted_at=now,
            data=data,
        )

        # Write individual record file
        record_path = self.base / f"{record_id}.json"
        record_path.write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )

        # Update manifest
        manifest = self._load_manifest()
        manifest[record_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "extracted_at": now,
        }
        self._save_manifest(manifest)

        return record

    def get(self, record_id: str) -> Optional[ExtractionRecord]:
        """Load a single record by ID."""
        path = self.base / f"{record_id}.json"
        if not path.exists():
            return None
        return ExtractionRecord.model_validate_json(path.read_text())

    def list_all(self) -> list[ExtractionRecord]:
        """Return all stored records, sorted newest first."""
        manifest = self._load_manifest()
        records: list[ExtractionRecord] = []
        for record_id in manifest:
            r = self.get(record_id)
            if r:
                records.append(r)
        # Sort newest first
        records.sort(key=lambda r: r.extracted_at, reverse=True)
        return records

    def list_by_doc(self, doc_id: str) -> list[ExtractionRecord]:
        """Return records for a specific document."""
        return [r for r in self.list_all() if r.doc_id == doc_id]

    def update(self, record_id: str, data: dict[str, Any]) -> Optional[ExtractionRecord]:
        """Update the data field of an existing record."""
        record = self.get(record_id)
        if record is None:
            return None
        updated = record.model_copy(update={"data": data})
        path = self.base / f"{record_id}.json"
        path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        return updated

    def delete(self, record_id: str) -> bool:
        """Delete a record. Returns True if it existed."""
        path = self.base / f"{record_id}.json"
        if not path.exists():
            return False
        path.unlink()
        manifest = self._load_manifest()
        manifest.pop(record_id, None)
        self._save_manifest(manifest)
        return True

    def export_dataset(self) -> list[dict[str, Any]]:
        """
        Export ALL records as a flat list of data dicts.
        This is the dataset endpoint consumed by other LLMs.
        """
        return [r.data for r in self.list_all()]


# Singleton
json_store = JSONStore()
