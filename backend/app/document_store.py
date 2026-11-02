"""Document Store and Registry module for managing uploaded documents and metadata."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid

MANIFEST_FILENAME = "documents_manifest.json"
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


@dataclass
class DocumentRecord:
    """Metadata record for an uploaded document."""

    document_id: str
    filename: str
    stored_filename: str
    extension: str
    file_size: int
    character_count: int
    uploaded_at: str
    indexed: bool = False
    indexed_at: Optional[str] = None
    chunks_indexed: int = 0
    chunk_summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DocumentRegistry:
    """Thread-safe persistent document registry tracking uploaded files and metadata."""

    def __init__(self, storage_dir: Path | str) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.storage_dir / MANIFEST_FILENAME
        self._lock = threading.RLock()
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        """Load manifest from disk and discover any unmanifested documents."""
        with self._lock:
            if self.manifest_path.is_file():
                try:
                    with open(self.manifest_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        self._documents = data
                    else:
                        self._documents = {}
                except Exception:
                    self._documents = {}
            else:
                self._documents = {}

            # Discover existing documents on disk that are not in manifest
            self._discover_existing_files()

    def _discover_existing_files(self) -> None:
        """Discover existing document files on disk and create baseline registry entries."""
        modified = False
        try:
            for item in self.storage_dir.iterdir():
                if not item.is_file() or item.name == MANIFEST_FILENAME or item.name == ".gitkeep":
                    continue

                ext = item.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    continue

                stem = item.stem
                # Check if this document or stored_filename is already registered
                already_known = False
                for rec in self._documents.values():
                    if rec.get("stored_filename") == item.name or rec.get("document_id") == stem:
                        already_known = True
                        break

                if not already_known:
                    doc_id = stem
                    try:
                        file_size = item.stat().st_size
                    except OSError:
                        file_size = 0

                    record = DocumentRecord(
                        document_id=doc_id,
                        filename=item.name,
                        stored_filename=item.name,
                        extension=ext,
                        file_size=file_size,
                        character_count=0,
                        uploaded_at=datetime.now(timezone.utc).isoformat(),
                        indexed=False,
                    )
                    self._documents[doc_id] = record.to_dict()
                    modified = True

            if modified:
                self._save_unlocked()
        except OSError:
            pass

    def _save_unlocked(self) -> None:
        """Atomically persist manifest to disk."""
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix="manifest_", suffix=".tmp", dir=str(self.storage_dir)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(self._documents, f, ensure_ascii=False, indent=2)
            # Atomic replacement
            os.replace(tmp_path, self.manifest_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise

    def save(self) -> None:
        """Thread-safe public save method."""
        with self._lock:
            self._save_unlocked()

    def register_document(
        self,
        document_id: str,
        filename: str,
        stored_filename: str,
        extension: str,
        file_size: int,
        character_count: int = 0,
        chunk_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Register a newly uploaded document record."""
        clean_id = document_id.strip()
        record = DocumentRecord(
            document_id=clean_id,
            filename=filename,
            stored_filename=stored_filename,
            extension=extension.lower(),
            file_size=file_size,
            character_count=character_count,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            indexed=False,
            chunk_summary=chunk_summary,
        )
        with self._lock:
            self._documents[clean_id] = record.to_dict()
            self._save_unlocked()
        return self._documents[clean_id]

    def get_document(self, document_id_or_filename: str) -> Optional[Dict[str, Any]]:
        """Lookup a document record by document_id, stored_filename, or stem."""
        clean = document_id_or_filename.strip()
        if not clean:
            return None

        with self._lock:
            # 1. Direct document_id match
            if clean in self._documents:
                return dict(self._documents[clean])

            # 2. Match by stored_filename or stem
            stem = Path(clean).stem
            for rec in self._documents.values():
                if rec.get("stored_filename") == clean or rec.get("document_id") == stem:
                    return dict(rec)

            # 3. Check if physical file exists in storage_dir and auto-register
            for ext in SUPPORTED_EXTENSIONS:
                candidate = self.storage_dir / f"{clean}{ext}"
                if candidate.is_file():
                    new_rec = self.register_document(
                        document_id=clean,
                        filename=candidate.name,
                        stored_filename=candidate.name,
                        extension=ext,
                        file_size=candidate.stat().st_size,
                    )
                    return dict(new_rec)

            direct_file = self.storage_dir / clean
            if direct_file.is_file() and direct_file.suffix.lower() in SUPPORTED_EXTENSIONS:
                new_rec = self.register_document(
                    document_id=stem,
                    filename=direct_file.name,
                    stored_filename=direct_file.name,
                    extension=direct_file.suffix.lower(),
                    file_size=direct_file.stat().st_size,
                )
                return dict(new_rec)

        return None

    def mark_as_indexed(
        self,
        document_id: str,
        chunks_indexed: int,
    ) -> Optional[Dict[str, Any]]:
        """Update indexing status of a document."""
        clean_id = document_id.strip()
        with self._lock:
            # Find the record key
            target_key = None
            if clean_id in self._documents:
                target_key = clean_id
            else:
                stem = Path(clean_id).stem
                for k, rec in self._documents.items():
                    if rec.get("stored_filename") == clean_id or rec.get("document_id") == stem:
                        target_key = k
                        break

            if target_key:
                self._documents[target_key]["indexed"] = True
                self._documents[target_key]["indexed_at"] = datetime.now(timezone.utc).isoformat()
                self._documents[target_key]["chunks_indexed"] = chunks_indexed
                self._save_unlocked()
                return dict(self._documents[target_key])

        return None

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return list of all registered document records."""
        with self._lock:
            return [dict(rec) for rec in self._documents.values()]

    def delete_document(self, document_id: str) -> bool:
        """Remove document record and physical file."""
        clean_id = document_id.strip()
        with self._lock:
            rec = self.get_document(clean_id)
            if not rec:
                return False

            key = rec["document_id"]
            stored_file = rec.get("stored_filename")
            if stored_file:
                target_file = self.storage_dir / stored_file
                if target_file.is_file():
                    try:
                        target_file.unlink()
                    except OSError:
                        pass

            self._documents.pop(key, None)
            self._save_unlocked()
            return True


# Cache of DocumentRegistry instances by directory path
_registries: Dict[str, DocumentRegistry] = {}
_registry_lock = threading.RLock()


def get_document_registry(storage_dir: Path | str) -> DocumentRegistry:
    """Factory/getter returning a cached DocumentRegistry for the given storage directory."""
    dir_path = str(Path(storage_dir).resolve())
    with _registry_lock:
        if dir_path not in _registries:
            _registries[dir_path] = DocumentRegistry(dir_path)
        return _registries[dir_path]


def generate_document_id() -> str:
    """Generate a unique document identifier (32-character hex UUID)."""
    return uuid.uuid4().hex


__all__ = [
    "MANIFEST_FILENAME",
    "DocumentRecord",
    "DocumentRegistry",
    "get_document_registry",
    "generate_document_id",
]

