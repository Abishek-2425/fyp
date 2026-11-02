"""Unit tests for DocumentRegistry and DocumentStore."""

from pathlib import Path
import pytest

from backend.app.document_store import (
    MANIFEST_FILENAME,
    DocumentRecord,
    DocumentRegistry,
    generate_document_id,
    get_document_registry,
)


def test_generate_document_id():
    """Verify generated document IDs are valid 32-character hexadecimal UUIDs."""
    doc_id1 = generate_document_id()
    doc_id2 = generate_document_id()
    assert len(doc_id1) == 32
    assert len(doc_id2) == 32
    assert doc_id1 != doc_id2
    assert all(c in "0123456789abcdef" for c in doc_id1)


def test_document_registry_register_and_get(tmp_path: Path):
    """Verify registering a document record and retrieving it."""
    registry = DocumentRegistry(tmp_path)
    doc_id = generate_document_id()
    stored_name = f"{doc_id}.pdf"

    # Create dummy physical file
    (tmp_path / stored_name).write_bytes(b"%PDF-1.4 dummy content")

    rec = registry.register_document(
        document_id=doc_id,
        filename="test_report.pdf",
        stored_filename=stored_name,
        extension=".pdf",
        file_size=len(b"%PDF-1.4 dummy content"),
        character_count=100,
        chunk_summary={"total_chunks": 2, "chunk_size": 180, "chunk_overlap": 35},
    )

    assert rec["document_id"] == doc_id
    assert rec["filename"] == "test_report.pdf"
    assert rec["stored_filename"] == stored_name
    assert rec["extension"] == ".pdf"
    assert rec["indexed"] is False

    # Lookup by exact document_id
    lookup1 = registry.get_document(doc_id)
    assert lookup1 is not None
    assert lookup1["document_id"] == doc_id
    assert lookup1["filename"] == "test_report.pdf"

    # Lookup by stored_filename
    lookup2 = registry.get_document(stored_name)
    assert lookup2 is not None
    assert lookup2["document_id"] == doc_id

    # Lookup by stem
    lookup3 = registry.get_document(Path(stored_name).stem)
    assert lookup3 is not None
    assert lookup3["document_id"] == doc_id


def test_document_registry_persistence(tmp_path: Path):
    """Verify manifest file is persisted and reloaded properly."""
    registry1 = DocumentRegistry(tmp_path)
    doc_id = generate_document_id()
    registry1.register_document(
        document_id=doc_id,
        filename="doc.docx",
        stored_filename=f"{doc_id}.docx",
        extension=".docx",
        file_size=500,
    )

    manifest_file = tmp_path / MANIFEST_FILENAME
    assert manifest_file.is_file()

    # Create a new registry instance on same directory
    registry2 = DocumentRegistry(tmp_path)
    retrieved = registry2.get_document(doc_id)
    assert retrieved is not None
    assert retrieved["filename"] == "doc.docx"


def test_document_registry_mark_as_indexed(tmp_path: Path):
    """Verify updating indexing status."""
    registry = DocumentRegistry(tmp_path)
    doc_id = generate_document_id()
    registry.register_document(
        document_id=doc_id,
        filename="notes.pdf",
        stored_filename=f"{doc_id}.pdf",
        extension=".pdf",
        file_size=300,
    )

    updated = registry.mark_as_indexed(doc_id, chunks_indexed=5)
    assert updated is not None
    assert updated["indexed"] is True
    assert updated["chunks_indexed"] == 5
    assert updated["indexed_at"] is not None

    # Verify persisted
    refreshed = registry.get_document(doc_id)
    assert refreshed["indexed"] is True
    assert refreshed["chunks_indexed"] == 5


def test_document_registry_auto_discovery(tmp_path: Path):
    """Verify that unmanifested existing files on disk are automatically discovered."""
    dummy_doc_id = "abc123def456abc123def456abc123de"
    (tmp_path / f"{dummy_doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")

    registry = DocumentRegistry(tmp_path)
    doc = registry.get_document(dummy_doc_id)
    assert doc is not None
    assert doc["document_id"] == dummy_doc_id
    assert doc["stored_filename"] == f"{dummy_doc_id}.pdf"
    assert doc["extension"] == ".pdf"


def test_document_registry_delete_document(tmp_path: Path):
    """Verify deleting a document removes both the record and disk file."""
    registry = DocumentRegistry(tmp_path)
    doc_id = generate_document_id()
    stored_name = f"{doc_id}.pdf"
    file_path = tmp_path / stored_name
    file_path.write_bytes(b"%PDF-1.4 to delete")

    registry.register_document(
        document_id=doc_id,
        filename="to_delete.pdf",
        stored_filename=stored_name,
        extension=".pdf",
        file_size=15,
    )

    assert registry.get_document(doc_id) is not None
    assert file_path.is_file()

    success = registry.delete_document(doc_id)
    assert success is True
    assert registry.get_document(doc_id) is None
    assert not file_path.is_file()

