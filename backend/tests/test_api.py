"""Integration and endpoint tests for FastAPI application."""

import io
from pathlib import Path
import zipfile

from docx import Document
from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.app.main import app, get_document_storage_dir


@pytest.fixture
def client(tmp_path: Path):
    test_storage = tmp_path / "documents"
    test_storage.mkdir()
    app.dependency_overrides[get_document_storage_dir] = lambda: test_storage
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_root_endpoint(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Multilingual Voice Assistant API is running"
    }


def test_health_check_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_docs_endpoint(client: TestClient):
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" in response.text.lower() or "html" in response.text.lower()


def test_upload_valid_pdf(client: TestClient, tmp_path: Path):
    # Generate a valid PDF in memory
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Multilingual Assistant PDF Document")
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/documents/upload",
        files={"file": ("user_guide.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Document uploaded and processed successfully"
    assert data["filename"] == "user_guide.pdf"
    assert data["extension"] == ".pdf"
    assert "user_guide" not in data["stored_filename"]
    assert data["stored_filename"].endswith(".pdf")
    assert "Multilingual Assistant PDF Document" in data["text"]
    assert len(data["sections"]) == 1
    assert data["sections"][0]["page"] == 1
    assert data["character_count"] == len(data["text"])


def test_upload_valid_docx_with_table(client: TestClient):
    # Generate a valid DOCX with paragraph and table in memory
    docx_doc = Document()
    docx_doc.add_paragraph("DOCX Overview Section")
    table = docx_doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Topic"
    table.cell(0, 1).text = "Coverage"
    table.cell(1, 0).text = "Multilingual RAG"
    table.cell(1, 1).text = "In Progress"

    buffer = io.BytesIO()
    docx_doc.save(buffer)
    docx_bytes = buffer.getvalue()

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "project_plan.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "project_plan.docx"
    assert data["extension"] == ".docx"
    assert "DOCX Overview Section" in data["text"]
    assert "Topic | Coverage" in data["text"]
    assert "Multilingual RAG | In Progress" in data["text"]
    assert data["character_count"] == len(data["text"])


def test_upload_unsupported_file(client: TestClient):
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Plain text file", "text/plain")},
    )
    assert response.status_code == 400
    assert "Only PDF and DOCX files are supported" in response.json()["detail"]


def test_upload_empty_file(client: TestClient):
    response = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_oversized_file(client: TestClient):
    # File exceeds 10 MB limit (10 MB + 1024 bytes)
    ten_mb = 10 * 1024 * 1024
    oversized_bytes = b"%PDF-" + b"0" * (ten_mb + 1024)

    response = client.post(
        "/documents/upload",
        files={"file": ("huge.pdf", oversized_bytes, "application/pdf")},
    )
    assert response.status_code == 413
    assert "10 MB" in response.json()["detail"]


def test_upload_malformed_pdf_signature(client: TestClient):
    # Extension says .pdf but content is not PDF
    response = client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"NOT_A_PDF_STREAM", "application/pdf")},
    )
    assert response.status_code == 400
    assert "Invalid file content" in response.json()["detail"]


def test_upload_malformed_pdf_corrupt_content(client: TestClient):
    # Begins with PDF magic but corrupted
    response = client.post(
        "/documents/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.7 corrupted payload", "application/pdf")},
    )
    assert response.status_code == 400
    assert "Failed to process PDF" in response.json()["detail"]


def test_upload_malformed_docx_signature(client: TestClient):
    # Extension says .docx but content is plain text
    response = client.post(
        "/documents/upload",
        files={"file": ("fake.docx", b"NOT_A_DOCX_FILE", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Invalid file content" in response.json()["detail"]


def test_upload_malformed_docx_not_opc(client: TestClient):
    # Valid ZIP archive, but NOT an OPC Word document
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("test.txt", "just a text file")
    zip_bytes = buf.getvalue()

    response = client.post(
        "/documents/upload",
        files={"file": ("fake_doc.docx", zip_bytes, "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Invalid or corrupted DOCX document" in response.json()["detail"]


def test_upload_pdf_no_extractable_text(client: TestClient):
    # Blank PDF with no text
    doc = pymupdf.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/documents/upload",
        files={"file": ("blank.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 400
    assert "No extractable text found" in response.json()["detail"]


def test_upload_docx_no_extractable_text(client: TestClient):
    # Blank DOCX with only whitespace
    docx_doc = Document()
    docx_doc.add_paragraph("   ")
    buf = io.BytesIO()
    docx_doc.save(buf)
    docx_bytes = buf.getvalue()

    response = client.post(
        "/documents/upload",
        files={"file": ("blank.docx", docx_bytes, "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "No extractable text found" in response.json()["detail"]


def test_upload_path_traversal_sanitization(client: TestClient):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Safe Traversal Test Content")
    pdf_bytes = doc.tobytes()
    doc.close()

    response = client.post(
        "/documents/upload",
        files={"file": ("../../../../etc/passwd.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "passwd.pdf"
    assert ".." not in data["stored_filename"]
    assert "/" not in data["stored_filename"]
    assert "\\" not in data["stored_filename"]


def test_real_storage_directory_unpolluted():
    real_storage_dir = Path("backend/data/documents")
    files = [f.name for f in real_storage_dir.iterdir() if f.is_file()]
    assert files == [".gitkeep"] or files == []

