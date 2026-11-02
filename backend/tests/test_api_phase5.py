"""Integration tests for Phase 5 API endpoints: index, search, and status."""

from pathlib import Path
from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.app.embeddings import MockEmbeddingService
from backend.app.main import (
    app,
    get_document_storage_dir,
    get_index_storage_dir,
    get_retrieval_service,
)
from backend.app.retrieval import RetrievalService
from backend.app.vector_store import FAISSVectorStore


@pytest.fixture
def client(tmp_path: Path):
    test_storage = tmp_path / "documents"
    test_storage.mkdir()
    test_index_dir = tmp_path / "index"
    test_index_dir.mkdir()

    app.dependency_overrides[get_document_storage_dir] = lambda: test_storage
    app.dependency_overrides[get_index_storage_dir] = lambda: test_index_dir

    mock_embed = MockEmbeddingService(dimension=32)
    mock_vstore = FAISSVectorStore(
        index_dir=test_index_dir,
        dimension=32,
        model_name="mock-model-32",
        auto_load=False,
    )
    test_retrieval_service = RetrievalService(
        embedding_service=mock_embed, vector_store=mock_vstore
    )

    app.dependency_overrides[get_retrieval_service] = lambda: test_retrieval_service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_index_document_endpoint_success(client: TestClient):
    # 1. Upload a PDF
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Speech-to-text pipeline architecture and retrieval.")
    pdf_bytes = doc.tobytes()
    doc.close()

    upload_res = client.post(
        "/documents/upload",
        files={"file": ("speech_pipeline.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    stored_name = upload_res.json()["stored_filename"]
    doc_id = Path(stored_name).stem

    # 2. Index the uploaded document
    index_res = client.post(f"/documents/{doc_id}/index")
    assert index_res.status_code == 200
    data = index_res.json()
    assert data["message"] == "Document indexed successfully into FAISS vector store"
    assert data["document_id"] == doc_id
    assert data["chunks_indexed"] >= 1
    assert data["total_chunks_in_index"] >= 1
    assert data["total_documents_in_index"] == 1


def test_index_document_endpoint_not_found(client: TestClient):
    response = client.post("/documents/nonexistent_document_id/index")
    assert response.status_code == 404
    assert "not found in storage" in response.json()["detail"]


def test_search_endpoint_success(client: TestClient):
    # Upload and index a document first
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Natural language queries in Tamil and Hindi.")
    pdf_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/documents/upload",
        files={"file": ("lang.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = Path(up.json()["stored_filename"]).stem
    client.post(f"/documents/{doc_id}/index")

    # Search for matching terms
    search_payload = {"query": "Natural language queries", "top_k": 3}
    search_res = client.post("/documents/search", json=search_payload)
    assert search_res.status_code == 200
    data = search_res.json()
    assert data["query"] == "Natural language queries"
    assert data["total_results"] >= 1
    top_hit = data["results"][0]
    assert top_hit["document_id"] == doc_id
    assert "Natural language queries" in top_hit["text"]
    assert "similarity_score" in top_hit


def test_search_endpoint_empty_query(client: TestClient):
    response = client.post("/documents/search", json={"query": "   ", "top_k": 5})
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"].lower()


def test_search_endpoint_invalid_top_k(client: TestClient):
    response = client.post("/documents/search", json={"query": "hello", "top_k": 0})
    assert response.status_code == 422 or response.status_code == 400


def test_search_empty_index_returns_empty_list(client: TestClient):
    response = client.post(
        "/documents/search", json={"query": "anything to search", "top_k": 5}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_results"] == 0
    assert data["results"] == []


def test_index_status_endpoint(client: TestClient):
    status_res = client.get("/index/status")
    assert status_res.status_code == 200
    data = status_res.json()
    assert data["total_chunks"] == 0
    assert data["total_documents"] == 0
    assert data["embedding_dimension"] == 32
    assert "mock-model" in data["model_name"]


def test_upload_and_index_end_to_end_flow(client: TestClient):
    """Verify upload returns document_id, which indexes correctly and updates /index/status."""
    # 0. Initial status check
    init_status = client.get("/index/status").json()
    assert init_status["total_documents"] == 0
    assert init_status["total_chunks"] == 0
    assert init_status["document_ids"] == []

    # 1. Upload first document (PDF)
    doc1 = pymupdf.open()
    page1 = doc1.new_page()
    page1.insert_text((72, 72), "First test document for end-to-end indexing validation.")
    pdf1_bytes = doc1.tobytes()
    doc1.close()

    up1 = client.post(
        "/documents/upload",
        files={"file": ("doc_one.pdf", pdf1_bytes, "application/pdf")},
    )
    assert up1.status_code == 200
    data1 = up1.json()
    assert "document_id" in data1
    doc_id_1 = data1["document_id"]
    assert len(doc_id_1) == 32
    assert data1["filename"] == "doc_one.pdf"
    assert data1["stored_filename"].startswith(doc_id_1)

    # 2. Index first document using the returned document_id
    idx1 = client.post(f"/documents/{doc_id_1}/index")
    assert idx1.status_code == 200
    idx_data1 = idx1.json()
    assert idx_data1["document_id"] == doc_id_1
    assert idx_data1["filename"] == "doc_one.pdf"
    assert idx_data1["chunks_indexed"] >= 1
    assert idx_data1["total_documents_in_index"] == 1

    # 3. Verify /index/status reflects first indexed document
    status1 = client.get("/index/status").json()
    assert status1["total_documents"] == 1
    assert status1["total_chunks"] == idx_data1["chunks_indexed"]
    assert status1["document_ids"] == [doc_id_1]

    # 4. Upload second document (DOCX)
    import io, docx
    docx_file = docx.Document()
    docx_file.add_heading("Second Document", level=1)
    docx_file.add_paragraph("Second document content for multi-document index verification.")
    docx_buf = io.BytesIO()
    docx_file.save(docx_buf)
    docx_bytes = docx_buf.getvalue()

    up2 = client.post(
        "/documents/upload",
        files={"file": ("doc_two.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up2.status_code == 200
    doc_id_2 = up2.json()["document_id"]
    assert doc_id_2 != doc_id_1

    # 5. Index second document
    idx2 = client.post(f"/documents/{doc_id_2}/index")
    assert idx2.status_code == 200
    idx_data2 = idx2.json()
    assert idx_data2["document_id"] == doc_id_2
    assert idx_data2["filename"] == "doc_two.docx"
    assert idx_data2["total_documents_in_index"] == 2

    # 6. Verify /index/status reflects both documents
    status2 = client.get("/index/status").json()
    assert status2["total_documents"] == 2
    assert status2["total_chunks"] == idx_data1["chunks_indexed"] + idx_data2["chunks_indexed"]
    assert set(status2["document_ids"]) == {doc_id_1, doc_id_2}


def test_indexing_supports_stored_filename_fallback(client: TestClient):
    """Verify indexing endpoint successfully resolves if stored_filename is passed instead of document_id."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Document for stored_filename fallback test.")
    pdf_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/documents/upload",
        files={"file": ("fallback_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document_id"]
    stored_filename = up.json()["stored_filename"]

    # Call index with stored_filename instead of doc_id
    idx_res = client.post(f"/documents/{stored_filename}/index")
    assert idx_res.status_code == 200
    data = idx_res.json()
    assert data["document_id"] == doc_id
    assert data["filename"] == "fallback_test.pdf"


def test_reindex_same_document_prevents_duplicate_chunks(client: TestClient):
    """Verify re-indexing the same document ID replaces chunks rather than duplicating."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Re-index deduplication test content.")
    pdf_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/documents/upload",
        files={"file": ("reindex_test.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()["document_id"]

    # Index once
    res1 = client.post(f"/documents/{doc_id}/index").json()
    chunks1 = res1["chunks_indexed"]

    # Index twice
    res2 = client.post(f"/documents/{doc_id}/index").json()
    assert res2["chunks_indexed"] == chunks1
    assert res2["total_documents_in_index"] == 1
    assert res2["total_chunks_in_index"] == chunks1


def test_real_index_directory_unpolluted():
    real_index_dir = Path("backend/data/index")
    files = [f.name for f in real_index_dir.iterdir() if f.is_file()]
    assert not any(f.startswith("test_") or f.startswith("tmp_") for f in files)
    assert all(f == ".gitkeep" or f in ("index.faiss", "metadata.json", "index_info.json") for f in files)

