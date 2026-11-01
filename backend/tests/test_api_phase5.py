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


def test_real_index_directory_unpolluted():
    real_index_dir = Path("backend/data/index")
    files = [f.name for f in real_index_dir.iterdir() if f.is_file()]
    assert files == [".gitkeep"] or files == []

