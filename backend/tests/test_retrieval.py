"""Unit and integration tests for the retrieval pipeline."""

from pathlib import Path
import pymupdf
import pytest
from docx import Document

from backend.app.embeddings import MockEmbeddingService
from backend.app.retrieval import RetrievalService
from backend.app.vector_store import FAISSVectorStore


@pytest.fixture
def mock_retrieval_service(tmp_path: Path) -> RetrievalService:
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    embed_svc = MockEmbeddingService(dimension=128)
    vstore = FAISSVectorStore(
        index_dir=index_dir,
        dimension=128,
        model_name="mock-model",
        auto_load=False,
    )
    return RetrievalService(embedding_service=embed_svc, vector_store=vstore)


def test_search_empty_query(mock_retrieval_service: RetrievalService):
    with pytest.raises(ValueError, match="cannot be empty or whitespace"):
        mock_retrieval_service.search("")

    with pytest.raises(ValueError, match="cannot be empty or whitespace"):
        mock_retrieval_service.search("    \n\t  ")


def test_search_invalid_top_k(mock_retrieval_service: RetrievalService):
    with pytest.raises(ValueError, match="positive integer"):
        mock_retrieval_service.search("sample query", top_k=0)

    with pytest.raises(ValueError, match="positive integer"):
        mock_retrieval_service.search("sample query", top_k=-2)


def test_search_empty_index(mock_retrieval_service: RetrievalService):
    results = mock_retrieval_service.search("sample query", top_k=5)
    assert results == []


def test_index_and_search_pdf_document(
    mock_retrieval_service: RetrievalService, tmp_path: Path
):
    storage_dir = tmp_path / "docs"
    storage_dir.mkdir()

    # Create a synthetic PDF document in storage
    doc_id = "test_pdf_01"
    pdf_path = storage_dir / f"{doc_id}.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "Multilingual Retrieval Augmented Generation enables natural language assistants.",
        )
        pdf.save(pdf_path)

    summary = mock_retrieval_service.index_document(
        document_id=doc_id, storage_dir=storage_dir
    )

    assert summary["document_id"] == doc_id
    assert summary["chunks_indexed"] >= 1
    assert summary["total_chunks_in_index"] >= 1

    # Search for matching content
    results = mock_retrieval_service.search("Multilingual Retrieval", top_k=3)
    assert len(results) >= 1
    top_hit = results[0]
    assert top_hit["document_id"] == doc_id
    assert "Multilingual Retrieval" in top_hit["text"]
    assert top_hit["page_numbers"] == [1]
    assert top_hit["similarity_score"] > 0


def test_index_and_search_docx_document(
    mock_retrieval_service: RetrievalService, tmp_path: Path
):
    storage_dir = tmp_path / "docs"
    storage_dir.mkdir()

    doc_id = "test_docx_01"
    docx_path = storage_dir / f"{doc_id}.docx"
    doc = Document()
    doc.add_paragraph("Voice assistant speech processing pipeline.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Language"
    table.cell(0, 1).text = "Tamil"
    doc.save(docx_path)

    summary = mock_retrieval_service.index_document(
        document_id=doc_id, storage_dir=storage_dir
    )

    assert summary["document_id"] == doc_id
    assert summary["chunks_indexed"] >= 1

    results = mock_retrieval_service.search("Voice assistant speech", top_k=2)
    assert len(results) >= 1
    assert results[0]["document_id"] == doc_id
    assert "Voice assistant speech" in results[0]["text"]
    assert results[0]["paragraph_numbers"] == [1]


def test_index_nonexistent_document_raises(
    mock_retrieval_service: RetrievalService, tmp_path: Path
):
    storage_dir = tmp_path / "docs"
    storage_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="not found in storage"):
        mock_retrieval_service.index_document("nonexistent_id", storage_dir=storage_dir)


def test_reindex_document_updates_cleanly(
    mock_retrieval_service: RetrievalService, tmp_path: Path
):
    storage_dir = tmp_path / "docs"
    storage_dir.mkdir()

    doc_id = "doc_update"
    pdf_path = storage_dir / f"{doc_id}.pdf"

    # Version 1
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Version 1 initial document content.")
        pdf.save(pdf_path)

    mock_retrieval_service.index_document(doc_id, storage_dir=storage_dir)
    assert mock_retrieval_service.vector_store.index.ntotal == 1

    # Version 2 with different content
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Version 2 completely revised text.")
        pdf.save(pdf_path)

    mock_retrieval_service.index_document(doc_id, storage_dir=storage_dir)
    # Ensure count is still 1, no duplicate/stale vectors
    assert mock_retrieval_service.vector_store.index.ntotal == 1

    results = mock_retrieval_service.search("Version 2 revised", top_k=1)
    assert len(results) == 1
    assert "Version 2 completely revised" in results[0]["text"]


def test_multilingual_corpus_ranking_and_provenance(
    mock_retrieval_service: RetrievalService, tmp_path: Path
):
    storage_dir = tmp_path / "docs"
    storage_dir.mkdir()

    # Document 1: Tamil Content (DOCX)
    tamil_id = "doc_tamil"
    doc_ta = Document()
    doc_ta.add_paragraph(
        "சென்னை இந்தியாவின் முக்கியமான பெருநகரங்களில் ஒன்றாகும். தமிழ்நாட்டில் அமைந்துள்ளது."
    )
    doc_ta.save(storage_dir / f"{tamil_id}.docx")

    # Document 2: Hindi Content (DOCX)
    hindi_id = "doc_hindi"
    doc_hi = Document()
    doc_hi.add_paragraph(
        "नई दिल्ली भारत की राजधानी है। यह यमुना नदी के किनारे स्थित है।"
    )
    doc_hi.save(storage_dir / f"{hindi_id}.docx")

    # Document 3: English Content (DOCX)
    english_id = "doc_english"
    doc_en = Document()
    doc_en.add_paragraph(
        "Bengaluru is the technology capital of India. It hosts leading research labs."
    )
    doc_en.save(storage_dir / f"{english_id}.docx")

    # Index all 3 documents
    mock_retrieval_service.index_document(tamil_id, storage_dir)
    mock_retrieval_service.index_document(hindi_id, storage_dir)
    mock_retrieval_service.index_document(english_id, storage_dir)

    status = mock_retrieval_service.get_status()
    assert status["total_documents"] == 3
    assert status["total_chunks"] == 3

    # Query Tamil: should rank doc_tamil highest
    tamil_hits = mock_retrieval_service.search("சென்னை தமிழ்நாட்டில்", top_k=3)
    assert tamil_hits[0]["document_id"] == tamil_id
    assert "சென்னை" in tamil_hits[0]["text"]

    # Query Hindi: should rank doc_hindi highest
    hindi_hits = mock_retrieval_service.search("नई दिल्ली राजधानी", top_k=3)
    assert hindi_hits[0]["document_id"] == hindi_id
    assert "नई दिल्ली" in hindi_hits[0]["text"]

    # Query English: should rank doc_english highest
    english_hits = mock_retrieval_service.search("technology capital Bengaluru", top_k=3)
    assert english_hits[0]["document_id"] == english_id
    assert "Bengaluru" in english_hits[0]["text"]
