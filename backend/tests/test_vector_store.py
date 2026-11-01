"""Unit tests for FAISS Vector Store module."""

import json
from pathlib import Path
import faiss
import numpy as np
import pytest

from backend.app.chunking import DocumentChunk
from backend.app.vector_store import (
    INDEX_FILENAME,
    INFO_FILENAME,
    METADATA_FILENAME,
    FAISSVectorStore,
)


@pytest.fixture
def temp_index_dir(tmp_path: Path) -> Path:
    index_dir = tmp_path / "test_index"
    index_dir.mkdir()
    return index_dir


def create_sample_chunk(doc_id: str, chunk_idx: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}_chunk_{chunk_idx:04d}",
        chunk_index=chunk_idx,
        text=text,
        word_count=len(text.split()),
        character_count=len(text),
        document_id=doc_id,
        filename=f"{doc_id}.pdf",
        file_type=".pdf",
        source_sections=[{"page": 1}],
        page_numbers=[1],
    )


def test_empty_vector_store(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    assert store.index.ntotal == 0
    assert len(store.metadata) == 0

    status = store.get_status()
    assert status["total_chunks"] == 0
    assert status["total_documents"] == 0

    # Search on empty index returns empty list
    qv = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    results = store.search(qv, top_k=5)
    assert results == []


def test_add_and_search_chunks(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)

    c1 = create_sample_chunk("doc_1", 0, "First chunk text")
    c2 = create_sample_chunk("doc_1", 1, "Second chunk text")

    # L2-normalized vectors
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    vectors = np.stack([v1, v2])

    count = store.add_chunks([c1, c2], vectors, document_id="doc_1")
    assert count == 2
    assert store.index.ntotal == 2
    assert len(store.metadata) == 2

    # Query matching c1
    qv = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    results = store.search(qv, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "doc_1_chunk_0000"
    assert np.isclose(results[0]["similarity_score"], 1.0, atol=1e-5)
    assert results[1]["chunk_id"] == "doc_1_chunk_0001"
    assert np.isclose(results[1]["similarity_score"], 0.0, atol=1e-5)


def test_dimension_validation(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_1", 0, "Sample")

    # Dimension mismatch in vectors
    bad_vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        store.add_chunks([c1], bad_vectors)

    # Dimension mismatch in query
    with pytest.raises(ValueError, match="Query vector dimension mismatch"):
        store.search(np.array([[1.0, 0.0]], dtype=np.float32))


def test_atomic_persistence_and_reload(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_persist", 0, "Persistent chunk text")
    v1 = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)

    store.add_chunks([c1], v1, document_id="doc_persist")

    # Verify files created
    assert (temp_index_dir / INDEX_FILENAME).is_file()
    assert (temp_index_dir / METADATA_FILENAME).is_file()
    assert (temp_index_dir / INFO_FILENAME).is_file()

    # Create new instance pointing to same directory with auto_load=True
    reloaded_store = FAISSVectorStore(
        index_dir=temp_index_dir, dimension=4, auto_load=True
    )
    assert reloaded_store.index.ntotal == 1
    assert len(reloaded_store.metadata) == 1

    status = reloaded_store.get_status()
    assert status["total_chunks"] == 1
    assert status["total_documents"] == 1
    assert "doc_persist" in status["document_ids"]

    # Search on reloaded store
    results = reloaded_store.search(v1, top_k=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "doc_persist_chunk_0000"


def test_reindex_replaces_old_vectors(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)

    # Initial indexing of doc_A with 2 chunks
    c1 = create_sample_chunk("doc_A", 0, "Old version chunk 0")
    c2 = create_sample_chunk("doc_A", 1, "Old version chunk 1")
    v_old = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
    )
    store.add_chunks([c1, c2], v_old, document_id="doc_A")
    assert store.index.ntotal == 2

    # Re-indexing doc_A with 1 new chunk
    c_new = create_sample_chunk("doc_A", 0, "Updated version chunk 0")
    v_new = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    store.add_chunks([c_new], v_new, document_id="doc_A")

    # Stale vectors must be removed; total chunks should be exactly 1
    assert store.index.ntotal == 1
    assert len(store.metadata) == 1

    results = store.search(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32), top_k=2)
    assert len(results) == 1
    assert results[0]["text"] == "Updated version chunk 0"


def test_remove_document(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_X", 0, "Text X")
    c2 = create_sample_chunk("doc_Y", 0, "Text Y")
    vectors = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
    )

    store.add_chunks([c1], vectors[:1], document_id="doc_X")
    store.add_chunks([c2], vectors[1:], document_id="doc_Y")
    assert store.index.ntotal == 2

    # Remove doc_X
    removed = store.remove_document("doc_X")
    assert removed == 1
    assert store.index.ntotal == 1
    assert "doc_X" not in store._doc_to_vector_ids

    # Reload store from disk and verify persistence of deletion
    reloaded = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=True)
    assert reloaded.index.ntotal == 1
    assert list(reloaded._doc_to_vector_ids.keys()) == ["doc_Y"]


def test_corrupted_index_files_detected(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_1", 0, "Sample")
    store.add_chunks([c1], np.array([[1, 0, 0, 0]], dtype=np.float32))

    # Corrupt the metadata file intentionally
    meta_path = temp_index_dir / METADATA_FILENAME
    meta_path.write_text("{ corrupt json ", encoding="utf-8")

    with pytest.raises(ValueError, match="Corrupted or invalid metadata JSON"):
        FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=True)


def test_inconsistent_vector_and_metadata_counts(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_1", 0, "Sample")
    store.add_chunks([c1], np.array([[1, 0, 0, 0]], dtype=np.float32))

    # Alter metadata to be empty while index has 1 vector
    meta_path = temp_index_dir / METADATA_FILENAME
    meta_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Consistency check failed"):
        FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=True)


def test_min_score_filtering(temp_index_dir: Path):
    store = FAISSVectorStore(index_dir=temp_index_dir, dimension=4, auto_load=False)
    c1 = create_sample_chunk("doc_1", 0, "High match")
    c2 = create_sample_chunk("doc_1", 1, "Low match")

    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.2, 0.8, 0.0, 0.0], dtype=np.float32)
    norm_v2 = v2 / np.linalg.norm(v2)

    store.add_chunks([c1, c2], np.stack([v1, norm_v2]), document_id="doc_1")

    # Search with min_score threshold
    qv = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    results_all = store.search(qv, top_k=2)
    assert len(results_all) == 2

    results_filtered = store.search(qv, top_k=2, min_score=0.5)
    assert len(results_filtered) == 1
    assert results_filtered[0]["chunk_id"] == "doc_1_chunk_0000"

