"""Real-model evaluation for multilingual embeddings and cross-lingual retrieval."""

import os
from pathlib import Path
import numpy as np
import pytest

from backend.app.chunking import DocumentChunk
from backend.app.embeddings import SentenceTransformerEmbeddingService
from backend.app.retrieval import RetrievalService
from backend.app.vector_store import FAISSVectorStore


@pytest.fixture(scope="module")
def real_embedding_service():
    """Load the real multilingual model once for the test module."""
    try:
        service = SentenceTransformerEmbeddingService(device="cpu")
        return service
    except Exception as exc:
        pytest.skip(f"SentenceTransformer real model not available: {exc}")


def test_real_embedding_dimension_and_normalization(real_embedding_service):
    assert real_embedding_service.dimension == 384

    texts = [
        "Hello world",
        "வணக்கம் உலகம்",
        "नमस्ते दुनिया",
    ]
    vectors = real_embedding_service.embed_texts(texts)

    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32

    # Verify L2 normalization
    for i in range(3):
        norm = np.linalg.norm(vectors[i])
        assert np.isclose(norm, 1.0, atol=1e-5)


def test_real_model_multilingual_semantic_retrieval(real_embedding_service, tmp_path_factory):
    """Evaluate real cross-lingual retrieval across Tamil, Hindi, and English."""
    index_dir = tmp_path_factory.mktemp("real_index")
    vstore = FAISSVectorStore(
        index_dir=index_dir,
        dimension=real_embedding_service.dimension,
        model_name=real_embedding_service.model_name,
        auto_load=False,
    )
    retrieval_svc = RetrievalService(
        embedding_service=real_embedding_service, vector_store=vstore
    )

    # 4 distinct topical chunks
    chunks = [
        DocumentChunk(
            chunk_id="chunk_tamil_chennai",
            chunk_index=0,
            text="சென்னை தமிழ்நாட்டின் தலைநகரம் ஆகும். இது தென்னிந்தியாவின் முக்கியமான கலாச்சார மையமாகும்.",
            word_count=9,
            character_count=87,
            document_id="doc_tamil",
            filename="chennai.pdf",
            file_type=".pdf",
            source_sections=[{"page": 1}],
        ),
        DocumentChunk(
            chunk_id="chunk_hindi_delhi",
            chunk_index=0,
            text="नई दिल्ली भारत की राजधानी है और यह देश का प्रमुख राजनीतिक केंद्र है।",
            word_count=13,
            character_count=67,
            document_id="doc_hindi",
            filename="delhi.pdf",
            file_type=".pdf",
            source_sections=[{"page": 1}],
        ),
        DocumentChunk(
            chunk_id="chunk_english_space",
            chunk_index=0,
            text="The James Webb Space Telescope observes distant galaxies using infrared astronomy instruments.",
            word_count=12,
            character_count=95,
            document_id="doc_space",
            filename="space.pdf",
            file_type=".pdf",
            source_sections=[{"page": 1}],
        ),
        DocumentChunk(
            chunk_id="chunk_english_ml",
            chunk_index=0,
            text="Retrieval augmented generation connects large language models to external indexed documents.",
            word_count=11,
            character_count=93,
            document_id="doc_ml",
            filename="rag.pdf",
            file_type=".pdf",
            source_sections=[{"page": 1}],
        ),
    ]

    texts = [c.text for c in chunks]
    vectors = real_embedding_service.embed_texts(texts)
    vstore.add_chunks(chunks, vectors)

    assert vstore.index.ntotal == 4

    # 1. Monolingual Tamil Query
    tamil_query = "தமிழ்நாட்டின் தலைநகரம் எது?"  # Which is the capital of Tamil Nadu?
    tamil_results = retrieval_svc.search(tamil_query, top_k=2)
    assert len(tamil_results) >= 1
    assert tamil_results[0]["chunk_id"] == "chunk_tamil_chennai"
    assert tamil_results[0]["similarity_score"] > 0.60

    # 2. Monolingual Hindi Query
    hindi_query = "भारत की राजधानी क्या है?"  # What is the capital of India?
    hindi_results = retrieval_svc.search(hindi_query, top_k=2)
    assert len(hindi_results) >= 1
    assert hindi_results[0]["chunk_id"] == "chunk_hindi_delhi"
    assert hindi_results[0]["similarity_score"] > 0.60

    # 3. Cross-lingual Query: English query targeting Tamil document
    cross_query = "What is the capital city of Tamil Nadu?"
    cross_results = retrieval_svc.search(cross_query, top_k=2)
    assert len(cross_results) >= 1
    # Multilingual MiniLM maps English to the Tamil document
    assert cross_results[0]["chunk_id"] == "chunk_tamil_chennai"
    assert cross_results[0]["similarity_score"] > 0.50

    # 4. English Technical Query
    tech_query = "Infrared telescope observations of outer space"
    tech_results = retrieval_svc.search(tech_query, top_k=2)
    assert len(tech_results) >= 1
    assert tech_results[0]["chunk_id"] == "chunk_english_space"
    assert tech_results[0]["similarity_score"] > 0.50

