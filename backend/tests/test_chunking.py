"""Automated unit and integration tests for document chunking."""

import json
from pathlib import Path
import pytest

from backend.app.chunking import (
    ChunkingConfig,
    DocumentChunk,
    chunk_document_sections,
    chunk_extraction_result,
    chunk_text,
    chunks_from_json,
    chunks_to_json,
    is_sentence_terminator,
)


def test_chunk_empty_input():
    assert chunk_text("") == []
    assert chunk_document_sections([]) == []
    assert chunk_document_sections([{"text": ""}]) == []
    assert chunk_extraction_result({"filename": "empty.pdf", "sections": []}) == []


def test_chunk_whitespace_only():
    assert chunk_text("   \n\t   \n  ") == []
    assert chunk_document_sections([{"text": "   \n\t  "}]) == []
    assert chunk_document_sections([{"text": "   "}, {"text": "\n\n"}]) == []


def test_chunk_text_shorter_than_one_chunk():
    words = [f"word{i}" for i in range(45)]
    text = " ".join(words) + "."

    config = ChunkingConfig(chunk_size=180, chunk_overlap=35)
    chunks = chunk_text(text, document_id="doc_test_1", config=config)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_id == "doc_test_1_chunk_0000"
    assert chunks[0].word_count == 45
    assert chunks[0].text == text
    assert chunks[0].character_count == len(text)


def test_chunk_text_multiple_chunks():
    # 450 words with sentence boundaries every 15 words
    sentences = []
    for s in range(30):
        sentence = " ".join(f"w{s}_{w}" for w in range(14)) + "."
        sentences.append(sentence)
    full_text = " ".join(sentences)

    config = ChunkingConfig(chunk_size=180, chunk_overlap=35)
    chunks = chunk_text(full_text, document_id="doc_multi", config=config)

    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c.chunk_index == i
        assert c.chunk_id == f"doc_multi_chunk_{i:04d}"
        assert c.word_count <= 180
        assert c.word_count > 0
        assert c.character_count == len(c.text)


def test_chunk_size_limits():
    # Enforce strict maximum chunk size limit
    words = [f"token{i}" for i in range(250)]
    text = " ".join(words)

    config = ChunkingConfig(chunk_size=60, chunk_overlap=15, snap_to_sentences=False)
    chunks = chunk_text(text, config=config)

    assert len(chunks) >= 4
    for c in chunks:
        assert c.word_count <= 60


def test_chunk_overlap_behavior():
    # Using exact word indices without sentence snapping to verify exact overlap window
    words = [f"word{i:03d}" for i in range(100)]
    text = " ".join(words)

    config = ChunkingConfig(chunk_size=30, chunk_overlap=10, snap_to_sentences=False)
    chunks = chunk_text(text, config=config)

    # Chunk 0: words 0..30
    # Chunk 1: words 20..50 (overlap = words 20..30, which is 10 words)
    assert len(chunks) >= 4
    c0_words = chunks[0].text.split()
    c1_words = chunks[1].text.split()

    overlap_words = c0_words[-10:]
    assert overlap_words == c1_words[:10]
    assert len(overlap_words) == 10


def test_no_infinite_loop_or_repeated_chunks():
    # High overlap stress test
    words = [f"item{i}" for i in range(50)]
    text = " ".join(words)

    config = ChunkingConfig(chunk_size=10, chunk_overlap=9, snap_to_sentences=False)
    chunks = chunk_text(text, config=config)

    # Must terminate, must have strictly increasing chunk indices, no duplicate chunk IDs
    seen_ids = set()
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.chunk_id not in seen_ids
        seen_ids.add(c.chunk_id)
        if idx > 0:
            assert c.text != chunks[idx - 1].text


def test_stable_ordering_and_deterministic_output():
    text = (
        "Multilingual retrieval augmented generation enables voice assistants to answer "
        "queries across diverse languages. It combines dense document embeddings with "
        "accurate chunk extraction. This pipeline supports English, Tamil, and Hindi."
    )
    config = ChunkingConfig(chunk_size=20, chunk_overlap=5)

    run1 = [c.to_dict() for c in chunk_text(text, document_id="fixed_doc", config=config)]
    run2 = [c.to_dict() for c in chunk_text(text, document_id="fixed_doc", config=config)]

    assert run1 == run2


def test_multilingual_unicode_preservation_tamil_hindi_english():
    # Authentic multilingual corpus
    tamil_sentences = (
        "சென்னை இந்தியாவின் முக்கியமான பெருநகரங்களில் ஒன்றாகும். "
        "இது தமிழ்நாட்டின் தலைநகரமாகவும் விளங்குகிறது. "
        "இங்கு தமிழ் மொழி பரவலாக பேசப்படுகிறது."
    )
    hindi_sentences = (
        "नई दिल्ली भारत की राजधानी है। "
        "यहाँ विभिन्न संस्कृतियों और भाषाओं का संगम देखने को मिलता है। "
        "हिंदी भारत में व्यापक रूप से बोली जाने वाली भाषा है।"
    )
    english_sentences = (
        "Natural language voice interfaces require robust chunking to preserve "
        "complete thoughts and context. Cross-lingual retrieval matches questions "
        "in one language with reference text in another."
    )

    combined_text = f"{tamil_sentences}\n\n{hindi_sentences}\n\n{english_sentences}"

    config = ChunkingConfig(chunk_size=40, chunk_overlap=10)
    chunks = chunk_text(combined_text, document_id="multi_lang_doc", config=config)

    assert len(chunks) >= 3

    # Verify Unicode preservation: no replacement chars, exact substrings present
    full_chunk_text = " ".join(c.text for c in chunks)
    assert "சென்னை" in full_chunk_text
    assert "பெருநகரங்களில்" in full_chunk_text
    assert "राजधानी" in full_chunk_text
    assert "संस्कृतियों" in full_chunk_text
    assert "Natural language" in full_chunk_text
    assert "\ufffd" not in full_chunk_text

    # Verify sentence terminators helper
    assert is_sentence_terminator("ஒன்றாகும்.") is True
    assert is_sentence_terminator("है।") is True
    assert is_sentence_terminator("context.") is True
    assert is_sentence_terminator("भाषा") is False


def test_long_unpunctuated_paragraph():
    # 300 words without any periods, exclamation marks, or sentence markers
    words = [f"word_without_period_{i}" for i in range(300)]
    unpunctuated_text = " ".join(words)

    config = ChunkingConfig(chunk_size=70, chunk_overlap=15, snap_to_sentences=True)
    chunks = chunk_text(unpunctuated_text, config=config)

    assert len(chunks) > 1
    for c in chunks:
        assert c.word_count <= 70
        assert c.word_count > 0

    # Ensure coverage of the full text
    first_word = words[0]
    last_word = words[-1]
    assert first_word in chunks[0].text
    assert last_word in chunks[-1].text


def test_source_metadata_across_chunk_boundaries():
    # 2 PDF pages: Page 1 with 100 words, Page 2 with 100 words
    page1_words = [f"p1_word_{i}" for i in range(100)]
    page2_words = [f"p2_word_{i}" for i in range(100)]

    sections = [
        {"page": 1, "text": " ".join(page1_words) + "."},
        {"page": 2, "text": " ".join(page2_words) + "."},
    ]

    config = ChunkingConfig(chunk_size=150, chunk_overlap=30, snap_to_sentences=False)
    chunks = chunk_document_sections(
        sections,
        document_id="doc_pdf_pages",
        filename="report.pdf",
        file_type=".pdf",
        config=config,
    )

    assert len(chunks) >= 2

    # Chunk 0 has 150 words: 100 from Page 1 and 50 from Page 2
    assert chunks[0].page_numbers == [1, 2]
    assert chunks[0].source_sections == [{"page": 1}, {"page": 2}]
    assert chunks[0].paragraph_numbers is None
    assert chunks[0].table_references is None
    assert chunks[0].filename == "report.pdf"
    assert chunks[0].file_type == ".pdf"

    # Chunk 1 starts at word 120 (which is word 20 of Page 2), so it only touches Page 2
    assert chunks[1].page_numbers == [2]
    assert chunks[1].source_sections == [{"page": 2}]


def test_mixed_docx_paragraphs_and_tables():
    sections = [
        {"paragraph": 1, "text": "Project introduction and motivation."},
        {"paragraph": 2, "text": "Architecture overview covering data processing."},
        {"table": 1, "row": 1, "text": "Language | Code | Status"},
        {"table": 1, "row": 2, "text": "Tamil | ta | Supported"},
        {"table": 1, "row": 3, "text": "Hindi | hi | Supported"},
    ]

    config = ChunkingConfig(chunk_size=100, chunk_overlap=10)
    chunks = chunk_document_sections(
        sections,
        document_id="docx_doc",
        filename="specs.docx",
        file_type=".docx",
        config=config,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.paragraph_numbers == [1, 2]
    assert chunk.table_references == [
        {"table": 1, "row": 1},
        {"table": 1, "row": 2},
        {"table": 1, "row": 3},
    ]
    assert chunk.page_numbers is None
    assert "Project introduction" in chunk.text
    assert "Tamil | ta | Supported" in chunk.text


def test_chunk_extraction_result_adapter():
    extraction_output = {
        "filename": "annual_summary.pdf",
        "extension": ".pdf",
        "sections": [
            {"page": 1, "text": "First page quarterly report."},
            {"page": 2, "text": "Second page financial analysis."},
        ],
        "text": "First page quarterly report.\n\nSecond page financial analysis.",
        "character_count": 61,
    }

    chunks = chunk_extraction_result(extraction_output, document_id="extracted_doc_99")
    assert len(chunks) == 1
    assert chunks[0].filename == "annual_summary.pdf"
    assert chunks[0].file_type == ".pdf"
    assert chunks[0].page_numbers == [1, 2]


def test_invalid_chunk_config():
    with pytest.raises(ValueError, match="positive"):
        ChunkingConfig(chunk_size=0)

    with pytest.raises(ValueError, match="positive"):
        ChunkingConfig(chunk_size=-5)

    with pytest.raises(ValueError, match="non-negative"):
        ChunkingConfig(chunk_overlap=-1)

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkingConfig(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="strictly smaller"):
        ChunkingConfig(chunk_size=100, chunk_overlap=150)

    with pytest.raises(ValueError, match="non-negative"):
        ChunkingConfig(min_chunk_size=-1)


def test_chunk_json_serialization_roundtrip():
    sections = [
        {"page": 1, "text": "வணக்கம் உலகம். This is English text. भारत एक सुंदर देश है।"},
    ]
    chunks = chunk_document_sections(
        sections,
        document_id="serial_test",
        filename="multilingual.pdf",
        file_type=".pdf",
    )

    assert len(chunks) == 1

    # Individual chunk serialization
    chunk_json = chunks[0].to_json()
    parsed_dict = json.loads(chunk_json)
    assert parsed_dict["chunk_id"] == "serial_test_chunk_0000"
    assert "வணக்கம்" in parsed_dict["text"]
    assert "भारत" in parsed_dict["text"]

    # Reconstruct from dict
    reconstructed = DocumentChunk.from_dict(parsed_dict)
    assert reconstructed == chunks[0]

    # Batch serialization
    batch_json = chunks_to_json(chunks, indent=2)
    reconstructed_batch = chunks_from_json(batch_json)
    assert reconstructed_batch == chunks

