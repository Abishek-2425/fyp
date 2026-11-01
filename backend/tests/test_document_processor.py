"""Unit tests for document processor."""

from pathlib import Path
import zipfile
import pymupdf
import pytest
from docx import Document

from backend.app.document_processor import (
    SUPPORTED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    extract_text,
    validate_file_signature,
)


def test_extract_pdf(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Multilingual voice assistant")
        pdf.save(pdf_path)

    result = extract_text(pdf_path)

    assert result["extension"] == ".pdf"
    assert "Multilingual voice assistant" in result["text"]
    assert result["sections"][0]["page"] == 1
    assert result["character_count"] == len(result["text"])
    assert result["filename"] == "sample.pdf"


def test_extract_pdf_multipage(tmp_path: Path):
    pdf_path = tmp_path / "multipage.pdf"

    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page one content.")
        page2 = pdf.new_page()
        page2.insert_text((72, 72), "Page two content.")
        pdf.save(pdf_path)

    result = extract_text(pdf_path)

    assert len(result["sections"]) == 2
    assert result["sections"][0]["page"] == 1
    assert result["sections"][0]["text"] == "Page one content."
    assert result["sections"][1]["page"] == 2
    assert result["sections"][1]["text"] == "Page two content."
    assert "Page one content.\n\nPage two content." == result["text"]


def test_extract_docx(tmp_path: Path):
    docx_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("Retrieval augmented generation")
    document.save(docx_path)

    result = extract_text(docx_path)

    assert result["extension"] == ".docx"
    assert "Retrieval augmented generation" in result["text"]
    assert result["sections"][0]["paragraph"] == 1
    assert result["character_count"] == len(result["text"])
    assert result["filename"] == "sample.docx"


def test_extract_docx_with_tables(tmp_path: Path):
    docx_path = tmp_path / "table_sample.docx"

    document = Document()
    document.add_paragraph("Table description header")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Language"
    table.cell(0, 1).text = "Status"
    table.cell(1, 0).text = "Tamil"
    table.cell(1, 1).text = "Supported"
    document.save(docx_path)

    result = extract_text(docx_path)

    assert result["extension"] == ".docx"
    assert "Table description header" in result["text"]
    assert "Language | Status" in result["text"]
    assert "Tamil | Supported" in result["text"]
    assert any("table" in s for s in result["sections"])


def test_extract_with_original_filename(tmp_path: Path):
    pdf_path = tmp_path / "internal_uuid.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Some document text")
        pdf.save(pdf_path)

    result = extract_text(pdf_path, original_filename="UserReport.pdf")
    assert result["filename"] == "UserReport.pdf"


def test_reject_unsupported_file(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Some text", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF and DOCX"):
        extract_text(file_path)


def test_reject_empty_file(tmp_path: Path):
    file_path = tmp_path / "empty.pdf"
    file_path.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        extract_text(file_path)


def test_reject_empty_docx_file(tmp_path: Path):
    file_path = tmp_path / "empty.docx"
    file_path.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        extract_text(file_path)


def test_reject_nonexistent_path(tmp_path: Path):
    nonexistent = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError, match="Document does not exist."):
        extract_text(nonexistent)


def test_reject_pdf_with_no_extractable_text(tmp_path: Path):
    pdf_path = tmp_path / "blank.pdf"

    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(pdf_path)

    with pytest.raises(ValueError, match="No extractable text found"):
        extract_text(pdf_path)


def test_reject_docx_with_no_extractable_text(tmp_path: Path):
    docx_path = tmp_path / "blank.docx"

    document = Document()
    document.add_paragraph("   ")
    document.save(docx_path)

    with pytest.raises(ValueError, match="No extractable text found"):
        extract_text(docx_path)


def test_reject_malformed_pdf_invalid_header(tmp_path: Path):
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"This is not a real PDF file")

    with pytest.raises(ValueError, match="Invalid file signature"):
        extract_text(fake_pdf)


def test_reject_malformed_pdf_corrupted_structure(tmp_path: Path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\ncorrupted junk bytes that fail parser")

    with pytest.raises(ValueError, match="Failed to process PDF"):
        extract_text(corrupt_pdf)


def test_reject_malformed_docx_invalid_header(tmp_path: Path):
    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_bytes(b"This is not a real DOCX file")

    with pytest.raises(ValueError, match="Invalid file signature"):
        extract_text(fake_docx)


def test_reject_malformed_docx_not_opc(tmp_path: Path):
    non_docx_zip = tmp_path / "not_doc.docx"
    with zipfile.ZipFile(non_docx_zip, "w") as zf:
        zf.writestr("test.txt", "hello")

    with pytest.raises(ValueError, match="Invalid or corrupted DOCX document"):
        extract_text(non_docx_zip)


def test_validate_file_signature_helper():
    assert validate_file_signature(b"%PDF-1.7 ...", ".pdf") is True
    assert validate_file_signature(b"PK\x03\x04 ...", ".docx") is True
    assert validate_file_signature(b"NOT_A_PDF", ".pdf") is False
    assert validate_file_signature(b"NOT_A_DOCX", ".docx") is False
    assert validate_file_signature(b"%PDF-", ".txt") is False
