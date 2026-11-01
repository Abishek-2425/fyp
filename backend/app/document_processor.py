"""Document processor module for PDF and DOCX text extraction."""

import io
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.opc.exceptions import OpcError, PackageNotFoundError
import pymupdf

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

PDF_MAGIC = b"%PDF-"
DOCX_MAGIC = b"PK\x03\x04"


def validate_file_signature(content: bytes, extension: str) -> bool:
    """Validate that the initial file bytes match the expected file signature."""
    ext = extension.lower()
    if ext == ".pdf":
        return content.startswith(PDF_MAGIC) or PDF_MAGIC in content[:1024]
    if ext == ".docx":
        return content.startswith(DOCX_MAGIC)
    return False


def extract_text(file_path: str | Path, original_filename: str | None = None) -> dict:
    """Extract text and source metadata from a PDF or DOCX file."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError("Document does not exist.")

    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError("The uploaded file is empty.")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError("File size exceeds the 10 MB limit.")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF and DOCX files are supported.")

    try:
        content = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Unable to read file: {exc}") from exc

    if not validate_file_signature(content[:2048], extension):
        raise ValueError(f"Invalid file signature for {extension.upper()} document.")

    sections = []

    if extension == ".pdf":
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if pdf.page_count == 0:
                    raise ValueError("The PDF contains no pages.")

                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text().strip()
                    if text:
                        sections.append({
                            "page": page_number,
                            "text": text,
                        })
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to process PDF: {exc}") from exc

    else:
        try:
            document = WordDocument(io.BytesIO(content))

            for paragraph_number, paragraph in enumerate(
                document.paragraphs, start=1
            ):
                text = paragraph.text.strip()
                if text:
                    sections.append({
                        "paragraph": paragraph_number,
                        "text": text,
                    })

            # Extract text from Word tables as well.
            for table_number, table in enumerate(document.tables, start=1):
                for row_number, row in enumerate(table.rows, start=1):
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        sections.append({
                            "table": table_number,
                            "row": row_number,
                            "text": " | ".join(cells),
                        })
        except ValueError:
            raise
        except (PackageNotFoundError, OpcError, BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid or corrupted DOCX document: {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed to process DOCX: {exc}") from exc

    combined_text = "\n\n".join(
        section["text"] for section in sections
    )

    if not combined_text.strip():
        raise ValueError(
            "No extractable text found. "
            "The document may be scanned or image-only."
        )

    return {
        "filename": original_filename or path.name,
        "extension": extension,
        "sections": sections,
        "text": combined_text,
        "character_count": len(combined_text),
    }
