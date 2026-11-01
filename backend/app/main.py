"""Main FastAPI application module."""

import os
from pathlib import Path
from typing import Any, Dict, List
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel

try:
    from backend.app.document_processor import (
        MAX_FILE_SIZE_BYTES,
        SUPPORTED_EXTENSIONS,
        extract_text,
        validate_file_signature,
    )
except ImportError:
    from app.document_processor import (
        MAX_FILE_SIZE_BYTES,
        SUPPORTED_EXTENSIONS,
        extract_text,
        validate_file_signature,
    )

app = FastAPI(
    title="Multilingual Voice Assistant API",
    description="Backend API for a multilingual retrieval-augmented voice assistant.",
    version="0.1.0",
)


def get_document_storage_dir() -> Path:
    """Resolve and ensure the document storage directory exists."""
    storage_path = os.getenv("DOCUMENT_STORAGE_DIR")
    if storage_path:
        path = Path(storage_path)
    else:
        path = Path(__file__).resolve().parent.parent / "data" / "documents"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_remove_file(file_path: Path) -> None:
    """Safely remove a file ignoring errors if locked or nonexistent."""
    try:
        if file_path.exists():
            file_path.unlink()
    except OSError:
        pass


class HealthResponse(BaseModel):
    status: str


class RootResponse(BaseModel):
    message: str


class DocumentUploadResponse(BaseModel):
    message: str
    filename: str
    stored_filename: str
    extension: str
    sections: List[Dict[str, Any]]
    text: str
    character_count: int


@app.get("/", response_model=RootResponse)
def root():
    return {
        "message": "Multilingual Voice Assistant API is running"
    }


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "healthy"
    }


@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and extract text from a PDF or DOCX document",
)
async def upload_document(
    file: UploadFile = File(...),
    storage_dir: Path = Depends(get_document_storage_dir),
):
    """Securely upload a document, validate size/type/content, store with a safe ID, and extract text."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename must be provided.",
        )

    sanitized_filename = Path(file.filename).name
    extension = Path(sanitized_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF and DOCX files are supported.",
        )

    # Stream file into memory while enforcing max size limit
    chunk_size = 64 * 1024  # 64 KB
    total_size = 0
    content_chunks = []

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File size exceeds the 10 MB limit.",
            )
        content_chunks.append(chunk)

    if total_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    full_content = b"".join(content_chunks)

    # Validate file signature / magic bytes
    if not validate_file_signature(full_content[:2048], extension):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file content: The file does not match the expected {extension.upper()} format.",
        )

    # Generate secure UUID-based storage filename
    storage_id = uuid.uuid4().hex
    stored_filename = f"{storage_id}{extension}"
    target_path = storage_dir / stored_filename

    # Save to storage directory
    try:
        with open(target_path, "wb") as f:
            f.write(full_content)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save document to storage: {exc}",
        )

    # Process and extract text
    try:
        extraction_result = extract_text(
            target_path, original_filename=sanitized_filename
        )
    except ValueError as val_err:
        # Clean up stored file if parsing or validation failed
        _safe_remove_file(target_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        _safe_remove_file(target_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process document: {exc}",
        )

    return {
        "message": "Document uploaded and processed successfully",
        "filename": extraction_result["filename"],
        "stored_filename": stored_filename,
        "extension": extraction_result["extension"],
        "sections": extraction_result["sections"],
        "text": extraction_result["text"],
        "character_count": extraction_result["character_count"],
    }
