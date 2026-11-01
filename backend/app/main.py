"""Main FastAPI application module."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

try:
    from backend.app.chunking import (
        ChunkingConfig,
        DocumentChunk,
        chunk_document_sections,
        chunk_extraction_result,
        chunk_text,
    )
    from backend.app.document_processor import (
        MAX_FILE_SIZE_BYTES,
        SUPPORTED_EXTENSIONS,
        extract_text,
        validate_file_signature,
    )
except ImportError:
    from app.chunking import (
        ChunkingConfig,
        DocumentChunk,
        chunk_document_sections,
        chunk_extraction_result,
        chunk_text,
    )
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


class ChunkSummary(BaseModel):
    total_chunks: int
    chunk_size: int
    chunk_overlap: int


class DocumentUploadResponse(BaseModel):
    message: str
    filename: str
    stored_filename: str
    extension: str
    sections: List[Dict[str, Any]]
    text: str
    character_count: int
    chunk_summary: Optional[ChunkSummary] = None


class ChunkRequest(BaseModel):
    text: Optional[str] = None
    sections: Optional[List[Dict[str, Any]]] = None
    document_id: Optional[str] = None
    filename: Optional[str] = "document"
    file_type: Optional[str] = ""
    chunk_size: int = Field(default=180, ge=1)
    chunk_overlap: int = Field(default=35, ge=0)
    snap_to_sentences: bool = True


class ChunkResponse(BaseModel):
    document_id: str
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    chunks: List[Dict[str, Any]]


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
    summary="Upload, extract text, and chunk a PDF or DOCX document",
)
async def upload_document(
    file: UploadFile = File(...),
    storage_dir: Path = Depends(get_document_storage_dir),
):
    """Securely upload a document, validate size/type/content, store with a safe ID, extract text, and chunk."""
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

    # Process chunking
    try:
        chunks = chunk_extraction_result(
            extraction_result,
            document_id=storage_id,
        )
        chunk_summary = ChunkSummary(
            total_chunks=len(chunks),
            chunk_size=180,
            chunk_overlap=35,
        )
    except Exception as exc:
        _safe_remove_file(target_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to chunk document: {exc}",
        )

    return {
        "message": "Document uploaded and processed successfully",
        "filename": extraction_result["filename"],
        "stored_filename": stored_filename,
        "extension": extraction_result["extension"],
        "sections": extraction_result["sections"],
        "text": extraction_result["text"],
        "character_count": extraction_result["character_count"],
        "chunk_summary": chunk_summary.model_dump(),
    }


@app.post(
    "/documents/chunk",
    response_model=ChunkResponse,
    status_code=status.HTTP_200_OK,
    summary="Chunk raw text or structured document sections",
)
def chunk_content(request: ChunkRequest):
    """Chunk input text or sections with configurable chunk size, overlap, and sentence boundary snapping."""
    doc_id = request.document_id or uuid.uuid4().hex

    try:
        config = ChunkingConfig(
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            snap_to_sentences=request.snap_to_sentences,
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )

    if request.sections:
        chunks = chunk_document_sections(
            sections=request.sections,
            document_id=doc_id,
            filename=request.filename or "document",
            file_type=request.file_type or "",
            config=config,
        )
    elif request.text and request.text.strip():
        chunks = chunk_text(
            text=request.text,
            document_id=doc_id,
            filename=request.filename or "document.txt",
            file_type=request.file_type or ".txt",
            config=config,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either non-empty 'text' or 'sections' must be provided.",
        )

    return {
        "document_id": doc_id,
        "total_chunks": len(chunks),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "chunks": [c.to_dict() for c in chunks],
    }
