"""Main FastAPI application module."""

import base64
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
import urllib.parse
import uuid

# Ensure project-root .env is loaded if available
try:
    from dotenv import load_dotenv

    _project_root = Path(__file__).resolve().parent.parent.parent
    _env_path = _project_root / ".env"
    if _env_path.is_file():
        load_dotenv(dotenv_path=_env_path)
    else:
        load_dotenv()
except ImportError:
    pass

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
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
    from backend.app.document_store import (
        generate_document_id,
        get_document_registry,
    )
    from backend.app.rag_service import (
        LLMGenerationError,
        MissingAPIKeyError,
        RAGService,
        create_rag_service,
    )
    from backend.app.retrieval import RetrievalService, create_retrieval_service
    from backend.app.transcription import (
        MAX_AUDIO_SIZE_BYTES,
        SUPPORTED_AUDIO_EXTENSIONS,
        BaseTranscriptionService,
        TranscriptionError,
        get_transcription_service,
        validate_audio_signature,
        validate_language as validate_audio_language,
    )
    from backend.app.tts_service import (
        AUDIO_MEDIA_TYPE,
        BaseTTSService,
        MAX_TTS_TEXT_LENGTH,
        MissingAPIKeyError as TTSMissingAPIKeyError,
        TTSError,
        TTSModelLoadError,
        TTSSynthesisError,
        get_tts_service,
        validate_language as validate_tts_language,
        validate_text as validate_tts_text,
    )
    from backend.app.pipeline import (
        EmptyTranscriptionError,
        PipelineRAGError,
        PipelineSTTError,
        PipelineTTSError,
        VoiceAssistantError,
        VoiceAssistantPipeline,
        create_voice_pipeline,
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
    from app.document_store import (
        generate_document_id,
        get_document_registry,
    )
    from app.rag_service import (
        LLMGenerationError,
        MissingAPIKeyError,
        RAGService,
        create_rag_service,
    )
    from app.retrieval import RetrievalService, create_retrieval_service
    from app.transcription import (
        MAX_AUDIO_SIZE_BYTES,
        SUPPORTED_AUDIO_EXTENSIONS,
        BaseTranscriptionService,
        TranscriptionError,
        get_transcription_service,
        validate_audio_signature,
        validate_language as validate_audio_language,
    )
    from app.tts_service import (
        AUDIO_MEDIA_TYPE,
        BaseTTSService,
        MAX_TTS_TEXT_LENGTH,
        MissingAPIKeyError as TTSMissingAPIKeyError,
        TTSError,
        TTSModelLoadError,
        TTSSynthesisError,
        get_tts_service,
        validate_language as validate_tts_language,
        validate_text as validate_tts_text,
    )
    from app.pipeline import (
        EmptyTranscriptionError,
        PipelineRAGError,
        PipelineSTTError,
        PipelineTTSError,
        VoiceAssistantError,
        VoiceAssistantPipeline,
        create_voice_pipeline,
    )

app = FastAPI(
    title="Multilingual Voice Assistant API",
    description="Backend API for a multilingual retrieval-augmented voice assistant.",
    version="0.1.0",
)

# Configure CORS with explicit development origins and configurable production origins
cors_origins_env = os.getenv("CORS_ORIGINS", "")
if cors_origins_env.strip():
    allowed_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
else:
    allowed_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ]

# Permit local area network (LAN) connections across localhost, 10.x.x.x, 192.168.x.x, 172.16-31.x.x
LAN_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(:\d+)?$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=LAN_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-Audio-Duration",
        "X-Audio-Sample-Rate",
        "X-Audio-Language",
        "X-Audio-Model",
        "X-Transcription-Text",
        "X-Transcription-Language",
        "X-RAG-Language",
        "X-RAG-Insufficient-Evidence",
        "X-RAG-Verified-Citations",
    ],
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


def get_index_storage_dir() -> Path:
    """Resolve and ensure the vector index storage directory exists."""
    storage_path = os.getenv("INDEX_STORAGE_DIR")
    if storage_path:
        path = Path(storage_path)
    else:
        path = Path(__file__).resolve().parent.parent / "data" / "index"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_retrieval_service(
    index_dir: Path = Depends(get_index_storage_dir),
) -> RetrievalService:
    """FastAPI dependency resolving the RetrievalService instance."""
    return create_retrieval_service(index_dir=index_dir)


def get_rag_service(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> RAGService:
    """FastAPI dependency resolving the RAGService instance."""
    return create_rag_service(retrieval_service=retrieval_service)


def get_voice_pipeline(
    transcription_service: BaseTranscriptionService = Depends(get_transcription_service),
    rag_service: RAGService = Depends(get_rag_service),
    tts_service: BaseTTSService = Depends(get_tts_service),
) -> VoiceAssistantPipeline:
    """FastAPI dependency resolving the VoiceAssistantPipeline instance."""
    return VoiceAssistantPipeline(
        transcription_service=transcription_service,
        rag_service=rag_service,
        tts_service=tts_service,
    )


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
    document_id: str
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


class IndexDocumentResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    chunks_indexed: int
    total_chunks_in_index: int
    total_documents_in_index: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1)
    min_score: Optional[float] = None


class SearchResultItem(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    similarity_score: float
    filename: str
    file_type: str
    page_numbers: Optional[List[int]] = None
    paragraph_numbers: Optional[List[int]] = None
    table_references: Optional[List[Dict[str, int]]] = None
    source_sections: Optional[List[Dict[str, Any]]] = None


class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResultItem]


class IndexStatusResponse(BaseModel):
    total_chunks: int
    total_documents: int
    embedding_dimension: int
    model_name: str
    document_ids: List[str]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    language: Optional[str] = "english"
    top_k: int = Field(default=5, ge=1)
    document_id: Optional[str] = None
    min_score: Optional[float] = None


class SourceCitation(BaseModel):
    source_index: int
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    page_numbers: Optional[List[int]] = None
    paragraph_numbers: Optional[List[int]] = None
    table_references: Optional[List[Dict[str, int]]] = None
    similarity_score: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    language: str
    insufficient_evidence: bool
    sources: List[SourceCitation]
    model: str
    verified_citations: List[int]
    unverified_citations: List[int]


class TranscriptionSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    language_code: str
    duration: float
    segments: List[TranscriptionSegment] = []
    model: str
    device: str


class TTSRequest(BaseModel):
    text: str = Field(..., description="Response text to synthesize into speech.")
    language: str = Field(default="en", description="Target language: 'en', 'ta', or 'hi'.")


class VoiceAssistantAudioResponse(BaseModel):
    audio_base64: str
    media_type: str = "audio/wav"
    duration: float
    sample_rate: int = 24000
    language_code: str
    model: str


class VoiceAssistantResponse(BaseModel):
    transcription: TranscriptionResponse
    rag: AskResponse
    audio: VoiceAssistantAudioResponse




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

    if not validate_file_signature(full_content[:2048], extension):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file content: The file does not match the expected {extension.upper()} format.",
        )

    document_id = generate_document_id()
    stored_filename = f"{document_id}{extension}"
    target_path = storage_dir / stored_filename

    try:
        with open(target_path, "wb") as f:
            f.write(full_content)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save document to storage: {exc}",
        )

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

    try:
        chunks = chunk_extraction_result(
            extraction_result,
            document_id=document_id,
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

    # Register document metadata in persistent document store
    registry = get_document_registry(storage_dir)
    registry.register_document(
        document_id=document_id,
        filename=extraction_result["filename"],
        stored_filename=stored_filename,
        extension=extraction_result["extension"],
        file_size=total_size,
        character_count=extraction_result["character_count"],
        chunk_summary=chunk_summary.model_dump(),
    )

    return {
        "message": "Document uploaded and processed successfully",
        "document_id": document_id,
        "filename": extraction_result["filename"],
        "stored_filename": stored_filename,
        "extension": extraction_result["extension"],
        "sections": extraction_result["sections"],
        "text": extraction_result["text"],
        "character_count": extraction_result["character_count"],
        "chunk_summary": chunk_summary.model_dump(),
    }


@app.get(
    "/documents",
    status_code=status.HTTP_200_OK,
    summary="List all registered documents and their indexing status",
)
def list_documents_endpoint(
    storage_dir: Path = Depends(get_document_storage_dir),
):
    """Return all registered documents in the manifest with their indexing status."""
    registry = get_document_registry(storage_dir)
    return {"documents": registry.list_documents()}


@app.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document from storage, manifest, and FAISS vector index",
)
def delete_document_endpoint(
    document_id: str,
    storage_dir: Path = Depends(get_document_storage_dir),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
):
    """Remove a document from registry, storage directory, and FAISS vector store."""
    clean_id = document_id.strip()
    registry = get_document_registry(storage_dir)
    doc = registry.get_document(clean_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{clean_id}' was not found.",
        )

    # 1. Remove vector chunks from FAISS index
    retrieval_service.vector_store.remove_document(clean_id)

    # 2. Remove physical document file if present
    stored_name = doc.get("stored_filename")
    if stored_name:
        target = storage_dir / stored_name
        _safe_remove_file(target)

    # 3. Delete record from registry manifest
    registry.delete_document(clean_id)

    return {
        "message": f"Document '{clean_id}' was successfully deleted.",
        "document_id": clean_id,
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


@app.post(
    "/documents/{document_id}/index",
    response_model=IndexDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Index an uploaded document into the FAISS vector store",
)
def index_document_endpoint(
    document_id: str,
    storage_dir: Path = Depends(get_document_storage_dir),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
):
    """Index a previously uploaded document into FAISS with multilingual embeddings."""
    try:
        result = retrieval_service.index_document(
            document_id=document_id,
            storage_dir=storage_dir,
        )
        return {
            "message": "Document indexed successfully into FAISS vector store",
            **result,
        }
    except FileNotFoundError as fnf_err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(fnf_err),
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document: {exc}",
        )


@app.post(
    "/documents/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search indexed documents using multilingual semantic similarity",
)
def search_documents_endpoint(
    request: SearchRequest,
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
):
    """Search indexed document chunks across Tamil, Hindi, and English using cosine similarity."""
    if not request.query or not request.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty or whitespace.",
        )

    try:
        results = retrieval_service.search(
            query=request.query,
            top_k=request.top_k,
            min_score=request.min_score,
        )
        return {
            "query": request.query.strip(),
            "total_results": len(results),
            "results": results,
        }
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to perform semantic search: {exc}",
        )


@app.get(
    "/index/status",
    response_model=IndexStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get FAISS vector index status and statistics",
)
def get_index_status_endpoint(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
):
    """Return vector index statistics including total indexed chunks and document IDs."""
    return retrieval_service.get_status()


@app.post(
    "/assistant/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question grounded in retrieved document evidence using Gemini",
)
def ask_question_endpoint(
    request: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
):
    """Answer questions grounded strictly in retrieved documents across Tamil, Hindi, and English."""
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace.",
        )

    try:
        req_lang = (request.language or "english").strip().lower()
        if req_lang == "auto":
            try:
                from backend.app.transcription import detect_script_language
            except ImportError:
                from app.transcription import detect_script_language
            _, detected_title = detect_script_language(request.question)
            req_lang = detected_title.lower()

        result = rag_service.answer_question(
            question=request.question,
            language=req_lang,
            top_k=request.top_k,
            document_id=request.document_id,
            min_score=request.min_score,
        )
        return result
    except MissingAPIKeyError as key_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(key_err),
        )
    except LLMGenerationError as gen_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(gen_err),
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        err_msg = str(exc)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in err_msg:
            err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {err_msg}",
        )


@app.post(
    "/voice/transcribe",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe uploaded speech audio using Google Gemini STT",
)
async def transcribe_audio_endpoint(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    temperature: Optional[float] = Form(0.0),
    transcription_service: BaseTranscriptionService = Depends(get_transcription_service),
):
    """Securely transcribe uploaded speech audio (WAV, MP3, M4A, OGG, FLAC, WEBM) supporting Tamil, English, and Hindi using Google Gemini."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An audio filename must be provided.",
        )

    sanitized_filename = Path(file.filename).name
    extension = Path(sanitized_filename).suffix.lower()

    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{extension}'. Supported formats are: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
        )

    try:
        validate_audio_language(language)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )

    chunk_size = 64 * 1024  # 64 KB
    total_size = 0
    content_chunks = []

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_AUDIO_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Audio file size exceeds the {MAX_AUDIO_SIZE_BYTES // (1024 * 1024)} MB limit.",
            )
        content_chunks.append(chunk)

    if total_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio file is empty.",
        )

    full_content = b"".join(content_chunks)

    if not validate_audio_signature(full_content[:2048], extension):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audio content: The file does not match the expected {extension.upper()} format.",
        )

    temp_dir = Path(tempfile.gettempdir()) / "transcribe_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file_path = temp_dir / f"transcribe_{uuid.uuid4().hex}{extension}"

    try:
        with open(temp_file_path, "wb") as f:
            f.write(full_content)

        result = transcription_service.transcribe(
            audio_path=temp_file_path,
            language=language,
            prompt=prompt,
            temperature=temperature or 0.0,
        )
        return result
    except TranscriptionError as terr:
        err_msg = str(terr)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in err_msg:
            err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=err_msg,
        )
    except Exception as exc:
        err_msg = str(exc)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in err_msg:
            err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio transcription failed: {err_msg}",
        )
    finally:
        if temp_file_path.exists():
            try:
                temp_file_path.unlink()
            except OSError:
                pass


@app.post(
    "/voice/speak",
    status_code=status.HTTP_200_OK,
    summary="Synthesize response text into speech audio",
    response_description="Synthesized audio in WAV format",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Playable WAV audio stream",
        },
        400: {"description": "Invalid input text or unsupported language"},
        500: {"description": "Speech synthesis or model loading failure"},
    },
)
async def speak_text_endpoint(
    request: Request,
    tts_service: BaseTTSService = Depends(get_tts_service),
):
    """Synthesize speech audio (WAV) from text supporting English, Tamil, and Hindi."""
    content_type = request.headers.get("content-type", "").lower()
    raw_text: Optional[str] = None
    raw_language: Optional[str] = None

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON payload.",
            )
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Payload must be a JSON object with 'text' and 'language'.",
            )
        raw_text = body.get("text")
        raw_language = body.get("language")
    elif "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
        form = await request.form()
        raw_text = form.get("text")
        raw_language = form.get("language")
    else:
        # Attempt JSON first, fallback to form
        try:
            body = await request.json()
            if isinstance(body, dict):
                raw_text = body.get("text")
                raw_language = body.get("language")
        except Exception:
            try:
                form = await request.form()
                raw_text = form.get("text")
                raw_language = form.get("language")
            except Exception:
                pass

    # Validate text
    try:
        validated_text = validate_tts_text(raw_text)
    except ValueError as text_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(text_err),
        )

    # Validate language
    try:
        lang_code, lang_title = validate_tts_language(raw_language)
    except ValueError as lang_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(lang_err),
        )

    # Perform speech synthesis
    try:
        result = tts_service.synthesize(text=validated_text, language=lang_code)
    except (TTSMissingAPIKeyError, MissingAPIKeyError) as key_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TTS configuration error: {key_err}",
        )
    except TTSModelLoadError as load_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TTS model loading failed: {load_err}",
        )
    except TTSSynthesisError as synth_err:
        err_msg = str(synth_err)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in err_msg:
            err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech synthesis failed: {err_msg}",
        )
    except Exception as exc:
        clean_msg = str(exc).split("\n")[0]
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in clean_msg:
            clean_msg = clean_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech synthesis failed: {clean_msg}",
        )

    return Response(
        content=result.audio_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'inline; filename="synthesized_speech_{lang_code}.wav"',
            "X-Audio-Duration": f"{result.duration:.2f}",
            "X-Audio-Sample-Rate": str(result.sample_rate),
            "X-Audio-Language": result.language_code,
            "X-Audio-Model": result.model_name,
        },
    )


@app.post(
    "/voice/assistant",
    status_code=status.HTTP_200_OK,
    summary="End-to-end voice assistant: Audio in -> Gemini STT -> RAG -> Gemini TTS -> Audio out",
    response_description="Voice assistant answer with metadata and synthesized audio",
    responses={
        200: {
            "description": "Processed voice query with transcription, grounded RAG answer, citations, and synthesized audio",
            "content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/VoiceAssistantResponse"}},
                "audio/wav": {"schema": {"type": "string", "format": "binary"}},
            },
        },
        400: {"description": "Invalid audio file, unsupported language, or empty speech"},
        413: {"description": "Audio file exceeds maximum size limit"},
        500: {"description": "Internal server error"},
        502: {"description": "External AI service gateway error"},
        503: {"description": "Gemini API key or service unavailable"},
    },
)
async def voice_assistant_endpoint(
    request: Request,
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    top_k: Optional[int] = Form(5),
    document_id: Optional[str] = Form(None),
    min_score: Optional[float] = Form(None),
    response_format: Optional[str] = Form("json"),
    pipeline: VoiceAssistantPipeline = Depends(get_voice_pipeline),
):
    """Process an audio voice query end-to-end and return structured metadata and/or audio."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="An audio filename must be provided.",
        )

    sanitized_filename = Path(file.filename).name
    extension = Path(sanitized_filename).suffix.lower()

    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{extension}'. Supported formats are: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}.",
        )

    if language is not None and str(language).strip():
        try:
            validate_audio_language(language)
        except ValueError as val_err:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(val_err),
            )

    chunk_size = 64 * 1024  # 64 KB
    total_size = 0
    content_chunks = []

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_AUDIO_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Audio file size exceeds the {MAX_AUDIO_SIZE_BYTES // (1024 * 1024)} MB limit.",
            )
        content_chunks.append(chunk)

    if total_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio file is empty.",
        )

    full_content = b"".join(content_chunks)

    if not validate_audio_signature(full_content[:2048], extension):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audio content: The file does not match the expected {extension.upper()} format.",
        )

    temp_dir = Path(tempfile.gettempdir()) / "voice_assistant_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file_path = temp_dir / f"voice_assist_{uuid.uuid4().hex}{extension}"

    try:
        with open(temp_file_path, "wb") as f:
            f.write(full_content)

        result = pipeline.process_voice_query(
            audio_path=temp_file_path,
            language=language,
            top_k=top_k or 5,
            document_id=document_id,
            min_score=min_score,
        )

        # Check response preference: binary WAV stream vs JSON
        accept_header = request.headers.get("accept", "").lower()
        format_param = (response_format or "").strip().lower()
        prefers_audio = format_param == "audio" or "audio/wav" in accept_header

        if prefers_audio:
            safe_text = urllib.parse.quote(result.transcription.get("text", "")[:200])
            safe_answer = urllib.parse.quote(result.rag.get("answer", "")[:200])
            citations_str = ",".join(str(c) for c in result.rag.get("verified_citations", []))
            return Response(
                content=result.audio.audio_bytes,
                media_type="audio/wav",
                headers={
                    "Content-Disposition": f'inline; filename="assistant_response_{result.audio.language_code}.wav"',
                    "X-Transcription-Text": safe_text,
                    "X-Transcription-Language": result.transcription.get("language", "English"),
                    "X-RAG-Language": result.rag.get("language", "English"),
                    "X-RAG-Insufficient-Evidence": str(result.rag.get("insufficient_evidence", False)).lower(),
                    "X-RAG-Verified-Citations": citations_str,
                    "X-Audio-Duration": f"{result.audio.duration:.2f}",
                    "X-Audio-Sample-Rate": str(result.audio.sample_rate),
                    "X-Audio-Language": result.audio.language_code,
                    "X-Audio-Model": result.audio.model_name,
                },
            )

        # Return structured JSON containing metadata and base64 audio
        audio_b64 = base64.b64encode(result.audio.audio_bytes).decode("ascii")
        audio_resp = VoiceAssistantAudioResponse(
            audio_base64=audio_b64,
            media_type=result.audio.media_type,
            duration=result.audio.duration,
            sample_rate=result.audio.sample_rate,
            language_code=result.audio.language_code,
            model=result.audio.model_name,
        )
        return VoiceAssistantResponse(
            transcription=TranscriptionResponse(**result.transcription),
            rag=AskResponse(**result.rag),
            audio=audio_resp,
        )

    except EmptyTranscriptionError as empty_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(empty_err),
        )
    except PipelineSTTError as stt_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(stt_err),
        )
    except PipelineRAGError as rag_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(rag_err),
        )
    except PipelineTTSError as tts_err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(tts_err),
        )
    except (MissingAPIKeyError, TTSMissingAPIKeyError) as key_err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(key_err),
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        err_msg = str(exc)
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and api_key in err_msg:
            err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Voice assistant processing failed: {err_msg}",
        )
    finally:
        _safe_remove_file(temp_file_path)



