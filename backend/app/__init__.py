"""Application package for Multilingual Voice Assistant backend."""

from pathlib import Path

# Load environment variables from project-root .env if present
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

from backend.app import (
    chunking,
    document_processor,
    document_store,
    embeddings,
    rag_service,
    retrieval,
    transcription,
    tts_service,
    vector_store,
    pipeline,
)

__all__ = [
    "chunking",
    "document_processor",
    "document_store",
    "embeddings",
    "pipeline",
    "rag_service",
    "retrieval",
    "transcription",
    "tts_service",
    "vector_store",
]

