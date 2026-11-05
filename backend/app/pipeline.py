"""Voice Assistant Pipeline orchestrating STT, RAG, and TTS services."""

import base64
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

try:
    from backend.app.rag_service import (
        DEFAULT_GEMINI_MODEL,
        LLMGenerationError,
        MissingAPIKeyError as RAGMissingAPIKeyError,
        RAGService,
        create_rag_service,
        normalize_language,
    )
    from backend.app.retrieval import RetrievalService, create_retrieval_service
    from backend.app.transcription import (
        BaseTranscriptionService,
        TranscriptionError,
        get_transcription_service,
        validate_language as validate_audio_language,
    )
    from backend.app.tts_service import (
        BaseTTSService,
        MissingAPIKeyError as TTSMissingAPIKeyError,
        TTSModelLoadError,
        TTSSynthesisError,
        TTSResult,
        get_tts_service,
        validate_language as validate_tts_language,
    )
except ImportError:
    from app.rag_service import (
        DEFAULT_GEMINI_MODEL,
        LLMGenerationError,
        MissingAPIKeyError as RAGMissingAPIKeyError,
        RAGService,
        create_rag_service,
        normalize_language,
    )
    from app.retrieval import RetrievalService, create_retrieval_service
    from app.transcription import (
        BaseTranscriptionService,
        TranscriptionError,
        get_transcription_service,
        validate_language as validate_audio_language,
    )
    from app.tts_service import (
        BaseTTSService,
        MissingAPIKeyError as TTSMissingAPIKeyError,
        TTSModelLoadError,
        TTSSynthesisError,
        TTSResult,
        get_tts_service,
        validate_language as validate_tts_language,
    )


class VoiceAssistantError(RuntimeError):
    """Base exception for voice assistant pipeline operations."""
    pass


class EmptyTranscriptionError(VoiceAssistantError, ValueError):
    """Raised when speech transcription produces empty or whitespace-only text."""
    pass


class PipelineSTTError(VoiceAssistantError):
    """Raised when the STT stage of the pipeline fails."""
    pass


class PipelineRAGError(VoiceAssistantError):
    """Raised when the RAG stage of the pipeline fails."""
    pass


class PipelineTTSError(VoiceAssistantError):
    """Raised when the TTS stage of the pipeline fails."""
    pass


@dataclass
class VoiceAssistantResult:
    """Structured result of an end-to-end voice assistant interaction."""

    transcription: Dict[str, Any]
    rag: Dict[str, Any]
    audio: TTSResult

    def to_dict(self) -> Dict[str, Any]:
        """Convert the result into a serializable dictionary."""
        return {
            "transcription": self.transcription,
            "rag": self.rag,
            "audio": {
                "audio_base64": base64.b64encode(self.audio.audio_bytes).decode("ascii"),
                "media_type": self.audio.media_type,
                "duration": self.audio.duration,
                "sample_rate": self.audio.sample_rate,
                "language_code": self.audio.language_code,
                "model": self.audio.model_name,
            },
        }


class VoiceAssistantPipeline:
    """Orchestrates end-to-end voice processing: Audio -> STT -> RAG -> TTS -> Audio."""

    def __init__(
        self,
        transcription_service: BaseTranscriptionService,
        rag_service: RAGService,
        tts_service: BaseTTSService,
    ) -> None:
        self.transcription_service = transcription_service
        self.rag_service = rag_service
        self.tts_service = tts_service

    def process_voice_query(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        top_k: int = 5,
        document_id: Optional[str] = None,
        min_score: Optional[float] = None,
        speaking_rate: Optional[float] = None,
    ) -> VoiceAssistantResult:
        """Process an audio file through STT, RAG, and TTS sequentially."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file '{audio_path}' does not exist.")

        # -------------------------------------------------------------
        # 1. Speech-to-Text Transcription
        # -------------------------------------------------------------
        try:
            stt_result = self.transcription_service.transcribe(
                audio_path=path,
                language=language,
            )
        except Exception as exc:
            err_msg = str(exc)
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key and api_key in err_msg:
                err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
            raise PipelineSTTError(f"STT processing failed: {err_msg}") from exc

        transcription_text = (stt_result.get("text") or "").strip()
        if not transcription_text:
            raise EmptyTranscriptionError(
                "Speech-to-text yielded empty transcription. Please provide clear speech audio."
            )

        # -------------------------------------------------------------
        # 2. Language Determination
        # -------------------------------------------------------------
        # If language was explicitly supplied, validate and use it;
        # otherwise use the language identified by STT.
        raw_lang = language or stt_result.get("language") or "english"
        try:
            rag_language = normalize_language(raw_lang)
        except ValueError:
            rag_language = "English"

        # -------------------------------------------------------------
        # 3. Grounded RAG Generation
        # -------------------------------------------------------------
        try:
            rag_result = self.rag_service.answer_question(
                question=transcription_text,
                language=rag_language,
                top_k=top_k,
                document_id=document_id,
                min_score=min_score,
            )
        except Exception as exc:
            err_msg = str(exc)
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key and api_key in err_msg:
                err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
            raise PipelineRAGError(f"RAG processing failed: {err_msg}") from exc

        answer_text = (rag_result.get("answer") or "").strip()
        if not answer_text:
            answer_text = (
                "I do not have sufficient information in the retrieved documents to answer your question."
            )
            rag_result["answer"] = answer_text
            rag_result["insufficient_evidence"] = True

        # -------------------------------------------------------------
        # 4. Text-to-Speech Synthesis
        # -------------------------------------------------------------
        tts_lang = rag_result.get("language", rag_language)
        try:
            tts_result = self.tts_service.synthesize(
                text=answer_text,
                language=tts_lang,
                speaking_rate=speaking_rate,
            )
        except Exception as exc:
            err_msg = str(exc)
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key and api_key in err_msg:
                err_msg = err_msg.replace(api_key, "[REDACTED_API_KEY]")
            raise PipelineTTSError(f"TTS synthesis failed: {err_msg}") from exc

        return VoiceAssistantResult(
            transcription=stt_result,
            rag=rag_result,
            audio=tts_result,
        )


def create_voice_pipeline(
    transcription_service: Optional[BaseTranscriptionService] = None,
    rag_service: Optional[RAGService] = None,
    tts_service: Optional[BaseTTSService] = None,
) -> VoiceAssistantPipeline:
    """Factory creating an end-to-end VoiceAssistantPipeline instance."""
    stt_svc = transcription_service or get_transcription_service()
    tts_svc = tts_service or get_tts_service()
    if rag_service is None:
        index_dir = Path(__file__).resolve().parent.parent / "data" / "index"
        retrieval_svc = create_retrieval_service(index_dir=index_dir)
        rag_svc = create_rag_service(retrieval_service=retrieval_svc)
    else:
        rag_svc = rag_service

    return VoiceAssistantPipeline(
        transcription_service=stt_svc,
        rag_service=rag_svc,
        tts_service=tts_svc,
    )


__all__ = [
    "VoiceAssistantError",
    "EmptyTranscriptionError",
    "PipelineSTTError",
    "PipelineRAGError",
    "PipelineTTSError",
    "VoiceAssistantResult",
    "VoiceAssistantPipeline",
    "create_voice_pipeline",
]

