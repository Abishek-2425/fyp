"""Unit and integration tests for the Voice Assistant Pipeline and /voice/assistant endpoint."""

import base64
import io
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
import wave

from fastapi.testclient import TestClient
import pytest

from backend.app.main import app, get_voice_pipeline
from backend.app.pipeline import (
    EmptyTranscriptionError,
    PipelineRAGError,
    PipelineSTTError,
    PipelineTTSError,
    VoiceAssistantError,
    VoiceAssistantPipeline,
    VoiceAssistantResult,
    create_voice_pipeline,
)
from backend.app.rag_service import MissingAPIKeyError, LLMGenerationError
from backend.app.transcription import TranscriptionError
from backend.app.tts_service import TTSResult, TTSSynthesisError


# ---------------------------------------------------------------------------
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------

def _create_minimal_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 24000) -> bytes:
    """Generate minimal valid mono 16-bit PCM WAV bytes."""
    buf = io.BytesIO()
    num_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Write silence frames
        wf.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


class MockTranscriptionService:
    """Mock STT service for deterministic testing."""

    def __init__(
        self,
        custom_text: str = "What is the unique project testing code?",
        language: str = "English",
        language_code: str = "en",
        raise_error: Optional[Exception] = None,
    ):
        self.custom_text = custom_text
        self.language = language
        self.language_code = language_code
        self.raise_error = raise_error
        self.last_audio_path: Optional[Path] = None
        self.last_language: Optional[str] = None

    def transcribe(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        self.last_audio_path = Path(audio_path)
        self.last_language = language
        if self.raise_error:
            raise self.raise_error
        return {
            "text": self.custom_text,
            "language": self.language,
            "language_code": self.language_code,
            "duration": 2.5,
            "segments": [
                {"id": 0, "start": 0.0, "end": 2.5, "text": self.custom_text}
            ],
            "model": "mock-stt",
            "device": "mock",
        }


class MockRAGService:
    """Mock RAG service for deterministic testing."""

    def __init__(
        self,
        answer: str = "The unique project testing code is ORCHID-482 [Source 1].",
        language: str = "English",
        insufficient_evidence: bool = False,
        verified_citations: Optional[List[int]] = None,
        raise_error: Optional[Exception] = None,
    ):
        self.answer = answer
        self.language = language
        self.insufficient_evidence = insufficient_evidence
        self.verified_citations = verified_citations if verified_citations is not None else [1]
        self.raise_error = raise_error
        self.last_question: Optional[str] = None
        self.last_language: Optional[str] = None

    def answer_question(
        self,
        question: str,
        language: str = "english",
        top_k: int = 5,
        document_id: Optional[str] = None,
        min_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.last_question = question
        self.last_language = language
        if self.raise_error:
            raise self.raise_error
        return {
            "question": question,
            "answer": self.answer,
            "language": self.language,
            "insufficient_evidence": self.insufficient_evidence,
            "sources": [
                {
                    "source_index": 1,
                    "chunk_id": "chunk_001",
                    "document_id": "doc_001",
                    "filename": "assistant_test.pdf",
                    "file_type": ".pdf",
                    "page_numbers": [1],
                    "paragraph_numbers": None,
                    "table_references": None,
                    "similarity_score": 0.85,
                    "snippet": "The unique project testing code is ORCHID-482.",
                }
            ],
            "model": "gemini-2.5-flash",
            "verified_citations": self.verified_citations,
            "unverified_citations": [],
        }


class MockTTSService:
    """Mock TTS service for deterministic testing."""

    def __init__(
        self,
        audio_bytes: Optional[bytes] = None,
        duration: float = 1.8,
        language_code: str = "en",
        model_name: str = "mock-tts",
        raise_error: Optional[Exception] = None,
    ):
        self.audio_bytes = audio_bytes or _create_minimal_wav_bytes(duration_sec=duration)
        self.duration = duration
        self.language_code = language_code
        self.model_name = model_name
        self.raise_error = raise_error
        self.last_text: Optional[str] = None
        self.last_language: Optional[str] = None

    def synthesize(
        self,
        text: str,
        language: Optional[str] = None,
        speaking_rate: Optional[float] = None,
        voice_name: Optional[str] = None,
    ) -> TTSResult:
        self.last_text = text
        self.last_language = language
        if self.raise_error:
            raise self.raise_error
        return TTSResult(
            audio_bytes=self.audio_bytes,
            duration=self.duration,
            sample_rate=24000,
            media_type="audio/wav",
            language="English",
            language_code=self.language_code,
            model_name=self.model_name,
        )


# ---------------------------------------------------------------------------
# Unit Tests for VoiceAssistantPipeline Class
# ---------------------------------------------------------------------------

def test_pipeline_process_voice_query_success_english(tmp_path):
    """Verify standard end-to-end processing in English."""
    wav_path = tmp_path / "test_input.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    stt_mock = MockTranscriptionService(custom_text="What is the testing code?", language="English", language_code="en")
    rag_mock = MockRAGService(answer="The code is ORCHID-482 [Source 1].", language="English", verified_citations=[1])
    tts_mock = MockTTSService(language_code="en")

    pipeline = VoiceAssistantPipeline(
        transcription_service=stt_mock,
        rag_service=rag_mock,
        tts_service=tts_mock,
    )

    result = pipeline.process_voice_query(audio_path=wav_path, language="english")

    assert isinstance(result, VoiceAssistantResult)
    assert result.transcription["text"] == "What is the testing code?"
    assert result.rag["answer"] == "The code is ORCHID-482 [Source 1]."
    assert result.rag["verified_citations"] == [1]
    assert result.audio.sample_rate == 24000
    assert len(result.audio.audio_bytes) > 44

    result_dict = result.to_dict()
    assert "transcription" in result_dict
    assert "rag" in result_dict
    assert "audio" in result_dict
    assert "audio_base64" in result_dict["audio"]


def test_pipeline_process_voice_query_tamil(tmp_path):
    """Verify end-to-end processing in Tamil."""
    wav_path = tmp_path / "test_tamil.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    stt_mock = MockTranscriptionService(
        custom_text="திட்ட சோதனை குறியீடு என்ன?",
        language="Tamil",
        language_code="ta",
    )
    rag_mock = MockRAGService(
        answer="திட்ட சோதனை குறியீடு ORCHID-482 ஆகும் [Source 1].",
        language="Tamil",
        verified_citations=[1],
    )
    tts_mock = MockTTSService(language_code="ta")

    pipeline = VoiceAssistantPipeline(stt_mock, rag_mock, tts_mock)
    result = pipeline.process_voice_query(audio_path=wav_path, language="tamil")

    assert result.transcription["language"] == "Tamil"
    assert result.rag["language"] == "Tamil"
    assert result.audio.language_code == "ta"
    assert "ORCHID-482" in result.rag["answer"]


def test_pipeline_process_voice_query_hindi(tmp_path):
    """Verify end-to-end processing in Hindi."""
    wav_path = tmp_path / "test_hindi.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    stt_mock = MockTranscriptionService(
        custom_text="परीक्षण कोड क्या है?",
        language="Hindi",
        language_code="hi",
    )
    rag_mock = MockRAGService(
        answer="परीक्षण कोड ORCHID-482 है [Source 1]।",
        language="Hindi",
        verified_citations=[1],
    )
    tts_mock = MockTTSService(language_code="hi")

    pipeline = VoiceAssistantPipeline(stt_mock, rag_mock, tts_mock)
    result = pipeline.process_voice_query(audio_path=wav_path, language="hindi")

    assert result.transcription["language"] == "Hindi"
    assert result.rag["language"] == "Hindi"
    assert result.audio.language_code == "hi"
    assert "ORCHID-482" in result.rag["answer"]


def test_pipeline_missing_audio_file():
    """Verify FileNotFoundError when audio file is absent."""
    pipeline = VoiceAssistantPipeline(MockTranscriptionService(), MockRAGService(), MockTTSService())
    with pytest.raises(FileNotFoundError):
        pipeline.process_voice_query("nonexistent_path_12345.wav")


def test_pipeline_empty_transcription_rejected(tmp_path):
    """Verify EmptyTranscriptionError is raised when STT produces empty string."""
    wav_path = tmp_path / "silent.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    stt_mock = MockTranscriptionService(custom_text="   \n\t  ")
    pipeline = VoiceAssistantPipeline(stt_mock, MockRAGService(), MockTTSService())

    with pytest.raises(EmptyTranscriptionError) as exc_info:
        pipeline.process_voice_query(wav_path)
    assert "empty transcription" in str(exc_info.value).lower()


def test_pipeline_stt_failure_handling(tmp_path):
    """Verify PipelineSTTError wraps STT exceptions and sanitizes API keys."""
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    fake_key = "AIzaSyFakeKeyForTesting123456789"
    os.environ["GEMINI_API_KEY"] = fake_key
    try:
        stt_mock = MockTranscriptionService(raise_error=TranscriptionError(f"API failed with {fake_key}"))
        pipeline = VoiceAssistantPipeline(stt_mock, MockRAGService(), MockTTSService())

        with pytest.raises(PipelineSTTError) as exc_info:
            pipeline.process_voice_query(wav_path)

        assert fake_key not in str(exc_info.value)
        assert "[REDACTED_API_KEY]" in str(exc_info.value)
    finally:
        # Load back true env
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


def test_pipeline_rag_failure_handling(tmp_path):
    """Verify PipelineRAGError wraps RAG exceptions."""
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    rag_mock = MockRAGService(raise_error=LLMGenerationError("Gemini 2.5 Flash model quota exceeded"))
    pipeline = VoiceAssistantPipeline(MockTranscriptionService(), rag_mock, MockTTSService())

    with pytest.raises(PipelineRAGError) as exc_info:
        pipeline.process_voice_query(wav_path)
    assert "quota exceeded" in str(exc_info.value)


def test_pipeline_tts_failure_handling(tmp_path):
    """Verify PipelineTTSError wraps TTS exceptions."""
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    tts_mock = MockTTSService(raise_error=TTSSynthesisError("TTS synthesis engine crashed"))
    pipeline = VoiceAssistantPipeline(MockTranscriptionService(), MockRAGService(), tts_mock)

    with pytest.raises(PipelineTTSError) as exc_info:
        pipeline.process_voice_query(wav_path)
    assert "TTS synthesis failed" in str(exc_info.value)


def test_pipeline_insufficient_evidence_synthesis(tmp_path):
    """Verify that insufficient evidence triggers localized TTS synthesis rather than failing."""
    wav_path = tmp_path / "unanswerable.wav"
    wav_path.write_bytes(_create_minimal_wav_bytes(0.5))

    rag_mock = MockRAGService(
        answer="I do not have sufficient information in the retrieved documents to answer your question.",
        language="English",
        insufficient_evidence=True,
        verified_citations=[],
    )
    tts_mock = MockTTSService()

    pipeline = VoiceAssistantPipeline(MockTranscriptionService(), rag_mock, tts_mock)
    result = pipeline.process_voice_query(wav_path)

    assert result.rag["insufficient_evidence"] is True
    assert tts_mock.last_text == rag_mock.answer
    assert result.audio.sample_rate == 24000


# ---------------------------------------------------------------------------
# Endpoint Tests: POST /voice/assistant
# ---------------------------------------------------------------------------

@pytest.fixture
def test_client():
    """Create FastAPI TestClient."""
    return TestClient(app)


def test_endpoint_voice_assistant_json_success(test_client):
    """Verify POST /voice/assistant returns structured JSON response with base64 audio."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(custom_text="What is the testing code?"),
        rag_service=MockRAGService(answer="The testing code is ORCHID-482 [Source 1]."),
        tts_service=MockTTSService(duration=2.1),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"language": "english", "response_format": "json"},
        )
        assert response.status_code == 200
        data = response.json()

        # Check transcription
        assert "transcription" in data
        assert data["transcription"]["text"] == "What is the testing code?"
        assert data["transcription"]["language"] == "English"

        # Check RAG
        assert "rag" in data
        assert "ORCHID-482" in data["rag"]["answer"]
        assert data["rag"]["verified_citations"] == [1]

        # Check audio
        assert "audio" in data
        assert data["audio"]["media_type"] == "audio/wav"
        assert data["audio"]["duration"] == 2.1
        assert data["audio"]["sample_rate"] == 24000
        raw_audio = base64.b64decode(data["audio"]["audio_base64"])
        assert raw_audio.startswith(b"RIFF")
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)


def test_endpoint_voice_assistant_audio_stream_success(test_client):
    """Verify POST /voice/assistant returns audio/wav binary stream when requested."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(custom_text="What is the testing code?"),
        rag_service=MockRAGService(answer="The testing code is ORCHID-482 [Source 1]."),
        tts_service=MockTTSService(duration=1.8),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
            data={"language": "english", "response_format": "audio"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert response.headers["X-Audio-Sample-Rate"] == "24000"
        assert response.headers["X-RAG-Verified-Citations"] == "1"
        assert response.content.startswith(b"RIFF")
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)


def test_endpoint_voice_assistant_empty_file_rejected(test_client):
    """Verify empty uploaded file is rejected with HTTP 400."""
    response = test_client.post(
        "/voice/assistant",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_endpoint_voice_assistant_unsupported_format(test_client):
    """Verify unsupported audio file format is rejected with HTTP 400."""
    response = test_client.post(
        "/voice/assistant",
        files={"file": ("test.exe", b"MZ12345", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "unsupported audio format" in response.json()["detail"].lower()


def test_endpoint_voice_assistant_corrupted_signature(test_client):
    """Verify corrupted header signature is rejected with HTTP 400."""
    response = test_client.post(
        "/voice/assistant",
        files={"file": ("corrupt.wav", b"NOT_A_WAV_HEADER" * 10, "audio/wav")},
    )
    assert response.status_code == 400
    assert "invalid audio content" in response.json()["detail"].lower()


def test_endpoint_voice_assistant_unsupported_language_param(test_client):
    """Verify unsupported language parameter is rejected with HTTP 400."""
    wav_bytes = _create_minimal_wav_bytes(0.5)
    response = test_client.post(
        "/voice/assistant",
        files={"file": ("query.wav", wav_bytes, "audio/wav")},
        data={"language": "spanish"},
    )
    assert response.status_code == 400
    assert "unsupported language" in response.json()["detail"].lower()


def test_endpoint_voice_assistant_empty_transcription_rejected_400(test_client):
    """Verify empty transcription raises HTTP 400."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(custom_text=""),
        rag_service=MockRAGService(),
        tts_service=MockTTSService(),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 400
        assert "empty transcription" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)


def test_endpoint_voice_assistant_stt_failure_502(test_client):
    """Verify STT failure returns HTTP 502 with sanitized message."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(raise_error=TranscriptionError("STT model offline")),
        rag_service=MockRAGService(),
        tts_service=MockTTSService(),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 502
        assert "stt processing failed" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)


def test_endpoint_voice_assistant_rag_failure_502(test_client):
    """Verify RAG failure returns HTTP 502 with sanitized message."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(),
        rag_service=MockRAGService(raise_error=LLMGenerationError("Gemini rate limit exceeded")),
        tts_service=MockTTSService(),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 502
        assert "rag processing failed" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)


def test_endpoint_voice_assistant_tts_failure_502(test_client):
    """Verify TTS failure returns HTTP 502 with sanitized message."""
    wav_bytes = _create_minimal_wav_bytes(0.5)

    mock_pipeline = VoiceAssistantPipeline(
        transcription_service=MockTranscriptionService(),
        rag_service=MockRAGService(),
        tts_service=MockTTSService(raise_error=TTSSynthesisError("TTS synthesis error")),
    )

    app.dependency_overrides[get_voice_pipeline] = lambda: mock_pipeline
    try:
        response = test_client.post(
            "/voice/assistant",
            files={"file": ("query.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 502
        assert "tts synthesis failed" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_voice_pipeline, None)
