"""Comprehensive automated tests for Phase 7B Text-to-Speech (TTS) module."""

import io
import os
from pathlib import Path
import struct
import tempfile

from fastapi import status
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.tts_service import (
    AUDIO_MEDIA_TYPE,
    AUDIO_SAMPLE_RATE,
    CANONICAL_LANGUAGE_CODES,
    DEFAULT_TTS_ENGINE,
    MAX_TTS_TEXT_LENGTH,
    MMS_MODEL_MAP,
    SUPPORTED_TTS_LANGUAGES,
    BaseTTSService,
    MMSTTSService,
    MockTTSService,
    TTSError,
    TTSModelLoadError,
    TTSResult,
    TTSSynthesisError,
    create_tts_service,
    get_tts_service,
    validate_language,
    validate_text,
)


# ============================================================================
# Unit Tests: Language Validation
# ============================================================================


def test_validate_language_supported():
    """Verify supported language codes and canonical titles."""
    test_cases = [
        ("en", ("en", "English")),
        ("EN", ("en", "English")),
        ("english", ("en", "English")),
        ("English", ("en", "English")),
        ("  en  ", ("en", "English")),
        ("ta", ("ta", "Tamil")),
        ("TA", ("ta", "Tamil")),
        ("tamil", ("ta", "Tamil")),
        ("Tamil", ("ta", "Tamil")),
        ("hi", ("hi", "Hindi")),
        ("HI", ("hi", "Hindi")),
        ("hindi", ("hi", "Hindi")),
        ("Hindi", ("hi", "Hindi")),
    ]
    for input_lang, expected in test_cases:
        code, title = validate_language(input_lang)
        assert code == expected[0]
        assert title == expected[1]


def test_validate_language_unsupported():
    """Verify unsupported languages raise informative ValueError."""
    invalid_cases = ["fr", "french", "de", "german", "es", "spanish", "zh", "unknown", "123"]
    for lang in invalid_cases:
        with pytest.raises(ValueError, match="Unsupported language"):
            validate_language(lang)


def test_validate_language_empty():
    """Verify empty or None language raises ValueError."""
    for empty in [None, "", "   ", "\t\n"]:
        with pytest.raises(ValueError, match="A target language must be specified"):
            validate_language(empty)


# ============================================================================
# Unit Tests: Text Validation
# ============================================================================


def test_validate_text_valid():
    """Verify valid text is accepted and stripped."""
    assert validate_text("Hello world") == "Hello world"
    assert validate_text("   Leading and trailing spaces   ") == "Leading and trailing spaces"
    assert validate_text("வணக்கம் உலகம்") == "வணக்கம் உலகம்"
    assert validate_text("नमस्ते दुनिया") == "नमस्ते दुनिया"


def test_validate_text_empty():
    """Verify empty or whitespace-only text raises ValueError."""
    for empty in [None, "", "   ", "\t\n"]:
        with pytest.raises(ValueError, match="Response text must be provided and non-empty"):
            validate_text(empty)


def test_validate_text_excessive_length():
    """Verify text exceeding MAX_TTS_TEXT_LENGTH raises ValueError."""
    long_text = "a" * (MAX_TTS_TEXT_LENGTH + 50)
    with pytest.raises(ValueError, match="exceeds the maximum allowed limit"):
        validate_text(long_text, max_length=MAX_TTS_TEXT_LENGTH)


# ============================================================================
# Unit Tests: MockTTSService
# ============================================================================


def test_mock_tts_service_success():
    """Verify MockTTSService generates valid RIFF WAV audio bytes."""
    svc = MockTTSService()
    result = svc.synthesize("Welcome to the multilingual voice assistant.", language="en")

    assert isinstance(result, TTSResult)
    assert result.language == "English"
    assert result.language_code == "en"
    assert result.sample_rate == AUDIO_SAMPLE_RATE
    assert result.duration > 0.0
    assert result.media_type == AUDIO_MEDIA_TYPE

    # Check WAV RIFF header
    assert len(result.audio_bytes) > 44
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"
    assert result.audio_bytes[12:16] == b"fmt "


def test_mock_tts_service_to_file():
    """Verify synthesize_to_file writes audio to disk with secure cleanup."""
    svc = MockTTSService()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        result = svc.synthesize_to_file("Testing file output", language="ta", output_path=tmp_path)
        assert tmp_path.exists()
        assert tmp_path.stat().st_size == len(result.audio_bytes)
        content = tmp_path.read_bytes()
        assert content[:4] == b"RIFF"
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_mock_tts_service_simulate_errors():
    """Verify MockTTSService error simulation."""
    svc_load_err = MockTTSService(simulate_load_error=True)
    with pytest.raises(TTSModelLoadError, match="Simulated TTS model loading failure"):
        svc_load_err.synthesize("Hello", "en")

    svc_synth_err = MockTTSService(simulate_synthesis_error=True)
    with pytest.raises(TTSSynthesisError, match="Simulated speech synthesis failure"):
        svc_synth_err.synthesize("Hello", "en")


# ============================================================================
# Unit Tests: Service Factory & Device Resolution
# ============================================================================


def test_create_tts_service_mock():
    """Verify create_tts_service returns MockTTSService when engine is 'mock'."""
    svc = create_tts_service(engine="mock")
    assert isinstance(svc, MockTTSService)


def test_create_tts_service_mms():
    """Verify create_tts_service returns MMSTTSService by default."""
    svc = create_tts_service(engine="mms")
    assert isinstance(svc, MMSTTSService)


def test_mms_tts_service_device_resolution(monkeypatch):
    """Verify MMSTTSService resolves device from argument, environment, or default."""
    # 1. Explicit argument
    svc_explicit = MMSTTSService(device="cpu")
    assert svc_explicit.device == "cpu"

    # 2. Environment override
    monkeypatch.setenv("TTS_DEVICE", "cpu")
    svc_env = MMSTTSService()
    assert svc_env.device == "cpu"


def test_mms_tts_service_unmapped_language():
    """Verify MMSTTSService raises TTSModelLoadError if language has no model mapping."""
    svc = MMSTTSService(model_map={})
    with pytest.raises(TTSModelLoadError, match="No MMS-TTS model mapped"):
        svc._get_model_and_tokenizer("en")


# ============================================================================
# Integration Tests: POST /voice/speak Endpoint
# ============================================================================


@pytest.fixture
def mock_speak_client():
    """Fixture providing TestClient with MockTTSService injected."""
    mock_svc = MockTTSService()
    app.dependency_overrides[get_tts_service] = lambda: mock_svc

    with TestClient(app) as client:
        yield client, mock_svc

    app.dependency_overrides.clear()


def test_api_speak_success_english_json(mock_speak_client):
    """Verify synthesizing English text via JSON payload returns 200 WAV."""
    client, mock_svc = mock_speak_client

    response = client.post(
        "/voice/speak",
        json={"text": "Hello, how can I assist you today?", "language": "en"},
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"] == "audio/wav"
    assert "synthesized_speech_en.wav" in response.headers.get("content-disposition", "")
    assert response.headers.get("x-audio-language") == "en"
    assert response.headers.get("x-audio-sample-rate") == "16000"
    assert float(response.headers.get("x-audio-duration", 0)) > 0.0

    audio_bytes = response.content
    assert len(audio_bytes) > 44
    assert audio_bytes[:4] == b"RIFF"
    assert audio_bytes[8:12] == b"WAVE"


def test_api_speak_success_tamil_json(mock_speak_client):
    """Verify synthesizing Tamil text via JSON payload returns 200 WAV."""
    client, mock_svc = mock_speak_client

    response = client.post(
        "/voice/speak",
        json={"text": "வணக்கம், உங்களுக்கு எப்படி உதவ முடியும்?", "language": "ta"},
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers.get("x-audio-language") == "ta"

    audio_bytes = response.content
    assert len(audio_bytes) > 44
    assert audio_bytes[:4] == b"RIFF"


def test_api_speak_success_hindi_json(mock_speak_client):
    """Verify synthesizing Hindi text via JSON payload returns 200 WAV."""
    client, mock_svc = mock_speak_client

    response = client.post(
        "/voice/speak",
        json={"text": "नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?", "language": "hi"},
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers.get("x-audio-language") == "hi"

    audio_bytes = response.content
    assert len(audio_bytes) > 44
    assert audio_bytes[:4] == b"RIFF"


def test_api_speak_success_form_data(mock_speak_client):
    """Verify synthesizing speech via form-encoded data returns 200 WAV."""
    client, mock_svc = mock_speak_client

    response = client.post(
        "/voice/speak",
        data={"text": "This is a form-encoded speech request.", "language": "english"},
    )
    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers.get("x-audio-language") == "en"


def test_api_speak_empty_text_validation(mock_speak_client):
    """Verify empty or whitespace-only text returns 400 Bad Request."""
    client, _ = mock_speak_client

    # Empty string
    res_empty = client.post("/voice/speak", json={"text": "", "language": "en"})
    assert res_empty.status_code == status.HTTP_400_BAD_REQUEST
    assert "non-empty" in res_empty.json()["detail"]

    # Whitespace only
    res_ws = client.post("/voice/speak", json={"text": "    ", "language": "en"})
    assert res_ws.status_code == status.HTTP_400_BAD_REQUEST
    assert "non-empty" in res_ws.json()["detail"]

    # Missing text field
    res_none = client.post("/voice/speak", json={"language": "en"})
    assert res_none.status_code == status.HTTP_400_BAD_REQUEST
    assert "non-empty" in res_none.json()["detail"]


def test_api_speak_unsupported_language(mock_speak_client):
    """Verify unsupported language returns 400 Bad Request."""
    client, _ = mock_speak_client

    for lang in ["french", "fr", "de", "es", "zh"]:
        res = client.post("/voice/speak", json={"text": "Hello", "language": lang})
        assert res.status_code == status.HTTP_400_BAD_REQUEST
        assert "Unsupported language" in res.json()["detail"]


def test_api_speak_missing_language(mock_speak_client):
    """Verify missing language returns 400 Bad Request."""
    client, _ = mock_speak_client

    res = client.post("/voice/speak", json={"text": "Hello world"})
    assert res.status_code == status.HTTP_400_BAD_REQUEST
    assert "target language must be specified" in res.json()["detail"]


def test_api_speak_excessive_text_length(mock_speak_client):
    """Verify text exceeding maximum limit returns 400 Bad Request."""
    client, _ = mock_speak_client

    long_text = "word " * 500  # 2500 characters
    res = client.post("/voice/speak", json={"text": long_text, "language": "en"})
    assert res.status_code == status.HTTP_400_BAD_REQUEST
    assert "exceeds the maximum allowed limit" in res.json()["detail"]


def test_api_speak_invalid_json(mock_speak_client):
    """Verify invalid JSON payload returns 400 Bad Request."""
    client, _ = mock_speak_client

    res = client.post(
        "/voice/speak",
        content="malformed json text",
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == status.HTTP_400_BAD_REQUEST
    assert "Invalid JSON payload" in res.json()["detail"]


def test_api_speak_model_loading_error():
    """Verify model loading failure returns 500 without leaking file paths."""
    mock_svc = MockTTSService(simulate_load_error=True)
    app.dependency_overrides[get_tts_service] = lambda: mock_svc

    with TestClient(app) as client:
        res = client.post("/voice/speak", json={"text": "Hello", "language": "en"})
        assert res.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        detail = res.json()["detail"]
        assert "TTS model loading failed" in detail
        assert "C:\\" not in detail
        assert "D:\\" not in detail

    app.dependency_overrides.clear()


def test_api_speak_synthesis_error():
    """Verify speech synthesis failure returns 500 without leaking file paths."""
    mock_svc = MockTTSService(simulate_synthesis_error=True)
    app.dependency_overrides[get_tts_service] = lambda: mock_svc

    with TestClient(app) as client:
        res = client.post("/voice/speak", json={"text": "Hello", "language": "en"})
        assert res.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        detail = res.json()["detail"]
        assert "Speech synthesis failed" in detail
        assert "C:\\" not in detail
        assert "D:\\" not in detail

    app.dependency_overrides.clear()

