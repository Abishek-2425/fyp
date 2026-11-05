"""Comprehensive automated tests for Phase 7B Text-to-Speech (TTS) module."""

import base64
import io
import os
from pathlib import Path
import struct
import tempfile
from typing import Any
from unittest.mock import MagicMock, patch
import wave

from fastapi import status
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.tts_service import (
    AUDIO_MEDIA_TYPE,
    AUDIO_SAMPLE_RATE,
    CANONICAL_LANGUAGE_CODES,
    DEFAULT_GEMINI_TTS_MODEL,
    DEFAULT_GEMINI_TTS_VOICE,
    DEFAULT_SENTENCE_PAUSE_SECONDS,
    DEFAULT_SPEAKING_RATES,
    DEFAULT_TTS_ENGINE,
    LANGUAGE_BCP47_MAP,
    MAX_TTS_TEXT_LENGTH,
    MMS_MODEL_MAP,
    SUPPORTED_TTS_LANGUAGES,
    BaseTTSService,
    GeminiTTSService,
    MMSTTSService,
    MissingAPIKeyError,
    MockTTSService,
    TTSError,
    TTSModelLoadError,
    TTSResult,
    TTSSynthesisError,
    create_tts_service,
    ensure_wav_audio,
    get_tts_service,
    resolve_sentence_pause_seconds,
    resolve_speaking_rates,
    split_into_sentences,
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


# ============================================================================
# Unit Tests: Sentence Splitting & Natural Pauses
# ============================================================================


def test_split_into_sentences_basic():
    """Verify sentence splitting on basic punctuation and newlines."""
    text = "First sentence. Second sentence! Third sentence? Fourth sentence."
    sentences = split_into_sentences(text)
    assert len(sentences) == 4
    assert sentences[0] == "First sentence."
    assert sentences[1] == "Second sentence!"
    assert sentences[2] == "Third sentence?"
    assert sentences[3] == "Fourth sentence."

    # Test newline splitting
    nl_text = "Line one.\nLine two.\n\nLine three."
    nl_sentences = split_into_sentences(nl_text)
    assert len(nl_sentences) == 3
    assert nl_sentences[0] == "Line one."
    assert nl_sentences[1] == "Line two."
    assert nl_sentences[2] == "Line three."


def test_split_into_sentences_abbreviations_and_decimals():
    """Verify splitting does not break abbreviations, acronyms, decimals, or URLs."""
    text = (
        "Dr. Smith visited the U.S. at 10.5 a.m. for a meeting. "
        "He purchased items, e.g., apples, etc. for $5.50 at https://example.com. "
        "Is Prof. Oak attending? Yes, he is."
    )
    sentences = split_into_sentences(text)
    assert len(sentences) == 4
    assert sentences[0] == "Dr. Smith visited the U.S. at 10.5 a.m. for a meeting."
    assert sentences[1] == "He purchased items, e.g., apples, etc. for $5.50 at https://example.com."
    assert sentences[2] == "Is Prof. Oak attending?"
    assert sentences[3] == "Yes, he is."


def test_split_into_sentences_abbreviations_detail():
    """Verify detailed abbreviation protection."""
    text = "Contact Mr. Watson or Dr. John. Visit https://antigravity.ai or email test@example.com."
    sentences = split_into_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == "Contact Mr. Watson or Dr. John."
    assert sentences[1] == "Visit https://antigravity.ai or email test@example.com."


def test_split_into_sentences_tamil_and_hindi():
    """Verify sentence splitting on Tamil and Hindi terminal punctuation."""
    # Tamil with . and ?
    ta_text = "வணக்கம்! இது முதல் வாக்கியம். இது இரண்டாவது வாக்கியம்?"
    ta_sentences = split_into_sentences(ta_text)
    assert len(ta_sentences) == 3
    assert ta_sentences[0] == "வணக்கம்!"
    assert ta_sentences[1] == "இது முதல் வாக்கியம்."
    assert ta_sentences[2] == "இது இரண்டாவது வாக்கியம்?"

    # Hindi with danda (।) and double danda (॥)
    hi_text = "नमस्ते! यह पहला वाक्य है। क्या यह दूसरा वाक्य है? हाँ, यह तीसरा वाक्य है॥"
    hi_sentences = split_into_sentences(hi_text)
    assert len(hi_sentences) == 4
    assert hi_sentences[0] == "नमस्ते!"
    assert hi_sentences[1] == "यह पहला वाक्य है।"
    assert hi_sentences[2] == "क्या यह दूसरा वाक्य है?"
    assert hi_sentences[3] == "हाँ, यह तीसरा वाक्य है॥"


def test_split_into_sentences_edge_cases():
    """Verify edge cases: empty, whitespace, None, single sentence without punctuation."""
    assert split_into_sentences(None) == []
    assert split_into_sentences("") == []
    assert split_into_sentences("    \t\n  ") == []

    # Single sentence with no terminal punctuation
    single = "This is a single sentence without punctuation"
    assert split_into_sentences(single) == [single]

    # Sentence with ellipses
    ellipsis_text = "Wait... what happened? Nothing."
    ell_sentences = split_into_sentences(ellipsis_text)
    assert len(ell_sentences) == 2
    assert ell_sentences[0] == "Wait... what happened?"
    assert ell_sentences[1] == "Nothing."


# ============================================================================
# Unit Tests: Speaking Rate & Pause Configuration
# ============================================================================


def test_resolve_speaking_rates_defaults():
    """Verify default speaking rates: en=0.75, ta=1.0, hi=1.0."""
    rates = resolve_speaking_rates()
    assert rates["en"] == 0.75
    assert rates["ta"] == 1.0
    assert rates["hi"] == 1.0


def test_resolve_speaking_rates_env_override(monkeypatch):
    """Verify environment variables override speaking rate defaults."""
    monkeypatch.setenv("TTS_SPEAKING_RATE_EN", "0.80")
    monkeypatch.setenv("TTS_SPEAKING_RATE_TA", "1.10")
    rates = resolve_speaking_rates()
    assert rates["en"] == 0.80
    assert rates["ta"] == 1.10
    assert rates["hi"] == 1.0


def test_resolve_speaking_rates_custom_dict():
    """Verify custom dict overrides default speaking rates."""
    rates = resolve_speaking_rates(custom_rates={"en": 0.65, "hindi": 0.90})
    assert rates["en"] == 0.65
    assert rates["hi"] == 0.90
    assert rates["ta"] == 1.0


def test_resolve_sentence_pause_seconds(monkeypatch):
    """Verify sentence pause resolution with default, env, and custom values."""
    # Default
    assert resolve_sentence_pause_seconds() == DEFAULT_SENTENCE_PAUSE_SECONDS
    assert resolve_sentence_pause_seconds() == 0.25

    # Environment override
    monkeypatch.setenv("TTS_SENTENCE_PAUSE_SECONDS", "0.30")
    assert resolve_sentence_pause_seconds() == 0.30

    # Explicit custom argument
    assert resolve_sentence_pause_seconds(0.40) == 0.40
    assert resolve_sentence_pause_seconds(0.0) == 0.0

    # Negative value raises ValueError
    with pytest.raises(ValueError, match="must be non-negative"):
        resolve_sentence_pause_seconds(-0.1)


# ============================================================================
# Unit Tests: MockTTSService Rate Scaling & Pauses
# ============================================================================


def test_mock_tts_service_speaking_rate_scaling():
    """Verify MockTTSService scales audio duration inversely with speaking_rate."""
    svc = MockTTSService()

    # English defaults to 0.75, so duration should be longer than rate=1.0
    res_en_default = svc.synthesize("A fairly long sentence for testing duration scaling.", language="en")
    res_en_fast = svc.synthesize("A fairly long sentence for testing duration scaling.", language="en", speaking_rate=1.0)
    res_en_slow = svc.synthesize("A fairly long sentence for testing duration scaling.", language="en", speaking_rate=0.5)

    assert res_en_slow.duration > res_en_default.duration
    assert res_en_default.duration > res_en_fast.duration

    # Tamil defaults to 1.0
    res_ta = svc.synthesize("வணக்கம் இது ஒரு சோதனை வாக்கியம்.", language="ta")
    assert svc.last_speaking_rate == 1.0

    # Hindi defaults to 1.0
    res_hi = svc.synthesize("नमस्ते यह एक परीक्षण वाक्य है।", language="hi")
    assert svc.last_speaking_rate == 1.0


def test_mock_tts_service_sentence_pauses():
    """Verify multi-sentence text accumulates pause duration."""
    svc = MockTTSService(sentence_pause_seconds=0.25)

    single_sentence = "This is a single sentence for testing."
    multi_sentence = "This is sentence one. This is sentence two. This is sentence three."

    res_single = svc.synthesize(single_sentence, language="en", speaking_rate=1.0)
    res_multi = svc.synthesize(multi_sentence, language="en", speaking_rate=1.0)

    # Multi-sentence has 3 sentences -> 2 pauses = +0.50s added
    assert res_multi.duration > res_single.duration


def test_mock_tts_service_invalid_speaking_rate():
    """Verify invalid speaking_rate (<= 0) raises ValueError."""
    svc = MockTTSService()
    with pytest.raises(ValueError, match="Speaking rate must be positive"):
        svc.synthesize("Hello", language="en", speaking_rate=0.0)

    with pytest.raises(ValueError, match="Speaking rate must be positive"):
        svc.synthesize("Hello", language="en", speaking_rate=-0.5)


# ============================================================================
# Unit Tests: ensure_wav_audio Helper
# ============================================================================


def test_ensure_wav_audio_valid_wav():
    """Verify ensure_wav_audio parses already valid RIFF WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(struct.pack("<h", 500) * 24000)

    input_wav = buf.getvalue()
    wav_bytes, duration, sample_rate = ensure_wav_audio(input_wav)

    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert sample_rate == 24000
    assert duration == 1.0


def test_ensure_wav_audio_raw_pcm():
    """Verify ensure_wav_audio wraps raw PCM byte buffer into valid RIFF WAV."""
    raw_pcm = struct.pack("<h", 300) * 12000  # 0.5s at 24000 Hz
    wav_bytes, duration, sample_rate = ensure_wav_audio(raw_pcm, default_sample_rate=24000)

    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert sample_rate == 24000
    assert duration == 0.5


def test_ensure_wav_audio_base64_string():
    """Verify ensure_wav_audio decodes base64 string audio."""
    raw_pcm = struct.pack("<h", 100) * 6000  # 0.25s at 24000 Hz
    b64_str = base64.b64encode(raw_pcm).decode("ascii")

    wav_bytes, duration, sample_rate = ensure_wav_audio(b64_str, default_sample_rate=24000)
    assert wav_bytes[:4] == b"RIFF"
    assert duration == 0.25
    assert sample_rate == 24000


def test_ensure_wav_audio_rate_from_mime_type():
    """Verify sample rate is parsed from mime_type string when present."""
    raw_pcm = struct.pack("<h", 200) * 16000  # 1.0s at 16000 Hz
    wav_bytes, duration, sample_rate = ensure_wav_audio(
        raw_pcm, mime_type="audio/pcm;rate=16000", default_sample_rate=24000
    )
    assert sample_rate == 16000
    assert duration == 1.0


def test_ensure_wav_audio_empty_data_raises():
    """Verify empty audio data raises TTSSynthesisError."""
    with pytest.raises(TTSSynthesisError, match="Received empty audio data"):
        ensure_wav_audio(b"")


def test_ensure_wav_audio_invalid_type_raises():
    """Verify invalid audio data type raises TTSSynthesisError."""
    with pytest.raises(TTSSynthesisError, match="Unexpected audio data type"):
        ensure_wav_audio(12345)  # type: ignore


# ============================================================================
# Unit Tests: Factory & GeminiTTSService Configuration
# ============================================================================


def test_create_tts_service_gemini_default(monkeypatch):
    """Verify create_tts_service returns GeminiTTSService by default."""
    monkeypatch.delenv("TTS_ENGINE", raising=False)
    svc = create_tts_service()
    assert isinstance(svc, GeminiTTSService)
    assert svc.model_name == DEFAULT_GEMINI_TTS_MODEL
    assert svc.voice_name == DEFAULT_GEMINI_TTS_VOICE


def test_create_tts_service_gemini_explicit():
    """Verify create_tts_service returns GeminiTTSService when engine is 'gemini'."""
    svc = create_tts_service(
        engine="gemini",
        model_name="gemini-3.8-flash-lite-tts",
        voice_name="Aoede",
    )
    assert isinstance(svc, GeminiTTSService)
    assert svc.model_name == "gemini-3.8-flash-lite-tts"
    assert svc.voice_name == "Aoede"


def test_create_tts_service_invalid_engine():
    """Verify create_tts_service raises ValueError for unsupported engine."""
    with pytest.raises(ValueError, match="Unsupported TTS engine"):
        create_tts_service(engine="unsupported_engine")


def test_gemini_tts_service_missing_api_key(monkeypatch):
    """Verify GeminiTTSService raises MissingAPIKeyError when GEMINI_API_KEY is unset."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = GeminiTTSService(api_key=None)
    with pytest.raises(MissingAPIKeyError, match="Gemini API key is not configured"):
        svc._get_client()


def test_gemini_tts_service_model_and_voice_resolution(monkeypatch):
    """Verify model and voice name resolution precedence."""
    # 1. Defaults
    monkeypatch.delenv("GEMINI_TTS_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_TTS_VOICE", raising=False)
    svc_def = GeminiTTSService()
    assert svc_def.model_name == DEFAULT_GEMINI_TTS_MODEL
    assert svc_def.voice_name == DEFAULT_GEMINI_TTS_VOICE

    # 2. Environment override
    monkeypatch.setenv("GEMINI_TTS_MODEL", "gemini-3.8-custom")
    monkeypatch.setenv("GEMINI_TTS_VOICE", "Fenrir")
    svc_env = GeminiTTSService()
    assert svc_env.model_name == "gemini-3.8-custom"
    assert svc_env.voice_name == "Fenrir"

    # 3. Explicit argument
    svc_arg = GeminiTTSService(model_name="gemini-explicit", voice_name="Kore")
    assert svc_arg.model_name == "gemini-explicit"
    assert svc_arg.voice_name == "Kore"


def test_gemini_tts_service_voice_language_override(monkeypatch):
    """Verify per-language voice overrides via environment variables."""
    monkeypatch.setenv("GEMINI_TTS_VOICE_TA", "Aoede")
    svc = GeminiTTSService(voice_name="Puck")
    assert svc._resolve_voice("ta") == "Aoede"
    assert svc._resolve_voice("en") == "Puck"
    assert svc._resolve_voice("hi") == "Puck"


def test_gemini_tts_service_invalid_speaking_rate():
    """Verify invalid speaking rate raises ValueError."""
    svc = GeminiTTSService(api_key="fake-key")
    with pytest.raises(ValueError, match="Speaking rate must be positive"):
        svc.synthesize("Hello", language="en", speaking_rate=0.0)

    with pytest.raises(ValueError, match="Speaking rate must be positive"):
        svc.synthesize("Hello", language="en", speaking_rate=-1.0)


# ============================================================================
# Unit Tests: Mocked GeminiTTSService Synthesis
# ============================================================================


def _create_mock_gemini_response(
    pcm_samples: int = 24000,
    sample_rate: int = 24000,
    finish_reason: Any = "STOP",
):
    """Helper to construct a mock generate_content response with audio inline_data."""
    raw_pcm = struct.pack("<h", 400) * pcm_samples
    mock_blob = MagicMock()
    mock_blob.data = raw_pcm
    mock_blob.mime_type = f"audio/pcm;rate={sample_rate}"

    mock_part = MagicMock()
    mock_part.inline_data = mock_blob

    mock_candidate = MagicMock()
    mock_candidate.finish_reason = finish_reason
    mock_candidate.content.parts = [mock_part]

    mock_response = MagicMock()
    mock_response.candidates = [mock_candidate]
    return mock_response


def test_gemini_tts_service_mocked_synthesis_english():
    """Verify English synthesis invokes Gemini API with correct parameters."""
    svc = GeminiTTSService(api_key="mock-test-key", voice_name="Puck")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(24000, 24000)

    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize("Welcome to the voice assistant.", language="en")

    assert isinstance(result, TTSResult)
    assert result.language == "English"
    assert result.language_code == "en"
    assert result.duration == 1.0
    assert result.sample_rate == 24000
    assert result.model_name == DEFAULT_GEMINI_TTS_MODEL
    assert result.audio_bytes[:4] == b"RIFF"

    # Verify generate_content call arguments
    mock_client.models.generate_content.assert_called_once()
    kwargs = mock_client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == DEFAULT_GEMINI_TTS_MODEL
    assert kwargs["contents"] == "Welcome to the voice assistant."
    cfg = kwargs["config"]
    assert cfg.response_modalities == ["AUDIO"]
    assert cfg.speech_config.language_code == "en-US"
    assert cfg.speech_config.voice_config.prebuilt_voice_config.voice_name == "Puck"


def test_gemini_tts_service_mocked_synthesis_tamil():
    """Verify Tamil synthesis preserves Tamil script and sends ta-IN locale."""
    svc = GeminiTTSService(api_key="mock-test-key", voice_name="Puck")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(24000, 24000)

    tamil_text = "வணக்கம், உங்களுக்கு எப்படி உதவ முடியும்?"
    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize(tamil_text, language="ta")

    assert result.language == "Tamil"
    assert result.language_code == "ta"
    assert result.audio_bytes[:4] == b"RIFF"

    kwargs = mock_client.models.generate_content.call_args.kwargs
    assert kwargs["contents"] == tamil_text
    assert kwargs["config"].speech_config.language_code == "ta-IN"


def test_gemini_tts_service_mocked_synthesis_hindi():
    """Verify Hindi synthesis preserves Hindi script and sends hi-IN locale."""
    svc = GeminiTTSService(api_key="mock-test-key", voice_name="Puck")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(24000, 24000)

    hindi_text = "नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?"
    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize(hindi_text, language="hi")

    assert result.language == "Hindi"
    assert result.language_code == "hi"
    assert result.audio_bytes[:4] == b"RIFF"

    kwargs = mock_client.models.generate_content.call_args.kwargs
    assert kwargs["contents"] == hindi_text
    assert kwargs["config"].speech_config.language_code == "hi-IN"


def test_gemini_tts_service_mocked_synthesis_to_file():
    """Verify synthesize_to_file writes synthesized WAV bytes to disk."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(12000, 24000)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with patch.object(svc, "_get_client", return_value=mock_client):
            result = svc.synthesize_to_file("File test", language="en", output_path=tmp_path)

        assert tmp_path.exists()
        assert tmp_path.stat().st_size == len(result.audio_bytes)
        assert tmp_path.read_bytes()[:4] == b"RIFF"
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_gemini_tts_service_api_failure_handling():
    """Verify API failure raises TTSSynthesisError."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("503 Service Unavailable")

    with patch.object(svc, "_get_client", return_value=mock_client):
        with pytest.raises(TTSSynthesisError, match="Gemini TTS generation failed"):
            svc.synthesize("Hello", language="en")


def test_gemini_tts_service_api_key_redaction():
    """Verify sensitive API keys are redacted from exception messages."""
    secret_key = "AIzaSySecretApiKey123456"
    svc = GeminiTTSService(api_key=secret_key)
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError(
        f"Invalid request for key {secret_key}: quota exceeded"
    )

    with patch.object(svc, "_get_client", return_value=mock_client):
        with pytest.raises(TTSSynthesisError) as exc_info:
            svc.synthesize("Hello", language="en")

        error_message = str(exc_info.value)
        assert secret_key not in error_message
        assert "[REDACTED_API_KEY]" in error_message


def test_gemini_tts_service_empty_candidates():
    """Verify empty candidates in response raises TTSSynthesisError."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.candidates = []
    mock_client.models.generate_content.return_value = mock_resp

    with patch.object(svc, "_get_client", return_value=mock_client):
        with pytest.raises(TTSSynthesisError, match="contained no candidates"):
            svc.synthesize("Hello", language="en")


def test_gemini_tts_service_missing_audio_parts():
    """Verify candidate with no audio data raises TTSSynthesisError."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_cand = MagicMock()
    mock_cand.finish_reason = "STOP"
    mock_cand.content.parts = [MagicMock(inline_data=None)]
    mock_resp = MagicMock(candidates=[mock_cand])
    mock_client.models.generate_content.return_value = mock_resp

    with patch.object(svc, "_get_client", return_value=mock_client):
        with pytest.raises(TTSSynthesisError, match="contained no audio data"):
            svc.synthesize("Hello", language="en")


def test_gemini_tts_service_finish_reason_enum_stop():
    """Verify FinishReason.STOP enum is accepted and succeeds."""
    from google.genai import types

    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(
        finish_reason=types.FinishReason.STOP
    )

    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize("Enum stop test", language="en")
    assert result.audio_bytes[:4] == b"RIFF"


def test_gemini_tts_service_finish_reason_string_stop():
    """Verify string 'STOP' is accepted and succeeds."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(
        finish_reason="STOP"
    )

    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize("String stop test", language="en")
    assert result.audio_bytes[:4] == b"RIFF"


def test_gemini_tts_service_finish_reason_max_tokens():
    """Verify FinishReason.MAX_TOKENS enum is accepted and succeeds."""
    from google.genai import types

    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(
        finish_reason=types.FinishReason.MAX_TOKENS
    )

    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize("Max tokens test", language="en")
    assert result.audio_bytes[:4] == b"RIFF"


def test_gemini_tts_service_finish_reason_missing():
    """Verify missing finish_reason (None) is accepted and succeeds."""
    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _create_mock_gemini_response(
        finish_reason=None
    )

    with patch.object(svc, "_get_client", return_value=mock_client):
        result = svc.synthesize("None finish reason test", language="en")
    assert result.audio_bytes[:4] == b"RIFF"


def test_gemini_tts_service_abnormal_finish_reason_safety():
    """Verify FinishReason.SAFETY and string 'SAFETY' raise TTSSynthesisError."""
    from google.genai import types

    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()

    for safety_val in [types.FinishReason.SAFETY, "SAFETY"]:
        mock_client.models.generate_content.return_value = _create_mock_gemini_response(
            finish_reason=safety_val
        )
        with patch.object(svc, "_get_client", return_value=mock_client):
            with pytest.raises(TTSSynthesisError, match="terminated abnormally with reason:"):
                svc.synthesize("Hello", language="en")


def test_gemini_tts_service_unrelated_finish_reason_rejected():
    """Verify unrelated enum values and unknown strings are rejected."""
    from google.genai import types

    svc = GeminiTTSService(api_key="mock-test-key")
    mock_client = MagicMock()

    for invalid_val in [types.FinishReason.RECITATION, types.FinishReason.OTHER, "UNKNOWN_FINISH"]:
        mock_client.models.generate_content.return_value = _create_mock_gemini_response(
            finish_reason=invalid_val
        )
        with patch.object(svc, "_get_client", return_value=mock_client):
            with pytest.raises(TTSSynthesisError, match="terminated abnormally with reason:"):
                svc.synthesize("Hello", language="en")


# ============================================================================
# Integration Tests: POST /voice/speak Endpoint with Gemini
# ============================================================================


def test_api_speak_success_gemini_headers():
    """Verify /voice/speak returns standard headers including X-Audio-Model."""
    mock_svc = MockTTSService()
    app.dependency_overrides[get_tts_service] = lambda: mock_svc

    with TestClient(app) as client:
        res = client.post(
            "/voice/speak",
            json={"text": "Integration test for speech headers", "language": "en"},
        )
        assert res.status_code == status.HTTP_200_OK
        assert res.headers.get("x-audio-model") == "mock-tts-en"
        assert res.headers.get("x-audio-language") == "en"
        assert "x-audio-duration" in res.headers
        assert res.headers.get("x-audio-sample-rate") == "16000"

    app.dependency_overrides.clear()


def test_api_speak_missing_api_key_returns_500():
    """Verify MissingAPIKeyError in /voice/speak returns 500 without crashing."""
    mock_svc = MagicMock()
    mock_svc.synthesize.side_effect = MissingAPIKeyError(
        "Gemini API key is not configured. Set the GEMINI_API_KEY environment variable."
    )
    app.dependency_overrides[get_tts_service] = lambda: mock_svc

    with TestClient(app) as client:
        res = client.post(
            "/voice/speak",
            json={"text": "Test missing key", "language": "en"},
        )
        assert res.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert "TTS configuration error" in res.json()["detail"]

    app.dependency_overrides.clear()


