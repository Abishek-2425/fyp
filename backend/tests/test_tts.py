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
    DEFAULT_SENTENCE_PAUSE_SECONDS,
    DEFAULT_SPEAKING_RATES,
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


