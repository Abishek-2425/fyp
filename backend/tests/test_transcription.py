"""Comprehensive test suite for Speech-to-Text Integration powered by Google Gemini API."""

import io
import math
from pathlib import Path
import struct
import tempfile
import threading
from unittest.mock import MagicMock
import wave
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.transcription import (
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_WHISPER_MODEL,
    MAX_AUDIO_SIZE_BYTES,
    SUPPORTED_AUDIO_EXTENSIONS,
    BaseTranscriptionService,
    GeminiTranscriptionService,
    MissingAPIKeyError,
    MockTranscriptionService,
    TranscriptionError,
    WhisperTranscriptionService,
    detect_script_language,
    get_audio_duration,
    get_transcription_service,
    validate_audio_signature,
    validate_language,
)


def make_synthetic_wav(duration_sec: float = 0.5, freq_hz: float = 440.0) -> bytes:
    """Generate in-memory PCM 16-bit 16kHz mono WAV bytes for testing."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        n_samples = int(16000 * duration_sec)
        samples = [
            int(32767 * 0.2 * math.sin(2 * math.pi * freq_hz * i / 16000))
            for i in range(n_samples)
        ]
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


# ============================================================================
# Unit Tests: Audio Signature Validation
# ============================================================================


def test_validate_audio_signature_wav():
    wav_bytes = make_synthetic_wav(0.1)
    assert validate_audio_signature(wav_bytes[:16], ".wav") is True
    assert validate_audio_signature(wav_bytes[:16], ".WAV") is True
    # Corrupt WAVE format marker
    corrupt_wav = b"RIFF" + b"\x00" * 4 + b"XXXX"
    assert validate_audio_signature(corrupt_wav, ".wav") is False
    # Truncated
    assert validate_audio_signature(b"RIFF", ".wav") is False


def test_validate_audio_signature_mp3():
    # ID3 tag
    id3_header = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    assert validate_audio_signature(id3_header, ".mp3") is True
    # MPEG sync word
    sync_header = b"\xff\xfb\x90\x00"
    assert validate_audio_signature(sync_header, ".mp3") is True
    # Corrupt
    assert validate_audio_signature(b"NOT_MP3", ".mp3") is False


def test_validate_audio_signature_ogg():
    ogg_header = b"OggS\x00\x02\x00\x00"
    assert validate_audio_signature(ogg_header, ".ogg") is True
    assert validate_audio_signature(b"BAD_OGG", ".ogg") is False


def test_validate_audio_signature_flac():
    flac_header = b"fLaC\x00\x00\x00\x22"
    assert validate_audio_signature(flac_header, ".flac") is True
    assert validate_audio_signature(b"BAD_FLAC", ".flac") is False


def test_validate_audio_signature_m4a():
    m4a_header = b"\x00\x00\x00\x20ftypM4A "
    assert validate_audio_signature(m4a_header, ".m4a") is True
    assert validate_audio_signature(b"\x00\x00\x00\x20bad_box", ".m4a") is False


def test_validate_audio_signature_webm():
    webm_header = b"\x1a\x45\xdf\xa3\x9f\x42\x86"
    assert validate_audio_signature(webm_header, ".webm") is True
    assert validate_audio_signature(b"BAD_WEBM", ".webm") is False


def test_validate_audio_signature_unsupported():
    assert validate_audio_signature(b"SOME_DATA", ".exe") is False
    assert validate_audio_signature(b"", ".wav") is False


# ============================================================================
# Unit Tests: Language Parameter Validation & Detection
# ============================================================================


def test_validate_language_supported():
    assert validate_language("english") == ("en", "English")
    assert validate_language("English") == ("en", "English")
    assert validate_language("en") == ("en", "English")
    assert validate_language("EN") == ("en", "English")
    assert validate_language("tamil") == ("ta", "Tamil")
    assert validate_language("ta") == ("ta", "Tamil")
    assert validate_language("TA") == ("ta", "Tamil")
    assert validate_language("hindi") == ("hi", "Hindi")
    assert validate_language("hi") == ("hi", "Hindi")
    assert validate_language("HI") == ("hi", "Hindi")
    assert validate_language("auto") == (None, "Auto")
    assert validate_language("Auto") == (None, "Auto")
    assert validate_language(None) == (None, "Auto")
    assert validate_language("") == (None, "Auto")
    assert validate_language("   ") == (None, "Auto")


def test_validate_language_unsupported():
    with pytest.raises(ValueError, match="Unsupported language 'french'"):
        validate_language("french")

    with pytest.raises(ValueError, match="Unsupported language 'spanish'"):
        validate_language("spanish")

    with pytest.raises(ValueError, match="Unsupported language 'japanese'"):
        validate_language("japanese")


def test_detect_script_language():
    assert detect_script_language("Hello, how are you?") == ("en", "English")
    assert detect_script_language("வணக்கம்") == ("ta", "Tamil")
    assert detect_script_language("नमस्ते") == ("hi", "Hindi")
    assert detect_script_language("") == ("en", "English")
    assert detect_script_language("   ") == ("en", "English")


def test_get_audio_duration_wav(tmp_path: Path):
    audio_file = tmp_path / "duration_test.wav"
    audio_file.write_bytes(make_synthetic_wav(1.25))
    dur = get_audio_duration(audio_file)
    assert pytest.approx(dur, rel=1e-2) == 1.25

    # Nonexistent file returns 0.0 safely
    assert get_audio_duration(tmp_path / "nonexistent.wav") == 0.0


# ============================================================================
# Unit Tests: Mock & Gemini Service Logic
# ============================================================================


def test_mock_transcription_service_multilingual(tmp_path: Path):
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(make_synthetic_wav(0.2))

    mock_svc = MockTranscriptionService()

    # English
    res_en = mock_svc.transcribe(audio_file, language="english")
    assert res_en["language"] == "English"
    assert res_en["language_code"] == "en"
    assert "speech recognition test" in res_en["text"]
    assert res_en["duration"] > 0
    assert len(res_en["segments"]) >= 1
    assert res_en["model"] == "gemini-3.5-transcribe"
    assert res_en["device"] == "cloud"

    # Tamil
    res_ta = mock_svc.transcribe(audio_file, language="tamil")
    assert res_ta["language"] == "Tamil"
    assert res_ta["language_code"] == "ta"
    assert "பேச்சு அங்கீகார" in res_ta["text"]

    # Hindi
    res_hi = mock_svc.transcribe(audio_file, language="hindi")
    assert res_hi["language"] == "Hindi"
    assert res_hi["language_code"] == "hi"
    assert "वाक् पहचान" in res_hi["text"]

    # Auto
    res_auto = mock_svc.transcribe(audio_file, language="auto")
    assert res_auto["language"] == "English"
    assert res_auto["language_code"] == "en"


def test_mock_transcription_service_exception():
    mock_svc = MockTranscriptionService(
        raise_exception=TranscriptionError("Simulated decode failure")
    )
    with pytest.raises(TranscriptionError, match="Simulated decode failure"):
        mock_svc.transcribe("dummy.wav")


def test_gemini_service_missing_api_key(monkeypatch):
    """Verify GeminiTranscriptionService raises MissingAPIKeyError when API key is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    svc = GeminiTranscriptionService(api_key=None)
    with pytest.raises(MissingAPIKeyError, match="Gemini API key is not configured"):
        svc._get_client()


def test_gemini_service_model_resolution_and_override(monkeypatch):
    """Verify GeminiTranscriptionService resolves 'gemini-3.5-transcribe' by default and honors overrides."""
    monkeypatch.delenv("GEMINI_STT_MODEL", raising=False)
    svc_default = GeminiTranscriptionService(api_key="mock_key")
    assert svc_default.model_name == DEFAULT_GEMINI_STT_MODEL

    monkeypatch.setenv("GEMINI_STT_MODEL", "gemini-custom-transcribe")
    svc_env = GeminiTranscriptionService(api_key="mock_key")
    assert svc_env.model_name == "gemini-custom-transcribe"

    svc_explicit = GeminiTranscriptionService(api_key="mock_key", model_name="gemini-explicit-model")
    assert svc_explicit.model_name == "gemini-explicit-model"


def test_gemini_service_nonexistent_file():
    svc = GeminiTranscriptionService(api_key="mock_key")
    with pytest.raises(FileNotFoundError, match="was not found"):
        svc.transcribe("nonexistent_speech_file.wav")


def test_gemini_service_unsupported_audio_format(tmp_path: Path):
    text_file = tmp_path / "notes.txt"
    text_file.write_text("Hello world")
    svc = GeminiTranscriptionService(api_key="mock_key")
    with pytest.raises(TranscriptionError, match="Unsupported audio format"):
        svc.transcribe(text_file)


def test_gemini_service_mocked_transcription_english(tmp_path: Path):
    """Verify standard English transcription path with mocked Google GenAI client."""
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(make_synthetic_wav(0.4))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key")

    mock_client = MagicMock()
    mock_file = MagicMock()
    mock_file.name = "files/test_audio_123"
    mock_file.uri = "https://generativelanguage.googleapis.com/v1beta/files/test_audio_123"
    mock_file.mime_type = "audio/wav"
    mock_client.files.upload.return_value = mock_file

    mock_interaction = MagicMock()
    mock_interaction.status = "completed"
    mock_interaction.output_text = "What are the main features of a voice assistant?"
    mock_client.interactions.create.return_value = mock_interaction

    svc._client = mock_client

    result = svc.transcribe(audio_file, language="english")

    assert result["text"] == "What are the main features of a voice assistant?"
    assert result["language"] == "English"
    assert result["language_code"] == "en"
    assert result["duration"] > 0
    assert len(result["segments"]) == 1
    assert result["model"] == "gemini-3.5-transcribe"
    assert result["device"] == "cloud"

    # Verify upload was called with correct mime type
    mock_client.files.upload.assert_called_once()
    # Verify interactions.create was called with audio input
    mock_client.interactions.create.assert_called_once()
    call_kwargs = mock_client.interactions.create.call_args[1]
    assert call_kwargs["model"] == "gemini-3.5-transcribe"
    assert call_kwargs["input"][0]["type"] == "audio"
    assert call_kwargs["input"][0]["uri"] == mock_file.uri
    # Verify remote file cleanup was invoked
    mock_client.files.delete.assert_called_once_with(name=mock_file.name)


def test_gemini_service_mocked_transcription_tamil(tmp_path: Path):
    """Verify Tamil transcription and script detection with mocked Google GenAI client."""
    audio_file = tmp_path / "tamil_test.wav"
    audio_file.write_bytes(make_synthetic_wav(0.3))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key")

    mock_client = MagicMock()
    mock_file = MagicMock()
    mock_file.name = "files/tamil_123"
    mock_file.uri = "https://example.com/ta"
    mock_file.mime_type = "audio/wav"
    mock_client.files.upload.return_value = mock_file

    mock_interaction = MagicMock(
        status="completed",
        output_text="எனக்கு குரல் உதவியாளரின் முக்கிய அம்சங்களை விளக்கவும்.",
    )
    mock_client.interactions.create.return_value = mock_interaction
    svc._client = mock_client

    # Explicit language
    res_explicit = svc.transcribe(audio_file, language="tamil")
    assert res_explicit["language"] == "Tamil"
    assert res_explicit["language_code"] == "ta"
    assert "குரல்" in res_explicit["text"]
    assert "உதவியாளரின்" in res_explicit["text"]

    # Auto language detection
    res_auto = svc.transcribe(audio_file, language="auto")
    assert res_auto["language"] == "Tamil"
    assert res_auto["language_code"] == "ta"
    assert "குரல்" in res_auto["text"]


def test_gemini_service_mocked_transcription_hindi(tmp_path: Path):
    """Verify Hindi transcription and script detection with mocked Google GenAI client."""
    audio_file = tmp_path / "hindi_test.wav"
    audio_file.write_bytes(make_synthetic_wav(0.3))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key")

    mock_client = MagicMock()
    mock_file = MagicMock()
    mock_file.name = "files/hindi_123"
    mock_file.uri = "https://example.com/hi"
    mock_file.mime_type = "audio/wav"
    mock_client.files.upload.return_value = mock_file

    mock_interaction = MagicMock(
        status="completed",
        output_text="मुझे बहुभाषी वॉइस असिस्टेंट की मुख्य विशेषताएं बताइए।",
    )
    mock_client.interactions.create.return_value = mock_interaction
    svc._client = mock_client

    res = svc.transcribe(audio_file, language="hindi")
    assert res["language"] == "Hindi"
    assert res["language_code"] == "hi"
    assert "वॉइस असिस्टेंट" in res["text"]


def test_gemini_service_api_failure_handling(tmp_path: Path):
    """Verify API exceptions are caught and wrapped into TranscriptionError."""
    audio_file = tmp_path / "fail.wav"
    audio_file.write_bytes(make_synthetic_wav(0.2))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key")

    mock_client = MagicMock()
    mock_file = MagicMock(name="files/fail_123", uri="https://example.com/f", mime_type="audio/wav")
    mock_client.files.upload.return_value = mock_file
    mock_client.interactions.create.side_effect = RuntimeError("Quota exceeded or connection error")

    svc._client = mock_client

    with pytest.raises(TranscriptionError, match="Gemini transcription API call failed"):
        svc.transcribe(audio_file)

    # Remote file cleanup should still have been called in finally block
    mock_client.files.delete.assert_called_once_with(name=mock_file.name)


def test_gemini_service_api_key_redaction(tmp_path: Path):
    """Verify sensitive API key is redacted from exception messages."""
    audio_file = tmp_path / "redact.wav"
    audio_file.write_bytes(make_synthetic_wav(0.2))

    secret_key = "AIzaSySecretTestingKey123456789"
    svc = GeminiTranscriptionService(api_key=secret_key)

    mock_client = MagicMock()
    mock_client.files.upload.side_effect = RuntimeError(f"Error connecting with key {secret_key}")
    svc._client = mock_client

    with pytest.raises(TranscriptionError) as exc_info:
        svc.transcribe(audio_file)

    err_str = str(exc_info.value)
    assert secret_key not in err_str
    assert "[REDACTED_API_KEY]" in err_str


def test_gemini_service_prompt_forwarding(tmp_path: Path):
    """Verify prompt is forwarded as custom vocabulary to bias speech recognition."""
    audio_file = tmp_path / "prompt_test.wav"
    audio_file.write_bytes(make_synthetic_wav(0.2))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key")

    mock_client = MagicMock()
    mock_file = MagicMock(name="files/p1", uri="https://example.com/p", mime_type="audio/wav")
    mock_client.files.upload.return_value = mock_file

    mock_interaction = MagicMock(status="completed", output_text="Recognized text")
    mock_client.interactions.create.return_value = mock_interaction
    svc._client = mock_client

    svc.transcribe(audio_file, prompt="speech recognition, neural acoustics")

    call_kwargs = mock_client.interactions.create.call_args[1]
    cfg = call_kwargs.get("generation_config", {})
    trans_cfg = cfg.get("transcription_config", {})
    assert "custom_vocabulary" in trans_cfg
    assert "speech recognition" in trans_cfg["custom_vocabulary"]
    assert "neural acoustics" in trans_cfg["custom_vocabulary"]


def test_gemini_service_multimodal_fallback_branch(tmp_path: Path):
    """Verify general audio-understanding fallback path when a multimodal model is configured."""
    audio_file = tmp_path / "multimodal.wav"
    audio_file.write_bytes(make_synthetic_wav(0.2))

    svc = GeminiTranscriptionService(api_key="mock_gemini_key", model_name="gemini-2.5-flash")

    mock_client = MagicMock()
    mock_file = MagicMock(name="files/m1", uri="https://example.com/m", mime_type="audio/wav")
    mock_client.files.upload.return_value = mock_file

    mock_response = MagicMock(text="Multimodal transcription result")
    mock_client.models.generate_content.return_value = mock_response
    svc._client = mock_client

    res = svc.transcribe(audio_file, language="en")
    assert res["text"] == "Multimodal transcription result"
    mock_client.models.generate_content.assert_called_once()
    mock_client.files.delete.assert_called_once_with(name=mock_file.name)


# ============================================================================
# Unit Tests: Whisper Service Backward Compatibility
# ============================================================================


def test_whisper_service_model_resolution_and_override(monkeypatch):
    """Verify Whisper resolves 'small' as default when WHISPER_MODEL_SIZE is absent, and honors overrides."""
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    svc_default = WhisperTranscriptionService()
    assert svc_default.model_name == "small"

    monkeypatch.setenv("WHISPER_MODEL_SIZE", "base")
    svc_env = WhisperTranscriptionService()
    assert svc_env.model_name == "base"

    svc_explicit = WhisperTranscriptionService(model_name="medium")
    assert svc_explicit.model_name == "medium"


def test_whisper_service_nonexistent_file():
    svc = WhisperTranscriptionService()
    with pytest.raises(FileNotFoundError, match="was not found"):
        svc.transcribe("nonexistent_audio_file.wav")


def test_whisper_service_model_load_failure(monkeypatch):
    svc = WhisperTranscriptionService(model_name="invalid-model-name")

    def mock_load_model(*args, **kwargs):
        raise RuntimeError("Model download failed: network unavailable")

    import whisper

    monkeypatch.setattr(whisper, "load_model", mock_load_model)

    with pytest.raises(TranscriptionError, match="Failed to load Whisper model"):
        svc._get_model()


def test_whisper_service_thread_safety(tmp_path: Path):
    """Verify thread-safe concurrent invocation using lock."""
    svc = WhisperTranscriptionService()
    audio_file = tmp_path / "thread_test.wav"
    audio_file.write_bytes(make_synthetic_wav(0.1))

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            return {
                "text": "Thread safe output",
                "language": "en",
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Thread safe output"}],
            }

    svc._model = FakeModel()

    results = []
    errors = []

    def worker():
        try:
            r = svc.transcribe(audio_file, language="en")
            results.append(r)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert len(results) == 5
    for r in results:
        assert r["text"] == "Thread safe output"


# ============================================================================
# Integration Tests: POST /voice/transcribe Endpoint
# ============================================================================


@pytest.fixture
def mock_voice_client():
    mock_svc = MockTranscriptionService(model_name="gemini-3.5-transcribe", device="cloud")
    app.dependency_overrides[get_transcription_service] = lambda: mock_svc

    with TestClient(app) as client:
        yield client, mock_svc

    app.dependency_overrides.clear()


def test_api_transcribe_success_wav(mock_voice_client):
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.5)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("recording.wav", wav_bytes, "audio/wav")},
        data={"language": "english"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["text"] == "Hello, this is a speech recognition test."
    assert data["language"] == "English"
    assert data["language_code"] == "en"
    assert data["duration"] == 2.50
    assert len(data["segments"]) == 1
    assert data["model"] == "gemini-3.5-transcribe"
    assert data["device"] == "cloud"


def test_api_transcribe_multilingual_tamil(mock_voice_client):
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.3)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("tamil_speech.wav", wav_bytes, "audio/wav")},
        data={"language": "tamil"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["language"] == "Tamil"
    assert data["language_code"] == "ta"
    assert "பேச்சு அங்கீகார" in data["text"]


def test_api_transcribe_multilingual_hindi(mock_voice_client):
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.3)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("hindi_speech.wav", wav_bytes, "audio/wav")},
        data={"language": "hi"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["language"] == "Hindi"
    assert data["language_code"] == "hi"
    assert "वाक् पहचान" in data["text"]


def test_api_transcribe_auto_language_detection(mock_voice_client):
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.3)

    # Omit language
    res = client.post(
        "/voice/transcribe",
        files={"file": ("auto_speech.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["language"] == "English"

    # Explicit "auto"
    res_auto = client.post(
        "/voice/transcribe",
        files={"file": ("auto_speech2.wav", wav_bytes, "audio/wav")},
        data={"language": "auto"},
    )
    assert res_auto.status_code == 200
    assert res_auto.json()["language"] == "English"


def test_api_transcribe_prompt_and_temperature_forwarding(mock_voice_client):
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.2)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        data={
            "language": "english",
            "prompt": "Technical terminology about speech recognition",
            "temperature": 0.2,
        },
    )
    assert res.status_code == 200
    assert mock_svc.last_prompt == "Technical terminology about speech recognition"


def test_api_transcribe_empty_file_rejected(mock_voice_client):
    client, _ = mock_voice_client

    res = client.post(
        "/voice/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_api_transcribe_unsupported_extension_rejected(mock_voice_client):
    client, _ = mock_voice_client

    res = client.post(
        "/voice/transcribe",
        files={"file": ("speech.txt", b"plain text", "text/plain")},
    )
    assert res.status_code == 400
    assert "unsupported audio format" in res.json()["detail"].lower()


def test_api_transcribe_corrupted_signature_rejected(mock_voice_client):
    client, _ = mock_voice_client

    # Named .wav but contains invalid header bytes
    res = client.post(
        "/voice/transcribe",
        files={"file": ("fake.wav", b"NOT_A_VALID_WAV_HEADER_DATA_12345", "audio/wav")},
    )
    assert res.status_code == 400
    assert "invalid audio content" in res.json()["detail"].lower()


def test_api_transcribe_unsupported_language_rejected(mock_voice_client):
    client, _ = mock_voice_client
    wav_bytes = make_synthetic_wav(0.1)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
        data={"language": "klingon"},
    )
    assert res.status_code == 400
    assert "unsupported language 'klingon'" in res.json()["detail"].lower()


def test_api_transcribe_oversized_file_rejected(mock_voice_client, monkeypatch):
    client, _ = mock_voice_client
    # Temporarily set max size to 1 KB for test
    import backend.app.main as main_module

    monkeypatch.setattr(main_module, "MAX_AUDIO_SIZE_BYTES", 1024)

    large_bytes = b"RIFF" + b"\x00" * 4 + b"WAVE" + (b"\x00" * 2048)

    res = client.post(
        "/voice/transcribe",
        files={"file": ("large.wav", large_bytes, "audio/wav")},
    )
    assert res.status_code == 413
    assert "exceeds" in res.json()["detail"].lower()


def test_api_transcribe_failure_handling(mock_voice_client):
    client, mock_svc = mock_voice_client
    mock_svc.raise_exception = TranscriptionError("Audio decode failed or corrupted track")

    wav_bytes = make_synthetic_wav(0.1)
    res = client.post(
        "/voice/transcribe",
        files={"file": ("error.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 500
    assert "Audio decode failed or corrupted track" in res.json()["detail"]


def test_api_transcribe_temp_file_cleanup(mock_voice_client):
    """Verify that uploaded audio files are always removed from the temporary directory."""
    client, mock_svc = mock_voice_client
    wav_bytes = make_synthetic_wav(0.2)

    temp_dir = Path(tempfile.gettempdir()) / "transcribe_uploads"

    temp_files_before = set(temp_dir.glob("*")) if temp_dir.exists() else set()

    res = client.post(
        "/voice/transcribe",
        files={"file": ("cleanup_test.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 200

    temp_files_after = set(temp_dir.glob("*")) if temp_dir.exists() else set()
    assert temp_files_after == temp_files_before


def test_api_transcribe_temp_file_cleanup_on_error(mock_voice_client):
    """Verify temporary files are cleaned up even when an exception is thrown."""
    client, mock_svc = mock_voice_client
    mock_svc.raise_exception = TranscriptionError("Crash during transcription")
    wav_bytes = make_synthetic_wav(0.2)

    temp_dir = Path(tempfile.gettempdir()) / "transcribe_uploads"
    temp_files_before = set(temp_dir.glob("*")) if temp_dir.exists() else set()

    res = client.post(
        "/voice/transcribe",
        files={"file": ("crash_test.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 500

    temp_files_after = set(temp_dir.glob("*")) if temp_dir.exists() else set()
    assert temp_files_after == temp_files_before


def test_real_storage_directories_unpolluted_by_voice_tests():
    real_doc_dir = Path("backend/data/documents")
    real_idx_dir = Path("backend/data/index")

    doc_files = [f.name for f in real_doc_dir.iterdir() if f.is_file()]
    idx_files = [f.name for f in real_idx_dir.iterdir() if f.is_file()]

    assert not any(f.startswith("test_") or f.startswith("tmp_") for f in doc_files)
    assert not any(f.startswith("test_") or f.startswith("tmp_") for f in idx_files)
    assert all(
        f == ".gitkeep"
        or f == "documents_manifest.json"
        or (len(f.split(".")[0]) == 32 and f.endswith((".pdf", ".docx")))
        for f in doc_files
    )
    assert all(f == ".gitkeep" or f in ("index.faiss", "metadata.json", "index_info.json") for f in idx_files)
