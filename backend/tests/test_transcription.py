"""Comprehensive test suite for Phase 7A: Whisper Speech-to-Text Integration."""

import io
import math
from pathlib import Path
import struct
import tempfile
import threading
import wave
from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.app.transcription import (
    DEFAULT_WHISPER_MODEL,
    MAX_AUDIO_SIZE_BYTES,
    SUPPORTED_AUDIO_EXTENSIONS,
    BaseTranscriptionService,
    MockTranscriptionService,
    TranscriptionError,
    WhisperTranscriptionService,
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
# Unit Tests: Language Parameter Validation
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


# ============================================================================
# Unit Tests: Mock & Whisper Service Logic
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


def test_whisper_service_model_resolution_and_override(monkeypatch):
    """Verify Whisper resolves 'small' as default when WHISPER_MODEL_SIZE is absent, and honors overrides."""
    # 1. When absent
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    svc_default = WhisperTranscriptionService()
    assert svc_default.model_name == "small"

    # 2. When environment override is provided
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "base")
    svc_env = WhisperTranscriptionService()
    assert svc_env.model_name == "base"

    # 3. When explicit constructor argument is passed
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

    # Mock _get_model to avoid downloading weights in unit test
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
    mock_svc = MockTranscriptionService()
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
    assert data["model"] == "mock-whisper"
    assert data["device"] == "cpu"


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

    temp_dir = Path(tempfile.gettempdir()) / "whisper_uploads"

    # Capture the temporary file path created during transcription
    temp_files_before = set(temp_dir.glob("*")) if temp_dir.exists() else set()

    res = client.post(
        "/voice/transcribe",
        files={"file": ("cleanup_test.wav", wav_bytes, "audio/wav")},
    )
    assert res.status_code == 200

    temp_files_after = set(temp_dir.glob("*")) if temp_dir.exists() else set()
    # Ensure no new residual file was left behind
    assert temp_files_after == temp_files_before


def test_api_transcribe_temp_file_cleanup_on_error(mock_voice_client):
    """Verify temporary files are cleaned up even when an exception is thrown."""
    client, mock_svc = mock_voice_client
    mock_svc.raise_exception = TranscriptionError("Crash during transcription")
    wav_bytes = make_synthetic_wav(0.2)

    temp_dir = Path(tempfile.gettempdir()) / "whisper_uploads"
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

