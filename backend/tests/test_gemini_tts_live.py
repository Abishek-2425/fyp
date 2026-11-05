"""Live integration tests for Google Gemini Text-to-Speech API (gemini-3.8-flash-tts).

These tests run against the live Google Gemini API using actual audio generation.
To run these live tests when GEMINI_API_KEY is configured:
    python -m pytest backend/tests/test_gemini_tts_live.py -v
or:
    RUN_LIVE_GEMINI_TTS_TESTS=1 python -m pytest -v
"""

import os
from pathlib import Path
import sys
import time
import wave
import pytest

from backend.app.tts_service import (
    DEFAULT_GEMINI_TTS_MODEL,
    GeminiTTSService,
    TTSResult,
)

_explicitly_invoked = any("test_gemini_tts_live" in arg for arg in sys.argv)
_opt_in = os.getenv("RUN_LIVE_GEMINI_TTS_TESTS", "").strip().lower() in ("1", "true", "yes")
_live_enabled = _explicitly_invoked or _opt_in

_api_key = os.getenv("GEMINI_API_KEY", "").strip()
_api_key_valid = bool(_api_key and not _api_key.startswith("your_"))

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "FYP_Manual_Test_Files" / "TTS_Results"


@pytest.mark.live
@pytest.mark.skipif(
    not _api_key_valid,
    reason="GEMINI_API_KEY is not configured or contains placeholder.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini TTS test is opt-in. Run directly via 'pytest backend/tests/test_gemini_tts_live.py' or set RUN_LIVE_GEMINI_TTS_TESTS=1.",
)
def test_live_gemini_tts_english():
    """Verify live speech generation of English text."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / "live_gemini_english.wav"

    svc = GeminiTTSService()
    text = "Welcome to the multilingual voice assistant. How may I help you today?"
    result = svc.synthesize_to_file(text, language="en", output_path=out_file)

    assert isinstance(result, TTSResult)
    assert result.language == "English"
    assert result.language_code == "en"
    assert result.duration > 0.0
    assert result.sample_rate == 24000
    assert result.media_type == "audio/wav"
    assert len(result.audio_bytes) > 44
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"
    assert out_file.exists()
    assert out_file.stat().st_size == len(result.audio_bytes)

    # Verify standard audio decoder can read the generated WAV file
    with wave.open(str(out_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() > 0


@pytest.mark.live
@pytest.mark.skipif(
    not _api_key_valid,
    reason="GEMINI_API_KEY is not configured or contains placeholder.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini TTS test is opt-in. Run directly via 'pytest backend/tests/test_gemini_tts_live.py' or set RUN_LIVE_GEMINI_TTS_TESTS=1.",
)
def test_live_gemini_tts_tamil():
    """Verify live speech generation of Tamil text in native Tamil script."""
    # Space requests by ~25s to respect Gemini API Free Tier 3 RPM quota
    time.sleep(25)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / "live_gemini_tamil.wav"

    svc = GeminiTTSService()
    text = "வணக்கம்! பலமொழி குரல் உதவியாளருக்கு உங்களை வரவேற்கிறோம். இன்று உங்களுக்கு நான் எவ்வாறு உதவ முடியும்?"
    result = svc.synthesize_to_file(text, language="ta", output_path=out_file)

    assert isinstance(result, TTSResult)
    assert result.language == "Tamil"
    assert result.language_code == "ta"
    assert result.duration > 0.0
    assert result.sample_rate == 24000
    assert result.media_type == "audio/wav"
    assert len(result.audio_bytes) > 44
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"
    assert out_file.exists()
    assert out_file.stat().st_size == len(result.audio_bytes)

    # Verify standard audio decoder can read the generated WAV file
    with wave.open(str(out_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() > 0


@pytest.mark.live
@pytest.mark.skipif(
    not _api_key_valid,
    reason="GEMINI_API_KEY is not configured or contains placeholder.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini TTS test is opt-in. Run directly via 'pytest backend/tests/test_gemini_tts_live.py' or set RUN_LIVE_GEMINI_TTS_TESTS=1.",
)
def test_live_gemini_tts_hindi():
    """Verify live speech generation of Hindi text in native Devanagari script."""
    # Space requests by ~25s to respect Gemini API Free Tier 3 RPM quota
    time.sleep(25)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / "live_gemini_hindi.wav"

    svc = GeminiTTSService()
    text = "नमस्ते! बहुभाषी वॉयस असिस्टेंट में आपका स्वागत है। आज मैं आपकी क्या सहायता कर सकता हूँ?"
    result = svc.synthesize_to_file(text, language="hi", output_path=out_file)

    assert isinstance(result, TTSResult)
    assert result.language == "Hindi"
    assert result.language_code == "hi"
    assert result.duration > 0.0
    assert result.sample_rate == 24000
    assert result.media_type == "audio/wav"
    assert len(result.audio_bytes) > 44
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"
    assert out_file.exists()
    assert out_file.stat().st_size == len(result.audio_bytes)

    # Verify standard audio decoder can read the generated WAV file
    with wave.open(str(out_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() > 0

