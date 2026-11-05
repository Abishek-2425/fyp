"""Live integration tests for Google Gemini Speech-to-Text API (gemini-3.5-transcribe).

These tests run against the live Google Gemini API using actual audio files.
To run these live tests when GEMINI_API_KEY is configured:
    python -m pytest backend/tests/test_gemini_stt_live.py -v
or:
    RUN_LIVE_GEMINI_STT_TESTS=1 python -m pytest -v
"""

import os
from pathlib import Path
import sys
import pytest

from backend.app.transcription import GeminiTranscriptionService

_explicitly_invoked = any("test_gemini_stt_live" in arg for arg in sys.argv)
_opt_in = os.getenv("RUN_LIVE_GEMINI_STT_TESTS", "").strip().lower() in ("1", "true", "yes")
_live_enabled = _explicitly_invoked or _opt_in

MANUAL_TEST_DIR = Path(__file__).resolve().parent.parent.parent / "FYP_Manual_Test_Files"


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY is not configured.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini STT test is opt-in. Run directly via 'pytest backend/tests/test_gemini_stt_live.py' or set RUN_LIVE_GEMINI_STT_TESTS=1.",
)
def test_live_gemini_stt_english():
    """Verify live transcription of English speech sample."""
    audio_path = MANUAL_TEST_DIR / "English_test.wav"
    assert audio_path.is_file(), f"Test asset missing: {audio_path}"

    svc = GeminiTranscriptionService()
    result = svc.transcribe(audio_path, language="en")

    assert result["language"] == "English"
    assert result["language_code"] == "en"
    assert result["duration"] > 0
    assert len(result["text"]) > 0
    assert "voice assistant" in result["text"].lower()
    assert result["model"] == "gemini-3.5-transcribe"
    assert result["device"] == "cloud"


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY is not configured.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini STT test is opt-in. Run directly via 'pytest backend/tests/test_gemini_stt_live.py' or set RUN_LIVE_GEMINI_STT_TESTS=1.",
)
def test_live_gemini_stt_tamil():
    """Verify live transcription of Tamil speech sample."""
    audio_path = MANUAL_TEST_DIR / "Tamil_test.wav"
    assert audio_path.is_file(), f"Test asset missing: {audio_path}"

    svc = GeminiTranscriptionService()
    result = svc.transcribe(audio_path, language="ta")

    assert result["language"] == "Tamil"
    assert result["language_code"] == "ta"
    assert result["duration"] > 0
    assert len(result["text"]) > 0
    # Must contain Tamil characters
    import re
    assert re.search(r"[\u0b80-\u0bff]", result["text"]) is not None


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY is not configured.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini STT test is opt-in. Run directly via 'pytest backend/tests/test_gemini_stt_live.py' or set RUN_LIVE_GEMINI_STT_TESTS=1.",
)
def test_live_gemini_stt_hindi():
    """Verify live transcription of Hindi speech sample."""
    audio_path = MANUAL_TEST_DIR / "Hindi_test.wav"
    assert audio_path.is_file(), f"Test asset missing: {audio_path}"

    svc = GeminiTranscriptionService()
    result = svc.transcribe(audio_path, language="hi")

    assert result["language"] == "Hindi"
    assert result["language_code"] == "hi"
    assert result["duration"] > 0
    assert len(result["text"]) > 0
    # Must contain Devanagari characters
    import re
    assert re.search(r"[\u0900-\u097f]", result["text"]) is not None

