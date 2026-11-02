"""Opt-in live synthesis tests using real Meta MMS-TTS models.

These tests execute real neural synthesis on CUDA/CPU. They are skipped by default
in standard test runs to ensure instant test feedback, and can be activated with:
    RUN_REAL_TTS_TESTS=1 pytest backend/tests/test_tts_real.py -v
"""

import os
from pathlib import Path
import tempfile
import pytest

from backend.app.tts_service import (
    AUDIO_MEDIA_TYPE,
    AUDIO_SAMPLE_RATE,
    MMSTTSService,
    TTSResult,
)


@pytest.fixture
def skip_unless_real_tts():
    """Skip test unless RUN_REAL_TTS_TESTS is explicitly set."""
    if not os.getenv("RUN_REAL_TTS_TESTS"):
        pytest.skip("Real MMS-TTS tests are opt-in. Set RUN_REAL_TTS_TESTS=1 to run.")


def test_real_mms_tts_english(skip_unless_real_tts):
    """Verify live synthesis for English with MMS-TTS."""
    svc = MMSTTSService()
    result = svc.synthesize(
        "Welcome to the multilingual voice assistant.",
        language="en",
    )
    assert isinstance(result, TTSResult)
    assert result.language_code == "en"
    assert result.sample_rate == AUDIO_SAMPLE_RATE
    assert result.duration > 0.5
    assert len(result.audio_bytes) > 1000
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"


def test_real_mms_tts_tamil(skip_unless_real_tts):
    """Verify live synthesis for Tamil with MMS-TTS."""
    svc = MMSTTSService()
    result = svc.synthesize(
        "வணக்கம், உங்களுக்கு எப்படி உதவ முடியும்?",
        language="ta",
    )
    assert isinstance(result, TTSResult)
    assert result.language_code == "ta"
    assert result.sample_rate == AUDIO_SAMPLE_RATE
    assert result.duration > 0.5
    assert len(result.audio_bytes) > 1000
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"


def test_real_mms_tts_hindi(skip_unless_real_tts):
    """Verify live synthesis for Hindi with MMS-TTS."""
    svc = MMSTTSService()
    result = svc.synthesize(
        "नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?",
        language="hi",
    )
    assert isinstance(result, TTSResult)
    assert result.language_code == "hi"
    assert result.sample_rate == AUDIO_SAMPLE_RATE
    assert result.duration > 0.5
    assert len(result.audio_bytes) > 1000
    assert result.audio_bytes[:4] == b"RIFF"
    assert result.audio_bytes[8:12] == b"WAVE"

