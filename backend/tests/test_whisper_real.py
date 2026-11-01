"""Optional real Whisper model integration test using openai-whisper.

This test is skipped automatically during general offline test runs to keep test suites fast.
To run this test with real Whisper inference:
    python -m pytest backend/tests/test_whisper_real.py -v
or:
    RUN_REAL_WHISPER_TESTS=1 python -m pytest -v
"""

import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import wave
import os
import pytest

from backend.app.transcription import WhisperTranscriptionService

_explicitly_invoked = any("test_whisper_real" in arg for arg in sys.argv)
_opt_in = os.getenv("RUN_REAL_WHISPER_TESTS", "").strip().lower() in ("1", "true", "yes")
_should_run = _explicitly_invoked or _opt_in


@pytest.mark.live
@pytest.mark.skipif(
    not _should_run,
    reason="Real Whisper test is opt-in. Run directly via 'pytest backend/tests/test_whisper_real.py' or set RUN_REAL_WHISPER_TESTS=1.",
)
def test_real_whisper_transcription():
    """Verify real Whisper model loading and inference on synthetic audio."""
    # Generate 1-second 16kHz sine tone
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        samples = [
            int(32767 * 0.2 * math.sin(2 * math.pi * 440 * i / 16000))
            for i in range(16000)
        ]
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(buf.getvalue())
        tmp_path = Path(tmp.name)

    try:
        # Verify default model resolves to small unless overridden
        expected_model = os.getenv("WHISPER_MODEL_SIZE", "small")
        svc = WhisperTranscriptionService()
        assert svc.model_name == expected_model

        result = svc.transcribe(tmp_path, language="en")
        assert result is not None
        assert "text" in result
        assert result["language"] == "English"
        assert result["language_code"] == "en"
        assert result["duration"] >= 0.0
        assert result["model"] == expected_model
        assert result["device"] in ("cuda", "cpu")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

