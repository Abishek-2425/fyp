"""Optional live integration test for Gemini API using google-genai.

This test is skipped automatically during general offline test runs to keep test suites reliable and fast.
To run this live test when GEMINI_API_KEY is configured:
    python -m pytest backend/tests/test_gemini_live.py -v
or:
    RUN_LIVE_GEMINI_TESTS=1 python -m pytest -v
"""

import os
import sys
import pytest

from backend.app.rag_service import GeminiLLMClient

_explicitly_invoked = any("test_gemini_live" in arg for arg in sys.argv)
_opt_in = os.getenv("RUN_LIVE_GEMINI_TESTS", "").strip().lower() in ("1", "true", "yes")
_live_enabled = _explicitly_invoked or _opt_in


@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY is not configured.",
)
@pytest.mark.skipif(
    not _live_enabled,
    reason="Live Gemini API test is opt-in to keep default test suites offline. Run directly via 'pytest backend/tests/test_gemini_live.py' or set RUN_LIVE_GEMINI_TESTS=1.",
)
def test_live_gemini_generation():
    """Verify live Gemini content generation using google-genai SDK."""
    client = GeminiLLMClient()
    prompt = "Reply with exactly the single word 'CONFIRMED'."
    system_instruction = "You are a concise testing assistant."

    response = client.generate(prompt=prompt, system_instruction=system_instruction)
    assert response is not None
    assert len(response.strip()) > 0
    assert "CONFIRMED" in response.upper()


