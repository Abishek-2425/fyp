"""Optional live integration test for Gemini API using google-genai.

This test is skipped automatically unless a valid GEMINI_API_KEY is configured in the environment.
"""

import os
import pytest

from backend.app.rag_service import GeminiLLMClient


@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY is not configured. Set GEMINI_API_KEY to run live Gemini tests.",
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

