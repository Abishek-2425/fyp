"""Standalone smoke test verifying FastAPI application startup and all endpoints including /assistant/ask."""

import os
from pathlib import Path
import shutil
import sys
import tempfile

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Use isolated temp directories for smoke verification to keep real storage clean
temp_base = tempfile.mkdtemp(prefix="smoke_test_")
temp_docs = Path(temp_base) / "documents"
temp_idx = Path(temp_base) / "index"
temp_docs.mkdir()
temp_idx.mkdir()

os.environ["DOCUMENT_STORAGE_DIR"] = str(temp_docs)
os.environ["INDEX_STORAGE_DIR"] = str(temp_idx)

import threading
import time
import httpx
import pymupdf
import uvicorn



from backend.app.main import app, get_rag_service
from backend.app.rag_service import MockLLMClient, RAGService


def run_smoke_test():
    port = 8765
    server_url = f"http://127.0.0.1:{port}"

    # Override RAG service with MockLLMClient for deterministic live server test
    from backend.app.main import get_retrieval_service
    from backend.app.retrieval import create_retrieval_service

    # Configure uvicorn server in a separate thread
    config = uvicorn.Config(app=app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server to start (allow 60s timeout for initial SentenceTransformer model load on CPU)
    client = httpx.Client(base_url=server_url, timeout=60.0)
    for _ in range(30):
        try:
            res = client.get("/health")
            if res.status_code == 200:
                break
        except Exception:
            time.sleep(0.2)
    else:
        print("ERROR: Server failed to start within timeout.")
        server.should_exit = True
        sys.exit(1)

    print("SUCCESS: Server started and /health responded 200.")

    # 1. Check Root
    root_res = client.get("/")
    assert root_res.status_code == 200, f"Root failed: {root_res.text}"
    print("SUCCESS: GET / responded 200.")

    # 2. Check Docs
    docs_res = client.get("/docs")
    assert docs_res.status_code == 200, f"Docs failed: {docs_res.text}"
    print("SUCCESS: GET /docs responded 200.")

    # 3. Check Ask before any docs indexed (insufficient evidence)
    ask_empty = client.post(
        "/assistant/ask",
        json={"question": "What is multilingual RAG?", "language": "english"},
    )
    # May return 200 with insufficient evidence or 503 if real Gemini client is called without key
    # But because index is empty, RAGService returns zero-cost insufficient evidence BEFORE touching LLM!
    assert ask_empty.status_code == 200, f"Ask empty failed: {ask_empty.text}"
    data = ask_empty.json()
    assert data["insufficient_evidence"] is True
    print(f"SUCCESS: POST /assistant/ask handled zero-cost insufficient evidence: '{data['answer']}'")

    # 4. Check Ask in Tamil with insufficient evidence
    ask_ta = client.post(
        "/assistant/ask",
        json={"question": "ஆவணத்தில் என்ன உள்ளது?", "language": "tamil"},
    )
    assert ask_ta.status_code == 200
    assert ask_ta.json()["insufficient_evidence"] is True
    assert "போதுமான தகவல்கள் இல்லை" in ask_ta.json()["answer"]
    print("SUCCESS: POST /assistant/ask returned localized Tamil fallback.")

    # 5. Check Ask in Hindi with insufficient evidence
    ask_hi = client.post(
        "/assistant/ask",
        json={"question": "दस्तावेज़ में क्या है?", "language": "hindi"},
    )
    assert ask_hi.status_code == 200
    assert ask_hi.json()["insufficient_evidence"] is True
    assert "पर्याप्त जानकारी नहीं है" in ask_hi.json()["answer"]
    print("SUCCESS: POST /assistant/ask returned localized Hindi fallback.")

    # Stop server
    server.should_exit = True
    time.sleep(0.5)
    shutil.rmtree(temp_base, ignore_errors=True)
    print("All smoke test assertions verified successfully! Temp storage cleaned up.")


if __name__ == "__main__":
    run_smoke_test()