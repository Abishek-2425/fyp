# Multilingual Retrieval-Augmented Generation for Voice-Based Personal Assistance

[![Python Version](https://img.shields.io/badge/python-3.11.9-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162.0-009688.svg)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU%201.15.1-green.svg)](https://github.com/facebookresearch/faiss)
[![Whisper](https://img.shields.io/badge/OpenAI%20Whisper-small-orange.svg)](https://github.com/openai/whisper)
[![Meta MMS-TTS](https://img.shields.io/badge/Meta%20MMS--TTS-VITS-red.svg)](https://huggingface.co/facebook/mms-tts-eng)
[![Google Gemini](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-4285F4.svg)](https://aistudio.google.com/)
[![Tests](https://img.shields.io/badge/tests-176%20passed%20%7C%205%20skipped-brightgreen.svg)]()

A comprehensive, production-grade multilingual voice assistant backend built with **FastAPI**. The system integrates **Retrieval-Augmented Generation (RAG)**, local **Speech-to-Text (STT)**, and local neural **Text-to-Speech (TTS)** across **English (`en`)**, **Tamil (`ta`)**, and **Hindi (`hi`)**. 

It allows users to upload enterprise documents (PDF/DOCX), indexes their content into a dense multilingual vector store (FAISS), executes grounded conversational question-answering powered by Google Gemini with strict anti-hallucination guardrails and source citations, and converts both questions and answers seamlessly between audio and text.

---

## Table of Contents

- [1. System Architecture](#1-system-architecture)
  - [1.1 High-Level Architecture Diagram](#11-high-level-architecture-diagram)
  - [1.2 Core Data Flows](#12-core-data-flows)
- [2. Key Features](#2-key-features)
- [3. Technology Stack](#3-technology-stack)
- [4. Project Structure](#4-project-structure)
- [5. Hardware & Software Requirements](#5-hardware--software-requirements)
- [6. Installation & Environment Setup](#6-installation--environment-setup)
  - [6.1 Clone & Virtual Environment](#61-clone--virtual-environment)
  - [6.2 Dependency Installation](#62-dependency-installation)
  - [6.3 Environment Configuration (`.env`)](#63-environment-configuration-env)
- [7. Running the Application](#7-running-the-application)
- [8. Complete API Reference](#8-complete-api-reference)
  - [8.1 System Health & Metadata](#81-system-health--metadata)
  - [8.2 Document Ingestion & Chunking](#82-document-ingestion--chunking)
  - [8.3 Vector Indexing & Semantic Search](#83-vector-indexing--semantic-search)
  - [8.4 Grounded RAG Assistant](#84-grounded-rag-assistant)
  - [8.5 Voice Speech-to-Text (Whisper STT)](#85-voice-speech-to-text-whisper-stt)
  - [8.6 Voice Text-to-Speech (Meta MMS-TTS)](#86-voice-text-to-speech-meta-mms-tts)
- [9. Configuration Guide (`.env.example`)](#9-configuration-guide-envexample)
- [10. Testing & Quality Assurance](#10-testing--quality-assurance)
  - [10.1 Running the Automated Test Suite](#101-running-the-automated-test-suite)
  - [10.2 Live Model Integration Tests](#102-live-model-integration-tests)
  - [10.3 Manual Test Assets](#103-manual-test-assets)
- [11. Development Status & Roadmap](#11-development-status--roadmap)
- [12. License & Acknowledgments](#12-license--acknowledgments)

---

## 1. System Architecture

### 1.1 High-Level Architecture Diagram

```
                                  +------------------------------------+
                                  |    Client / UI / Audio Input       |
                                  +-----------------+------------------+
                                                    |
                         +--------------------------+--------------------------+
                         | (Audio: WAV/MP3)                                    | (Documents: PDF/DOCX)
                         v                                                     v
          +-----------------------------+                       +-----------------------------+
          |   POST /voice/transcribe    |                       |    POST /documents/upload   |
          |  (Local OpenAI Whisper)     |                       |  (PyMuPDF / python-docx)    |
          +--------------+--------------+                       +--------------+--------------+
                         |                                                     |
                         | Transcribed Text                                    | Extracted Text & Metadata
                         v                                                     v
          +-----------------------------+                       +-----------------------------+
          |      User Query (Text)      |                       |  Chunking & Provenance      |
          |  (English / Tamil / Hindi)  |                       |  (180 words, 35 overlap)    |
          +--------------+--------------+                       +--------------+--------------+
                         |                                                     |
                         |                                                     v
                         |                                      +-----------------------------+
                         |                                      | Document Registry Store     |
                         |                                      |  (documents_manifest.json)  |
                         |                                      +--------------+--------------+
                         |                                                     |
                         |                                                     v
                         |                                      +-----------------------------+
                         |                                      | POST /documents/{id}/index  |
                         |                                      +--------------+--------------+
                         |                                                     |
                         v                                                     v
          +-----------------------------+                       +-----------------------------+
          | Multilingual Embedding      | <-------------------> | Dense Vector Store (FAISS)  |
          | MiniLM-L12-v2 (384-dim)     |   Semantic Retrieval  | IndexIDMap2(IndexFlatIP)    |
          +--------------+--------------+                       +-----------------------------+
                         |
                         | Top-k Retrieved Chunks & Source Citations
                         v
          +------------------------------------------------------------+
          | Grounded RAG Orchestration (backend/app/rag_service.py)     |
          | - Prompt Injection Defense & Context Sanitation            |
          | - 8,000 Char Context Budgeting                             |
          | - Strict Citation Verification & Fallback Logic            |
          +------------------------------+-----------------------------+
                                         |
                                         v
          +------------------------------------------------------------+
          | Google Gemini API (gemini-2.5-flash)                       |
          | - Grounded Answer Generation                               |
          +------------------------------+-----------------------------+
                                         |
                         +---------------+---------------+
                         | Text Answer                   |
                         v                               v
          +-----------------------------+ +-----------------------------+
          |      POST /assistant/ask    | |      POST /voice/speak      |
          |    (JSON Response + Refs)   | |   (Meta MMS-TTS VITS Local) |
          +-----------------------------+ +--------------+--------------+
                                                         |
                                                         | 16 kHz 16-bit PCM WAV
                                                         v
                                          +-----------------------------+
                                          | Synthesized Speech Audio    |
                                          +-----------------------------+
```

### 1.2 Core Data Flows

1. **Document Ingestion Pipeline (`/documents/upload` & `/documents/{id}/index`):**
   - **Upload & Validation:** Verifies file size ($\le 10\text{ MB}$) and file signatures (Magic Bytes: `%PDF-` for PDF, `PK\x03\x04` for DOCX).
   - **Extraction:** Extracts structured textual content, section headings, and table cells using `PyMuPDF` and `python-docx`. Rejects empty or scanned/image-only PDFs lacking extractable text.
   - **Chunking:** Partitions text into chunks of 180 words with a 35-word overlap, snapping to sentence boundaries to retain context and tracking page numbers, section paths, and character offsets.
   - **Registry & Manifest:** Generates a persistent 32-character hexadecimal `document_id` and records metadata atomically in `backend/data/documents/documents_manifest.json`.
   - **FAISS Indexing:** Converts chunks into 384-dimensional dense vectors using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and persists them to `backend/data/index/`.

2. **Grounded RAG Pipeline (`/assistant/ask`):**
   - **Embedding & Search:** Transforms incoming user queries (in English, Tamil, or Hindi) into vector representations and performs cosine-similarity search against FAISS.
   - **Context Filtering:** Filters chunks by minimum score thresholds (`min_score`) and optional `document_id` constraints.
   - **Anti-Hallucination & Prompt Guarding:** Enforces a context budget of 8,000 characters, injects guardrails against prompt injection, and requires citations. If the retrieved context contains insufficient evidence, the assistant returns a localized fallback message rather than hallucinating facts.
   - **LLM Synthesis:** Communicates with Google Gemini (`gemini-2.5-flash`) via `google-genai` SDK and verifies returned citations against indexed chunk IDs.

3. **Speech Processing Pipelines (`/voice/transcribe` & `/voice/speak`):**
   - **Speech-to-Text (STT):** Takes uploaded audio files ($\le 25\text{ MB}$ in WAV, MP3, M4A, OGG, FLAC, or WEBM), validates audio signatures, decodes via FFmpeg, and transcribes using OpenAI Whisper `small` with automatic language detection or forced language tags (`en`, `ta`, `hi`).
   - **Text-to-Speech (TTS):** Converts response text into 16 kHz mono 16-bit PCM WAV audio using Meta MMS-TTS VITS models (`facebook/mms-tts-eng`, `facebook/mms-tts-tam`, `facebook/mms-tts-hin`). Includes sentence segmentation, a 250 ms natural inter-sentence pause buffer, and a calibrated speaking rate of `0.75` for clear English articulation.

---

## 2. Key Features

- **True Multilingual Retrieval:** Native vector indexing and cross-lingual search supporting English, Tamil, and Hindi without third-party translation layers.
- **Strict Grounding & Citation Verification:** Answers are backed by retrieved document chunks; every claim is paired with verified citations (`source`, `page`, `chunk_id`).
- **Prompt Injection & Adversarial Defense:** Sanitizes query context and rejects instruction overrides attempted within document content.
- **Local & Private Audio Inference:** Speech recognition and synthesis run entirely offline on local hardware (CPU or NVIDIA CUDA), preserving user privacy.
- **Pacing & Articulation Calibration:** English MMS-TTS uses custom duration scaling (`speaking_rate = 0.75`) and safe regex-based sentence segmentation to eliminate rushed delivery.
- **Production-Grade Error Handling:** Sanitized error responses without leaking internal filesystem paths, stack traces, or credentials.

---

## 3. Technology Stack

| Layer | Component | Version / Identifier | Description |
| :--- | :--- | :--- | :--- |
| **API Framework** | FastAPI | `0.162.0` | Asynchronous high-performance REST API |
| **ASGI Server** | Uvicorn | `0.54.0` | Production ASGI web server |
| **Language** | Python | `3.11.9` | Primary runtime environment |
| **LLM Engine** | Google Gemini | `gemini-2.5-flash` | Grounded generative answer synthesis |
| **LLM SDK** | google-genai | `2.34.0` | Official Google GenAI Python client |
| **Vector Index** | FAISS | `faiss-cpu 1.15.1` | `IndexIDMap2(IndexFlatIP(384))` dense indexing |
| **Embeddings** | SentenceTransformers | `paraphrase-multilingual-MiniLM-L12-v2` | 384-dimensional multilingual embeddings |
| **Speech-to-Text** | OpenAI Whisper | `small` (local) | Local multi-format neural speech recognition |
| **Text-to-Speech** | Meta MMS-TTS | `facebook/mms-tts-{eng,tam,hin}` | Local VITS neural voice synthesis |
| **Document Parsing** | PyMuPDF & python-docx | `pymupdf 2.0`, `python-docx 1.2.0` | PDF and DOCX text/table extraction |
| **ML Framework** | PyTorch | `2.11.0+cu128` | CUDA 12.8 GPU-accelerated neural inference |
| **Audio Processing** | SciPy & FFmpeg | `scipy 1.17.1`, `FFmpeg 9.0.2` | PCM WAV encoding, resampling, decoding |
| **Validation** | Pydantic | `2.14.2` | Strict schema validation and data serialization |
| **Test Suite** | Pytest | `9.2.0` | Comprehensive unit and integration test framework |

---

## 4. Project Structure

```
D:\PROJECTS\FYP\
├── backend\
│   ├── app\
│   │   ├── __init__.py               # Application package exports
│   │   ├── chunking.py               # Token/word sliding window chunker with sentence snapping
│   │   ├── document_processor.py     # PDF & DOCX text/table extraction & magic byte validation
│   │   ├── document_store.py         # Document registry, ID generation & JSON manifest store
│   │   ├── embeddings.py             # Multilingual MiniLM embedding service wrapper
│   │   ├── main.py                   # FastAPI application routes, dependencies & handlers
│   │   ├── rag_service.py            # Gemini RAG service, citation verification & fallbacks
│   │   ├── retrieval.py              # Retrieval coordination between embeddings and FAISS
│   │   ├── transcription.py          # OpenAI Whisper STT service & audio signature checks
│   │   ├── tts_service.py            # Meta MMS-TTS service, rate scaling & sentence splitter
│   │   └── vector_store.py           # FAISS index wrapper, persistence, and similarity search
│   ├── data\
│   │   ├── documents\                # Stored raw documents and documents_manifest.json
│   │   └── index\                    # Serialized FAISS index (faiss_index.bin & chunks.json)
│   └── tests\
│       ├── test_api.py               # Endpoint integration tests for health, upload, chunking
│       ├── test_api_phase5.py        # Vector indexing and status endpoint tests
│       ├── test_chunking.py          # Chunk size, overlap, and sentence boundary tests
│       ├── test_document_processor.py# PDF/DOCX extraction and invalid file rejection tests
│       ├── test_document_store.py    # Document manifest and registry atomic persistence tests
│       ├── test_embeddings_real.py   # Embedding dimension and multilingual vector tests
│       ├── test_gemini_live.py       # Opt-in live Google Gemini API integration tests
│       ├── test_rag.py               # RAG service, prompt injection, and citation tests
│       ├── test_retrieval.py         # Semantic retrieval and score filtering tests
│       ├── test_transcription.py     # Whisper STT mock, validation, and error tests
│       ├── test_tts.py               # TTS service, rate scaling, pause, and endpoint tests
│       ├── test_tts_real.py          # Opt-in live MMS-TTS neural synthesis tests (CUDA/CPU)
│       ├── test_vector_store.py      # FAISS index creation, search, and persistence tests
│       └── test_whisper_real.py      # Opt-in live Whisper transcription tests (CUDA/CPU)
├── FYP_Manual_Test_Files\            # Manual QA assets (test PDFs, DOCXs, sample audio)
│   └── TTS_Results\                  # Generated output audio WAV files
├── .env                              # Active environment variables (git-ignored)
├── .env.example                      # Documented environment variable template
├── .gitignore                        # Git exclusion rules (.env, .venv, indices, uploads)
├── .python-version                   # Pinned Python version (3.11.9)
├── pyproject.toml                    # Pytest configuration and path settings
└── README.md                         # Complete project documentation
```

---

## 5. Hardware & Software Requirements

- **Operating System:** Windows 10/11 64-bit (Linux/macOS also supported).
- **Python:** Version `3.11.9` (required for torch, numba, and transformers binary compatibility).
- **FFmpeg:** Installed and added to system `PATH` (essential for Whisper audio format conversions).
- **GPU Acceleration (Recommended):**
  - NVIDIA GPU with $\ge 6\text{ GB}$ VRAM (tested on NVIDIA GeForce RTX 4050 Laptop GPU).
  - CUDA Toolkit 12.x compatible driver.
  - *Note:* The system automatically falls back to CPU execution if CUDA is unavailable.
- **External Accounts:** Google Gemini API Key (obtainable free from [Google AI Studio](https://aistudio.google.com/)).

---

## 6. Installation & Environment Setup

### 6.1 Clone & Virtual Environment

Open PowerShell (or terminal) in the project workspace:

```powershell
# Navigate to the project root
cd D:\PROJECTS\FYP

# Create a Python 3.11 virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
```

### 6.2 Dependency Installation

Install PyTorch with CUDA 12.8 support, followed by project dependencies:

```powershell
# Install PyTorch with CUDA 12.8 acceleration
pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128

# Install core backend dependencies
pip install fastapi uvicorn pydantic python-dotenv python-multipart
pip install pymupdf python-docx
pip install sentence-transformers faiss-cpu
pip install google-genai
pip install openai-whisper
pip install transformers scipy
pip install pytest pytest-asyncio httpx
```

*Verify that FFmpeg is available on your machine:*
```powershell
ffmpeg -version
```

### 6.3 Environment Configuration (`.env`)

Copy the template file `.env.example` to create `.env`:

```powershell
Copy-Item .env.example .env
```

Open `.env` and provide your Google Gemini API key:

```ini
# Google Gemini API Key for Grounded Generation (Required for /assistant/ask)
GEMINI_API_KEY=AIzaSyYourActualSecretGeminiAPIKeyHere
GEMINI_MODEL_ID=gemini-2.5-flash

# Multilingual Embeddings
EMBEDDING_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBEDDING_DEVICE=cpu

# Whisper Speech-to-Text
WHISPER_MODEL_SIZE=small
WHISPER_DEVICE=cuda

# Text-to-Speech (MMS-TTS)
TTS_ENGINE=mms
TTS_DEVICE=cuda
TTS_SPEAKING_RATE_EN=0.75
TTS_SPEAKING_RATE_TA=1.0
TTS_SPEAKING_RATE_HI=1.0
TTS_SENTENCE_PAUSE_SECONDS=0.25
```

> [!CAUTION]
> Never commit `.env` containing your real API keys to version control. The `.gitignore` file is configured to exclude `.env` automatically.

---

## 7. Running the Application

To launch the FastAPI backend server using Uvicorn:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Once running:
- **Base API URL:** `http://127.0.0.1:8000`
- **Interactive Swagger Documentation:** `http://127.0.0.1:8000/docs`
- **ReDoc Documentation:** `http://127.0.0.1:8000/redoc`

---

## 8. Complete API Reference

### 8.1 System Health & Metadata

#### `GET /`
Returns basic metadata and welcome information.

```bash
curl -X GET http://127.0.0.1:8000/
```
**Response (200 OK):**
```json
{
  "message": "Welcome to the Multilingual Retrieval-Augmented Voice Assistant API",
  "version": "0.1.0",
  "docs_url": "/docs"
}
```

#### `GET /health`
Returns system status, active dependencies, and runtime health.

```bash
curl -X GET http://127.0.0.1:8000/health
```
**Response (200 OK):**
```json
{
  "status": "healthy",
  "version": "0.1.0"
}
```

---

### 8.2 Document Ingestion & Chunking

#### `POST /documents/upload`
Uploads and validates a PDF or DOCX file, extracts text, generates initial chunks, and registers the file in the document manifest.

- **Request:** `multipart/form-data` with field `file`.
- **Limits:** Maximum 10 MB; only `.pdf` and `.docx` with extractable text.

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "file=@FYP_Manual_Test_Files/assistant_test.pdf"
```
**Response (200 OK):**
```json
{
  "message": "Document uploaded and processed successfully",
  "document_id": "2ae939bba502453fa5b533953f75357c",
  "filename": "assistant_test.pdf",
  "stored_filename": "2ae939bba502453fa5b533953f75357c.pdf",
  "extension": ".pdf",
  "sections": [{"title": "Overview", "content": "..."}],
  "text": "Full extracted document text...",
  "character_count": 1420,
  "chunk_summary": {
    "total_chunks": 2,
    "chunk_size": 180,
    "chunk_overlap": 35
  }
}
```

#### `POST /documents/chunk`
Utility endpoint to test chunking on raw text or custom structured sections without saving to disk.

```bash
curl -X POST http://127.0.0.1:8000/documents/chunk \
  -H "Content-Type: application/json" \
  -d '{
    "text": "First sentence. Second sentence with detailed explanation.",
    "chunk_size": 180,
    "chunk_overlap": 35,
    "snap_to_sentences": true
  }'
```

---

### 8.3 Vector Indexing & Semantic Search

#### `POST /documents/{document_id}/index`
Indexes the chunks of an uploaded document into the FAISS vector database.

```bash
curl -X POST http://127.0.0.1:8000/documents/2ae939bba502453fa5b533953f75357c/index
```
**Response (200 OK):**
```json
{
  "message": "Document chunks indexed successfully",
  "document_id": "2ae939bba502453fa5b533953f75357c",
  "indexed_chunks": 2,
  "total_indexed_chunks": 2
}
```

#### `POST /documents/search`
Executes vector similarity search over indexed chunks across English, Tamil, and Hindi.

```bash
curl -X POST http://127.0.0.1:8000/documents/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the unique testing code?",
    "top_k": 3,
    "min_score": 0.3,
    "document_id": "2ae939bba502453fa5b533953f75357c"
  }'
```
**Response (200 OK):**
```json
{
  "query": "What is the unique testing code?",
  "total_results": 1,
  "results": [
    {
      "chunk_id": "2ae939bba502453fa5b533953f75357c_c0",
      "document_id": "2ae939bba502453fa5b533953f75357c",
      "text": "The unique system verification code is ORCHID-482.",
      "score": 0.842,
      "metadata": {
        "source": "assistant_test.pdf",
        "page": 1,
        "chunk_index": 0
      }
    }
  ]
}
```

#### `GET /index/status`
Returns metrics and document IDs currently active in the vector database.

```bash
curl -X GET http://127.0.0.1:8000/index/status
```
**Response (200 OK):**
```json
{
  "total_chunks": 2,
  "total_documents": 1,
  "dimension": 384,
  "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "document_ids": ["2ae939bba502453fa5b533953f75357c"]
}
```

---

### 8.4 Grounded RAG Assistant

#### `POST /assistant/ask`
Generates an answer grounded strictly in retrieved document context, verified with citations. Supports queries in English, Tamil, or Hindi.

```bash
curl -X POST http://127.0.0.1:8000/assistant/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the unique testing code?",
    "language": "en",
    "top_k": 5,
    "document_id": "2ae939bba502453fa5b533953f75357c"
  }'
```
**Response (200 OK):**
```json
{
  "answer": "According to the documentation, the unique testing code is ORCHID-482 [1].",
  "language": "en",
  "citations": [
    {
      "citation_id": 1,
      "chunk_id": "2ae939bba502453fa5b533953f75357c_c0",
      "document_id": "2ae939bba502453fa5b533953f75357c",
      "source": "assistant_test.pdf",
      "page": 1,
      "text": "The unique system verification code is ORCHID-482."
    }
  ],
  "retrieved_chunks": 1,
  "insufficient_evidence": false,
  "model_used": "gemini-2.5-flash"
}
```

*Tamil Query Example:*
```bash
curl -X POST http://127.0.0.1:8000/assistant/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "இந்த அமைப்பின் தனித்துவமான குறியீடு என்ன?",
    "language": "ta"
  }'
```

---

### 8.5 Voice Speech-to-Text (Whisper STT)

#### `POST /voice/transcribe`
Transcribes audio recordings up to 25 MB into text using local OpenAI Whisper.

- **Request:** `multipart/form-data` with fields `file`, optional `language` (`auto`, `en`, `ta`, `hi`), and optional `prompt`.
- **Supported Formats:** WAV, MP3, M4A, OGG, FLAC, WEBM.

```bash
curl -X POST http://127.0.0.1:8000/voice/transcribe \
  -F "file=@FYP_Manual_Test_Files/English_test.wav" \
  -F "language=en"
```
**Response (200 OK):**
```json
{
  "text": "Welcome to the multilingual voice assistant.",
  "language": "en",
  "duration": 3.42,
  "model_size": "small",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.42,
      "text": "Welcome to the multilingual voice assistant."
    }
  ]
}
```

---

### 8.6 Voice Text-to-Speech (Meta MMS-TTS)

#### `POST /voice/speak`
Synthesizes text into high-quality 16 kHz 16-bit mono PCM WAV audio using Meta MMS-TTS.

- **Request:** Accepts JSON (`{"text": "...", "language": "en"}`) or Form data.
- **Languages:** `en` (English), `ta` (Tamil), `hi` (Hindi).
- **Features:** English speaking rate scaled to `0.75` for natural clarity; inter-sentence pause buffer ($250\text{ ms}$).
- **Response:** Playable `audio/wav` stream with metadata headers.

```bash
curl -X POST http://127.0.0.1:8000/voice/speak \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello. Your multilingual voice assistant is ready.",
    "language": "en"
  }' \
  --output synthesized_speech.wav
```

**Response Headers:**
```http
HTTP/1.1 200 OK
Content-Type: audio/wav
Content-Disposition: inline; filename="synthesized_speech_en.wav"
X-Audio-Duration: 5.85
X-Audio-Sample-Rate: 16000
X-Audio-Language: en
```

---

## 9. Configuration Guide (`.env.example`)

All configurable parameters can be overridden using environment variables in `.env`:

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(None / Required)* | Google Gemini API Key for grounded RAG generation |
| `GEMINI_MODEL_ID` | `gemini-2.5-flash` | Gemini model variant (`gemini-2.5-flash`, `gemini-2.0-flash`) |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Multilingual dense embedding model |
| `EMBEDDING_DEVICE` | `cpu` | Device for embeddings computation (`cpu` or `cuda`) |
| `DOCUMENT_STORAGE_DIR` | `backend/data/documents` | Storage location for uploaded files and document manifest |
| `INDEX_STORAGE_DIR` | `backend/data/index` | Storage directory for FAISS vector index files |
| `WHISPER_MODEL_SIZE` | `small` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `WHISPER_DEVICE` | `cuda` | Execution device for Whisper (`cuda` or `cpu`) |
| `TTS_ENGINE` | `mms` | TTS engine selector (`mms` for local neural VITS, `mock` for tests) |
| `TTS_DEVICE` | `cuda` | Execution device for MMS-TTS (`cuda` or `cpu`) |
| `TTS_SPEAKING_RATE_EN` | `0.75` | English speaking rate factor ($<1.0$ is slower and clearer) |
| `TTS_SPEAKING_RATE_TA` | `1.0` | Tamil speaking rate factor |
| `TTS_SPEAKING_RATE_HI` | `1.0` | Hindi speaking rate factor |
| `TTS_SENTENCE_PAUSE_SECONDS` | `0.25` | Silence duration (seconds) inserted between sentences |

---

## 10. Testing & Quality Assurance

### 10.1 Running the Automated Test Suite

The project includes 181 automated tests with 100% pass rate for offline/unit execution:

```powershell
# Run the complete offline automated test suite
.venv\Scripts\python.exe -m pytest backend/tests/ -v
```

Expected result:
```
================= 176 passed, 5 skipped in 70.74s (0:01:10) ==================
```
*(The 5 skipped tests are opt-in live tests that require live external API calls or real audio downloads).*

To run specific test modules:
```powershell
# Run only Document Processing and Chunking tests
pytest backend/tests/test_document_processor.py backend/tests/test_chunking.py -v

# Run only RAG and Retrieval tests
pytest backend/tests/test_rag.py backend/tests/test_retrieval.py -v

# Run only Whisper STT and TTS tests
pytest backend/tests/test_transcription.py backend/tests/test_tts.py -v
```

### 10.2 Live Model Integration Tests

Live tests exercise actual neural inference on GPU/CPU:

```powershell
# Execute live Whisper Speech-to-Text inference
$env:RUN_WHISPER_REAL_TESTS="1"; pytest backend/tests/test_whisper_real.py -v

# Execute live Meta MMS-TTS synthesis across English, Tamil, and Hindi
$env:RUN_REAL_TTS_TESTS="1"; pytest backend/tests/test_tts_real.py -v

# Execute live Google Gemini API generation (requires valid GEMINI_API_KEY)
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest backend/tests/test_gemini_live.py -v
```

### 10.3 Manual Test Assets

The folder `FYP_Manual_Test_Files/` contains pre-built assets for end-to-end verification:
- `assistant_test.pdf`: Test document containing specific system codes (`ORCHID-482`) and multilingual specifications.
- `assistant_test.docx`: Test document with tabular operational parameters.
- `English_test.wav`, `Tamil_test.wav`, `Hindi_test.wav`: Recorded speech files for validating `/voice/transcribe`.
- `TTS_Results/`: Destination folder for generated WAV outputs (`S1_English_v2.wav`, etc.).

---

## 11. Development Status & Roadmap

| Phase | Milestone | Status | Description |
| :---: | :--- | :---: | :--- |
| **1** | Environment & Setup | **Complete** | Python 3.11 virtual environment, Torch, CUDA, and dependencies |
| **2** | FastAPI Backend | **Complete** | Application foundation, OpenAPI/Swagger docs, and health monitoring |
| **3** | Document Ingestion | **Complete** | PDF/DOCX magic-byte validation, text extraction, and error handling |
| **4** | Chunking & Provenance | **Complete** | 180-word sliding window chunker, sentence snapping, citation mapping |
| **5** | Multilingual Embeddings & FAISS | **Complete** | MiniLM-L12-v2 384-d vectors, FAISS indexing, metadata registry |
| **6** | Grounded Gemini RAG | **Complete** | Prompt injection defense, 8k context cap, verified citations, fallbacks |
| **7A** | Whisper Speech-to-Text | **Complete** | Local Whisper `small` model with multi-format audio support |
| **7B** | Meta MMS-TTS | **Complete** | Local VITS voice synthesis; English rate calibration & pause insertion |
| **7C** | End-to-End Voice Flow | *Planned* | Unified endpoint linking Whisper STT $\to$ Gemini RAG $\to$ MMS-TTS |
| **8** | Frontend Application | *Planned* | Modern Next.js + TypeScript voice UI with visual waveform feedback |

> [!NOTE]
> **Gemini vs. Whisper/MMS Architecture Note:**
> In this implementation, Google Gemini is utilized strictly for generative conversational answer synthesis (`/assistant/ask`). Speech recognition and voice synthesis are handled locally and privately by OpenAI Whisper (`small`) and Meta MMS-TTS (`vits`), respectively.

---

## 12. License & Acknowledgments

This project is developed as part of an academic Final Year Project (FYP).

Special thanks to the open-source communities powering this work:
- [FastAPI](https://fastapi.tiangolo.com/) by Sebastián Ramírez
- [FAISS](https://github.com/facebookresearch/faiss) by Meta AI Research
- [Whisper](https://github.com/openai/whisper) by OpenAI
- [Massively Multilingual Speech (MMS)](https://huggingface.co/facebook/mms-tts-eng) by Meta AI
- [Sentence-Transformers](https://www.sbert.net/) by UKP Lab
- [Google Gemini API](https://ai.google.dev/) by Google DeepMind

