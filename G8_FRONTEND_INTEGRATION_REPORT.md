# G8 — Frontend Development and Backend Integration Report

**Project:** Multilingual Retrieval-Augmented Generation for Voice-Based Personal Assistance  
**Active Branch:** `gemini`  
**Phase:** G8 (Frontend Development & Full-Stack Integration)  
**Date:** 2026-11-05  

---

## 1. Executive Summary

Phase G8 successfully implemented and integrated a modern, responsive, full-featured web frontend for the Multilingual Voice-Based RAG Personal Assistant. The frontend communicates seamlessly with the FastAPI backend developed and verified through phases G1 to G7.

### Key Deliverables Completed:
1. **Full-Featured Frontend Application:** Built with **Next.js 16 (App Router)**, **React 19**, **TypeScript**, and **Tailwind CSS v4** with **Lucide** icons.
2. **Audio Query Workflow:** Integrated browser `MediaRecorder` and Web Audio API with real-time volume metering, recording timer, audio preview, file upload fallback, and automatic language parameterization (Auto, English, Tamil, Hindi).
3. **End-to-End Voice Response Experience:** Visualizes recognized speech, grounded RAG answer, verified citations (`[Source X]`), and provides a custom **24 kHz WAV Audio Player** with playback speed controls (0.8x, 1.0x, 1.25x), scrub bar, and download capability.
4. **Document Knowledge Base Management:** Interactive modal allowing PDF and DOCX file upload, text extraction, automatic FAISS multilingual indexing, chunk summaries, document inventory listing, and document deletion.
5. **Backend CORS & Document API Expansion:** Non-destructively added FastAPI `CORSMiddleware` with custom exposed headers (`X-Audio-Duration`, `X-Transcription-Text`, etc.) and added `GET /documents` and `DELETE /documents/{document_id}` endpoints backed by unit tests.
6. **Zero Secrets Exposed:** Environment variables sanitized across `.env.example` files; no API keys or credentials committed or leaked.
7. **Strict Scope Integrity:** Maintained active branch `gemini`, preserved all Gemini STT, RAG, and TTS models and contracts, and preserved legacy Whisper and MMS modules.

---

## 2. Updated Project Structure

```
D:\PROJECTS\FYP
├── .env.example                          # Backend environment variable template (sanitized)
├── .gitignore                            # Root gitignore (Python, ML, audio, and frontend node/build)
├── pyproject.toml                        # Backend Python dependencies and pytest configuration
│
├── backend/                              # FastAPI Backend Service
│   ├── app/
│   │   ├── main.py                       # FastAPI entrypoint (Endpoints, CORS, Document API)
│   │   ├── transcription.py              # Gemini STT (gemini-3.5-transcribe) + Whisper fallback
│   │   ├── tts_service.py                # Gemini TTS (gemini-3.8-flash-tts) + MMS fallback
│   │   ├── rag_service.py                # Gemini 2.5 Flash RAG Answer Generation
│   │   ├── retrieval.py                  # SentenceTransformer + FAISS Multilingual Retrieval
│   │   ├── pipeline.py                   # Orchestration service (Audio -> STT -> RAG -> TTS)
│   │   ├── document_processing.py        # PDF/DOCX extraction & structure-aware chunking
│   │   ├── document_registry.py          # Persistent document manifest manager
│   │   └── vector_store.py               # FAISS vector store wrapper with delete support
│   └── tests/                            # Pytest Backend Test Suite (41 tests passed in G8)
│       ├── test_api.py                   # API endpoint tests (including GET/DELETE /documents)
│       ├── test_pipeline.py              # End-to-end voice assistant pipeline tests
│       ├── test_transcription.py         # STT unit and endpoint tests
│       ├── test_tts.py                   # TTS unit and endpoint tests
│       └── ...
│
└── frontend/                             # Next.js Web Frontend Application
    ├── .env.example                      # Frontend environment variable template
    ├── .env.local                        # Local development environment (git-ignored)
    ├── .gitignore                        # Frontend gitignore (node_modules, .next, etc.)
    ├── package.json                      # Next.js, React, Tailwind, Lucide dependencies
    ├── tsconfig.json                     # TypeScript strict configuration
    ├── next.config.ts                    # Next.js configuration
    └── src/
        ├── app/
        │   ├── globals.css               # Tailwind CSS v4 styling & dark mode support
        │   ├── layout.tsx                # Root layout with FYP metadata and Geist fonts
        │   └── page.tsx                  # Main voice assistant page & dashboard
        ├── components/
        │   ├── Header.tsx                # System header, model badges, live backend health
        │   ├── LanguageSelector.tsx      # Language pill selector (Auto, EN, TA, HI)
        │   ├── VoiceRecorderCard.tsx     # Mic recording, volume meter, preview, file upload
        │   ├── ResponseDisplay.tsx       # Stepper loader, transcription, answer, citations
        │   ├── AudioPlayer.tsx           # Custom 24 kHz WAV player (speed, scrub, download)
        │   ├── CitationCard.tsx          # Provenance card with similarity score & snippet
        │   └── DocumentManagerModal.tsx  # Document upload, indexing, and deletion modal
        ├── hooks/
        │   └── useAudioRecorder.ts       # MediaRecorder hook with Web Audio analyser
        ├── lib/
        │   └── api.ts                    # Typed client API for FastAPI backend
        └── types/
            └── index.ts                  # Shared TypeScript interfaces & schemas
```

---

## 3. Frontend Architecture & Component Breakdown

### 3.1. Main Dashboard (`src/app/page.tsx`)
- **Dual Query Modes:**
  - **Voice Mode (Default):** Real-time microphone recording or audio file upload submitted directly to `POST /voice/assistant` in single-roundtrip JSON mode.
  - **Text Mode:** Fallback text query input with optional automatic voice synthesis toggle via `POST /assistant/ask` and `POST /voice/speak`.
- **Multilingual Presets:** One-click quick-start sample questions in English, Tamil (`வருகைப் பதிவு...`), and Hindi (`उपस्थिति...`).
- **Progressive Stepper:** Visualizes the 4-step execution pipeline during query execution:
  1. *STT:* Gemini 3.5 Transcribe
  2. *Retrieval:* Multilingual FAISS Index
  3. *RAG:* Gemini 2.5 Flash Grounded Synthesis
  4. *TTS:* Gemini 3.8 Flash Voice Generation

### 3.2. Voice Recorder & Audio Capture (`src/components/VoiceRecorderCard.tsx` & `src/hooks/useAudioRecorder.ts`)
- **Browser Audio Negotiation:** Dynamically selects the best supported browser MIME type (`audio/webm;codecs=opus`, `audio/webm`, `audio/ogg`, or `audio/wav`).
- **Real-Time Visual Meter:** Uses browser `AudioContext` and `AnalyserNode` to compute real-time RMS volume level, rendering a dynamic pulsating glow and volume bar.
- **Recording Controls:** Start, Stop, and Cancel with an elapsed timer counter.
- **Pre-Submission Audio Preview:** Built-in preview player allowing users to review their recorded voice before sending it to the backend.
- **File Upload Fallback:** File drag-and-drop / file browser for `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, and `.flac`.

### 3.3. Audio Player (`src/components/AudioPlayer.tsx`)
- **High-Fidelity Audio:** Specially crafted to play 24 kHz mono PCM WAV responses returned by Gemini 3.8 Flash TTS.
- **Interactive Controls:**
  - Play / Pause with seekable scrub bar and current/total duration indicators.
  - Playback speed switcher: `0.8x` (slow), `1.0x` (normal), `1.25x` (fast).
  - Volume slider and mute toggle.
  - Restart playback button.
  - Direct WAV download button.

### 3.4. Citation & Evidence Visualization (`src/components/CitationCard.tsx`)
- **Strict Provenance:** Displays source index (`Source 1`, `Source 2`), document filename, and similarity match percentage badge.
- **Location Metadata:** Surfaces page numbers and paragraph numbers where available from chunk metadata.
- **Interactive Highlighting:** Clicking a citation card highlights the card with a dynamic ring and expands the snippet preview.

### 3.5. Document Knowledge Base Manager (`src/components/DocumentManagerModal.tsx`)
- **Drag-and-Drop Ingestion:** Accepts PDF and DOCX files with size and MIME validation.
- **Automatic Indexing:** Automatically invokes `POST /documents/{id}/index` upon successful upload to update the local FAISS index immediately.
- **Document Inventory Table:** Lists stored documents, character counts, chunk count summary, and indexing status.
- **Delete Management:** Supports deleting documents, automatically removing corresponding vectors from the active FAISS index, deleting files from disk, and updating the manifest.
- **Index Statistics Widget:** Displays total chunks indexed, total documents, embedding dimension (384), and embedding model.

### 3.6. Typed API Client (`src/lib/api.ts`)
- Configurable base URL via `NEXT_PUBLIC_API_URL` (default: `http://localhost:8000`).
- Comprehensive error handling wrapping HTTP status codes and backend `detail` messages into typed `ApiError` instances.
- Handles both JSON responses and binary `audio/wav` streaming responses.

---

## 4. Backend Integrations & Adjustments

To enable the frontend to communicate smoothly without modifying core speech or RAG logic:

### 4.1. CORS Middleware Added
Configured `CORSMiddleware` in `backend/app/main.py`:
- `allow_origins=["*"]` (enables `http://localhost:3000` during development)
- `allow_credentials=True`
- `allow_methods=["*"]`
- `allow_headers=["*"]`
- `expose_headers`: Exposes custom audio metadata headers (`X-Audio-Duration`, `X-Audio-Sample-Rate`, `X-Audio-Language`, `X-Audio-Model`, `X-Transcription-Text`, `X-RAG-Insufficient-Evidence`, `X-RAG-Verified-Citations`).

### 4.2. Document Endpoints Added
- `GET /documents`: Queries `DocumentRegistry` and returns a list of registered documents with indexing state and chunk counts.
- `DELETE /documents/{document_id}`: Removes vectors from FAISS via `vector_store.remove_document()`, deletes physical files safely, and removes the entry from the registry manifest.
- Validated via unit tests in `backend/tests/test_api.py`.

---

## 5. Environment & Security Configuration

### 5.1. Frontend Environment (`frontend/.env.example`)
```env
# Backend API URL (FastAPI)
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 5.2. Backend Environment (`.env.example`)
```env
# Gemini API Key (Required for STT, RAG, and TTS)
GEMINI_API_KEY=your_gemini_api_key_here

# Speech-to-Text Model
GEMINI_STT_MODEL=gemini-3.5-transcribe

# RAG Generation Model
GEMINI_MODEL=gemini-2.5-flash

# Text-to-Speech Model & Voice
GEMINI_TTS_MODEL=gemini-3.8-flash-tts
GEMINI_TTS_VOICE=en-US-Journey-F

# Local Multilingual Embeddings
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

> [!IMPORTANT]
> No real API keys, credentials, or private secrets were hardcoded into frontend source code, git tracked files, or commit logs.

---

## 6. Verification and Test Results

### 6.1. Frontend Production Build Verification
The Next.js production build was executed with zero errors:
```
> frontend@0.1.0 build
> next build

▲ Next.js 16.4.5 (Turbopack)
✓ Running next.config.ts took 55ms
  Creating an optimized production build ...
✓ Compiled successfully in 1915ms
  Running TypeScript ...
  Finished TypeScript in 3.2s ...
✓ Generating static pages using 5 workers (4/4) in 1640ms
  Finalizing page optimization ...

Route (app)
┌ ○ /
└ ○ /_not-found
○  (Static)  prerendered as static content
```
- **TypeScript Type Checking:** Passed with 0 errors across all components, hooks, and types.
- **Turbopack Compilation:** Passed with 0 syntax or bundling errors.

### 6.2. Backend Regression Test Suite
Executed the backend API and pipeline test suite (`backend/tests/test_api.py` and `backend/tests/test_pipeline.py`):
```
============================= 41 passed in 14.47s =============================
```
All 41 tests passed, including:
- Root and health check endpoints.
- PDF and DOCX upload, chunking, and validation.
- New `GET /documents` and `DELETE /documents/{id}` endpoints.
- End-to-end voice assistant JSON and audio streaming pipelines across English, Tamil, and Hindi.
- Error handling (empty audio, corrupted headers, STT/RAG/TTS 502 error mapping).

---

## 7. How to Run the Complete System

### Step 1: Start the Backend Service
From the repository root (`D:\PROJECTS\FYP`):
```powershell
# Activate virtual environment
.venv\Scripts\activate

# Set offline mode for cached HF models (optional, speeds up cold start)
$env:HF_HUB_OFFLINE = "1"

# Run FastAPI backend
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
The backend API documentation is available at: `http://localhost:8000/docs`

### Step 2: Start the Frontend Application
In a separate terminal:
```powershell
cd D:\PROJECTS\FYP\frontend

# Install dependencies (if not already installed)
npm install

# Start development server
npm run dev
```
Open your browser and navigate to: `http://localhost:3000`

### Step 3: Test Workflows
1. **Index Documents:** Click **"Knowledge Base"** in the top navigation, upload a PDF or DOCX file (e.g., student handbook or attendance policy), and verify it indexes into FAISS.
2. **Select Language:** Choose **Auto**, **English**, **Tamil (தமிழ்)**, or **Hindi (हिन्दी)**.
3. **Record Voice Query:** Click the large microphone button, speak your question, review the audio preview, and click **"Ask Assistant"**.
4. **Inspect Response:**
   - Review the recognized transcription.
   - Listen to the 24 kHz WAV synthesized speech response.
   - Read the grounded answer.
   - Click the citation cards to inspect source snippets and similarity scores.

---

## 8. Known Limitations & Browser Notes

1. **Browser Microphone Permissions:** Modern web browsers require either a secure context (`https://`) or `localhost` to access the microphone through `navigator.mediaDevices.getUserMedia`.
2. **Audio Formats:** Chrome and Edge record using `audio/webm;codecs=opus`, which is natively supported and validated by the backend. Safari may record using `audio/mp4`, which is also handled by the backend's audio validator.
3. **Gemini API Free-Tier Quota:** As noted in the G7 report, the Gemini 2.5 Flash free tier enforces daily request quotas. When the quota is reached, the backend safely catches the 429 response and returns an HTTP 502 with a sanitized error message, which the frontend displays cleanly in an alert banner without crashing.

---

## 9. Git Working-Tree Status

- **Active Git Branch:** `gemini`
- **Modified Files:**
  - `.gitignore` (Added frontend node_modules, .next, and local env rules)
  - `backend/app/main.py` (Added CORS middleware & GET/DELETE /documents)
  - `backend/tests/test_api.py` (Added tests for new document endpoints)
- **New Frontend Files:**
  - `frontend/` (Next.js application, components, hooks, types, configuration)
- **Report File:**
  - `G8_FRONTEND_INTEGRATION_REPORT.md`
- **Git State:** Nothing staged, no commits made (strictly awaiting user authorization).

