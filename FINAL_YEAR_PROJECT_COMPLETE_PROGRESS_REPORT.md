# Final Year Project --- Complete Progress Report

**Project title:** Multilingual Retrieval-Augmented Generation for
Voice-Based Personal Assistance\
**Report date:** 2 November 2026\
**Project root:** `D:\PROJECTS\FYP`\
**Current stage:** Phase 7B --- Text-to-Speech (TTS)\
**Overall status:** Phases 1--7B have been implemented according to
development reports. Manual testing is still in progress. Phase 7C and
frontend development have not started.

------------------------------------------------------------------------

## 1. Project Overview

The project is a multilingual, voice-based personal assistant that uses
retrieval-augmented generation (RAG) to answer questions using
information from uploaded documents.

The intended interaction is:

1.  The user speaks a question.
2.  Speech is converted into text.
3.  The question is processed by the assistant.
4.  Relevant information is retrieved from indexed documents.
5.  Gemini generates an answer grounded in the retrieved context.
6.  The answer can be converted into speech.
7.  The system supports English, Tamil and Hindi.

No IoT hardware integration has been confirmed in the implementation
status recorded here.

## 2. Technology Stack and Architecture

### 2.1 Current architecture

  ---------------------------------------------------------------------------------------------------------------
  Component               Technology                                                      Role
  ----------------------- --------------------------------------------------------------- -----------------------
  Backend API             Python 3.11.9 + FastAPI                                         Health, document, RAG,
                                                                                          STT and TTS endpoints

  LLM / answer generation Google Gemini API, `gemini-2.5-flash`                           Generates answers
                                                                                          grounded in retrieved
                                                                                          context

  Speech-to-text (STT)    OpenAI Whisper, local inference                                 Converts spoken input
                                                                                          into text

  Text-to-speech (TTS)    Meta MMS-TTS, local inference                                   Converts text into
                                                                                          spoken audio

  Embeddings              `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`   Creates multilingual
                                                                                          vector representations

  Vector search           FAISS, `IndexIDMap2(IndexFlatIP(384))`                          Stores and searches
                                                                                          document chunks

  Document processing     PDF and DOCX extraction                                         Extracts source content
                                                                                          for indexing

  Frontend                Planned Next.js + TypeScript                                    User-facing interface;
                                                                                          not completed in this
                                                                                          phase sequence

  GPU                     NVIDIA RTX 4050 Laptop GPU, 6 GB; CUDA reported available       Accelerates local
                                                                                          inference where
                                                                                          configured
  ---------------------------------------------------------------------------------------------------------------

### 2.2 Supported languages

-   English (`en`)
-   Tamil (`ta`)
-   Hindi (`hi`)

### 2.3 Important clarification: Gemini and speech processing

The implementation recorded so far uses Gemini for LLM answer
generation, Whisper for local STT and Meta MMS-TTS for local TTS.

The project history does **not** establish that Gemini was implemented
for all STT and TTS operations. A Gemini API key is not automatically
used by Whisper or MMS-TTS. If the approved project specification
requires Gemini audio capabilities for STT and/or TTS, that requirement
must be checked against the original proposal and reconciled with the
current implementation before changing the architecture.

Do not describe the current Whisper/MMS implementation as Gemini-powered
speech processing.

## 3. Development Environment and Project Structure

### 3.1 Environment

  Item                    Recorded configuration
  ----------------------- ----------------------------------------------
  Operating system        Windows / PowerShell
  Python                  3.11.9
  Virtual environment     `.venv`
  Backend                 FastAPI
  Local API base URL      `http://127.0.0.1:8000`
  Swagger documentation   `http://127.0.0.1:8000/docs`
  GPU                     NVIDIA RTX 4050 Laptop GPU, 6 GB
  CUDA                    Available according to previous test reports
  FFmpeg                  9.0.2, reported available

### 3.2 Important paths

-   Project root: `D:\PROJECTS\FYP`
-   Backend application: `D:\PROJECTS\FYP\backend\app\`
-   Documents: `backend\data\documents\`
-   FAISS index: `backend\data\index\`
-   Manual test files: `D:\PROJECTS\FYP\FYP_Manual_Test_Files`
-   TTS outputs: `D:\PROJECTS\FYP\FYP_Manual_Test_Files\TTS_Results`

**Constraint:** Do not modify the project-root `data/` folder. The
recorded document and index paths are under `backend/data/`.

## 4. System Architecture and Data Flow

### 4.1 Document indexing

1.  User uploads a PDF or DOCX.
2.  Backend validates file type, size and content.
3.  Text is extracted.
4.  Text is divided into chunks.
5.  Multilingual embeddings are generated.
6.  Vectors and metadata are stored in FAISS and the document registry.
7.  Indexed content becomes available for retrieval.

### 4.2 Question answering

1.  Receive a question and selected language.
2.  Generate an embedding for the question.
3.  Search FAISS for relevant chunks.
4.  Construct a grounded prompt using retrieved context.
5.  Send the prompt to Gemini.
6.  Verify and format citations against retrieved source material.
7.  Return the answer and source information.
8.  If evidence is insufficient, avoid inventing unsupported facts.

### 4.3 Current voice endpoints

-   STT: audio input → Whisper → recognized text.
-   RAG: recognized or typed text → retrieval → Gemini answer.
-   TTS: text answer → language-specific MMS-TTS → WAV audio.

The integrated end-to-end voice endpoint belongs to Phase 7C and has
**not** started.

## 5. Development Progress by Phase

> The phase descriptions reflect implementation reports and test results
> shared during this project. Automated test counts are reported by the
> development environment and have not been independently rerun in this
> conversation.

### Phase 1 --- Environment and project setup

**Reported status: Implemented**

-   Python environment configured.
-   Virtual environment created.
-   Backend project structure established.
-   Required packages and supporting tools installed/configured.
-   Local development workflow established.

### Phase 2 --- FastAPI backend foundation

**Reported status: Implemented**

-   FastAPI application created.
-   Server startup configured.
-   Health endpoint implemented and manually checked.
-   Swagger/OpenAPI documentation available at `/docs`.

Manual backend health tests B1--B3 were reported as completed
successfully.

### Phase 3 --- Document upload and extraction

**Reported status: Implemented and manually tested**

Reported capabilities: - PDF and DOCX upload. - 10 MB file-size limit. -
File signature/type validation. - PDF text extraction. - DOCX text
extraction, including tables. - Rejection of unsupported file types. -
Rejection of documents with no extractable text, including
scanned/image-only PDFs.

Manual results:

  Test   Input                    Observed result                         Status
  ------ ------------------------ --------------------------------------- --------
  D1     `assistant_test.pdf`     HTTP 200; text extracted                Pass
  D2     `assistant_test.docx`    HTTP 200; text extracted                Pass
  D3     TXT file                 HTTP 400; only PDF and DOCX supported   Pass
  D4     Invalid/image-only PDF   HTTP 400; no extractable text           Pass

### Phase 4 --- Text chunking and provenance

**Reported status: Implemented**

-   Chunk size: 180 words.
-   Overlap: 35 words.
-   Source metadata retained for provenance and citations.

### Phase 5 --- Multilingual embeddings and FAISS

**Reported status: Implemented and manually checked**

-   Embedding model:
    `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
-   Embedding dimension: 384.
-   FAISS index: `IndexIDMap2(IndexFlatIP(384))`.
-   Index persisted under `backend/data/index/`.

### Phase 6 --- Gemini-powered RAG

**Reported status: Implemented and manually tested**

Reported capabilities: - Gemini model: `gemini-2.5-flash`. - Endpoint:
`POST /assistant/ask`. - Retrieval of relevant chunks from FAISS. -
Grounded prompts using retrieved document context. - Context length
limit: 8,000 characters. - Prompt-injection defense. - Citation
verification. - Localized insufficient-evidence fallback.

#### Document registry and indexing-response correction

Manual testing initially exposed that the upload response did not return
a `document_id`. This blocked reliable document-specific indexing and
RAG testing.

A subsequent implementation change reportedly: - Added
`backend/app/document_store.py`. - Added `DocumentRegistry` and
`DocumentRecord`. - Added atomic persistence through
`documents_manifest.json`. - Added document auto-discovery. - Updated
`main.py`, `retrieval.py` and package initialization. - Returned
`document_id` in upload responses. - Updated indexing to resolve
document IDs and preserve original filenames. - Prevented duplicate
chunks during reindexing.

The development report for this correction stated that 164 tests passed
and 5 were skipped at that point. A later full-suite report provided
updated counts.

#### Manual indexing test D5

  Document                         Document ID
  -------------------------------- ------------------------------------
  `assistant_test.pdf`             `2ae939bba502453fa5b533953f75357c`
  `assistant_test.docx`            `b2263b74a8d547778c1ba045cf5b7439`
  Previously discovered document   `ae0fd1a0610d4df9b82a1277741fd8dc`

Observed: - PDF: 1 chunk indexed. - DOCX: 1 chunk indexed. - Final
status: 3 chunks and 3 documents. - Embedding dimension: 384. -
Embedding model: expected multilingual MiniLM model.

D5 was marked Pass. The third document was an older discovered document
and was not deleted merely to force a count of two.

### Phase 7A --- Speech-to-text (Whisper)

**Reported status: Implemented; manual tests completed with accuracy
limitations**

Endpoint: - `POST /voice/transcribe`

Reported configuration: - Whisper model: `small`. - Device: CUDA. -
Languages: English, Tamil and Hindi. - Supported formats: WAV, MP3, M4A,
OGG, FLAC and WEBM. - Maximum audio upload: 25 MB.

#### Manual STT results

  ----------------------------------------------------------------------------
  Test              Input / condition Result                 Status
  ----------------- ----------------- ---------------------- -----------------
  T1                English audio,    Exact transcript       Pass
                    forced `en`                              

  T1                English audio,    Exact transcript       Pass
                    automatic                                
                    detection                                

  T2                Tamil audio,      Tamil detected;        Partial Pass
                    automatic         several                
                    detection         spelling/recognition   
                                      errors                 

  T2                Tamil audio,      Similar transcript     Partial Pass
                    forced `ta`       with recognition       
                                      errors                 

  T3                Hindi audio,      Hindi detected;        Partial Pass
                    automatic         multiple recognition   
                    detection         errors                 

  T3                Hindi audio,      Similar transcript     Partial Pass
                    forced `hi`       with recognition       
                                      errors                 

  T4                Invalid TXT file  HTTP 400; unsupported  Pass
                    supplied as audio format reported        
  ----------------------------------------------------------------------------

Tamil and Hindi speech was generally recognizable, but the transcripts
were not exact. Accuracy improvements should be considered after the
current manual testing sequence is completed.

For the supplied samples, automatic and forced-language modes returned
identical or very similar transcripts. This is an observation, not proof
of a defect.

### Phase 7B --- Text-to-speech (Meta MMS-TTS)

**Reported status: Implemented; English manually passed after
improvement; Tamil currently failing; Hindi manual test not yet
performed.**

Endpoint: - `POST /voice/speak`

Reported model mapping: - English: `facebook/mms-tts-eng` - Tamil:
`facebook/mms-tts-tam` - Hindi: `facebook/mms-tts-hin`

Reported output: - WAV - PCM, 16-bit - 16,000 Hz - Mono

Reported maximum text length: - 2,000 characters.

The endpoint accepts JSON or form data with `text` and `language`.
Swagger may show no request parameters because the implementation reads
a raw `Request` object; this does not mean the endpoint has no inputs.

#### Initial S1 English test

Input: - Text: `Hello. Your multilingual voice assistant is ready.` -
Language: `en`

Observed: - Backend returned HTTP 200. - WAV file generated. - RIFF
signature confirmed. - Audio played but sounded rushed and unclear.

Initial result: **Partial Pass**.

#### Investigation of initial English audio

The read-only investigation report stated: - VITS supports a
`speaking_rate` parameter. - The original synthesis call did not pass a
custom rate. - The model default was `1.0`. - Model sampling rate and
WAV packaging were 16 kHz. - No sample-rate mismatch or waveform
truncation was identified. - The English tokenizer did not retain
conventional punctuation, contributing to missing pauses between
sentences.

These findings motivated the TTS improvement.

#### English TTS speed and pause improvement

Antigravity reported implementing:

1.  English default speaking rate: `0.75`.
2.  Tamil and Hindi default rates retained at `1.0`.
3.  Per-language configuration:
    -   `TTS_SPEAKING_RATE_EN`
    -   `TTS_SPEAKING_RATE_TA`
    -   `TTS_SPEAKING_RATE_HI`
4.  Sentence-level segmentation.
5.  Default 250 ms silence between adjacent synthesized sentences.
6.  Pause configuration through `TTS_SENTENCE_PAUSE_SECONDS`.
7.  Protection for abbreviations, decimals, URLs, email addresses,
    acronyms and ellipses.
8.  Existing API contract and WAV output format retained.

Reported benchmark:

  Scenario                    Original   Improved   Duration increase
  ------------------------- ---------- ---------- -------------------
  Single English sentence       4.67 s     6.22 s               33.2%
  Two English sentences        10.00 s    13.60 s               36.0%

These are reported benchmark results, not a substitute for listening
tests.

#### Automated test results reported after the improvement

  Test group                         Reported result
  ---------------------------------- -----------------------
  `backend/tests/test_tts.py`        36 passed
  `backend/tests/test_tts_real.py`   3 passed
  Full repository suite              176 passed, 5 skipped

The three live MMS-TTS tests reportedly covered English, Tamil and Hindi
synthesis on CUDA. This confirms that the automated live synthesis
checks completed; it does not establish that all three languages have
acceptable real-world audio quality for the manual test sentences.

#### S1 English manual retest

Output file: - `FYP_Manual_Test_Files\TTS_Results\S1_English_v2.wav`

User's listening assessment:

  Check            Assessment
  ---------------- ------------------------------------------
  Speech speed     Improved, but slightly slower than ideal
  Clarity          Clear
  Sentence pause   Natural
  Complete audio   Pass

**S1 final manual status: Pass.**

The English rate remains `0.75` for the current test cycle. A possible
later fine-tuning value is `0.80`, but no further adjustment should be
made during the current sequence unless necessary.

#### S2 Tamil TTS --- current failure

Input: - Text: `வணக்கம். உங்கள் பன்மொழி குரல் உதவியாளர் தயாராக உள்ளது.` -
Language: `ta`

Backend error:

``` text
Speech synthesis failed: Generated audio waveform is empty.
Text contains no pronounceable tokens.
```

No `S2_Tamil.wav` file was created.

**S2 current status: Fail / blocked pending investigation.**

The root cause has not yet been established. Areas requiring
diagnosis: - Tamil MMS model and tokenizer loading. - Whether the Tamil
tokenizer recognizes the supplied Unicode characters. - Effect of the
new sentence-splitting/token-validation logic on Tamil. - Whether the
waveform is empty immediately after model inference. - Whether direct
Tamil MMS inference works without the sentence-splitting pipeline.

A read-only investigation prompt has been prepared, but its results have
not yet been supplied. No Tamil fix should be assumed complete.

#### S3 Hindi TTS

**Not started manually.**

Hindi TTS passed a reported live automated synthesis test, but its
manual listening test has not been performed.

## 6. Manual Test Assets

### 6.1 Documents

`assistant_test.pdf` contains: - Project name: Multilingual
Retrieval-Augmented Generation for Voice-Based Personal Assistance. -
Supported languages: English, Tamil and Hindi. - STT technology:
Whisper. - TTS technology: Meta MMS-TTS. - Retrieval: multilingual
sentence embeddings and FAISS. - Unique test code: `ORCHID-482`. -
Instruction to use retrieved evidence rather than invent unsupported
facts.

`assistant_test.docx` contains: - Test department: Voice Assistant
Development. - Supported languages: English, Tamil and Hindi. - Maximum
test users: 25. - Test location: Laboratory A. - Test schedule: Monday
to Friday.

### 6.2 Audio files

-   `English_test.wav`
-   `Tamil_test.wav`
-   `Hindi_test.wav`
-   `invalid_audio.txt`

These were used for Whisper STT testing.

### 6.3 TTS outputs

Folder: - `FYP_Manual_Test_Files\TTS_Results`

Known files: - `S1_English.wav` --- initial English output; rushed. -
`S1_English_v2.wav` --- improved English output; manually passed. -
`S1_headers.txt` --- stale output from an earlier failed request;
contains HTTP 400 and is not evidence of the successful S1 request's
headers. - `S2_Tamil.wav` --- not created because the request failed.

## 7. RAG Manual Test Results

Endpoint: - `POST /assistant/ask`

The tested request used the actual PDF document ID:

``` json
{
  "question": "What is the unique testing code?",
  "language": "english",
  "top_k": 5,
  "document_id": "2ae939bba502453fa5b533953f75357c",
  "min_score": 0
}
```

  -------------------------------------------------------------------------------
  Test              Question /        Observed result           Status
                    purpose                                     
  ----------------- ----------------- ------------------------- -----------------
  R1                Ask for unique    Correctly returned        Pass
                    test code         `ORCHID-482`              

  R2                Ask supported     Correctly returned        Pass
                    languages         English, Tamil and Hindi  

  R3                Ask STT           Correctly returned        Pass
                    technology        Whisper                   

  R4                Ask TTS           Correctly returned Meta   Pass
                    technology        MMS-TTS                   

  R5                Ask for project   Did not invent a name;    Partial Pass
                    manager's name,   said information was      
                    absent from       insufficient, but         
                    source            `insufficient_evidence`   
                                      field was false           
  -------------------------------------------------------------------------------

For R1--R4: - HTTP 200. - Citations pointed to `assistant_test.pdf`,
page 1 and relevant chunks. - `insufficient_evidence` was false. -
`verified_citations` contained citation 1. - No unverified citations
were reported.

R5 is an outstanding metadata issue: the natural-language answer avoided
inventing the project manager's name, but the `insufficient_evidence`
flag did not reflect that answer.

## 8. Overall Test Dashboard

  ---------------------------------------------------------------------------
  Area                        Status                  Notes
  --------------------------- ----------------------- -----------------------
  Backend health (B1--B3)     Pass                    Manually checked

  Document upload/extraction  Pass                    Upload, extraction,
  (D1--D5)                                            rejection and indexing
                                                      checks completed

  RAG (R1--R5)                Partial overall         R1--R4 pass; R5
                                                      metadata inconsistency

  English STT                 Pass                    Exact transcript in
                                                      supplied sample

  Tamil STT                   Partial Pass            Recognition errors

  Hindi STT                   Partial Pass            Recognition errors

  English TTS (S1)            Pass                    Improved output
                                                      manually listened to
                                                      and accepted

  Tamil TTS (S2)              Fail / blocked          Empty waveform error

  Hindi TTS (S3)              Not started             Manual test pending

  Phase 7B                    Not started             Planned after S-series
  configuration/reliability                           
  checks (C-series)                                   

  Phase 7C integrated voice   Not started             Explicitly deferred
  flow                                                

  Frontend                    Not started in this     Next.js/TypeScript
                              testing sequence        planned
  ---------------------------------------------------------------------------

## 9. Outstanding Issues

### 9.1 Tamil TTS empty waveform

**Priority: Immediate**

Observed error:
`Generated audio waveform is empty. Text contains no pronounceable tokens.`

Next actions: 1. Obtain the Antigravity read-only investigation report.
2. Identify whether the failure originates in tokenizer input, sentence
segmentation, model inference or waveform handling. 3. Implement the
smallest safe fix after confirming the cause. 4. Retest S2 with the
exact same Tamil sentence. 5. Listen to and assess the resulting WAV.

Do not alter English TTS behavior while fixing Tamil unless a
shared-code change is demonstrably necessary and regression-tested.

### 9.2 Hindi TTS manual quality

**Priority: Next in the TTS sequence**

After S2 is resolved: 1. Send Hindi text to `/voice/speak` with
`language: "hi"`. 2. Save the result under `TTS_Results`. 3. Verify
valid WAV generation. 4. Listen for pronunciation, pace, clarity, pauses
and completeness.

### 9.3 Tamil and Hindi STT accuracy

The supplied samples were detected in the correct languages, but
transcripts contained recognition errors. Revisit Whisper
model/configuration, audio quality and language-specific prompting after
the current Phase 7B manual sequence is completed.

### 9.4 R5 insufficient-evidence metadata

The answer avoided inventing an unsupported project manager name, but
`insufficient_evidence` was false. Investigate and correct the metadata
logic after the remaining manual test sequence.

### 9.5 English TTS speed fine-tuning

S1 passed, although the user described the improved audio as slightly
slow. Keep `0.75` during the current test cycle. Consider a controlled
comparison at `0.80` later.

### 9.6 Gemini/STT/TTS specification alignment

The current recorded architecture is Gemini for answer generation,
Whisper for local STT and Meta MMS-TTS for local TTS. Verify the
original approved project requirements before deciding whether STT/TTS
should instead use Gemini audio capabilities. Do not claim that the
current STT/TTS modules use the Gemini API.

## 10. Remaining Manual Testing Plan

Follow the sequence. Do not skip ahead.

### Step 1 --- Finish S2 Tamil TTS

1.  Obtain the Antigravity read-only investigation report.
2.  Confirm the exact cause of the empty waveform.
3.  Approve and implement a minimal fix.
4.  Restart the backend.
5.  Repeat the exact S2 request.
6.  Play the generated WAV.
7.  Record pronunciation, speed, clarity and completeness.

### Step 2 --- Run S3 Hindi TTS

After S2 has been reviewed: 1. Send Hindi text to `/voice/speak` with
`language: "hi"`. 2. Save the output under `TTS_Results`. 3. Verify
valid WAV generation. 4. Listen and assess pronunciation, pace, clarity
and completeness.

### Step 3 --- Complete S4/S5

Continue with the remaining TTS checks in the existing manual test plan.
Confirm the exact test definitions from the active checklist before
executing them; do not invent test cases or skip required checks.

### Step 4 --- Complete Phase 7B C-series

Planned checks:

-   **C1 --- Whisper configuration:** confirm model `small` and CUDA
    device in actual runtime/configuration.
-   **C2 --- TTS configuration:** verify language-specific MMS model
    selection and relevant settings.
-   **C3 --- Repeated requests:** run three STT and three TTS requests;
    check backend stability and GPU memory behavior.
-   **C4 --- Safe error handling:** test invalid audio, unsupported
    document input and empty TTS text. Confirm responses do not expose
    stack traces, local paths or secrets and that the server remains
    alive.
-   **C5 --- API key and Git check:** confirm `.env` is configured,
    `.env` is in `.gitignore`, and secrets are not tracked. Never paste
    or share the actual API key.

### Step 5 --- Review before moving forward

After all Phase 7B manual checks: - Review every pass, partial pass and
failure. - Resolve critical issues. - Confirm the actual Gemini/STT/TTS
architecture against the approved project specification. - Only then
decide whether to begin Phase 7C.

**Do not start Phase 7C or frontend testing before the Phase 1--7B
manual checks have been reviewed.**

## 11. Operational Notes

-   Start the backend from `D:\PROJECTS\FYP` using the project's virtual
    environment.
-   Local API base URL: `http://127.0.0.1:8000`.
-   Swagger: `http://127.0.0.1:8000/docs`.
-   For binary TTS responses, save the response body to a `.wav` file.
-   Do not treat an old headers file from a failed request as evidence
    of a successful response.
-   The successful English S1 retest is `S1_English_v2.wav`.
-   The failed Tamil S2 request did not produce an audio file.
-   Do not expose API keys, `.env` contents, credentials or other
    secrets.
-   Do not modify the project-root `data/` directory.
-   Antigravity implementation reports and automated test summaries are
    development-reported evidence. Manual listening and endpoint checks
    remain necessary for quality acceptance.

## 12. Current Project Status --- Executive Summary

The project has a working backend foundation, document ingestion and
indexing, multilingual FAISS retrieval, Gemini-based grounded question
answering, and separate speech endpoints using Whisper STT and Meta
MMS-TTS.

Document tests D1--D5 passed. RAG tests R1--R4 passed, while R5 has an
insufficient-evidence metadata inconsistency. English STT passed on the
supplied sample; Tamil and Hindi STT were partially successful because
of recognition errors. The English TTS improvement passed manual
listening after reducing its speaking rate and adding sentence pauses.
Tamil TTS is currently blocked by an empty-waveform error and requires
diagnosis. Hindi TTS manual testing has not yet begun.

**Current stopping point:** Phase 7B, S2 Tamil TTS failure investigation
pending. Phase 7C and frontend work remain deferred.
