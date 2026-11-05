import {
  AskResponse,
  DocumentRecord,
  DocumentUploadResponse,
  IndexDocumentResponse,
  IndexStatusResponse,
  VoiceAssistantResponse,
} from "../types";

export function getApiBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL;
  }
  if (typeof window !== "undefined" && window.location.hostname) {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

export let API_BASE_URL = getApiBaseUrl();

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorDetail = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data && data.detail) {
        errorDetail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // response wasn't JSON
    }
    throw new ApiError(res.status, errorDetail);
  }
  return res.json() as Promise<T>;
}

/**
 * Check backend health with a fast 4s timeout and automatic localhost / 127.0.0.1 fallback
 */
export async function checkBackendHealth(): Promise<{ status: string; url: string }> {
  if (typeof window !== "undefined" && window.location.hostname && !process.env.NEXT_PUBLIC_API_URL) {
    API_BASE_URL = `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  // First attempt with configured API_BASE_URL
  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(3500),
    });
    const data = await handleResponse<{ status: string }>(res);
    return { status: data.status, url: API_BASE_URL };
  } catch (primaryErr: unknown) {
    // If localhost failed, try 127.0.0.1 to bypass Windows IPv6 loopback delay
    if (API_BASE_URL.includes("localhost")) {
      const fallbackUrl = API_BASE_URL.replace("localhost", "127.0.0.1");
      try {
        const res2 = await fetch(`${fallbackUrl}/health`, {
          cache: "no-store",
          signal: AbortSignal.timeout(2500),
        });
        const data2 = await handleResponse<{ status: string }>(res2);
        API_BASE_URL = fallbackUrl; // switch active base URL
        return { status: data2.status, url: fallbackUrl };
      } catch {
        // ignore fallback failure
      }
    }
    if (primaryErr instanceof ApiError) throw primaryErr;
    throw new ApiError(0, `Cannot connect to backend server at ${API_BASE_URL}`);
  }
}

/**
 * Submit voice query audio file or recording blob
 */
export async function sendVoiceQuery(
  audioBlob: Blob,
  filename: string,
  language?: string,
  top_k: number = 5
): Promise<VoiceAssistantResponse> {
  const formData = new FormData();
  formData.append("file", audioBlob, filename);
  if (language && language !== "auto") {
    formData.append("language", language);
  }
  formData.append("top_k", top_k.toString());
  formData.append("response_format", "json");

  const res = await fetch(`${API_BASE_URL}/voice/assistant`, {
    method: "POST",
    body: formData,
    signal: AbortSignal.timeout(90000), // 90s max for STT+RAG+TTS pipeline
  });

  return handleResponse<VoiceAssistantResponse>(res);
}

/**
 * Submit text question to RAG service
 */
export async function askQuestion(
  question: string,
  language: string = "auto",
  top_k: number = 5
): Promise<AskResponse> {
  const res = await fetch(`${API_BASE_URL}/assistant/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: question.trim(),
      language: language || "auto",
      top_k,
    }),
    signal: AbortSignal.timeout(45000),
  });

  return handleResponse<AskResponse>(res);
}

/**
 * Synthesize text into speech audio WAV blob
 */
export async function synthesizeSpeech(
  text: string,
  language: string = "en"
): Promise<Blob> {
  const res = await fetch(`${API_BASE_URL}/voice/speak`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language }),
    signal: AbortSignal.timeout(45000),
  });

  if (!res.ok) {
    let errorDetail = `TTS synthesis failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data && data.detail) errorDetail = data.detail;
    } catch {
      // ignore
    }
    throw new ApiError(res.status, errorDetail);
  }

  return res.blob();
}

/**
 * Upload a PDF or DOCX document
 */
export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: "POST",
    body: formData,
    signal: AbortSignal.timeout(60000),
  });

  return handleResponse<DocumentUploadResponse>(res);
}

/**
 * Index an uploaded document into the FAISS vector database
 */
export async function indexDocument(documentId: string): Promise<IndexDocumentResponse> {
  const res = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/index`, {
    method: "POST",
    signal: AbortSignal.timeout(60000),
  });

  return handleResponse<IndexDocumentResponse>(res);
}

/**
 * List all registered documents and their indexing status
 */
export async function listDocuments(): Promise<{ documents: DocumentRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/documents`, {
    cache: "no-store",
    signal: AbortSignal.timeout(10000),
  });
  return handleResponse<{ documents: DocumentRecord[] }>(res);
}

/**
 * Delete a document from storage, manifest, and FAISS index
 */
export async function deleteDocument(documentId: string): Promise<{ message: string; document_id: string }> {
  const res = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
    signal: AbortSignal.timeout(15000),
  });

  return handleResponse<{ message: string; document_id: string }>(res);
}

/**
 * Get FAISS vector store status and chunk metrics
 */
export async function getIndexStatus(): Promise<IndexStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/index/status`, {
    cache: "no-store",
    signal: AbortSignal.timeout(10000),
  });
  return handleResponse<IndexStatusResponse>(res);
}
