import {
  AskResponse,
  DocumentRecord,
  DocumentUploadResponse,
  IndexDocumentResponse,
  IndexStatusResponse,
  VoiceAssistantResponse,
} from "../types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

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

export async function checkBackendHealth(): Promise<{ status: string }> {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
    return handleResponse<{ status: string }>(res);
  } catch (err: unknown) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(0, "Cannot connect to backend server at " + API_BASE_URL);
  }
}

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
  });

  return handleResponse<VoiceAssistantResponse>(res);
}

export async function askQuestion(
  question: string,
  language: string = "english",
  top_k: number = 5
): Promise<AskResponse> {
  const res = await fetch(`${API_BASE_URL}/assistant/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      language: language === "auto" ? "english" : language,
      top_k,
    }),
  });

  return handleResponse<AskResponse>(res);
}

export async function synthesizeSpeech(
  text: string,
  language: string = "en"
): Promise<Blob> {
  const res = await fetch(`${API_BASE_URL}/voice/speak`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language }),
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

export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: "POST",
    body: formData,
  });

  return handleResponse<DocumentUploadResponse>(res);
}

export async function indexDocument(documentId: string): Promise<IndexDocumentResponse> {
  const res = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}/index`, {
    method: "POST",
  });

  return handleResponse<IndexDocumentResponse>(res);
}

export async function listDocuments(): Promise<{ documents: DocumentRecord[] }> {
  const res = await fetch(`${API_BASE_URL}/documents`, { cache: "no-store" });
  return handleResponse<{ documents: DocumentRecord[] }>(res);
}

export async function deleteDocument(documentId: string): Promise<{ message: string; document_id: string }> {
  const res = await fetch(`${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });

  return handleResponse<{ message: string; document_id: string }>(res);
}

export async function getIndexStatus(): Promise<IndexStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/index/status`, { cache: "no-store" });
  return handleResponse<IndexStatusResponse>(res);
}

