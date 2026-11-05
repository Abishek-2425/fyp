export type SupportedLanguage = "auto" | "en" | "ta" | "hi";

export interface TranscriptionSegment {
  id: number;
  start: number;
  end: number;
  text: string;
}

export interface TranscriptionResponse {
  text: string;
  language: string;
  language_code: string;
  duration: number;
  segments?: TranscriptionSegment[];
  model: string;
  device?: string;
}

export interface SourceCitation {
  source_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  file_type: string;
  page_numbers?: number[] | null;
  paragraph_numbers?: number[] | null;
  table_references?: Record<string, number>[] | null;
  similarity_score: number;
  snippet: string;
}

export interface AskResponse {
  question: string;
  answer: string;
  language: string;
  insufficient_evidence: boolean;
  sources: SourceCitation[];
  model: string;
  verified_citations: number[];
  unverified_citations: number[];
}

export interface VoiceAssistantAudioResponse {
  audio_base64: string;
  media_type: string;
  duration: number;
  sample_rate: number;
  language_code: string;
  model: string;
}

export interface VoiceAssistantResponse {
  transcription: TranscriptionResponse;
  rag: AskResponse;
  audio: VoiceAssistantAudioResponse;
}

export interface DocumentRecord {
  document_id: string;
  filename: string;
  stored_filename: string;
  extension: string;
  file_size: number;
  character_count: number;
  uploaded_at: string;
  indexed: boolean;
  indexed_at?: string | null;
  chunks_indexed: number;
  chunk_summary?: {
    total_chunks: number;
    chunk_size: number;
    chunk_overlap: number;
  } | null;
}

export interface DocumentUploadResponse {
  message: string;
  document_id: string;
  filename: string;
  stored_filename: string;
  extension: string;
  character_count: number;
  chunk_summary?: {
    total_chunks: number;
    chunk_size: number;
    chunk_overlap: number;
  };
}

export interface IndexDocumentResponse {
  message: string;
  document_id: string;
  filename: string;
  chunks_indexed: number;
  total_chunks_in_index: number;
  total_documents_in_index: number;
}

export interface IndexStatusResponse {
  total_chunks: number;
  total_documents: number;
  embedding_dimension: number;
  model_name: string;
  document_ids: string[];
}
