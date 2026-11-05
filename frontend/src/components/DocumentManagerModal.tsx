"use client";

import { useEffect, useState, useRef } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  FileUp,
  Layers,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  deleteDocument,
  getIndexStatus,
  indexDocument,
  listDocuments,
  uploadDocument,
} from "../lib/api";
import { DocumentRecord, IndexStatusResponse } from "../types";

interface DocumentManagerModalProps {
  isOpen: boolean;
  onClose: () => void;
  onIndexChanged?: () => void;
}

export function DocumentManagerModal({
  isOpen,
  onClose,
  onIndexChanged,
}: DocumentManagerModalProps) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadingFile, setUploadingFile] = useState(false);
  const [actionInProgress, setActionInProgress] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const fetchData = async () => {
    setIsLoading(true);
    setStatusMessage(null);
    try {
      const [docsRes, statusRes] = await Promise.all([
        listDocuments(),
        getIndexStatus().catch(() => null),
      ]);
      setDocuments(docsRes.documents || []);
      if (statusRes) setIndexStatus(statusRes);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to load documents";
      setStatusMessage({ type: "error", text: msg });
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (isOpen) {
      fetchData();
    }
  }, [isOpen]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploadingFile(true);
    setStatusMessage(null);

    try {
      // 1. Upload document
      const uploadRes = await uploadDocument(file);
      setStatusMessage({
        type: "success",
        text: `Uploaded "${file.name}". Automatically indexing into vector database...`,
      });

      // 2. Automatically index into FAISS
      await indexDocument(uploadRes.document_id);

      setStatusMessage({
        type: "success",
        text: `Successfully uploaded and indexed "${file.name}"!`,
      });

      if (fileInputRef.current) fileInputRef.current.value = "";
      await fetchData();
      if (onIndexChanged) onIndexChanged();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Document upload failed.";
      setStatusMessage({ type: "error", text: msg });
    } finally {
      setUploadingFile(false);
    }
  };

  const handleReindex = async (docId: string, filename: string) => {
    setActionInProgress(docId);
    setStatusMessage(null);
    try {
      const res = await indexDocument(docId);
      setStatusMessage({
        type: "success",
        text: `Indexed "${filename}": ${res.chunks_indexed} chunks added.`,
      });
      await fetchData();
      if (onIndexChanged) onIndexChanged();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Indexing failed.";
      setStatusMessage({ type: "error", text: msg });
    } finally {
      setActionInProgress(null);
    }
  };

  const handleDelete = async (docId: string, filename: string) => {
    if (!confirm(`Are you sure you want to delete "${filename}"? This will remove its vectors from the FAISS database.`)) {
      return;
    }

    setActionInProgress(docId);
    setStatusMessage(null);
    try {
      await deleteDocument(docId);
      setStatusMessage({
        type: "success",
        text: `Deleted "${filename}" from storage and vector database.`,
      });
      await fetchData();
      if (onIndexChanged) onIndexChanged();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to delete document.";
      setStatusMessage({ type: "error", text: msg });
    } finally {
      setActionInProgress(null);
    }
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl w-full max-w-4xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-blue-100 dark:bg-blue-950/60 text-blue-600 dark:text-blue-400">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100">
                Knowledge Base & Document Management
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Manage PDF and DOCX files indexed into the FAISS vector store
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-lg hover:bg-slate-200 dark:hover:bg-slate-800 text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Status stats widget */}
        <div className="px-6 py-3 bg-slate-100/70 dark:bg-slate-950/30 border-b border-slate-200 dark:border-slate-800/80 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-500" />
            <div>
              <span className="text-slate-400 block text-[10px]">Indexed Chunks</span>
              <span className="font-bold text-slate-800 dark:text-slate-200 font-mono">
                {indexStatus?.total_chunks ?? "—"}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-emerald-500" />
            <div>
              <span className="text-slate-400 block text-[10px]">Indexed Documents</span>
              <span className="font-bold text-slate-800 dark:text-slate-200 font-mono">
                {indexStatus?.total_documents ?? "—"}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-amber-500" />
            <div>
              <span className="text-slate-400 block text-[10px]">Vector Dimension</span>
              <span className="font-bold text-slate-800 dark:text-slate-200 font-mono">
                {indexStatus?.embedding_dimension ?? 384}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-blue-500" />
            <div>
              <span className="text-slate-400 block text-[10px]">Embedding Model</span>
              <span className="font-medium text-slate-800 dark:text-slate-200 truncate max-w-[130px] block" title={indexStatus?.model_name}>
                MiniLM-L12-v2
              </span>
            </div>
          </div>
        </div>

        {/* Content Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {/* Status Message */}
          {statusMessage && (
            <div
              className={`p-3 rounded-xl flex items-center gap-2.5 text-xs font-medium border ${
                statusMessage.type === "success"
                  ? "bg-emerald-50 dark:bg-emerald-950/40 text-emerald-800 dark:text-emerald-300 border-emerald-300 dark:border-emerald-800"
                  : "bg-red-50 dark:bg-red-950/40 text-red-800 dark:text-red-300 border-red-300 dark:border-red-800"
              }`}
            >
              {statusMessage.type === "success" ? (
                <CheckCircle2 className="w-4 h-4 flex-shrink-0" />
              ) : (
                <AlertCircle className="w-4 h-4 flex-shrink-0" />
              )}
              <span>{statusMessage.text}</span>
            </div>
          )}

          {/* Upload Dropzone */}
          <div className="border-2 border-dashed border-slate-300 dark:border-slate-700 hover:border-blue-500 dark:hover:border-blue-400 rounded-2xl p-6 text-center transition bg-slate-50/50 dark:bg-slate-950/40">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx"
              onChange={handleFileUpload}
              disabled={uploadingFile}
              className="hidden"
              id="doc-upload-input"
            />
            <label
              htmlFor="doc-upload-input"
              className="cursor-pointer flex flex-col items-center justify-center gap-2"
            >
              <div className="p-3 rounded-full bg-blue-100 dark:bg-blue-950/80 text-blue-600 dark:text-blue-400 mb-1">
                {uploadingFile ? (
                  <Loader2 className="w-6 h-6 animate-spin" />
                ) : (
                  <FileUp className="w-6 h-6" />
                )}
              </div>
              <span className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                {uploadingFile ? "Processing and Indexing..." : "Upload New Document"}
              </span>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Supported formats: PDF (`.pdf`) or Word (`.docx`) up to 10 MB
              </p>
            </label>
          </div>

          {/* Documents Table */}
          <div>
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-800 dark:text-slate-200 flex items-center gap-2">
                <FileText className="w-4 h-4 text-blue-500" />
                Documents ({documents.length})
              </h3>
              <button
                onClick={fetchData}
                disabled={isLoading}
                className="flex items-center gap-1.5 text-xs text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200 transition"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            </div>

            {documents.length === 0 ? (
              <div className="text-center py-8 text-xs text-slate-400">
                No documents found. Upload a PDF or DOCX file to populate the knowledge base.
              </div>
            ) : (
              <div className="border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden shadow-sm">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-100 dark:bg-slate-950/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                    <tr>
                      <th className="py-2.5 px-4 font-semibold">Filename</th>
                      <th className="py-2.5 px-4 font-semibold">Size</th>
                      <th className="py-2.5 px-4 font-semibold">Status</th>
                      <th className="py-2.5 px-4 font-semibold">Chunks</th>
                      <th className="py-2.5 px-4 font-semibold text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60 bg-white dark:bg-slate-900">
                    {documents.map((doc) => {
                      const isIndexed = doc.indexed || (indexStatus?.document_ids || []).includes(doc.document_id);
                      const isOperating = actionInProgress === doc.document_id;

                      return (
                        <tr key={doc.document_id} className="hover:bg-slate-50/50 dark:hover:bg-slate-800/30 transition">
                          <td className="py-2.5 px-4">
                            <div className="flex items-center gap-2">
                              <span className="p-1 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 uppercase font-mono text-[10px]">
                                {doc.extension.replace(".", "")}
                              </span>
                              <span className="font-medium text-slate-800 dark:text-slate-200 truncate max-w-[220px]" title={doc.filename}>
                                {doc.filename}
                              </span>
                            </div>
                          </td>
                          <td className="py-2.5 px-4 text-slate-500 font-mono">
                            {formatFileSize(doc.file_size)}
                          </td>
                          <td className="py-2.5 px-4">
                            {isIndexed ? (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-100 text-emerald-800 dark:bg-emerald-950/80 dark:text-emerald-300">
                                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                                Indexed
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-100 text-amber-800 dark:bg-amber-950/80 dark:text-amber-300">
                                <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
                                Staged
                              </span>
                            )}
                          </td>
                          <td className="py-2.5 px-4 font-mono text-slate-600 dark:text-slate-300">
                            {doc.chunks_indexed || doc.chunk_summary?.total_chunks || 1}
                          </td>
                          <td className="py-2.5 px-4 text-right">
                            <div className="flex items-center justify-end gap-1.5">
                              {!isIndexed && (
                                <button
                                  onClick={() => handleReindex(doc.document_id, doc.filename)}
                                  disabled={isOperating}
                                  className="px-2 py-1 rounded-md text-[11px] font-medium bg-blue-50 dark:bg-blue-950 text-blue-600 dark:text-blue-400 hover:bg-blue-100 transition"
                                  title="Index into vector store"
                                >
                                  {isOperating ? <Loader2 className="w-3 h-3 animate-spin" /> : "Index"}
                                </button>
                              )}
                              <button
                                onClick={() => handleDelete(doc.document_id, doc.filename)}
                                disabled={isOperating}
                                className="p-1.5 rounded-md text-slate-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-950/40 transition"
                                title="Delete document and remove from FAISS"
                              >
                                {isOperating ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="px-6 py-3 border-t border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/50 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-1.5 text-xs font-semibold rounded-lg bg-slate-200 dark:bg-slate-800 hover:bg-slate-300 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-200 transition"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

