"use client";

import React, { useEffect, useState, useRef } from "react";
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
  const [isLoading, setIsLoading] = useState(true);
  const [uploadingFile, setUploadingFile] = useState(false);
  const [actionInProgress, setActionInProgress] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<{
    type: "success" | "error";
    text: string;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const fetchData = async (keepMessage = false) => {
    setIsLoading(true);
    if (!keepMessage) {
      setStatusMessage(null);
    }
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
    if (!isOpen) return;
    let isSubscribed = true;

    Promise.all([
      listDocuments(),
      getIndexStatus().catch(() => null),
    ])
      .then(([docsRes, statusRes]) => {
        if (!isSubscribed) return;
        setDocuments(docsRes.documents || []);
        if (statusRes) setIndexStatus(statusRes);
        setIsLoading(false);
      })
      .catch((err: unknown) => {
        if (!isSubscribed) return;
        const msg = err instanceof Error ? err.message : "Failed to load documents";
        setStatusMessage({ type: "error", text: msg });
        setIsLoading(false);
      });

    return () => {
      isSubscribed = false;
    };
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

      if (fileInputRef.current) fileInputRef.current.value = "";
      await fetchData(true);
      setStatusMessage({
        type: "success",
        text: `Successfully uploaded and indexed "${file.name}"!`,
      });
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
      await fetchData(true);
      setStatusMessage({
        type: "success",
        text: `Indexed "${filename}": ${res.chunks_indexed} chunks added.`,
      });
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
      await fetchData(true);
      setStatusMessage({
        type: "success",
        text: `Deleted "${filename}" from storage and vector database.`,
      });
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
    <div role="dialog" aria-modal="true" className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/40 backdrop-blur-xs">
      <div className="bg-white border border-slate-200 rounded-xl w-full max-w-4xl max-h-[88vh] flex flex-col shadow-xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 bg-slate-50/50">
          <div className="flex items-center gap-2.5">
            <div className="p-1.5 rounded-lg bg-slate-900 text-white">
              <Database className="w-4 h-4 text-blue-400" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Knowledge Base & Document Index
              </h2>
              <p className="text-[11px] text-slate-500">
                PDF and DOCX documents indexed into the local FAISS vector store
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-md hover:bg-slate-200 text-slate-400 hover:text-slate-600 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Telemetry Stats Bar */}
        <div className="px-5 py-2.5 bg-slate-50 border-b border-slate-200 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <div className="flex items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-blue-600" />
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-bold tracking-wider">Total Chunks</span>
              <span className="font-semibold text-slate-800 font-mono text-xs">
                {indexStatus?.total_chunks ?? "—"}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <FileText className="w-3.5 h-3.5 text-emerald-600" />
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-bold tracking-wider">Total Documents</span>
              <span className="font-semibold text-slate-800 font-mono text-xs">
                {indexStatus?.total_documents ?? "—"}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Database className="w-3.5 h-3.5 text-slate-600" />
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-bold tracking-wider">Vector Dimension</span>
              <span className="font-semibold text-slate-800 font-mono text-xs">
                {indexStatus?.embedding_dimension ?? 384}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-3.5 h-3.5 text-purple-600" />
            <div>
              <span className="text-slate-400 block text-[9px] uppercase font-bold tracking-wider">Embedding Model</span>
              <span className="font-medium text-slate-800 text-[11px] truncate max-w-[130px] block" title={indexStatus?.model_name}>
                MiniLM-L12-v2
              </span>
            </div>
          </div>
        </div>

        {/* Modal Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {/* Status Message */}
          {statusMessage && (
            <div
              className={`p-3 rounded-lg flex items-center gap-2 text-xs font-medium border ${
                statusMessage.type === "success"
                  ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                  : "bg-red-50 text-red-800 border-red-200"
              }`}
            >
              {statusMessage.type === "success" ? (
                <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600" />
              ) : (
                <AlertCircle className="w-4 h-4 shrink-0 text-red-600" />
              )}
              <span>{statusMessage.text}</span>
            </div>
          )}

          {/* Upload Dropzone */}
          <div className="border border-dashed border-slate-300 hover:border-slate-400 rounded-xl p-5 text-center transition-colors bg-slate-50/50">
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
              className="cursor-pointer flex flex-col items-center justify-center gap-1.5"
            >
              <div className="p-2 rounded-lg bg-slate-100 text-slate-700">
                {uploadingFile ? (
                  <Loader2 className="w-5 h-5 animate-spin text-blue-600" />
                ) : (
                  <FileUp className="w-5 h-5 text-slate-600" />
                )}
              </div>
              <span className="text-xs font-semibold text-slate-800">
                {uploadingFile ? "Processing & Indexing Document..." : "Upload PDF or Word Document"}
              </span>
              <p className="text-[11px] text-slate-400">
                Supported formats: PDF (`.pdf`) or Word (`.docx`) up to 25 MB
              </p>
            </label>
          </div>

          {/* Document Inventory Table */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-xs font-bold text-slate-800 flex items-center gap-1.5 uppercase tracking-wider">
                <FileText className="w-3.5 h-3.5 text-slate-500" />
                <span>Indexed Documents ({documents.length})</span>
              </h3>
              <button
                onClick={() => fetchData()}
                disabled={isLoading}
                className="flex items-center gap-1 text-[11px] text-slate-500 hover:text-slate-800 transition-colors"
              >
                <RefreshCw className={`w-3 h-3 ${isLoading ? "animate-spin" : ""}`} />
                <span>Refresh</span>
              </button>
            </div>

            {documents.length === 0 ? (
              <div className="text-center py-6 text-xs text-slate-400 border border-slate-200 rounded-lg">
                No documents found. Upload a PDF or DOCX file to populate the knowledge base.
              </div>
            ) : (
              <div className="border border-slate-200 rounded-lg overflow-hidden">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="py-2 px-3 font-semibold">Document</th>
                      <th className="py-2 px-3 font-semibold">Size</th>
                      <th className="py-2 px-3 font-semibold">Status</th>
                      <th className="py-2 px-3 font-semibold">Chunks</th>
                      <th className="py-2 px-3 font-semibold text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {documents.map((doc) => {
                      const isIndexed = doc.indexed || (indexStatus?.document_ids || []).includes(doc.document_id);
                      const isOperating = actionInProgress === doc.document_id;

                      return (
                        <tr key={doc.document_id} className="hover:bg-slate-50/70 transition-colors">
                          <td className="py-2 px-3">
                            <div className="flex items-center gap-2">
                              <span className="p-1 rounded bg-slate-100 text-slate-700 uppercase font-mono text-[9px] font-bold">
                                {doc.extension.replace(".", "")}
                              </span>
                              <span className="font-medium text-slate-800 truncate max-w-[220px]" title={doc.filename}>
                                {doc.filename}
                              </span>
                            </div>
                          </td>
                          <td className="py-2 px-3 text-slate-500 font-mono text-[11px]">
                            {formatFileSize(doc.file_size)}
                          </td>
                          <td className="py-2 px-3">
                            {isIndexed ? (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-semibold bg-emerald-50 text-emerald-800 border border-emerald-200">
                                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                                Indexed
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-semibold bg-amber-50 text-amber-800 border border-amber-200">
                                <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
                                Staged
                              </span>
                            )}
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-600 text-[11px]">
                            {doc.chunks_indexed || doc.chunk_summary?.total_chunks || 1}
                          </td>
                          <td className="py-2 px-3 text-right">
                            <div className="flex items-center justify-end gap-1">
                              {!isIndexed && (
                                <button
                                  onClick={() => handleReindex(doc.document_id, doc.filename)}
                                  disabled={isOperating}
                                  className="px-2 py-1 rounded text-[11px] font-medium bg-blue-50 text-blue-700 hover:bg-blue-100 transition-colors"
                                  title="Index into vector store"
                                >
                                  {isOperating ? <Loader2 className="w-3 h-3 animate-spin" /> : "Index"}
                                </button>
                              )}
                              <button
                                onClick={() => handleDelete(doc.document_id, doc.filename)}
                                disabled={isOperating}
                                className="p-1 text-slate-400 hover:text-red-600 rounded transition-colors"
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
        <div className="px-5 py-3 border-t border-slate-200 bg-slate-50 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-1.5 text-xs font-semibold rounded-lg bg-slate-900 hover:bg-slate-800 text-white transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
