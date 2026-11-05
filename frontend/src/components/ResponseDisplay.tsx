"use client";

import React, { useState } from "react";
import {
  MessageSquare,
  Volume2,
  FileText,
  AlertTriangle,
  Clock,
  CheckCircle2,
  Loader2,
} from "lucide-react";
import { VoiceAssistantResponse, AskResponse } from "../types";
import { AudioPlayer } from "./AudioPlayer";
import { CitationCard } from "./CitationCard";

interface ResponseDisplayProps {
  response: VoiceAssistantResponse | AskResponse | null;
  isLoading: boolean;
  loadingStep?: string;
  originalQuestion?: string;
}

export function ResponseDisplay({
  response,
  isLoading,
  loadingStep,
  originalQuestion,
}: ResponseDisplayProps) {
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);

  if (isLoading) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs text-center">
        <div className="flex flex-col items-center justify-center space-y-3 max-w-md mx-auto">
          <div className="w-10 h-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shadow-xs">
            <Loader2 className="w-5 h-5 animate-spin text-blue-400" />
          </div>

          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Processing Query
            </h3>
            <p className="text-xs text-slate-500 mt-1">
              {loadingStep || "Orchestrating Gemini STT, FAISS retrieval, and Gemini 2.5 Flash RAG..."}
            </p>
          </div>

          {/* Stepper Pipeline */}
          <div className="w-full pt-2 grid grid-cols-4 gap-1.5 text-center font-mono">
            <div className="p-1.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-[10px] font-bold text-slate-700 block">1. STT</span>
              <span className="text-[9px] text-slate-400">Gemini 3.5</span>
            </div>
            <div className="p-1.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-[10px] font-bold text-slate-700 block">2. Search</span>
              <span className="text-[9px] text-slate-400">FAISS Index</span>
            </div>
            <div className="p-1.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-[10px] font-bold text-slate-700 block">3. RAG</span>
              <span className="text-[9px] text-slate-400">Gemini 2.5</span>
            </div>
            <div className="p-1.5 rounded bg-slate-50 border border-slate-200">
              <span className="text-[10px] font-bold text-slate-700 block">4. Voice</span>
              <span className="text-[9px] text-slate-400">Gemini 3.8</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="bg-slate-50/50 border border-dashed border-slate-200 rounded-xl p-8 text-center">
        <MessageSquare className="w-8 h-8 text-slate-300 mx-auto mb-2" />
        <h3 className="text-xs font-semibold text-slate-600">
          No Query Response Yet
        </h3>
        <p className="text-[11px] text-slate-400 mt-0.5 max-w-sm mx-auto">
          Record a voice query or submit a text question to receive a grounded answer with citations and speech.
        </p>
      </div>
    );
  }

  // Determine response format
  const isVoiceAssistant = "transcription" in response && "audio" in response;
  const ragData = isVoiceAssistant ? (response as VoiceAssistantResponse).rag : (response as AskResponse);
  const transcriptionData = isVoiceAssistant ? (response as VoiceAssistantResponse).transcription : null;
  const audioData = isVoiceAssistant ? (response as VoiceAssistantResponse).audio : null;

  return (
    <div className="flex flex-col gap-4">
      {/* 1. Speech Transcription (if voice query) */}
      {transcriptionData && (
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs">
          <div className="flex items-center justify-between pb-2.5 border-b border-slate-100">
            <div className="flex items-center gap-2">
              <div className="p-1 rounded bg-slate-100 text-slate-700">
                <Volume2 className="w-3.5 h-3.5" />
              </div>
              <h3 className="text-xs font-bold text-slate-800 tracking-wide">
                Recognized Speech Transcription
              </h3>
            </div>
            <div className="flex items-center gap-2 text-[11px] text-slate-500 font-mono">
              <span className="font-semibold uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                {transcriptionData.language || "Detected"}
              </span>
              {transcriptionData.duration > 0 && (
                <span className="flex items-center gap-1">
                  <Clock className="w-3 h-3 text-slate-400" />
                  {transcriptionData.duration.toFixed(1)}s
                </span>
              )}
            </div>
          </div>
          <div className="mt-2.5 text-xs text-slate-800 font-medium leading-relaxed italic">
            &ldquo;{transcriptionData.text}&rdquo;
          </div>
        </div>
      )}

      {/* 1b. Text Question Display (if text query without transcription) */}
      {!transcriptionData && originalQuestion && (
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs">
          <div className="flex items-center gap-2 pb-2 border-b border-slate-100">
            <div className="p-1 rounded bg-slate-100 text-slate-700">
              <MessageSquare className="w-3.5 h-3.5" />
            </div>
            <h3 className="text-xs font-bold text-slate-800 tracking-wide">
              Submitted Question
            </h3>
          </div>
          <div className="mt-2.5 text-xs text-slate-800 font-medium leading-relaxed italic">
            &ldquo;{originalQuestion}&rdquo;
          </div>
        </div>
      )}

      {/* 2. Synthesized Speech Audio Player (if voice audio available) */}
      {audioData?.audio_base64 && (
        <div className="space-y-1.5">
          <AudioPlayer
            audioBase64={audioData.audio_base64}
            sampleRate={audioData.sample_rate || 24000}
            durationSeconds={audioData.duration}
            title={`Spoken Voice Response (${audioData.language_code.toUpperCase()})`}
          />
        </div>
      )}

      {/* 3. Grounded Answer Card */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
        <div className="flex items-center justify-between pb-3 border-b border-slate-100">
          <div className="flex items-center gap-2">
            <div className="p-1 rounded bg-blue-50 text-blue-700 border border-blue-100">
              <MessageSquare className="w-3.5 h-3.5" />
            </div>
            <h3 className="text-xs font-bold text-slate-900 tracking-wide">
              Grounded Assistant Answer
            </h3>
          </div>
          <div className="flex items-center gap-2">
            {!ragData.insufficient_evidence ? (
              <span className="flex items-center gap-1 text-[11px] font-medium text-emerald-800 bg-emerald-50 px-2 py-0.5 rounded-full border border-emerald-200">
                <CheckCircle2 className="w-3 h-3 text-emerald-600" />
                Grounded in Documents
              </span>
            ) : (
              <span className="flex items-center gap-1 text-[11px] font-medium text-amber-800 bg-amber-50 px-2 py-0.5 rounded-full border border-amber-200">
                <AlertTriangle className="w-3 h-3 text-amber-600" />
                Insufficient Evidence in Knowledge Base
              </span>
            )}
          </div>
        </div>

        {/* Answer Content */}
        <div className="mt-3.5 text-xs text-slate-800 leading-relaxed whitespace-pre-wrap font-sans">
          {ragData.answer}
        </div>
      </div>

      {/* 4. Verified Citations & Retrieved Document Sources */}
      {ragData.sources && ragData.sources.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <div className="p-1 rounded bg-slate-100 text-slate-600">
                <FileText className="w-3.5 h-3.5" />
              </div>
              <h3 className="text-xs font-bold text-slate-800 tracking-wide">
                Document Evidence & Sources ({ragData.sources.length})
              </h3>
            </div>
            <span className="text-[11px] text-slate-400">
              Click source to highlight
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {ragData.sources.map((source, idx) => (
              <CitationCard
                key={`${source.filename}-${idx}`}
                citation={source}
                index={idx + 1}
                isActive={activeCitationIndex === idx + 1}
                onClick={() =>
                  setActiveCitationIndex(
                    activeCitationIndex === idx + 1 ? null : idx + 1
                  )
                }
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
