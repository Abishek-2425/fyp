"use client";

import React, { useState } from "react";
import {
  MessageSquare,
  Volume2,
  FileText,
  AlertTriangle,
  Clock,
  Sparkles,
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
}

export function ResponseDisplay({
  response,
  isLoading,
  loadingStep,
}: ResponseDisplayProps) {
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);

  if (isLoading) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-8 shadow-sm">
        <div className="flex flex-col items-center justify-center text-center space-y-4">
          <div className="relative">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-blue-600 via-indigo-600 to-purple-600 flex items-center justify-center text-white shadow-lg shadow-blue-500/25 animate-pulse">
              <Sparkles className="w-8 h-8 animate-spin" style={{ animationDuration: "6s" }} />
            </div>
            <Loader2 className="w-6 h-6 text-blue-500 animate-spin absolute -bottom-1 -right-1" />
          </div>

          <div>
            <h3 className="text-base font-bold text-slate-800 dark:text-slate-100">
              Processing Voice Query
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 max-w-sm">
              {loadingStep || "Orchestrating Gemini STT, Multilingual RAG, and Gemini TTS..."}
            </p>
          </div>

          {/* Stepper indicator */}
          <div className="w-full max-w-md pt-4 grid grid-cols-4 gap-2 text-center">
            <div className="p-2 rounded-lg bg-blue-50 dark:bg-blue-950/40 border border-blue-200 dark:border-blue-900/50">
              <span className="text-[10px] font-bold text-blue-600 dark:text-blue-300 uppercase block">
                1. STT
              </span>
              <span className="text-[10px] text-slate-500">Gemini 3.5</span>
            </div>
            <div className="p-2 rounded-lg bg-indigo-50 dark:bg-indigo-950/40 border border-indigo-200 dark:border-indigo-900/50">
              <span className="text-[10px] font-bold text-indigo-600 dark:text-indigo-300 uppercase block">
                2. Retrieval
              </span>
              <span className="text-[10px] text-slate-500">FAISS Multilingual</span>
            </div>
            <div className="p-2 rounded-lg bg-purple-50 dark:bg-purple-950/40 border border-purple-200 dark:border-purple-900/50">
              <span className="text-[10px] font-bold text-purple-600 dark:text-purple-300 uppercase block">
                3. RAG
              </span>
              <span className="text-[10px] text-slate-500">Gemini 2.5</span>
            </div>
            <div className="p-2 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-900/50">
              <span className="text-[10px] font-bold text-emerald-600 dark:text-emerald-300 uppercase block">
                4. Voice
              </span>
              <span className="text-[10px] text-slate-500">Gemini 3.8</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!response) {
    return (
      <div className="bg-slate-50 dark:bg-slate-900/50 border border-dashed border-slate-200 dark:border-slate-800 rounded-2xl p-12 text-center">
        <MessageSquare className="w-10 h-10 text-slate-300 dark:text-slate-700 mx-auto mb-3" />
        <h3 className="text-sm font-semibold text-slate-700 dark:text-slate-300">
          No active query response
        </h3>
        <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
          Record your voice or type a question above to receive a grounded answer with audio and citations.
        </p>
      </div>
    );
  }

  // Determine if response is full VoiceAssistantResponse or AskResponse
  const isVoiceAssistant = "transcription" in response && "audio" in response;
  const ragData = isVoiceAssistant ? (response as VoiceAssistantResponse).rag : (response as AskResponse);
  const transcriptionData = isVoiceAssistant ? (response as VoiceAssistantResponse).transcription : null;
  const audioData = isVoiceAssistant ? (response as VoiceAssistantResponse).audio : null;

  return (
    <div className="flex flex-col gap-5">
      {/* 1. Speech Transcription (if voice query) */}
      {transcriptionData && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-5 shadow-sm">
          <div className="flex items-center justify-between pb-3 border-b border-slate-100 dark:border-slate-800">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-blue-100 dark:bg-blue-950/60 text-blue-600 dark:text-blue-400">
                <Volume2 className="w-4 h-4" />
              </div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                Speech Transcription
              </h3>
            </div>
            <div className="flex items-center gap-2 text-[11px] text-slate-500">
              <span className="font-mono font-bold uppercase px-2 py-0.5 rounded bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300 border border-blue-200 dark:border-blue-800">
                {transcriptionData.language || "Detected"}
              </span>
              <span className="flex items-center gap-1">
                <Clock className="w-3 h-3" />
                {transcriptionData.duration.toFixed(1)}s
              </span>
            </div>
          </div>
          <div className="mt-3 text-sm text-slate-800 dark:text-slate-100 font-medium italic">
            "{transcriptionData.text}"
          </div>
        </div>
      )}

      {/* 2. Synthesized Speech Audio Player (if voice response available) */}
      {audioData?.audio_base64 && (
        <div className="bg-gradient-to-r from-blue-500/5 via-indigo-500/5 to-purple-500/5 dark:from-blue-950/30 dark:via-indigo-950/30 dark:to-purple-950/30 border border-blue-200/60 dark:border-blue-900/50 rounded-2xl p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-indigo-100 dark:bg-indigo-950/60 text-indigo-600 dark:text-indigo-400">
                <Sparkles className="w-4 h-4" />
              </div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                Synthesized Voice Response
              </h3>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-100 dark:bg-indigo-950/70 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800">
              24 kHz PCM WAV • {audioData.language_code.toUpperCase()}
            </span>
          </div>

          <AudioPlayer
            audioBase64={audioData.audio_base64}
            sampleRate={audioData.sample_rate || 24000}
            durationSeconds={audioData.duration}
          />
        </div>
      )}

      {/* 3. Grounded Answer */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-sm">
        <div className="flex items-center justify-between pb-3 border-b border-slate-100 dark:border-slate-800">
          <div className="flex items-center gap-2">
            <div className="p-1.5 rounded-lg bg-emerald-100 dark:bg-emerald-950/60 text-emerald-600 dark:text-emerald-400">
              <MessageSquare className="w-4 h-4" />
            </div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              Grounded Assistant Answer
            </h3>
          </div>
          <div className="flex items-center gap-2 text-[11px]">
            {!ragData.insufficient_evidence ? (
              <span className="flex items-center gap-1 font-semibold text-emerald-600 dark:text-emerald-400 bg-emerald-50 dark:bg-emerald-950/40 px-2 py-0.5 rounded-full border border-emerald-200 dark:border-emerald-800">
                <CheckCircle2 className="w-3 h-3" />
                Grounded
              </span>
            ) : (
              <span className="flex items-center gap-1 font-semibold text-amber-600 dark:text-amber-400 bg-amber-50 dark:bg-amber-950/40 px-2 py-0.5 rounded-full border border-amber-200 dark:border-amber-800">
                <AlertTriangle className="w-3 h-3" />
                Insufficient Evidence
              </span>
            )}
          </div>
        </div>

        {/* Answer Text */}
        <div className="mt-4 prose dark:prose-invert max-w-none text-slate-800 dark:text-slate-100 text-sm leading-relaxed whitespace-pre-wrap">
          {ragData.answer}
        </div>
      </div>

      {/* 4. Document Citations & Evidence */}
      {ragData.sources && ragData.sources.length > 0 && (
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                <FileText className="w-4 h-4" />
              </div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                Verified Document Sources ({ragData.sources.length})
              </h3>
            </div>
            <span className="text-[11px] text-slate-400">
              Click a card to highlight
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {ragData.sources.map((source, index) => (
              <CitationCard
                key={`${source.filename}-${index}`}
                citation={source}
                index={index + 1}
                isActive={activeCitationIndex === index + 1}
                onClick={() =>
                  setActiveCitationIndex(
                    activeCitationIndex === index + 1 ? null : index + 1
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
