"use client";

import React, { useState } from "react";
import {
  Mic,
  Keyboard,
  Send,
  Sparkles,
  AlertCircle,
  HelpCircle,
  BookOpen,
  Volume2,
} from "lucide-react";
import { Header } from "../components/Header";
import { LanguageSelector } from "../components/LanguageSelector";
import { VoiceRecorderCard } from "../components/VoiceRecorderCard";
import { ResponseDisplay } from "../components/ResponseDisplay";
import { DocumentManagerModal } from "../components/DocumentManagerModal";
import {
  SupportedLanguage,
  VoiceAssistantResponse,
  AskResponse,
} from "../types";
import { sendVoiceQuery, askQuestion, synthesizeSpeech } from "../lib/api";

const SAMPLE_QUESTIONS = [
  {
    lang: "en",
    text: "What are the rules regarding student attendance and condonation?",
  },
  {
    lang: "ta",
    text: "வருகைப் பதிவு மற்றும் தேர்வுத் தகுதி தொடர்பான விதிகள் யாவை?",
  },
  {
    lang: "hi",
    text: "उपस्थिति और परीक्षा पात्रता से संबंधित नियम क्या हैं?",
  },
];

export default function Home() {
  const [selectedLanguage, setSelectedLanguage] = useState<SupportedLanguage>("auto");
  const [activeTab, setActiveTab] = useState<"voice" | "text">("voice");
  const [isDocModalOpen, setIsDocModalOpen] = useState(false);
  const [refreshTrigger, setRefreshTrigger] = useState(0);

  // Text query state
  const [textQuery, setTextQuery] = useState("");
  const [autoPlaySpeech, setAutoPlaySpeech] = useState(true);

  // Response state
  const [isLoading, setIsLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState<string>("");
  const [response, setResponse] = useState<VoiceAssistantResponse | AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Handle Voice Query Submission
  const handleVoiceSubmit = async (audioBlob: Blob, filename?: string) => {
    setIsLoading(true);
    setError(null);
    setLoadingStep("1/4 Uploading audio & transcribing with Gemini STT...");

    try {
      const audioFilename = filename || "user_voice_query.webm";
      const langParam = selectedLanguage === "auto" ? undefined : selectedLanguage;
      const result = await sendVoiceQuery(
        audioBlob,
        audioFilename,
        langParam
      );
      setResponse(result);
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : "Failed to process voice query.";
      setError(message);
    } finally {
      setIsLoading(false);
      setLoadingStep("");
    }
  };

  // Helper to convert Blob to Base64
  const blobToBase64 = async (blob: Blob): Promise<string> => {
    const arrayBuffer = await blob.arrayBuffer();
    const bytes = new Uint8Array(arrayBuffer);
    let binary = "";
    for (let i = 0; i < bytes.byteLength; i++) {
      binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
  };

  // Handle Text Query Submission
  const handleTextSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!textQuery.trim() || isLoading) return;

    setIsLoading(true);
    setError(null);
    setLoadingStep("Retrieving knowledge chunks and generating answer with Gemini 2.5 Flash...");

    try {
      const askResult = await askQuestion(
        textQuery.trim(),
        selectedLanguage === "auto" ? "english" : selectedLanguage
      );

      // If user enabled auto-voice synthesis, synthesize speech for the answer
      if (autoPlaySpeech && askResult.answer) {
        setLoadingStep("Synthesizing voice response with Gemini 3.8 Flash TTS...");
        try {
          const ttsLang =
            selectedLanguage !== "auto"
              ? selectedLanguage
              : askResult.language === "tamil"
              ? "ta"
              : askResult.language === "hindi"
              ? "hi"
              : "en";
          const audioBlob = await synthesizeSpeech(askResult.answer, ttsLang);
          const base64Audio = await blobToBase64(audioBlob);

          // Combine into VoiceAssistantResponse format
          const combinedResponse: VoiceAssistantResponse = {
            transcription: {
              text: textQuery.trim(),
              language: ttsLang,
              language_code: ttsLang,
              duration: 0,
              model: "user-typed-query",
            },
            rag: askResult,
            audio: {
              audio_base64: base64Audio,
              media_type: "audio/wav",
              duration: 0,
              sample_rate: 24000,
              language_code: ttsLang,
              model: "gemini-3.8-flash-tts",
            },
          };
          setResponse(combinedResponse);
        } catch (ttsErr) {
          console.warn("TTS synthesis error during text query:", ttsErr);
          setResponse(askResult);
        }
      } else {
        setResponse(askResult);
      }
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : "Failed to process question.";
      setError(message);
    } finally {
      setIsLoading(false);
      setLoadingStep("");
    }
  };

  const handleApplySample = (text: string, lang: string) => {
    setTextQuery(text);
    if (lang === "ta") setSelectedLanguage("ta");
    else if (lang === "hi") setSelectedLanguage("hi");
    else setSelectedLanguage("en");
    setActiveTab("text");
  };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 flex flex-col font-sans transition-colors">
      {/* Top Navigation & Status */}
      <Header
        onOpenDocuments={() => setIsDocModalOpen(true)}
        refreshTrigger={refreshTrigger}
      />

      {/* Main Content Area */}
      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 flex flex-col gap-8">
        {/* Hero Section */}
        <div className="text-center space-y-2">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-blue-50 dark:bg-blue-950/60 border border-blue-200 dark:border-blue-800 text-blue-700 dark:text-blue-300 text-xs font-semibold">
            <Sparkles className="w-3.5 h-3.5" />
            <span>End-to-End Gemini Architecture (STT • RAG • TTS)</span>
          </div>
          <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            Multilingual Voice Personal Assistant
          </h2>
          <p className="text-sm text-slate-500 dark:text-slate-400 max-w-2xl mx-auto">
            Ask questions by voice in English, Tamil, or Hindi. The assistant retrieves facts
            from your indexed documents and responds with natural voice synthesis and verified citations.
          </p>
        </div>

        {/* Global Error Banner */}
        {error && (
          <div className="p-4 bg-red-50 dark:bg-red-950/50 border border-red-200 dark:border-red-900 rounded-xl flex items-start gap-3 text-red-800 dark:text-red-200 text-sm shadow-sm">
            <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
            <div className="flex-1">
              <p className="font-semibold">Query Processing Error</p>
              <p className="text-xs text-red-700 dark:text-red-300 mt-0.5">{error}</p>
            </div>
            <button
              onClick={() => setError(null)}
              className="text-xs font-semibold underline hover:no-underline ml-2"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Query Input Section */}
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-sm space-y-6">
          {/* Language Selector */}
          <LanguageSelector
            selectedLanguage={selectedLanguage}
            onChange={setSelectedLanguage}
            disabled={isLoading}
          />

          {/* Mode Tabs (Voice vs Text) */}
          <div className="flex border-b border-slate-200 dark:border-slate-800">
            <button
              type="button"
              onClick={() => setActiveTab("voice")}
              className={`flex items-center gap-2 pb-3 px-4 text-xs font-bold uppercase tracking-wider transition-all border-b-2 -mb-px ${
                activeTab === "voice"
                  ? "border-blue-600 text-blue-600 dark:text-blue-400"
                  : "border-transparent text-slate-400 hover:text-slate-600 dark:hover:text-slate-300"
              }`}
            >
              <Mic className="w-4 h-4" />
              <span>Voice Query</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("text")}
              className={`flex items-center gap-2 pb-3 px-4 text-xs font-bold uppercase tracking-wider transition-all border-b-2 -mb-px ${
                activeTab === "text"
                  ? "border-blue-600 text-blue-600 dark:text-blue-400"
                  : "border-transparent text-slate-400 hover:text-slate-600 dark:hover:text-slate-300"
              }`}
            >
              <Keyboard className="w-4 h-4" />
              <span>Text Query</span>
            </button>
          </div>

          {/* Tab 1: Voice Query */}
          {activeTab === "voice" && (
            <VoiceRecorderCard
              onSubmitAudio={handleVoiceSubmit}
              isLoading={isLoading}
              selectedLanguage={selectedLanguage}
            />
          )}

          {/* Tab 2: Text Query */}
          {activeTab === "text" && (
            <form onSubmit={handleTextSubmit} className="space-y-4">
              <div className="relative">
                <textarea
                  value={textQuery}
                  onChange={(e) => setTextQuery(e.target.value)}
                  placeholder={
                    selectedLanguage === "ta"
                      ? "உங்கள் கேள்வியை இங்கே தட்டச்சு செய்யவும்..."
                      : selectedLanguage === "hi"
                      ? "अपना प्रश्न यहाँ टाइप करें..."
                      : "Type your question here (e.g., What are the rules regarding student attendance?)..."
                  }
                  rows={3}
                  disabled={isLoading}
                  className="w-full p-4 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/50 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/20 focus:border-blue-500 transition-all resize-none"
                />
              </div>

              <div className="flex flex-col sm:flex-row items-center justify-between gap-3">
                <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={autoPlaySpeech}
                    onChange={(e) => setAutoPlaySpeech(e.target.checked)}
                    className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                  />
                  <Volume2 className="w-3.5 h-3.5 text-blue-500" />
                  <span>Synthesize spoken voice response with Gemini TTS</span>
                </label>

                <button
                  type="submit"
                  disabled={!textQuery.trim() || isLoading}
                  className="w-full sm:w-auto flex items-center justify-center gap-2 px-5 py-2.5 bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold rounded-xl shadow-md shadow-blue-500/20 transition-all disabled:opacity-50 cursor-pointer"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>{isLoading ? "Querying RAG..." : "Submit Question"}</span>
                </button>
              </div>
            </form>
          )}

          {/* Prompt Suggestions */}
          <div className="pt-2">
            <div className="flex items-center gap-1.5 text-xs text-slate-400 mb-2">
              <HelpCircle className="w-3.5 h-3.5" />
              <span>Sample multilingual questions:</span>
            </div>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleApplySample(q.text, q.lang)}
                  className="text-left text-xs px-3 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-300 transition-colors border border-slate-200/60 dark:border-slate-700/60"
                >
                  <span className="font-mono text-[10px] text-blue-600 dark:text-blue-400 mr-1.5 font-bold uppercase">
                    [{q.lang}]
                  </span>
                  {q.text}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Results & Response Section */}
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300 flex items-center gap-2">
              <BookOpen className="w-4 h-4 text-blue-500" />
              <span>Assistant Response</span>
            </h3>
            {response && (
              <button
                type="button"
                onClick={() => setResponse(null)}
                className="text-xs text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 underline"
              >
                Clear Results
              </button>
            )}
          </div>

          <ResponseDisplay
            response={response}
            isLoading={isLoading}
            loadingStep={loadingStep}
          />
        </div>
      </main>

      {/* Document Knowledge Base Modal */}
      <DocumentManagerModal
        isOpen={isDocModalOpen}
        onClose={() => {
          setIsDocModalOpen(false);
          setRefreshTrigger((prev) => prev + 1);
        }}
        onIndexChanged={() => setRefreshTrigger((prev) => prev + 1)}
      />

      {/* Footer */}
      <footer className="border-t border-slate-200 dark:border-slate-800 bg-white/50 dark:bg-slate-900/50 py-6 text-center text-xs text-slate-400">
        <p>
          Final Year Project • Multilingual Retrieval-Augmented Generation for Voice-Based Personal Assistance
        </p>
        <p className="mt-1 text-[11px] text-slate-400/80">
          Google GenAI Gemini 3.5 STT • SentenceTransformer MiniLM-L12 FAISS • Gemini 2.5 Flash RAG • Gemini 3.8 Flash TTS
        </p>
      </footer>
    </div>
  );
}
