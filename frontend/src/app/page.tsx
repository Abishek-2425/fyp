"use client";

import React, { useState } from "react";
import {
  Mic,
  Keyboard,
  Send,
  AlertCircle,
  HelpCircle,
  BookOpen,
  Volume2,
  Trash2,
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
    label: "English",
    text: "What are the rules regarding student attendance and condonation?",
  },
  {
    lang: "ta",
    label: "தமிழ்",
    text: "வருகைப் பதிவு மற்றும் தேர்வுத் தகுதி தொடர்பான விதிகள் யாவை?",
  },
  {
    lang: "hi",
    label: "हिन्दी",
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

  // Handle Voice Query Submission
  const handleVoiceSubmit = async (audioBlob: Blob, filename?: string) => {
    setIsLoading(true);
    setError(null);
    setLoadingStep("Uploading audio and transcribing with Gemini STT...");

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

  // Handle Text Query Submission
  const handleTextSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const trimmed = textQuery.trim();
    if (!trimmed) {
      setError("Please enter a question before submitting.");
      return;
    }
    if (isLoading) return;

    setIsLoading(true);
    setError(null);
    setLoadingStep("Searching document index and generating grounded answer with Gemini 2.5 Flash...");

    try {
      // Send question with selected language (or "auto" for server-side script detection)
      const askResult = await askQuestion(
        trimmed,
        selectedLanguage === "auto" ? "auto" : selectedLanguage
      );

      // If voice synthesis requested, synthesize speech for the answer
      if (autoPlaySpeech && askResult.answer) {
        setLoadingStep("Synthesizing spoken audio with Gemini 3.8 Flash TTS...");
        try {
          const ttsLang =
            selectedLanguage !== "auto"
              ? selectedLanguage
              : askResult.language.toLowerCase() === "tamil"
              ? "ta"
              : askResult.language.toLowerCase() === "hindi"
              ? "hi"
              : "en";
          const audioBlob = await synthesizeSpeech(askResult.answer, ttsLang);
          const base64Audio = await blobToBase64(audioBlob);

          const combinedResponse: VoiceAssistantResponse = {
            transcription: {
              text: trimmed,
              language: askResult.language,
              language_code: ttsLang,
              duration: 0,
              model: "user-text-input",
              device: "keyboard",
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

  // Handle Enter key submission
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey || !e.shiftKey) && e.key === "Enter") {
      e.preventDefault();
      handleTextSubmit();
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
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans">
      {/* SaaS Navigation Header */}
      <Header
        onOpenDocuments={() => setIsDocModalOpen(true)}
        refreshTrigger={refreshTrigger}
      />

      {/* Main Container */}
      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col gap-5">
        {/* Project Context Subtitle */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-1">
          <div>
            <h2 className="text-lg font-bold text-slate-900 tracking-tight">
              Multilingual Voice Assistant
            </h2>
            <p className="text-xs text-slate-500">
              Retrieval-Augmented Generation across English, Tamil, and Hindi grounded in your document repository
            </p>
          </div>
        </div>

        {/* Global Error Banner */}
        {error && (
          <div className="p-3 bg-red-50 border border-red-200 rounded-lg flex items-start gap-2.5 text-xs text-red-800 shadow-xs">
            <AlertCircle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
            <div className="flex-1">
              <span className="font-semibold">Query Processing Notice: </span>
              <span>{error}</span>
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
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs space-y-4">
          {/* Language Selector */}
          <LanguageSelector
            selectedLanguage={selectedLanguage}
            onChange={setSelectedLanguage}
            disabled={isLoading}
          />

          {/* Mode Switcher Tabs */}
          <div className="flex border-b border-slate-200">
            <button
              type="button"
              onClick={() => setActiveTab("voice")}
              className={`flex items-center gap-2 pb-2.5 px-3 text-xs font-semibold transition-colors border-b-2 -mb-px ${
                activeTab === "voice"
                  ? "border-slate-900 text-slate-900"
                  : "border-transparent text-slate-400 hover:text-slate-600"
              }`}
            >
              <Mic className="w-4 h-4" />
              <span>Voice Query</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("text")}
              className={`flex items-center gap-2 pb-2.5 px-3 text-xs font-semibold transition-colors border-b-2 -mb-px ${
                activeTab === "text"
                  ? "border-slate-900 text-slate-900"
                  : "border-transparent text-slate-400 hover:text-slate-600"
              }`}
            >
              <Keyboard className="w-4 h-4" />
              <span>Text Query</span>
            </button>
          </div>

          {/* Voice Query Mode */}
          {activeTab === "voice" && (
            <VoiceRecorderCard
              onSubmitAudio={handleVoiceSubmit}
              isLoading={isLoading}
              selectedLanguage={selectedLanguage}
            />
          )}

          {/* Text Query Mode */}
          {activeTab === "text" && (
            <form onSubmit={handleTextSubmit} className="space-y-3">
              <div className="relative">
                <textarea
                  value={textQuery}
                  onChange={(e) => setTextQuery(e.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder={
                    selectedLanguage === "ta"
                      ? "உங்கள் கேள்வியை இங்கே உள்ளிடவும்... (Press Enter to submit)"
                      : selectedLanguage === "hi"
                      ? "अपना प्रश्न यहाँ दर्ज करें... (Press Enter to submit)"
                      : "Type your question here... (e.g. What are the rules regarding student attendance? Press Enter to submit)"
                  }
                  rows={3}
                  disabled={isLoading}
                  className="w-full p-3.5 rounded-lg border border-slate-200 bg-slate-50/50 text-xs focus:outline-none focus:ring-1 focus:ring-slate-400 focus:bg-white transition-all resize-none"
                />
              </div>

              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 pt-1">
                <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={autoPlaySpeech}
                    onChange={(e) => setAutoPlaySpeech(e.target.checked)}
                    className="rounded border-slate-300 text-slate-900 focus:ring-slate-500"
                  />
                  <Volume2 className="w-3.5 h-3.5 text-slate-600" />
                  <span>Synthesize spoken response with Gemini TTS</span>
                </label>

                <button
                  type="submit"
                  disabled={!textQuery.trim() || isLoading}
                  className="w-full sm:w-auto flex items-center justify-center gap-2 px-4 py-2 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold rounded-lg shadow-xs transition-colors disabled:opacity-50 cursor-pointer"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>{isLoading ? "Querying..." : "Submit Question"}</span>
                </button>
              </div>
            </form>
          )}

          {/* Multilingual Sample Prompt Toolbar */}
          <div className="pt-2 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center gap-2">
            <span className="text-[11px] font-medium text-slate-400 shrink-0 flex items-center gap-1">
              <HelpCircle className="w-3.5 h-3.5" />
              <span>Sample queries:</span>
            </span>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_QUESTIONS.map((q, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleApplySample(q.text, q.lang)}
                  className="text-left text-xs px-2.5 py-1 rounded-md bg-slate-100 hover:bg-slate-200 text-slate-700 transition-colors border border-slate-200/80"
                >
                  <span className="font-mono text-[10px] text-slate-500 font-bold uppercase mr-1">
                    [{q.label}]
                  </span>
                  <span className="line-clamp-1">{q.text}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Results & Response Section */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5 text-slate-500" />
              <span>Assistant Response</span>
            </h3>
            {response && (
              <button
                type="button"
                onClick={() => setResponse(null)}
                className="text-xs text-slate-400 hover:text-slate-600 underline flex items-center gap-1"
              >
                <Trash2 className="w-3 h-3" />
                <span>Clear Response</span>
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

      {/* Enterprise SaaS Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-400 mt-auto">
        <p className="font-medium text-slate-500">
          Final Year Project • Multilingual Retrieval-Augmented Generation for Voice-Based Personal Assistance
        </p>
        <p className="mt-0.5 text-[11px] text-slate-400">
          Gemini 3.5 Transcribe STT • FAISS Multilingual Index • Gemini 2.5 Flash RAG • Gemini 3.8 Flash TTS
        </p>
      </footer>
    </div>
  );
}
