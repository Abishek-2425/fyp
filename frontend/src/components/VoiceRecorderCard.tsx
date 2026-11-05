"use client";

import React, { useRef } from "react";
import { Mic, MicOff, Square, Upload, Play, Pause, Trash2, Send, AlertCircle } from "lucide-react";
import { useAudioRecorder } from "../hooks/useAudioRecorder";

interface VoiceRecorderCardProps {
  onSubmitAudio: (audioBlob: Blob, filename?: string) => Promise<void>;
  isLoading: boolean;
  selectedLanguage: string;
}

export function VoiceRecorderCard({
  onSubmitAudio,
  isLoading,
  selectedLanguage,
}: VoiceRecorderCardProps) {
  const {
    isRecording,
    recordingTime,
    audioBlob,
    audioUrl,
    volumeLevel,
    error,
    startRecording,
    stopRecording,
    clearAudio,
    loadAudioFile,
  } = useAudioRecorder();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const previewAudioRef = useRef<HTMLAudioElement>(null);
  const [isPreviewPlaying, setIsPreviewPlaying] = React.useState(false);

  // Format seconds to MM:SS
  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
  };

  const togglePreviewPlay = () => {
    if (!previewAudioRef.current) return;
    if (isPreviewPlaying) {
      previewAudioRef.current.pause();
      setIsPreviewPlaying(false);
    } else {
      previewAudioRef.current.play();
      setIsPreviewPlaying(true);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files[0]) {
      loadAudioFile(files[0]);
    }
  };

  const handleSubmit = async () => {
    if (!audioBlob || isLoading) return;
    await onSubmitAudio(audioBlob, "user_voice_query.webm");
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-2xl p-6 shadow-sm">
      <div className="flex flex-col items-center justify-center gap-6">
        {/* Error notification */}
        {error && (
          <div className="w-full flex items-center gap-2 p-3 text-xs text-red-700 bg-red-50 dark:bg-red-950/40 dark:text-red-300 rounded-xl border border-red-200 dark:border-red-900/50">
            <AlertCircle className="w-4 h-4 shrink-0 text-red-500" />
            <span>{error}</span>
          </div>
        )}

        {/* Central Record Button / Visualization */}
        <div className="relative flex flex-col items-center justify-center">
          {/* Animated pulse wave when recording */}
          {isRecording && (
            <div
              className="absolute -inset-4 rounded-full bg-red-500/20 dark:bg-red-500/30 animate-ping pointer-events-none"
              style={{
                animationDuration: "1.8s",
                transform: `scale(${1 + volumeLevel / 150})`,
              }}
            />
          )}

          {/* Record button */}
          <button
            type="button"
            disabled={isLoading}
            onClick={isRecording ? stopRecording : startRecording}
            className={`relative z-10 w-24 h-24 rounded-full flex flex-col items-center justify-center transition-all duration-300 shadow-lg ${
              isRecording
                ? "bg-red-600 hover:bg-red-700 text-white shadow-red-500/40 scale-105"
                : audioBlob
                ? "bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 text-slate-700 dark:text-slate-300 border-2 border-dashed border-slate-300 dark:border-slate-700"
                : "bg-gradient-to-tr from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white shadow-blue-500/30 hover:scale-105"
            } ${isLoading ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}
          >
            {isRecording ? (
              <Square className="w-8 h-8 fill-current" />
            ) : audioBlob ? (
              <MicOff className="w-8 h-8 text-slate-500" />
            ) : (
              <Mic className="w-10 h-10" />
            )}
            <span className="text-[10px] font-semibold mt-1">
              {isRecording ? "Stop" : audioBlob ? "Re-record" : "Record"}
            </span>
          </button>
        </div>

        {/* Real-time Status and Timer */}
        <div className="flex flex-col items-center gap-1.5">
          {isRecording ? (
            <>
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-red-600 animate-pulse" />
                <span className="text-sm font-semibold text-red-600 dark:text-red-400">
                  Recording in progress...
                </span>
                <span className="font-mono text-sm font-bold text-slate-800 dark:text-slate-200">
                  {formatTime(recordingTime)}
                </span>
              </div>
              {/* Volume bar meter */}
              <div className="w-48 h-2 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden mt-1">
                <div
                  className="h-full bg-gradient-to-r from-emerald-500 via-amber-500 to-red-500 transition-all duration-75"
                  style={{ width: `${Math.min(100, volumeLevel * 1.5)}%` }}
                />
              </div>
            </>
          ) : audioBlob ? (
            <div className="text-xs text-slate-500 dark:text-slate-400">
              Audio ready • {formatTime(recordingTime || 0)} recorded
            </div>
          ) : (
            <div className="text-center">
              <p className="text-sm font-medium text-slate-700 dark:text-slate-300">
                Click the microphone to speak your question
              </p>
              <p className="text-xs text-slate-400 mt-0.5">
                Target language: <span className="font-semibold">{selectedLanguage.toUpperCase()}</span>
              </p>
            </div>
          )}
        </div>

        {/* Audio Preview Player (if audio recorded or uploaded) */}
        {audioUrl && !isRecording && (
          <div className="w-full max-w-md p-3.5 bg-slate-50 dark:bg-slate-800/60 rounded-xl border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-3">
            <audio
              ref={previewAudioRef}
              src={audioUrl}
              onEnded={() => setIsPreviewPlaying(false)}
              className="hidden"
            />
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={togglePreviewPlay}
                className="w-9 h-9 rounded-full bg-blue-600 text-white flex items-center justify-center hover:bg-blue-700 transition-colors shadow-sm"
              >
                {isPreviewPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
              </button>
              <div>
                <p className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                  Preview Recorded Query
                </p>
                <p className="text-[11px] text-slate-400">Ready to submit to Gemini</p>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={clearAudio}
                title="Discard audio"
                className="p-2 text-slate-400 hover:text-red-600 hover:bg-red-50 dark:hover:bg-red-950/40 rounded-lg transition-colors"
              >
                <Trash2 className="w-4 h-4" />
              </button>
              <button
                type="button"
                disabled={isLoading}
                onClick={handleSubmit}
                className="flex items-center gap-2 px-4 py-2 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white text-xs font-semibold rounded-lg shadow-md shadow-blue-500/20 transition-all disabled:opacity-50"
              >
                <Send className="w-3.5 h-3.5" />
                <span>{isLoading ? "Processing..." : "Ask Assistant"}</span>
              </button>
            </div>
          </div>
        )}

        {/* Audio File Upload Alternative */}
        {!isRecording && !audioBlob && (
          <div className="w-full pt-3 border-t border-slate-100 dark:border-slate-800 flex items-center justify-center gap-3">
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*,.wav,.mp3,.m4a,.webm,.ogg,.flac"
              className="hidden"
              onChange={handleFileInputChange}
            />
            <button
              type="button"
              disabled={isLoading}
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-2 text-xs font-medium text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 transition-colors py-1.5 px-3 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800/60"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Or upload an audio file (.wav, .mp3, .webm)</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

