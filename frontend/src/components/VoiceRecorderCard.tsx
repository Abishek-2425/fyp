"use client";

import React, { useRef, useState } from "react";
import {
  Mic,
  Square,
  Upload,
  Play,
  Pause,
  Trash2,
  Send,
  AlertCircle,
  CheckCircle2,
  X,
} from "lucide-react";
import { useAudioRecorder } from "../hooks/useAudioRecorder";

interface VoiceRecorderCardProps {
  onSubmitAudio: (audioBlob: Blob, filename?: string) => Promise<void>;
  isLoading: boolean;
  selectedLanguage: string;
}

const MAX_FILE_SIZE_MB = 25;
const ALLOWED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"];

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
    extension,
    mimeType,
    volumeLevel,
    error: recorderError,
    startRecording,
    stopRecording,
    clearAudio,
    loadAudioFile,
  } = useAudioRecorder();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const previewAudioRef = useRef<HTMLAudioElement>(null);
  const [isPreviewPlaying, setIsPreviewPlaying] = useState(false);
  const [fileValidationError, setFileValidationError] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [uploadedFileSize, setUploadedFileSize] = useState<number | null>(null);

  // Format seconds to MM:SS
  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
  };

  const formatFileSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const togglePreviewPlay = () => {
    if (!previewAudioRef.current) return;
    if (isPreviewPlaying) {
      previewAudioRef.current.pause();
      setIsPreviewPlaying(false);
    } else {
      previewAudioRef.current.play().then(() => setIsPreviewPlaying(true)).catch(() => {});
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setFileValidationError(null);
    const files = e.target.files;
    if (!files || files.length === 0) return;

    const file = files[0];
    const fileExt = file.name.substring(file.name.lastIndexOf(".")).toLowerCase();

    // Validate extension
    if (!ALLOWED_AUDIO_EXTENSIONS.includes(fileExt)) {
      setFileValidationError(
        `Unsupported audio format '${fileExt}'. Please select a valid audio file (${ALLOWED_AUDIO_EXTENSIONS.join(", ")}).`
      );
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    // Validate size (25MB limit)
    if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
      setFileValidationError(
        `Audio file size (${formatFileSize(file.size)}) exceeds the maximum allowed limit of ${MAX_FILE_SIZE_MB} MB.`
      );
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    if (file.size === 0) {
      setFileValidationError("The selected audio file is empty (0 bytes). Please select a valid recording.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setUploadedFileName(file.name);
    setUploadedFileSize(file.size);
    loadAudioFile(file);
  };

  const handleClear = () => {
    clearAudio();
    setUploadedFileName(null);
    setUploadedFileSize(null);
    setFileValidationError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    if (previewAudioRef.current) {
      previewAudioRef.current.pause();
      setIsPreviewPlaying(false);
    }
  };

  const handleSubmit = async () => {
    if (!audioBlob || isLoading) return;
    const cleanExt = extension.startsWith(".") ? extension : `.${extension}`;
    const filenameToSend = uploadedFileName || `user_voice_query${cleanExt}`;
    await onSubmitAudio(audioBlob, filenameToSend);
  };

  const activeError = fileValidationError || recorderError;

  return (
    <div className="bg-slate-50/70 border border-slate-200/90 rounded-xl p-5 transition-all">
      <div className="flex flex-col items-center justify-center gap-5">
        {/* Error notification */}
        {activeError && (
          <div className="w-full flex items-start gap-2.5 p-3 text-xs text-red-700 bg-red-50 rounded-lg border border-red-200">
            <AlertCircle className="w-4 h-4 shrink-0 text-red-500 mt-0.5" />
            <div className="flex-1">
              <span className="font-semibold">Audio Capture Alert: </span>
              <span>{activeError}</span>
            </div>
            <button
              onClick={() => setFileValidationError(null)}
              className="text-slate-400 hover:text-slate-600"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Central Audio Action Area */}
        <div className="w-full flex flex-col items-center justify-center py-2">
          {/* Record Button */}
          <div className="relative flex flex-col items-center justify-center">
            {isRecording && (
              <div
                className="absolute -inset-3 rounded-full bg-red-500/15 animate-ping pointer-events-none"
                style={{
                  transform: `scale(${1 + volumeLevel / 120})`,
                }}
              />
            )}

            <button
              type="button"
              disabled={isLoading}
              onClick={isRecording ? stopRecording : startRecording}
              className={`relative z-10 w-20 h-20 rounded-full flex flex-col items-center justify-center transition-all duration-200 shadow-sm ${
                isRecording
                  ? "bg-red-600 hover:bg-red-700 text-white shadow-red-500/30 scale-105"
                  : audioBlob
                  ? "bg-white hover:bg-slate-100 text-slate-700 border border-slate-300"
                  : "bg-slate-900 hover:bg-slate-800 text-white shadow-slate-900/10 hover:scale-102"
              } ${isLoading ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}
            >
              {isRecording ? (
                <Square className="w-6 h-6 fill-current" />
              ) : audioBlob ? (
                <Mic className="w-7 h-7 text-slate-600" />
              ) : (
                <Mic className="w-8 h-8 text-white" />
              )}
              <span className="text-[10px] font-semibold mt-1">
                {isRecording ? "Stop" : audioBlob ? "Re-record" : "Record"}
              </span>
            </button>
          </div>

          {/* Status & Timing */}
          <div className="mt-3 flex flex-col items-center gap-1.5">
            {isRecording ? (
              <>
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-red-600 animate-pulse" />
                  <span className="text-xs font-semibold text-red-600">
                    Recording audio...
                  </span>
                  <span className="font-mono text-xs font-bold text-slate-800">
                    {formatTime(recordingTime)}
                  </span>
                </div>

                {/* Volume bar meter */}
                <div className="w-44 h-1.5 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-slate-800 transition-all duration-75"
                    style={{ width: `${Math.min(100, volumeLevel * 1.6)}%` }}
                  />
                </div>
              </>
            ) : audioBlob ? (
              <div className="text-xs text-slate-600 flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                <span>
                  Audio ready • {uploadedFileName ? uploadedFileName : `Recorded (${formatTime(recordingTime)})`}
                </span>
                <span className="font-mono text-[11px] text-slate-400">
                  [{uploadedFileName ? extension.toUpperCase() : (mimeType ? mimeType.split(";")[0] : "audio/webm")}]
                </span>
              </div>
            ) : (
              <div className="text-center">
                <p className="text-xs font-medium text-slate-700">
                  Click the microphone to speak, or upload an audio file below
                </p>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  Target Language: <span className="font-semibold text-slate-600">{selectedLanguage.toUpperCase()}</span>
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Audio Preview & Submit Controls (if audio is ready) */}
        {audioUrl && !isRecording && (
          <div className="w-full max-w-lg p-3 bg-white rounded-xl border border-slate-200 shadow-xs flex flex-col sm:flex-row items-center justify-between gap-3">
            <audio
              ref={previewAudioRef}
              src={audioUrl}
              onEnded={() => setIsPreviewPlaying(false)}
              className="hidden"
            />
            <div className="flex items-center gap-3 w-full sm:w-auto">
              <button
                type="button"
                onClick={togglePreviewPlay}
                className="w-8 h-8 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-800 flex items-center justify-center transition-colors shrink-0"
              >
                {isPreviewPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
              </button>
              <div className="truncate">
                <p className="text-xs font-semibold text-slate-800 truncate">
                  {uploadedFileName || "Recorded Voice Query"}
                </p>
                <p className="text-[11px] text-slate-400">
                  {uploadedFileSize ? formatFileSize(uploadedFileSize) : `${formatTime(recordingTime)} audio preview`}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 w-full sm:w-auto justify-end">
              <button
                type="button"
                onClick={handleClear}
                title="Discard audio"
                className="p-1.5 text-slate-400 hover:text-red-600 hover:bg-red-50 rounded-lg transition-colors"
              >
                <Trash2 className="w-4 h-4" />
              </button>
              <button
                type="button"
                disabled={isLoading}
                onClick={handleSubmit}
                className="flex items-center gap-2 px-4 py-2 bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold rounded-lg shadow-xs transition-all disabled:opacity-50 cursor-pointer"
              >
                <Send className="w-3.5 h-3.5" />
                <span>{isLoading ? "Processing..." : "Ask Assistant"}</span>
              </button>
            </div>
          </div>
        )}

        {/* Audio File Upload Alternative */}
        {!isRecording && !audioBlob && (
          <div className="w-full pt-3 border-t border-slate-200/80 flex items-center justify-center">
            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,.m4a,.webm,.ogg,.flac,audio/*"
              className="hidden"
              onChange={handleFileInputChange}
            />
            <button
              type="button"
              disabled={isLoading}
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-2 text-xs font-medium text-slate-600 hover:text-slate-900 transition-colors py-1.5 px-3 rounded-lg hover:bg-white border border-transparent hover:border-slate-200"
            >
              <Upload className="w-3.5 h-3.5 text-slate-500" />
              <span>Or upload an audio file (.wav, .mp3, .m4a, .webm)</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
