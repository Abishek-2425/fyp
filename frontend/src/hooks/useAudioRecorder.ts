"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export interface AudioRecorderState {
  isRecording: boolean;
  recordingTime: number;
  audioBlob: Blob | null;
  audioUrl: string | null;
  mimeType: string;
  extension: string;
  volume: number;
  error: string | null;
}

export function useAudioRecorder() {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [mimeType, setMimeType] = useState<string>("audio/webm");
  const [extension, setExtension] = useState<string>(".webm");
  const [volume, setVolume] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const timerRef = useRef<NodeJS.Timeout | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Clean up URL object on unmount
  useEffect(() => {
    return () => {
      if (audioUrl) {
        URL.revokeObjectURL(audioUrl);
      }
      if (timerRef.current) clearInterval(timerRef.current);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (audioContextRef.current && audioContextRef.current.state !== "closed") {
        audioContextRef.current.close().catch(() => {});
      }
    };
  }, [audioUrl]);

  const getSupportedMimeType = (): { mimeType: string; extension: string } => {
    if (typeof window === "undefined" || !window.MediaRecorder) {
      return { mimeType: "audio/webm", extension: ".webm" };
    }

    const candidates = [
      { mime: "audio/webm;codecs=opus", ext: ".webm" },
      { mime: "audio/webm", ext: ".webm" },
      { mime: "audio/ogg;codecs=opus", ext: ".ogg" },
      { mime: "audio/mp4", ext: ".m4a" },
      { mime: "audio/wav", ext: ".wav" },
    ];

    for (const cand of candidates) {
      if (MediaRecorder.isTypeSupported(cand.mime)) {
        return { mimeType: cand.mime, extension: cand.ext };
      }
    }

    return { mimeType: "", extension: ".webm" };
  };

  const startRecording = useCallback(async () => {
    setError(null);
    setAudioBlob(null);
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
      setAudioUrl(null);
    }
    setRecordingTime(0);

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Audio recording is not supported in this browser.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      streamRef.current = stream;

      // Audio volume analyzer
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const audioCtx = new AudioCtx();
        audioContextRef.current = audioCtx;
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);
        analyserRef.current = analyser;

        const dataArray = new Uint8Array(analyser.frequencyBinCount);
        const updateVolume = () => {
          if (!analyserRef.current) return;
          analyserRef.current.getByteFrequencyData(dataArray);
          let sum = 0;
          for (let i = 0; i < dataArray.length; i++) {
            sum += dataArray[i];
          }
          const avg = sum / dataArray.length;
          setVolume(Math.min(100, Math.round((avg / 128) * 100)));
          animFrameRef.current = requestAnimationFrame(updateVolume);
        };
        updateVolume();
      } catch {
        // Volume metering is non-critical
      }

      const supported = getSupportedMimeType();
      setMimeType(supported.mimeType);
      setExtension(supported.extension);

      const options: MediaRecorderOptions = {};
      if (supported.mimeType) {
        options.mimeType = supported.mimeType;
      }

      const mediaRecorder = new MediaRecorder(stream, options);
      mediaRecorderRef.current = mediaRecorder;
      const chunks: Blob[] = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunks.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const actualMime = mediaRecorder.mimeType || supported.mimeType || "audio/webm";
        const finalBlob = new Blob(chunks, { type: actualMime });
        setAudioBlob(finalBlob);
        const url = URL.createObjectURL(finalBlob);
        setAudioUrl(url);

        // Stop all tracks on media stream
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((track) => track.stop());
          streamRef.current = null;
        }

        if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
        setVolume(0);
      };

      mediaRecorder.start(250); // collect 250ms chunks
      setIsRecording(true);

      timerRef.current = setInterval(() => {
        setRecordingTime((prev) => prev + 1);
      }, 1000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to access microphone.";
      setError(msg);
      setIsRecording(false);
    }
  }, [audioUrl]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, [isRecording]);

  const cancelRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setAudioBlob(null);
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
      setAudioUrl(null);
    }
    setRecordingTime(0);
    setVolume(0);
  }, [isRecording, audioUrl]);

  const setManualAudioFile = useCallback((blob: Blob, ext: string = ".wav") => {
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
    }
    setAudioBlob(blob);
    setAudioUrl(URL.createObjectURL(blob));
    setExtension(ext);
    setError(null);
  }, [audioUrl]);

  const loadAudioFile = useCallback((file: File) => {
    const ext = file.name.substring(file.name.lastIndexOf(".")).toLowerCase() || ".wav";
    setManualAudioFile(file, ext);
  }, [setManualAudioFile]);

  return {
    isRecording,
    recordingTime,
    audioBlob,
    audioUrl,
    mimeType,
    extension,
    volume,
    volumeLevel: volume,
    error,
    startRecording,
    stopRecording,
    cancelRecording,
    clearAudio: cancelRecording,
    setManualAudioFile,
    loadAudioFile,
  };
}
