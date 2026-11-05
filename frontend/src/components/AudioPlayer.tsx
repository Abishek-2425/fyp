"use client";

import React, { useEffect, useRef, useState } from "react";
import { Download, Pause, Play, RotateCcw, Volume2, VolumeX, AlertCircle } from "lucide-react";

interface AudioPlayerProps {
  audioSrc?: string | null;
  audioBase64?: string;
  sampleRate?: number;
  durationSeconds?: number;
  title?: string;
  autoPlay?: boolean;
}

export function AudioPlayer({
  audioSrc,
  audioBase64,
  sampleRate,
  durationSeconds,
  title = "Synthesized Voice Response",
  autoPlay = true,
}: AudioPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [isMuted, setIsMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [audioError, setAudioError] = useState<string | null>(null);

  const duration = mediaDuration || durationSeconds || 0;
  const resolvedSrc = audioSrc || (audioBase64 ? `data:audio/wav;base64,${audioBase64}` : null);

  useEffect(() => {
    if (resolvedSrc && audioRef.current && autoPlay) {
      audioRef.current.currentTime = 0;
      audioRef.current
        .play()
        .then(() => setIsPlaying(true))
        .catch(() => {
          // Autoplay may be restricted by browser policy until user interacts
          setIsPlaying(false);
        });
    }
  }, [resolvedSrc, autoPlay]);

  const togglePlay = () => {
    if (!audioRef.current || !resolvedSrc) return;
    setAudioError(null);
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current
        .play()
        .then(() => setIsPlaying(true))
        .catch(() => {
          setAudioError("Unable to play audio. Browser playback restricted.");
          setIsPlaying(false);
        });
    }
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
    }
  };

  const handleLoadedMetadata = () => {
    if (audioRef.current && audioRef.current.duration) {
      setMediaDuration(audioRef.current.duration);
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const time = parseFloat(e.target.value);
    setCurrentTime(time);
    if (audioRef.current) {
      audioRef.current.currentTime = time;
    }
  };

  const toggleMute = () => {
    if (audioRef.current) {
      audioRef.current.muted = !isMuted;
      setIsMuted(!isMuted);
    }
  };

  const cyclePlaybackRate = () => {
    const rates = [0.8, 1.0, 1.25];
    const nextIdx = (rates.indexOf(playbackRate) + 1) % rates.length;
    const nextRate = rates[nextIdx];
    setPlaybackRate(nextRate);
    if (audioRef.current) {
      audioRef.current.playbackRate = nextRate;
    }
  };

  const handleRestart = () => {
    if (audioRef.current) {
      audioRef.current.currentTime = 0;
      setCurrentTime(0);
      if (!isPlaying) {
        audioRef.current.play().then(() => setIsPlaying(true)).catch(() => {});
      }
    }
  };

  const formatTime = (sec: number) => {
    if (isNaN(sec) || sec < 0) return "0:00";
    const mins = Math.floor(sec / 60);
    const secs = Math.floor(sec % 60);
    return `${mins}:${secs < 10 ? "0" : ""}${secs}`;
  };

  if (!resolvedSrc) return null;

  return (
    <div className="bg-slate-900 text-slate-100 rounded-xl p-4 shadow-sm border border-slate-800">
      <audio
        ref={audioRef}
        src={resolvedSrc}
        onTimeUpdate={handleTimeUpdate}
        onLoadedMetadata={handleLoadedMetadata}
        onEnded={() => setIsPlaying(false)}
        onError={() => setAudioError("Audio playback error. Invalid WAV stream.")}
      />

      {audioError && (
        <div className="mb-2 text-xs text-red-400 flex items-center gap-1.5">
          <AlertCircle className="w-3.5 h-3.5 shrink-0" />
          <span>{audioError}</span>
        </div>
      )}

      {/* Top Header */}
      <div className="flex items-center justify-between mb-2.5">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-400" />
          <h4 className="text-xs font-semibold text-slate-200 tracking-wide">{title}</h4>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={cyclePlaybackRate}
            className="px-2 py-0.5 text-[11px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors"
            title="Adjust playback speed"
          >
            {playbackRate}x
          </button>
          <a
            href={resolvedSrc}
            download="assistant_speech_response.wav"
            className="p-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors"
            title="Download WAV audio"
          >
            <Download className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {/* Scrub Bar */}
      <div className="flex items-center gap-2.5">
        <span className="text-[11px] font-mono text-slate-400 w-9 text-left">
          {formatTime(currentTime)}
        </span>
        <input
          type="range"
          min={0}
          max={duration || 100}
          value={currentTime}
          onChange={handleSeek}
          className="flex-1 h-1.5 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
        />
        <span className="text-[11px] font-mono text-slate-400 w-9 text-right">
          {formatTime(duration)}
        </span>
      </div>

      {/* Control Buttons */}
      <div className="flex items-center justify-between mt-2.5 pt-2 border-t border-slate-800">
        <div className="flex items-center gap-1.5">
          <button
            onClick={handleRestart}
            className="p-1.5 rounded-md hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors"
            title="Restart playback"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={togglePlay}
            className="p-1.5 rounded-full bg-blue-600 hover:bg-blue-500 text-white transition-colors"
            title={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 fill-white ml-0.5" />}
          </button>
          <button
            onClick={toggleMute}
            className="p-1.5 rounded-md hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition-colors"
            title={isMuted ? "Unmute" : "Mute"}
          >
            {isMuted ? <VolumeX className="w-3.5 h-3.5 text-red-400" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
        </div>

        <span className="text-[11px] text-slate-400 font-mono">
          {sampleRate ? `${Math.round(sampleRate / 1000)} kHz` : "24 kHz"} • 16-bit PCM WAV
        </span>
      </div>
    </div>
  );
}
