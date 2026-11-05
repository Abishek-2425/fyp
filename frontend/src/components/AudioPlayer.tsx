"use client";

import { useEffect, useRef, useState } from "react";
import { Download, Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";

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
  const [duration, setDuration] = useState(0);
  const [isMuted, setIsMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1.0);

  const resolvedSrc = audioSrc || (audioBase64 ? `data:audio/wav;base64,${audioBase64}` : null);

  useEffect(() => {
    if (resolvedSrc && audioRef.current && autoPlay) {
      audioRef.current.currentTime = 0;
      audioRef.current.play().then(() => setIsPlaying(true)).catch(() => {
        // Autoplay may be blocked by user-interaction policy
        setIsPlaying(false);
      });
    }
  }, [resolvedSrc, autoPlay]);

  const togglePlay = () => {
    if (!audioRef.current || !resolvedSrc) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current.play().then(() => setIsPlaying(true)).catch(() => {});
    }
  };

  const handleTimeUpdate = () => {
    if (audioRef.current) {
      setCurrentTime(audioRef.current.currentTime);
    }
  };

  const handleLoadedMetadata = () => {
    if (audioRef.current) {
      setDuration(audioRef.current.duration || 0);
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
    if (isNaN(sec)) return "0:00";
    const mins = Math.floor(sec / 60);
    const secs = Math.floor(sec % 60);
    return `${mins}:${secs < 10 ? "0" : ""}${secs}`;
  };

  if (!resolvedSrc) return null;

  return (
    <div className="bg-slate-900 text-slate-100 rounded-xl p-4 shadow-lg border border-slate-800">
      <audio
        ref={audioRef}
        src={resolvedSrc}
        onTimeUpdate={handleTimeUpdate}
        onLoadedMetadata={handleLoadedMetadata}
        onEnded={() => setIsPlaying(false)}
      />

      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse" />
          <h4 className="text-sm font-semibold text-slate-200">{title}</h4>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={cyclePlaybackRate}
            className="px-2 py-0.5 text-xs font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
            title="Cycle playback speed"
          >
            {playbackRate}x
          </button>
          <a
            href={resolvedSrc}
            download="assistant_speech_response.wav"
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
            title="Download synthesized audio (WAV)"
          >
            <Download className="w-4 h-4" />
          </a>
        </div>
      </div>

      {/* Progress slider */}
      <div className="flex items-center gap-3">
        <span className="text-xs font-mono text-slate-400 w-10">
          {formatTime(currentTime)}
        </span>
        <input
          type="range"
          min={0}
          max={duration || 100}
          value={currentTime}
          onChange={handleSeek}
          className="flex-1 h-1.5 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-emerald-500"
        />
        <span className="text-xs font-mono text-slate-400 w-10 text-right">
          {formatTime(duration)}
        </span>
      </div>

      {/* Control Buttons */}
      <div className="flex items-center justify-between mt-3 pt-2 border-t border-slate-800/80">
        <div className="flex items-center gap-2">
          <button
            onClick={handleRestart}
            className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition"
            title="Restart playback"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
          <button
            onClick={togglePlay}
            className="p-2 rounded-full bg-emerald-600 hover:bg-emerald-500 text-white shadow-md transition"
            title={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 fill-white" />}
          </button>
          <button
            onClick={toggleMute}
            className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-slate-200 transition"
            title={isMuted ? "Unmute" : "Mute"}
          >
            {isMuted ? <VolumeX className="w-4 h-4 text-red-400" /> : <Volume2 className="w-4 h-4" />}
          </button>
        </div>

        <span className="text-xs text-slate-500 font-mono">
          24 kHz • 16-bit PCM Mono
        </span>
      </div>
    </div>
  );
}
