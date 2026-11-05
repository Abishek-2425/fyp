"use client";

import React, { useEffect, useState } from "react";
import { Database, Activity, Cpu, Layers } from "lucide-react";
import { checkBackendHealth, getIndexStatus } from "../lib/api";
import { IndexStatusResponse } from "../types";

interface HeaderProps {
  onOpenDocuments: () => void;
  refreshTrigger?: number;
}

export function Header({ onOpenDocuments, refreshTrigger }: HeaderProps) {
  const [isBackendHealthy, setIsBackendHealthy] = useState<boolean | null>(null);
  const [indexStats, setIndexStats] = useState<IndexStatusResponse | null>(null);
  const [checking, setChecking] = useState(false);

  const checkStatus = async () => {
    setChecking(true);
    try {
      const res = await checkBackendHealth();
      const healthy = res && res.status === "healthy";
      setIsBackendHealthy(healthy);
      if (healthy) {
        const stats = await getIndexStatus();
        setIndexStats(stats);
      } else {
        setIndexStats(null);
      }
    } catch {
      setIsBackendHealthy(false);
      setIndexStats(null);
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    checkStatus();
    const interval = setInterval(checkStatus, 30000); // 30s poll
    return () => clearInterval(interval);
  }, [refreshTrigger]);

  return (
    <header className="border-b border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur sticky top-0 z-30 transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-col md:flex-row items-center justify-between gap-4">
        {/* Project Branding */}
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-blue-600 via-indigo-600 to-violet-600 flex items-center justify-center text-white shadow-md shadow-blue-500/20">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
                Multilingual Voice RAG
              </h1>
              <span className="text-[10px] uppercase font-bold tracking-widest px-2 py-0.5 rounded-full bg-blue-100 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300 border border-blue-200 dark:border-blue-800">
                FYP Gemini
              </span>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Personal Voice Assistant • English • தமிழ் • हिन्दी
            </p>
          </div>
        </div>

        {/* Model Pipeline Badges */}
        <div className="hidden lg:flex items-center gap-2 text-[11px] font-medium text-slate-600 dark:text-slate-300">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
            <Cpu className="w-3.5 h-3.5 text-blue-500" />
            <span className="text-slate-400 dark:text-slate-500">STT:</span>
            <span className="font-mono font-semibold">gemini-3.5-transcribe</span>
          </div>
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
            <Cpu className="w-3.5 h-3.5 text-purple-500" />
            <span className="text-slate-400 dark:text-slate-500">RAG:</span>
            <span className="font-mono font-semibold">gemini-2.5-flash</span>
          </div>
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
            <Cpu className="w-3.5 h-3.5 text-emerald-500" />
            <span className="text-slate-400 dark:text-slate-500">TTS:</span>
            <span className="font-mono font-semibold">gemini-3.8-flash-tts</span>
          </div>
        </div>

        {/* Status indicator & Document Manager button */}
        <div className="flex items-center gap-3">
          {/* Health Pill */}
          <button
            onClick={checkStatus}
            disabled={checking}
            title="Click to recheck backend status"
            className="flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border transition-colors bg-white dark:bg-slate-800 shadow-sm border-slate-200 dark:border-slate-700 hover:border-slate-300 dark:hover:border-slate-600"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isBackendHealthy === null
                  ? "bg-amber-400 animate-pulse"
                  : isBackendHealthy
                  ? "bg-emerald-500"
                  : "bg-red-500"
              }`}
            />
            <span className="text-slate-700 dark:text-slate-200">
              {isBackendHealthy === null
                ? "Connecting..."
                : isBackendHealthy
                ? "Backend Online"
                : "Backend Offline"}
            </span>
            {isBackendHealthy && indexStats && indexStats.total_chunks !== undefined && (
              <span className="text-slate-400 text-[10px] pl-1 border-l border-slate-200 dark:border-slate-700">
                {indexStats.total_chunks} chunks
              </span>
            )}
          </button>

          {/* Document Knowledge Base Trigger */}
          <button
            onClick={onOpenDocuments}
            className="flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold text-white bg-slate-900 dark:bg-blue-600 hover:bg-slate-800 dark:hover:bg-blue-500 transition-colors shadow-sm"
          >
            <Database className="w-3.5 h-3.5" />
            <span>Knowledge Base</span>
          </button>
        </div>
      </div>
    </header>
  );
}
