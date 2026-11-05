"use client";

import React, { useEffect, useState } from "react";
import { Database, RefreshCw, Bot, Loader2 } from "lucide-react";
import { checkBackendHealth, getIndexStatus } from "../lib/api";
import { IndexStatusResponse } from "../types";

interface HeaderProps {
  onOpenDocuments: () => void;
  refreshTrigger?: number;
}

type ConnectionState = "connecting" | "connected" | "disconnected";

export function Header({ onOpenDocuments, refreshTrigger }: HeaderProps) {
  const [connectionState, setConnectionState] = useState<ConnectionState>("connecting");
  const [indexStats, setIndexStats] = useState<IndexStatusResponse | null>(null);
  const [checking, setChecking] = useState(false);
  const [backendUrl, setBackendUrl] = useState<string>("");

  const performCheck = async () => {
    setChecking(true);
    try {
      const res = await checkBackendHealth();
      if (res && res.status === "healthy") {
        setConnectionState("connected");
        setBackendUrl(res.url);
        try {
          const stats = await getIndexStatus();
          setIndexStats(stats);
        } catch {
          // Index status non-critical
        }
      } else {
        setConnectionState("disconnected");
        setIndexStats(null);
      }
    } catch {
      setConnectionState("disconnected");
      setIndexStats(null);
    } finally {
      setChecking(false);
    }
  };

  const handleManualRefresh = () => {
    setConnectionState("connecting");
    performCheck();
  };

  useEffect(() => {
    let isMounted = true;

    const run = async () => {
      try {
        const res = await checkBackendHealth();
        if (!isMounted) return;
        if (res && res.status === "healthy") {
          setConnectionState("connected");
          setBackendUrl(res.url);
          try {
            const stats = await getIndexStatus();
            if (isMounted) setIndexStats(stats);
          } catch {
            // ignore
          }
        } else {
          setConnectionState("disconnected");
          setIndexStats(null);
        }
      } catch {
        if (isMounted) {
          setConnectionState("disconnected");
          setIndexStats(null);
        }
      }
    };

    run();
    const interval = setInterval(run, 25000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, [refreshTrigger]);

  return (
    <header className="border-b border-slate-200 bg-white/95 backdrop-blur-sm sticky top-0 z-30 transition-all">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3 flex flex-col md:flex-row items-center justify-between gap-3">
        {/* Product Identity */}
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-slate-900 flex items-center justify-center text-white shadow-sm">
            <Bot className="w-5 h-5 text-blue-400" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-semibold text-slate-900 tracking-tight">
                Multilingual Voice RAG Assistant
              </h1>
              <span className="text-[10px] font-medium tracking-wide px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
                FYP
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Personal Voice Assistant • English • தமிழ் • हिन्दी
            </p>
          </div>
        </div>

        {/* Model Telemetry Indicators */}
        <div className="hidden xl:flex items-center gap-2 text-[11px] text-slate-600 font-mono">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-50 border border-slate-200">
            <span className="text-slate-400 font-sans text-[10px]">STT</span>
            <span className="font-semibold text-slate-800">gemini-3.5-transcribe</span>
          </div>
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-50 border border-slate-200">
            <span className="text-slate-400 font-sans text-[10px]">RAG</span>
            <span className="font-semibold text-slate-800">gemini-2.5-flash</span>
          </div>
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-50 border border-slate-200">
            <span className="text-slate-400 font-sans text-[10px]">TTS</span>
            <span className="font-semibold text-slate-800">gemini-3.8-flash-tts</span>
          </div>
        </div>

        {/* Status Pill & Action Buttons */}
        <div className="flex items-center gap-2.5">
          {/* Health Status Indicator */}
          <div className="flex items-center">
            <button
              onClick={handleManualRefresh}
              disabled={checking}
              title={`Click to recheck status ${backendUrl ? `(${backendUrl})` : ""}`}
              className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                connectionState === "connected"
                  ? "bg-emerald-50 text-emerald-800 border-emerald-200 hover:bg-emerald-100/60"
                  : connectionState === "connecting"
                  ? "bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100/60"
                  : "bg-red-50 text-red-800 border-red-200 hover:bg-red-100/60"
              }`}
            >
              {connectionState === "connecting" ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 text-amber-600 animate-spin" />
                  <span>Connecting...</span>
                </>
              ) : connectionState === "connected" ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  <span>Connected</span>
                  {indexStats?.total_chunks !== undefined && (
                    <span className="text-emerald-700/80 text-[11px] pl-1 border-l border-emerald-300">
                      {indexStats.total_chunks} chunks
                    </span>
                  )}
                </>
              ) : (
                <>
                  <span className="h-2 w-2 rounded-full bg-red-500" />
                  <span>Disconnected</span>
                  <RefreshCw className="w-3 h-3 text-red-500 ml-1 hover:rotate-180 transition-transform" />
                </>
              )}
            </button>
          </div>

          {/* Knowledge Base Modal Trigger */}
          <button
            onClick={onOpenDocuments}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 hover:text-slate-900 transition-colors shadow-xs"
          >
            <Database className="w-3.5 h-3.5 text-slate-500" />
            <span>Knowledge Base</span>
          </button>
        </div>
      </div>
    </header>
  );
}
