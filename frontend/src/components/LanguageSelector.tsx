"use client";

import React from "react";
import { Globe } from "lucide-react";
import { SupportedLanguage } from "../types";

interface LanguageSelectorProps {
  selectedLanguage: SupportedLanguage;
  onChange: (lang: SupportedLanguage) => void;
  disabled?: boolean;
}

const LANGUAGES: Array<{
  id: SupportedLanguage;
  name: string;
  nativeName: string;
  badge: string;
}> = [
  {
    id: "auto",
    name: "Auto Detect",
    nativeName: "Automatic",
    badge: "Auto",
  },
  {
    id: "en",
    name: "English",
    nativeName: "English",
    badge: "EN",
  },
  {
    id: "ta",
    name: "Tamil",
    nativeName: "தமிழ்",
    badge: "TA",
  },
  {
    id: "hi",
    name: "Hindi",
    nativeName: "हिन्दी",
    badge: "HI",
  },
];

export function LanguageSelector({
  selectedLanguage,
  onChange,
  disabled = false,
}: LanguageSelectorProps) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <label className="text-xs font-semibold text-slate-700 dark:text-slate-300 flex items-center gap-1.5 uppercase tracking-wider">
          <Globe className="w-3.5 h-3.5 text-blue-500" />
          <span>Speech & Response Language</span>
        </label>
        <span className="text-[11px] text-slate-400">
          Selected:{" "}
          <strong className="text-slate-700 dark:text-slate-200">
            {LANGUAGES.find((l) => l.id === selectedLanguage)?.name}
          </strong>
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {LANGUAGES.map((lang) => {
          const isSelected = selectedLanguage === lang.id;
          return (
            <button
              key={lang.id}
              type="button"
              disabled={disabled}
              onClick={() => onChange(lang.id)}
              className={`flex items-center justify-between p-2.5 rounded-xl border text-left transition-all ${
                isSelected
                  ? "bg-blue-50/80 dark:bg-blue-950/40 border-blue-500/80 shadow-sm shadow-blue-500/10 ring-2 ring-blue-500/20"
                  : "bg-white dark:bg-slate-800/80 border-slate-200 dark:border-slate-700/80 hover:border-slate-300 dark:hover:border-slate-600"
              } ${disabled ? "opacity-60 cursor-not-allowed" : "cursor-pointer"}`}
            >
              <div className="flex flex-col">
                <span
                  className={`text-xs font-semibold ${
                    isSelected
                      ? "text-blue-900 dark:text-blue-200"
                      : "text-slate-800 dark:text-slate-200"
                  }`}
                >
                  {lang.name}
                </span>
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  {lang.nativeName}
                </span>
              </div>
              <span
                className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded ${
                  isSelected
                    ? "bg-blue-500 text-white"
                    : "bg-slate-100 dark:bg-slate-700 text-slate-600 dark:text-slate-300"
                }`}
              >
                {lang.badge}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

