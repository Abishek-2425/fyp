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
    <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2.5 pb-2 border-b border-slate-100">
      <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-700">
        <Globe className="w-3.5 h-3.5 text-slate-500" />
        <span>Language Mode</span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 w-full sm:w-auto">
        {LANGUAGES.map((lang) => {
          const isSelected = selectedLanguage === lang.id;
          return (
            <button
              key={lang.id}
              type="button"
              disabled={disabled}
              onClick={() => onChange(lang.id)}
              className={`flex items-center justify-between gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium transition-all ${
                isSelected
                  ? "bg-slate-900 text-white border-slate-900 shadow-xs"
                  : "bg-white text-slate-700 border-slate-200 hover:border-slate-300 hover:bg-slate-50"
              } ${disabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}
            >
              <div className="flex items-center gap-1.5">
                <span>{lang.name}</span>
                <span
                  className={`text-[10px] ${
                    isSelected ? "text-slate-300" : "text-slate-400"
                  }`}
                >
                  ({lang.nativeName})
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
