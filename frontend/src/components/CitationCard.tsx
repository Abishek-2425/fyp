"use client";

import { FileText, MapPin, Sparkles } from "lucide-react";
import { SourceCitation } from "../types";

interface CitationCardProps {
  source?: SourceCitation;
  citation?: SourceCitation;
  index?: number;
  isVerified?: boolean;
  isHighlighted?: boolean;
  isActive?: boolean;
  onClick?: () => void;
}

export function CitationCard({
  source: sourceProp,
  citation,
  index,
  isVerified = true,
  isHighlighted = false,
  isActive = false,
  onClick,
}: CitationCardProps) {
  const source = sourceProp || citation;
  if (!source) return null;

  const matchPct = Math.min(100, Math.max(0, Math.round(source.similarity_score * 100)));
  const highlighted = isHighlighted || isActive;
  const sourceIndex = index !== undefined ? index : source.source_index;

  return (
    <div
      id={`source-${sourceIndex}`}
      onClick={onClick}
      className={`rounded-xl p-4 transition-all duration-300 border ${
        onClick ? "cursor-pointer" : ""
      } ${
        highlighted
          ? "bg-blue-50/80 dark:bg-blue-950/40 border-blue-500 shadow-md ring-2 ring-blue-400/50"
          : "bg-white dark:bg-slate-900 border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700 shadow-sm"
      }`}
    >
      <div className="flex items-start justify-between gap-2 mb-2">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center justify-center px-2 py-0.5 text-xs font-bold rounded-md ${
              isVerified
                ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-800"
                : "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300 border border-amber-300 dark:border-amber-800"
            }`}
          >
            Source {sourceIndex}
          </span>
          <span className="text-xs text-slate-500 dark:text-slate-400 flex items-center gap-1 font-medium truncate max-w-[180px]">
            <FileText className="w-3.5 h-3.5 text-slate-400" />
            {source.filename}
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-xs font-mono">
          <Sparkles className="w-3 h-3 text-indigo-500" />
          <span className="font-semibold text-slate-700 dark:text-slate-300">
            {matchPct}%
          </span>
          <span className="text-slate-400 text-[10px]">match</span>
        </div>
      </div>

      {/* Provenance Location (Pages or Paragraphs) */}
      {(source.page_numbers || source.paragraph_numbers) && (
        <div className="flex items-center gap-2 mb-2 text-[11px] text-slate-500 dark:text-slate-400">
          <MapPin className="w-3 h-3 text-slate-400" />
          {source.page_numbers && source.page_numbers.length > 0 && (
            <span>Page(s): {source.page_numbers.join(", ")}</span>
          )}
          {source.paragraph_numbers && source.paragraph_numbers.length > 0 && (
            <span>Paragraph(s): {source.paragraph_numbers.join(", ")}</span>
          )}
        </div>
      )}

      {/* Snippet text */}
      <blockquote className="text-xs text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-950/60 p-2.5 rounded-lg border border-slate-100 dark:border-slate-800/80 italic line-clamp-3 leading-relaxed">
        &ldquo;{source.snippet}&rdquo;
      </blockquote>
    </div>
  );
}
