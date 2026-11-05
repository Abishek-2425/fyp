"use client";

import React from "react";
import { FileText, MapPin } from "lucide-react";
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
      className={`rounded-lg p-3 transition-all duration-150 border text-left ${
        onClick ? "cursor-pointer" : ""
      } ${
        highlighted
          ? "bg-blue-50/70 border-blue-400 shadow-xs ring-1 ring-blue-400/40"
          : "bg-white border-slate-200 hover:border-slate-300 shadow-xs"
      }`}
    >
      <div className="flex items-start justify-between gap-2 mb-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className={`inline-flex items-center px-1.5 py-0.5 text-[10px] font-bold rounded ${
              isVerified
                ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                : "bg-amber-50 text-amber-800 border border-amber-200"
            }`}
          >
            Source {sourceIndex}
          </span>
          <span className="text-xs text-slate-700 font-medium truncate flex items-center gap-1">
            <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            <span className="truncate">{source.filename}</span>
          </span>
        </div>

        <div className="flex items-center gap-1 text-[11px] font-mono shrink-0">
          <span className="font-semibold text-slate-700">{matchPct}%</span>
          <span className="text-slate-400 text-[10px]">match</span>
        </div>
      </div>

      {/* Provenance Metadata */}
      {(source.page_numbers?.length || source.paragraph_numbers?.length) && (
        <div className="flex items-center gap-2 text-[10px] text-slate-500 mb-1.5">
          <MapPin className="w-3 h-3 text-slate-400 shrink-0" />
          <span>
            {source.page_numbers?.length ? `Page ${source.page_numbers.join(", ")}` : ""}
            {source.page_numbers?.length && source.paragraph_numbers?.length ? " • " : ""}
            {source.paragraph_numbers?.length ? `Para ${source.paragraph_numbers.join(", ")}` : ""}
          </span>
        </div>
      )}

      {/* Snippet text */}
      <p className="text-[11px] text-slate-600 line-clamp-3 leading-relaxed italic bg-slate-50/70 p-2 rounded border border-slate-100">
        &ldquo;{source.snippet}&rdquo;
      </p>
    </div>
  );
}
