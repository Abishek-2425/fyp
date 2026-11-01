"""Document chunking module for Multilingual RAG."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

SENTENCE_TERMINATORS = (".", "!", "?", "\u0964", "\u0965")
CLOSING_PUNCTUATION = ('"', "'", "”", "’", ")", "]", "}", "»")


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration settings for document chunking."""

    chunk_size: int = 180
    chunk_overlap: int = 35
    min_chunk_size: int = 10
    snap_to_sentences: bool = True
    sentence_tolerance: int = 35

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(
                f"chunk_overlap must be non-negative, got {self.chunk_overlap}"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly smaller "
                f"than chunk_size ({self.chunk_size})"
            )
        if self.min_chunk_size < 0:
            raise ValueError(
                f"min_chunk_size must be non-negative, got {self.min_chunk_size}"
            )


@dataclass
class WordToken:
    """An annotated word token carrying source provenance metadata."""

    text: str
    section_index: int
    section_meta: Dict[str, Any]
    ends_sentence: bool


@dataclass
class DocumentChunk:
    """A structured text chunk with complete provenance metadata."""

    chunk_id: str
    chunk_index: int
    text: str
    word_count: int
    character_count: int
    document_id: str
    filename: str
    file_type: str
    source_sections: List[Dict[str, Any]]
    page_numbers: Optional[List[int]] = None
    paragraph_numbers: Optional[List[int]] = None
    table_references: Optional[List[Dict[str, int]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk into a JSON-serializable dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "word_count": self.word_count,
            "character_count": self.character_count,
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "source_sections": self.source_sections,
            "page_numbers": self.page_numbers,
            "paragraph_numbers": self.paragraph_numbers,
            "table_references": self.table_references,
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serialize chunk to a JSON string preserving Unicode text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentChunk":
        """Reconstruct a DocumentChunk from a dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            chunk_index=data["chunk_index"],
            text=data["text"],
            word_count=data["word_count"],
            character_count=data["character_count"],
            document_id=data["document_id"],
            filename=data["filename"],
            file_type=data["file_type"],
            source_sections=data.get("source_sections", []),
            page_numbers=data.get("page_numbers"),
            paragraph_numbers=data.get("paragraph_numbers"),
            table_references=data.get("table_references"),
        )


def is_sentence_terminator(word: str) -> bool:
    """Check if a word ends a sentence across English, Tamil, and Hindi."""
    stripped = word.strip()
    if not stripped:
        return False

    while stripped and stripped[-1] in CLOSING_PUNCTUATION:
        stripped = stripped[:-1]

    if not stripped:
        return False

    if re.match(r"^\d+\.\d+$", stripped):
        return False

    return stripped.endswith(SENTENCE_TERMINATORS)


def tokenize_sections(sections: List[Dict[str, Any]]) -> List[WordToken]:
    """Tokenize sections into words while preserving source section metadata."""
    tokens: List[WordToken] = []
    for sec_idx, section in enumerate(sections):
        sec_text = section.get("text", "")
        if not sec_text or not sec_text.strip():
            continue

        sec_meta = {k: v for k, v in section.items() if k != "text"}
        words = sec_text.split()
        for word in words:
            ends = is_sentence_terminator(word)
            tokens.append(
                WordToken(
                    text=word,
                    section_index=sec_idx,
                    section_meta=sec_meta,
                    ends_sentence=ends,
                )
            )
    return tokens


def _build_chunk(
    tokens: List[WordToken],
    chunk_index: int,
    document_id: str,
    filename: str,
    file_type: str,
) -> DocumentChunk:
    """Build a DocumentChunk with derived provenance metadata."""
    chunk_text = " ".join(t.text for t in tokens)
    word_count = len(tokens)
    character_count = len(chunk_text)
    chunk_id = f"{document_id}_chunk_{chunk_index:04d}"

    seen_sections: List[Dict[str, Any]] = []
    for t in tokens:
        if t.section_meta and t.section_meta not in seen_sections:
            seen_sections.append(t.section_meta)

    pages = sorted(list({s["page"] for s in seen_sections if "page" in s}))
    page_numbers = pages if pages else None

    paras = sorted(list({s["paragraph"] for s in seen_sections if "paragraph" in s}))
    paragraph_numbers = paras if paras else None

    tables = [
        {"table": s["table"], "row": s["row"]}
        for s in seen_sections
        if "table" in s and "row" in s
    ]
    table_references = tables if tables else None

    return DocumentChunk(
        chunk_id=chunk_id,
        chunk_index=chunk_index,
        text=chunk_text,
        word_count=word_count,
        character_count=character_count,
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        source_sections=seen_sections,
        page_numbers=page_numbers,
        paragraph_numbers=paragraph_numbers,
        table_references=table_references,
    )


def chunk_tokens(
    tokens: List[WordToken],
    document_id: str = "doc_0",
    filename: str = "document",
    file_type: str = "",
    config: Optional[ChunkingConfig] = None,
) -> List[DocumentChunk]:
    """Segment a stream of tokens into overlapping chunks with guaranteed termination."""
    if config is None:
        config = ChunkingConfig()

    n = len(tokens)
    if n == 0:
        return []

    if n <= config.chunk_size:
        return [
            _build_chunk(
                tokens=tokens,
                chunk_index=0,
                document_id=document_id,
                filename=filename,
                file_type=file_type,
            )
        ]

    chunks: List[DocumentChunk] = []
    start_idx = 0
    chunk_index = 0

    while start_idx < n:
        remaining = n - start_idx
        if remaining <= config.chunk_size:
            end_idx = n
        else:
            tentative_end = start_idx + config.chunk_size
            end_idx = tentative_end

            if config.snap_to_sentences:
                lookback_limit = max(
                    start_idx + config.chunk_overlap + 1,
                    tentative_end - config.sentence_tolerance,
                )
                for i in range(tentative_end - 1, lookback_limit - 1, -1):
                    if tokens[i].ends_sentence:
                        end_idx = i + 1
                        break

        chunk_tokens_slice = tokens[start_idx:end_idx]
        if chunk_tokens_slice:
            chunk = _build_chunk(
                tokens=chunk_tokens_slice,
                chunk_index=chunk_index,
                document_id=document_id,
                filename=filename,
                file_type=file_type,
            )
            chunks.append(chunk)
            chunk_index += 1

        if end_idx >= n:
            break

        tentative_next_start = end_idx - config.chunk_overlap
        next_start = tentative_next_start

        if config.snap_to_sentences:
            snap_range = min(15, max(1, config.chunk_overlap // 2))
            window_start = max(start_idx + 1, tentative_next_start - snap_range)
            window_end = min(end_idx - 1, tentative_next_start + snap_range)
            for j in range(tentative_next_start, window_start - 1, -1):
                if tokens[j - 1].ends_sentence:
                    next_start = j
                    break
            else:
                for j in range(tentative_next_start + 1, window_end + 1):
                    if tokens[j - 1].ends_sentence:
                        next_start = j
                        break

        # Guarantee strict monotonic progress and termination
        if next_start <= start_idx:
            next_start = start_idx + 1
        if next_start >= end_idx:
            next_start = end_idx - 1

        start_idx = next_start

    return chunks


def chunk_document_sections(
    sections: List[Dict[str, Any]],
    document_id: str = "doc_0",
    filename: str = "document",
    file_type: str = "",
    config: Optional[ChunkingConfig] = None,
) -> List[DocumentChunk]:
    """Chunk extracted document sections while preserving source provenance."""
    tokens = tokenize_sections(sections)
    return chunk_tokens(
        tokens=tokens,
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        config=config,
    )


def chunk_text(
    text: str,
    document_id: str = "doc_0",
    filename: str = "document.txt",
    file_type: str = ".txt",
    config: Optional[ChunkingConfig] = None,
) -> List[DocumentChunk]:
    """Chunk raw text without structured section metadata."""
    if not text or not text.strip():
        return []
    sections = [{"text": text.strip()}]
    return chunk_document_sections(
        sections=sections,
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        config=config,
    )


def chunk_extraction_result(
    extraction_result: Dict[str, Any],
    document_id: Optional[str] = None,
    config: Optional[ChunkingConfig] = None,
) -> List[DocumentChunk]:
    """Chunk the extraction result dictionary returned by document_processor.extract_text."""
    doc_id = document_id or "doc_0"
    filename = extraction_result.get("filename", "document")
    file_type = extraction_result.get("extension", "")
    sections = extraction_result.get("sections", [])

    if sections:
        return chunk_document_sections(
            sections=sections,
            document_id=doc_id,
            filename=filename,
            file_type=file_type,
            config=config,
        )
    elif "text" in extraction_result and extraction_result["text"].strip():
        return chunk_text(
            text=extraction_result["text"],
            document_id=doc_id,
            filename=filename,
            file_type=file_type,
            config=config,
        )
    return []


def chunks_to_json(chunks: List[DocumentChunk], indent: Optional[int] = None) -> str:
    """Serialize a list of DocumentChunks into a JSON string."""
    return json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=indent)


def chunks_from_json(json_str: str) -> List[DocumentChunk]:
    """Deserialize a JSON string into a list of DocumentChunks."""
    raw_list = json.loads(json_str)
    return [DocumentChunk.from_dict(item) for item in raw_list]

