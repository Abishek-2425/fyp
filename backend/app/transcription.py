"""Whisper Speech-to-Text Transcription Service for Multilingual Voice Assistant."""

import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Protocol, Tuple

# Supported audio configurations
DEFAULT_WHISPER_MODEL = "small"
MAX_AUDIO_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".ogg",
    ".flac",
    ".webm",
}

SUPPORTED_AUDIO_LANGUAGES = {
    "english": "English",
    "en": "English",
    "tamil": "Tamil",
    "ta": "Tamil",
    "hindi": "Hindi",
    "hi": "Hindi",
    "auto": "Auto",
}

LANGUAGE_CODE_MAP = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "Auto": None,
}

WHISPER_CODE_TO_TITLE = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
}


def validate_audio_signature(header: bytes, extension: str) -> bool:
    """Validate binary file header against expected audio format signature."""
    if len(header) < 4:
        return False

    ext = extension.lower().strip()

    if ext == ".wav":
        # RIFF header with WAVE format marker
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"

    if ext == ".mp3":
        # ID3 tag or MPEG sync word (0xFFE0 mask)
        if header.startswith(b"ID3"):
            return True
        if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
            return True
        return False

    if ext == ".ogg":
        # Ogg container marker
        return header.startswith(b"OggS")

    if ext == ".flac":
        # Free Lossless Audio Codec marker
        return header.startswith(b"fLaC")

    if ext == ".m4a":
        # ISO Base Media File Format box marker 'ftyp'
        return len(header) >= 8 and header[4:8] == b"ftyp"

    if ext == ".webm":
        # EBML header marker
        return header.startswith(b"\x1a\x45\xdf\xa3")

    return False


def validate_language(lang: Optional[str]) -> Tuple[Optional[str], str]:
    """Validate and normalize language identifier to (iso_code_or_none, canonical_title)."""
    if lang is None or not str(lang).strip():
        return None, "Auto"

    clean = str(lang).strip().lower()
    if clean in SUPPORTED_AUDIO_LANGUAGES:
        title = SUPPORTED_AUDIO_LANGUAGES[clean]
        code = LANGUAGE_CODE_MAP[title]
        return code, title

    raise ValueError(
        f"Unsupported language '{lang}'. Supported languages are: English ('en'), Tamil ('ta'), Hindi ('hi'), or 'auto'."
    )


class TranscriptionError(RuntimeError):
    """Raised when audio transcription fails."""
    pass


class BaseTranscriptionService(Protocol):
    """Protocol for speech transcription services."""

    def transcribe(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Transcribe audio file into text with metadata."""
        ...


class WhisperTranscriptionService:
    """Production transcription service powered by OpenAI Whisper."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = (
            model_name or os.getenv("WHISPER_MODEL_SIZE") or DEFAULT_WHISPER_MODEL
        )
        if device:
            self.device = device
        else:
            env_dev = os.getenv("WHISPER_DEVICE")
            if env_dev:
                self.device = env_dev.lower().strip()
            else:
                try:
                    import torch
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    self.device = "cpu"

        self._model = None
        self._lock = threading.RLock()

    def _get_model(self):
        """Lazy thread-safe initialization of Whisper model."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        import whisper

                        self._model = whisper.load_model(
                            self.model_name, device=self.device
                        )
                    except Exception as exc:
                        raise TranscriptionError(
                            f"Failed to load Whisper model '{self.model_name}' on device '{self.device}': {exc}"
                        ) from exc
        return self._model

    def transcribe(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Transcribe an audio file using Whisper."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file '{path.name}' was not found.")

        target_code, canonical_lang = validate_language(language)
        model = self._get_model()

        kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "fp16": (self.device == "cuda"),
        }
        if target_code is not None:
            kwargs["language"] = target_code
        if prompt and prompt.strip():
            kwargs["initial_prompt"] = prompt.strip()

        with self._lock:
            try:
                result = model.transcribe(str(path), **kwargs)
            except Exception as exc:
                raise TranscriptionError(f"Transcription failed: {exc}") from None

        detected_code = result.get("language", target_code or "en")
        detected_title = WHISPER_CODE_TO_TITLE.get(detected_code, detected_code.title())

        raw_segments = result.get("segments", [])
        segments = [
            {
                "id": seg.get("id", idx),
                "start": round(float(seg.get("start", 0.0)), 2),
                "end": round(float(seg.get("end", 0.0)), 2),
                "text": seg.get("text", "").strip(),
            }
            for idx, seg in enumerate(raw_segments)
        ]

        duration = 0.0
        if segments:
            duration = segments[-1]["end"]

        return {
            "text": result.get("text", "").strip(),
            "language": detected_title,
            "language_code": detected_code,
            "duration": round(duration, 2),
            "segments": segments,
            "model": self.model_name,
            "device": self.device,
        }


class MockTranscriptionService:
    """Deterministic mock transcription service for fast offline unit tests."""

    def __init__(
        self,
        custom_text: Optional[str] = None,
        custom_language: Optional[str] = None,
        raise_exception: Optional[Exception] = None,
    ) -> None:
        self.custom_text = custom_text
        self.custom_language = custom_language
        self.raise_exception = raise_exception
        self.last_audio_path: Optional[str] = None
        self.last_language: Optional[str] = None
        self.last_prompt: Optional[str] = None
        self.model_name = "mock-whisper"
        self.device = "cpu"

    def transcribe(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        self.last_audio_path = str(audio_path)
        self.last_language = language
        self.last_prompt = prompt

        if self.raise_exception:
            raise self.raise_exception

        target_code, canonical_lang = validate_language(language)
        lang_title = self.custom_language or (canonical_lang if canonical_lang != "Auto" else "English")
        lang_code = LANGUAGE_CODE_MAP.get(lang_title, "en")

        text = self.custom_text
        if text is None:
            if lang_title == "Tamil":
                text = "வணக்கம், இது பேச்சு அங்கீகார சோதனை."
            elif lang_title == "Hindi":
                text = "नमस्ते, यह वाक् पहचान परीक्षण है।"
            else:
                text = "Hello, this is a speech recognition test."

        return {
            "text": text,
            "language": lang_title,
            "language_code": lang_code,
            "duration": 2.50,
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 2.50,
                    "text": text,
                }
            ],
            "model": self.model_name,
            "device": self.device,
        }


_transcription_service_instance: Optional[BaseTranscriptionService] = None


def create_transcription_service(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseTranscriptionService:
    """Factory creating a configured WhisperTranscriptionService instance."""
    return WhisperTranscriptionService(model_name=model_name, device=device)


def get_transcription_service() -> BaseTranscriptionService:
    """Singleton getter for WhisperTranscriptionService."""
    global _transcription_service_instance
    if _transcription_service_instance is None:
        _transcription_service_instance = create_transcription_service()
    return _transcription_service_instance


__all__ = [
    "DEFAULT_WHISPER_MODEL",
    "MAX_AUDIO_SIZE_BYTES",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SUPPORTED_AUDIO_LANGUAGES",
    "LANGUAGE_CODE_MAP",
    "WHISPER_CODE_TO_TITLE",
    "validate_audio_signature",
    "validate_language",
    "TranscriptionError",
    "BaseTranscriptionService",
    "WhisperTranscriptionService",
    "MockTranscriptionService",
    "create_transcription_service",
    "get_transcription_service",
]

