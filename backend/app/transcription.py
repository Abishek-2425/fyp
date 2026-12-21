"""Speech-to-Text Transcription Service powered by Google Gemini API (gemini-3.5-transcribe)."""

import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Dict, List, Optional, Protocol, Tuple
import wave

# Ensure project-root .env is loaded if available
try:
    from dotenv import load_dotenv

    _project_root = Path(__file__).resolve().parent.parent.parent
    _env_path = _project_root / ".env"
    if _env_path.is_file():
        load_dotenv(dotenv_path=_env_path)
    else:
        load_dotenv()
except ImportError:
    pass

# Supported speech models and limits
DEFAULT_GEMINI_STT_MODEL = "gemini-3.5-transcribe"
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

AUDIO_MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/m4a",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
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

LANGUAGE_BCP47_MAP = {
    "en": "en-US",
    "ta": "ta-IN",
    "hi": "hi-IN",
}

CODE_TO_LANGUAGE_TITLE = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
}

WHISPER_CODE_TO_TITLE = CODE_TO_LANGUAGE_TITLE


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


def detect_script_language(text: str) -> Tuple[str, str]:
    """Detect script language from text characters (Tamil, Hindi, or English default)."""
    if not text or not str(text).strip():
        return "en", "English"
    if re.search(r"[\u0b80-\u0bff]", text):
        return "ta", "Tamil"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi", "Hindi"
    return "en", "English"


def get_audio_duration(audio_path: Path | str) -> float:
    """Extract audio duration in seconds from audio file, falling back gracefully to 0.0."""
    path = Path(audio_path)
    if not path.is_file():
        return 0.0

    ext = path.suffix.lower().strip()
    if ext == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return round(frames / float(rate), 2)
        except Exception:
            pass

    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return round(float(res.stdout.strip()), 2)
    except Exception:
        pass

    return 0.0


class TranscriptionError(RuntimeError):
    """Raised when audio transcription fails."""
    pass


class MissingAPIKeyError(TranscriptionError, ValueError):
    """Raised when GEMINI_API_KEY is missing or empty."""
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


class GeminiTranscriptionService:
    """Production speech transcription service powered by Google Gemini API (gemini-3.5-transcribe)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = (
            model_name or os.getenv("GEMINI_STT_MODEL") or DEFAULT_GEMINI_STT_MODEL
        )
        self.timeout_seconds = timeout_seconds
        self._client = None
        self._lock = threading.RLock()

    def _get_client(self):
        """Lazy thread-safe initialization of Google GenAI client."""
        current_api_key = self.api_key or os.getenv("GEMINI_API_KEY")
        if not current_api_key or not current_api_key.strip():
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Set the GEMINI_API_KEY environment variable."
            )
        if self._client is None or self.api_key != current_api_key:
            with self._lock:
                if self._client is None or self.api_key != current_api_key:
                    try:
                        from google import genai

                        self.api_key = current_api_key.strip()
                        self._client = genai.Client(api_key=self.api_key)
                    except Exception as exc:
                        raise TranscriptionError(
                            f"Failed to initialize Google GenAI client: {exc}"
                        ) from exc
        return self._client

    def transcribe(
        self,
        audio_path: Path | str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Transcribe an audio file using Google Gemini API."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file '{path.name}' was not found.")

        ext = path.suffix.lower().strip()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise TranscriptionError(
                f"Unsupported audio format '{ext}'. Supported formats are: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}."
            )

        target_code, canonical_lang = validate_language(language)
        duration = get_audio_duration(path)
        mime_type = AUDIO_MIME_TYPES.get(ext, "audio/wav")

        client = self._get_client()

        uploaded_file = None
        try:
            try:
                uploaded_file = client.files.upload(
                    file=str(path),
                    config={"mime_type": mime_type},
                )
            except Exception as upload_err:
                err_msg = str(upload_err)
                if self.api_key and self.api_key in err_msg:
                    err_msg = err_msg.replace(self.api_key, "[REDACTED_API_KEY]")
                raise TranscriptionError(f"Failed to upload audio file to Gemini: {err_msg}") from upload_err

            # Dedicated transcription models use Interactions API
            if "transcribe" in self.model_name.lower():
                transcription_config = {}
                if target_code is not None:
                    bcp47_code = LANGUAGE_BCP47_MAP.get(target_code, target_code)
                    transcription_config["language_codes"] = [bcp47_code]

                if prompt and str(prompt).strip():
                    vocab = [w.strip() for w in str(prompt).split(",") if w.strip()]
                    if not vocab:
                        vocab = [str(prompt).strip()]
                    transcription_config["custom_vocabulary"] = vocab[:100]

                generation_config = {}
                if transcription_config:
                    generation_config["transcription_config"] = transcription_config

                try:
                    interaction = client.interactions.create(
                        model=self.model_name,
                        input=[
                            {
                                "type": "audio",
                                "uri": uploaded_file.uri,
                                "mime_type": getattr(uploaded_file, "mime_type", None) or mime_type,
                            }
                        ],
                        timeout=self.timeout_seconds,
                        **( {"generation_config": generation_config} if generation_config else {} ),
                    )
                except Exception as api_err:
                    err_msg = str(api_err)
                    if self.api_key and self.api_key in err_msg:
                        err_msg = err_msg.replace(self.api_key, "[REDACTED_API_KEY]")
                    raise TranscriptionError(f"Gemini transcription API call failed: {err_msg}") from api_err

                status_str = getattr(interaction, "status", "completed")
                if status_str in ("failed", "error"):
                    errors = getattr(interaction, "errors", None)
                    raise TranscriptionError(f"Gemini transcription failed with status '{status_str}': {errors}")

                raw_text = (getattr(interaction, "output_text", None) or "").strip()
            else:
                # Multimodal general audio understanding fallback path
                try:
                    lang_instruction = (
                        f"in {canonical_lang} script"
                        if target_code is not None
                        else "in its original spoken language"
                    )
                    response = client.models.generate_content(
                        model=self.model_name,
                        contents=[
                            uploaded_file,
                            f"Transcribe this speech audio verbatim {lang_instruction}. Do not translate. Output ONLY the transcription text with no additional commentary.",
                        ],
                    )
                    raw_text = (getattr(response, "text", None) or "").strip()
                except Exception as api_err:
                    err_msg = str(api_err)
                    if self.api_key and self.api_key in err_msg:
                        err_msg = err_msg.replace(self.api_key, "[REDACTED_API_KEY]")
                    raise TranscriptionError(f"Gemini audio generation call failed: {err_msg}") from api_err

        finally:
            if uploaded_file and hasattr(uploaded_file, "name") and uploaded_file.name:
                try:
                    client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass

        # Language identification
        if target_code is not None:
            detected_title = canonical_lang
            detected_code = target_code
        else:
            detected_code, detected_title = detect_script_language(raw_text)

        # Build segments list conforming to API schema
        segments = []
        if raw_text:
            segments.append(
                {
                    "id": 0,
                    "start": 0.0,
                    "end": round(duration, 2),
                    "text": raw_text,
                }
            )

        return {
            "text": raw_text,
            "language": detected_title,
            "language_code": detected_code,
            "duration": round(duration, 2),
            "segments": segments,
            "model": self.model_name,
            "device": "cloud",
        }


class WhisperTranscriptionService:
    """Legacy local transcription service powered by OpenAI Whisper (retained for fallback and evaluation)."""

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
        model_name: str = DEFAULT_GEMINI_STT_MODEL,
        device: str = "cloud",
    ) -> None:
        self.custom_text = custom_text
        self.custom_language = custom_language
        self.raise_exception = raise_exception
        self.last_audio_path: Optional[str] = None
        self.last_language: Optional[str] = None
        self.last_prompt: Optional[str] = None
        self.last_temperature: float = 0.0
        self.model_name = model_name
        self.device = device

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
        self.last_temperature = temperature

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
    api_key: Optional[str] = None,
    timeout_seconds: float = 60.0,
    engine: Optional[str] = None,
) -> BaseTranscriptionService:
    """Factory creating the configured transcription service.

    The engine is chosen by the ``engine`` argument or the ``STT_ENGINE`` environment
    variable: ``gemini`` (default, cloud) or ``whisper`` (local).
    """
    chosen = (engine or os.getenv("STT_ENGINE") or "gemini").strip().lower()
    if chosen == "whisper":
        return WhisperTranscriptionService()
    if chosen != "gemini":
        raise ValueError(f"Unsupported STT_ENGINE '{chosen}'. Use 'gemini' or 'whisper'.")
    return GeminiTranscriptionService(
        model_name=model_name,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )


def get_transcription_service() -> BaseTranscriptionService:
    """Singleton getter for GeminiTranscriptionService."""
    global _transcription_service_instance
    if _transcription_service_instance is None:
        _transcription_service_instance = create_transcription_service()
    return _transcription_service_instance


__all__ = [
    "DEFAULT_GEMINI_STT_MODEL",
    "DEFAULT_WHISPER_MODEL",
    "MAX_AUDIO_SIZE_BYTES",
    "SUPPORTED_AUDIO_EXTENSIONS",
    "AUDIO_MIME_TYPES",
    "SUPPORTED_AUDIO_LANGUAGES",
    "LANGUAGE_CODE_MAP",
    "LANGUAGE_BCP47_MAP",
    "CODE_TO_LANGUAGE_TITLE",
    "WHISPER_CODE_TO_TITLE",
    "validate_audio_signature",
    "validate_language",
    "detect_script_language",
    "get_audio_duration",
    "TranscriptionError",
    "MissingAPIKeyError",
    "BaseTranscriptionService",
    "GeminiTranscriptionService",
    "WhisperTranscriptionService",
    "MockTranscriptionService",
    "create_transcription_service",
    "get_transcription_service",
]
