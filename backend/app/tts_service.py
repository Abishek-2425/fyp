"""Multilingual Text-to-Speech (TTS) Service for Voice-Based Personal Assistant."""

from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Protocol, Tuple

# Supported TTS Configuration
DEFAULT_TTS_ENGINE = "mms"
DEFAULT_TTS_LANGUAGE = "en"
MAX_TTS_TEXT_LENGTH = 2000  # Maximum characters per synthesis request
AUDIO_SAMPLE_RATE = 16000
AUDIO_MEDIA_TYPE = "audio/wav"

# Default speaking rates per language (1.0 = standard speed, <1.0 = slower/clearer)
DEFAULT_SPEAKING_RATES: Dict[str, float] = {
    "en": 0.75,  # 25% slower for improved English VITS articulation
    "ta": 1.0,   # Standard rate for Tamil
    "hi": 1.0,   # Standard rate for Hindi
}

# Default pause inserted between sentences (250 ms = 4000 samples @ 16 kHz)
DEFAULT_SENTENCE_PAUSE_SECONDS: float = 0.25

# Supported languages mapping
SUPPORTED_TTS_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "english": "English",
    "ta": "Tamil",
    "tamil": "Tamil",
    "hi": "Hindi",
    "hindi": "Hindi",
}

CANONICAL_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
}

# Hugging Face MMS-TTS models per language
MMS_MODEL_MAP: Dict[str, str] = {
    "en": "facebook/mms-tts-eng",
    "ta": "facebook/mms-tts-tam",
    "hi": "facebook/mms-tts-hin",
}

# Sentence boundary and protection regexes
_SENTENCE_PLACEHOLDER = "\uE000"
_URL_EMAIL_PATTERN = re.compile(r"https?://\S+|www\.\S+|\S+@\S+")
_DECIMAL_PATTERN = re.compile(r"\d+\.\d+")
_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|Inc|Ltd|Corp|No|Vol|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_ACRONYM_PATTERN = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_ELLIPSIS_PATTERN = re.compile(r"\.{2,}")
_SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?\u0964\u0965])\s+|\n+")


def split_into_sentences(text: Optional[str]) -> List[str]:
    """Safely split text into individual sentences for speech synthesis.

    Protects abbreviations (Dr., Mr., etc.), acronyms (U.S., e.g., i.e.),
    decimal numbers (10.5, 3.14), URLs, and ellipses from accidental splits.
    Supports English, Tamil, and Hindi sentence terminators (., !, ?, ।, ॥).
    """
    if text is None or not str(text).strip():
        return []

    s = str(text).strip()

    def _protect_url_email(match: re.Match) -> str:
        val = match.group(0)
        trailing = ""
        while val and val[-1] in ".,!?;:":
            trailing = val[-1] + trailing
            val = val[:-1]
        return val.replace(".", _SENTENCE_PLACEHOLDER) + trailing

    def _protect(match: re.Match) -> str:
        return match.group(0).replace(".", _SENTENCE_PLACEHOLDER)

    # Protect non-sentence periods
    s = _URL_EMAIL_PATTERN.sub(_protect_url_email, s)
    s = _DECIMAL_PATTERN.sub(_protect, s)
    s = _ABBREVIATION_PATTERN.sub(_protect, s)
    s = _ACRONYM_PATTERN.sub(_protect, s)
    s = _ELLIPSIS_PATTERN.sub(_protect, s)

    # Split on sentence boundary punctuation or newlines
    raw_parts = _SENTENCE_BOUNDARY_PATTERN.split(s)
    sentences: List[str] = []
    for part in raw_parts:
        restored = part.replace(_SENTENCE_PLACEHOLDER, ".").strip()
        if restored:
            sentences.append(restored)

    return sentences if sentences else [str(text).strip()]


def resolve_speaking_rates(
    custom_rates: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Resolve speaking rates per canonical language code with environment variable overrides."""
    rates = dict(DEFAULT_SPEAKING_RATES)

    # Check environment variable overrides (e.g. TTS_SPEAKING_RATE_EN=0.75)
    for code in ["en", "ta", "hi"]:
        env_val = os.getenv(f"TTS_SPEAKING_RATE_{code.upper()}")
        if env_val:
            try:
                val = float(env_val.strip())
                if val > 0:
                    rates[code] = val
            except ValueError:
                pass

    # Apply custom overrides
    if custom_rates:
        for code, rate in custom_rates.items():
            if rate is not None and rate > 0:
                clean_code = str(code).lower().strip()
                if clean_code in CANONICAL_LANGUAGE_CODES.values():
                    rates[clean_code] = float(rate)
                elif clean_code in SUPPORTED_TTS_LANGUAGES:
                    canon = CANONICAL_LANGUAGE_CODES[SUPPORTED_TTS_LANGUAGES[clean_code]]
                    rates[canon] = float(rate)

    return rates


def resolve_sentence_pause_seconds(custom_pause: Optional[float] = None) -> float:
    """Resolve pause duration between sentences in seconds."""
    if custom_pause is not None:
        if custom_pause < 0:
            raise ValueError(f"Sentence pause duration must be non-negative, got {custom_pause}.")
        return float(custom_pause)

    env_val = os.getenv("TTS_SENTENCE_PAUSE_SECONDS")
    if env_val:
        try:
            val = float(env_val.strip())
            if val >= 0:
                return val
        except ValueError:
            pass

    return DEFAULT_SENTENCE_PAUSE_SECONDS


def validate_language(lang: Optional[str]) -> Tuple[str, str]:
    """Validate and normalize language code to (canonical_code, language_title).

    Raises:
        ValueError: If language is None, empty, or not in supported languages.
    """
    if lang is None or not str(lang).strip():
        raise ValueError(
            "A target language must be specified. Supported languages: 'en' (English), 'ta' (Tamil), 'hi' (Hindi)."
        )

    clean = str(lang).strip().lower()
    if clean in SUPPORTED_TTS_LANGUAGES:
        title = SUPPORTED_TTS_LANGUAGES[clean]
        code = CANONICAL_LANGUAGE_CODES[title]
        return code, title

    raise ValueError(
        f"Unsupported language '{lang}'. Supported languages are: 'en' (English), 'ta' (Tamil), 'hi' (Hindi)."
    )


def validate_text(text: Optional[str], max_length: int = MAX_TTS_TEXT_LENGTH) -> str:
    """Validate input text for speech synthesis.

    Raises:
        ValueError: If text is None, empty, whitespace-only, or exceeds max_length.
    """
    if text is None or not str(text).strip():
        raise ValueError("Response text must be provided and non-empty.")

    cleaned = str(text).strip()
    if len(cleaned) > max_length:
        raise ValueError(
            f"Text length ({len(cleaned)} characters) exceeds the maximum allowed limit of {max_length} characters."
        )

    return cleaned


class TTSError(RuntimeError):
    """Base exception for all TTS errors."""

    pass


class TTSModelLoadError(TTSError):
    """Raised when loading a TTS model fails."""

    pass


class TTSSynthesisError(TTSError):
    """Raised when speech synthesis fails."""

    pass


@dataclass
class TTSResult:
    """Container for synthesized speech audio and metadata."""

    audio_bytes: bytes
    duration: float
    sample_rate: int
    language: str
    language_code: str
    model_name: str
    media_type: str = AUDIO_MEDIA_TYPE


class BaseTTSService(Protocol):
    """Protocol for text-to-speech services."""

    def synthesize(
        self,
        text: str,
        language: str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Synthesize input text into speech audio bytes."""
        ...

    def synthesize_to_file(
        self,
        text: str,
        language: str,
        output_path: Path | str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Synthesize input text and write audio to a file path."""
        ...


class MMSTTSService:
    """Production local offline TTS service using Meta MMS-TTS VITS models."""

    def __init__(
        self,
        device: Optional[str] = None,
        model_map: Optional[Dict[str, str]] = None,
        speaking_rates: Optional[Dict[str, float]] = None,
        sentence_pause_seconds: Optional[float] = None,
    ) -> None:
        self.model_map = model_map if model_map is not None else dict(MMS_MODEL_MAP)
        self.speaking_rates = resolve_speaking_rates(speaking_rates)
        self.sentence_pause_seconds = resolve_sentence_pause_seconds(sentence_pause_seconds)

        if device:
            self.device = device.lower().strip()
        else:
            env_dev = os.getenv("TTS_DEVICE")
            if env_dev:
                self.device = env_dev.lower().strip()
            else:
                try:
                    import torch

                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    self.device = "cpu"

        # Lazy cache of (model, tokenizer) per canonical language code
        self._models: Dict[str, Tuple[Any, Any]] = {}
        self._lock = threading.RLock()

    def _get_model_and_tokenizer(self, lang_code: str) -> Tuple[Any, Any]:
        """Lazy thread-safe initialization of MMS-TTS model and tokenizer for a language."""
        if lang_code not in self.model_map:
            raise TTSModelLoadError(f"No MMS-TTS model mapped for language code '{lang_code}'.")

        model_id = self.model_map[lang_code]

        if lang_code not in self._models:
            with self._lock:
                if lang_code not in self._models:
                    try:
                        import torch
                        from transformers import AutoTokenizer, VitsModel

                        tokenizer = AutoTokenizer.from_pretrained(model_id)
                        model = VitsModel.from_pretrained(model_id).to(self.device)
                        model.eval()
                        self._models[lang_code] = (model, tokenizer)
                    except Exception as exc:
                        sanitized_msg = str(exc).split("\n")[0]
                        raise TTSModelLoadError(
                            f"Failed to load TTS model '{model_id}' on device '{self.device}': {sanitized_msg}"
                        ) from None

        return self._models[lang_code]

    def synthesize(
        self,
        text: str,
        language: str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Synthesize text into WAV audio bytes using the corresponding language model."""
        clean_text = validate_text(text)
        lang_code, lang_title = validate_language(language)

        if speaking_rate is not None and speaking_rate <= 0:
            raise ValueError(f"Speaking rate must be positive, got {speaking_rate}.")

        effective_rate = (
            float(speaking_rate)
            if speaking_rate is not None
            else self.speaking_rates.get(lang_code, 1.0)
        )

        sentences = split_into_sentences(clean_text)
        if not sentences:
            sentences = [clean_text]

        model, tokenizer = self._get_model_and_tokenizer(lang_code)

        with self._lock:
            try:
                import numpy as np
                import scipy.io.wavfile
                import torch

                sample_rate = int(getattr(model.config, "sampling_rate", AUDIO_SAMPLE_RATE))
                silence_samples = int(sample_rate * self.sentence_pause_seconds)
                silence_gap = (
                    np.zeros(silence_samples, dtype=np.float32)
                    if silence_samples > 0
                    else np.empty(0, dtype=np.float32)
                )

                waveforms: List[np.ndarray] = []
                for sentence in sentences:
                    inputs = tokenizer(sentence, return_tensors="pt").to(self.device)
                    # Skip sentences containing no pronounceable tokens in tokenizer vocabulary
                    if inputs["input_ids"].shape[1] == 0:
                        continue

                    with torch.no_grad():
                        output = model(**inputs, speaking_rate=effective_rate).waveform

                    sent_audio = output.squeeze().cpu().numpy()
                    if sent_audio.ndim == 0 or sent_audio.size == 0:
                        continue

                    # Insert inter-sentence silence gap between adjacent spoken segments
                    if len(waveforms) > 0 and silence_samples > 0:
                        waveforms.append(silence_gap)
                    waveforms.append(sent_audio)

                if not waveforms:
                    raise TTSSynthesisError(
                        "Generated audio waveform is empty. Text contains no pronounceable tokens."
                    )

                if len(waveforms) == 1:
                    audio_np = waveforms[0]
                else:
                    audio_np = np.concatenate(waveforms, axis=0)

                # Convert float32 waveform [-1.0, 1.0] to 16-bit PCM [-32768, 32767]
                audio_int16 = (audio_np * 32767.0).clip(-32768.0, 32767.0).astype(np.int16)
                duration = round(float(len(audio_int16)) / float(sample_rate), 2)

                buf = io.BytesIO()
                scipy.io.wavfile.write(buf, sample_rate, audio_int16)
                audio_bytes = buf.getvalue()

            except TTSError:
                raise
            except Exception as exc:
                sanitized_msg = str(exc).split("\n")[0]
                raise TTSSynthesisError(f"Speech synthesis failed: {sanitized_msg}") from None

        return TTSResult(
            audio_bytes=audio_bytes,
            duration=duration,
            sample_rate=sample_rate,
            language=lang_title,
            language_code=lang_code,
            model_name=self.model_map[lang_code],
            media_type=AUDIO_MEDIA_TYPE,
        )

    def synthesize_to_file(
        self,
        text: str,
        language: str,
        output_path: Path | str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Synthesize text and write output WAV bytes safely to disk."""
        result = self.synthesize(text, language, speaking_rate=speaking_rate)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(result.audio_bytes)
        return result


class MockTTSService:
    """Mock TTS service for fast, deterministic, offline testing."""

    def __init__(
        self,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        simulate_load_error: bool = False,
        simulate_synthesis_error: bool = False,
        speaking_rates: Optional[Dict[str, float]] = None,
        sentence_pause_seconds: Optional[float] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.simulate_load_error = simulate_load_error
        self.simulate_synthesis_error = simulate_synthesis_error
        self.speaking_rates = resolve_speaking_rates(speaking_rates)
        self.sentence_pause_seconds = resolve_sentence_pause_seconds(sentence_pause_seconds)
        self.last_synthesized_text: Optional[str] = None
        self.last_synthesized_language: Optional[str] = None
        self.last_speaking_rate: Optional[float] = None

    def _generate_synthetic_wav(self, duration_sec: float = 1.0) -> bytes:
        """Generate a valid 16-bit PCM mono RIFF WAV byte string."""
        import math
        import struct

        num_samples = int(self.sample_rate * duration_sec)
        data_bytes = bytearray()
        frequency = 440.0  # 440 Hz tone

        for i in range(num_samples):
            sample = int(32767.0 * 0.2 * math.sin(2.0 * math.pi * frequency * (i / self.sample_rate)))
            data_bytes.extend(struct.pack("<h", sample))

        byte_rate = self.sample_rate * 2
        block_align = 2
        subchunk2_size = len(data_bytes)
        chunk_size = 36 + subchunk2_size

        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            chunk_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            1,  # mono
            self.sample_rate,
            byte_rate,
            block_align,
            16,  # bits per sample
            b"data",
            subchunk2_size,
        )
        return bytes(header + data_bytes)

    def synthesize(
        self,
        text: str,
        language: str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Mock synthesis returning valid WAV bytes."""
        if self.simulate_load_error:
            raise TTSModelLoadError("Simulated TTS model loading failure.")

        clean_text = validate_text(text)
        lang_code, lang_title = validate_language(language)

        if self.simulate_synthesis_error:
            raise TTSSynthesisError("Simulated speech synthesis failure.")

        if speaking_rate is not None and speaking_rate <= 0:
            raise ValueError(f"Speaking rate must be positive, got {speaking_rate}.")

        effective_rate = (
            float(speaking_rate)
            if speaking_rate is not None
            else self.speaking_rates.get(lang_code, 1.0)
        )

        self.last_synthesized_text = clean_text
        self.last_synthesized_language = lang_code
        self.last_speaking_rate = effective_rate

        sentences = split_into_sentences(clean_text)
        num_sentences = max(1, len(sentences))

        base_duration = max(0.5, min(10.0, len(clean_text) * 0.05))
        scaled_duration = base_duration / effective_rate
        pause_duration = (num_sentences - 1) * self.sentence_pause_seconds
        duration = round(scaled_duration + pause_duration, 2)
        audio_bytes = self._generate_synthetic_wav(duration)

        return TTSResult(
            audio_bytes=audio_bytes,
            duration=duration,
            sample_rate=self.sample_rate,
            language=lang_title,
            language_code=lang_code,
            model_name=f"mock-tts-{lang_code}",
            media_type=AUDIO_MEDIA_TYPE,
        )

    def synthesize_to_file(
        self,
        text: str,
        language: str,
        output_path: Path | str,
        speaking_rate: Optional[float] = None,
    ) -> TTSResult:
        """Write synthetic audio to file path."""
        result = self.synthesize(text, language, speaking_rate=speaking_rate)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(result.audio_bytes)
        return result


_tts_service_instance: Optional[BaseTTSService] = None


def create_tts_service(
    engine: Optional[str] = None,
    device: Optional[str] = None,
    speaking_rates: Optional[Dict[str, float]] = None,
    sentence_pause_seconds: Optional[float] = None,
) -> BaseTTSService:
    """Factory to create a TTS service instance based on configuration."""
    selected_engine = (engine or os.getenv("TTS_ENGINE", DEFAULT_TTS_ENGINE)).lower().strip()

    if selected_engine == "mock":
        return MockTTSService(
            speaking_rates=speaking_rates,
            sentence_pause_seconds=sentence_pause_seconds,
        )

    # Default to production MMS-TTS
    return MMSTTSService(
        device=device,
        speaking_rates=speaking_rates,
        sentence_pause_seconds=sentence_pause_seconds,
    )


def get_tts_service() -> BaseTTSService:
    """Dependency injection provider / singleton getter for TTS service."""
    global _tts_service_instance
    if _tts_service_instance is None:
        _tts_service_instance = create_tts_service()
    return _tts_service_instance


__all__ = [
    "DEFAULT_TTS_ENGINE",
    "DEFAULT_TTS_LANGUAGE",
    "DEFAULT_SPEAKING_RATES",
    "DEFAULT_SENTENCE_PAUSE_SECONDS",
    "MAX_TTS_TEXT_LENGTH",
    "AUDIO_SAMPLE_RATE",
    "AUDIO_MEDIA_TYPE",
    "SUPPORTED_TTS_LANGUAGES",
    "CANONICAL_LANGUAGE_CODES",
    "MMS_MODEL_MAP",
    "validate_language",
    "validate_text",
    "split_into_sentences",
    "resolve_speaking_rates",
    "resolve_sentence_pause_seconds",
    "TTSError",
    "TTSModelLoadError",
    "TTSSynthesisError",
    "TTSResult",
    "BaseTTSService",
    "MMSTTSService",
    "MockTTSService",
    "create_tts_service",
    "get_tts_service",
]
