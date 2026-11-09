#!/usr/bin/env python3
"""
NIR In-Memory ASR Engine powered by whisper.cpp.

Provides zero-cold-start, cross-platform speech-to-text inference on CPU
with dynamic switching between GGML models (tiny / base), Web Audio 16 kHz mono
PCM/WAV ingestion, and automatic language detection.
"""

import io
import os
import re
import sys
import time
import wave
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
MODELS_DIR = PROJECT_ROOT / "code" / "model-versions" / "whisper"

# Attempt pywhispercpp import
try:
    import pywhispercpp
    from pywhispercpp.model import Model as PyWhisperModel
    HAS_PYWHISPERCPP = True
except ImportError:
    PyWhisperModel = None
    HAS_PYWHISPERCPP = False

import ctypes
from ctypes import c_bool, c_int, c_char_p, c_size_t, c_float, POINTER, Structure, c_void_p


def find_native_whisper_library() -> Optional[Path]:
    """Finds compiled native whisper library (whisper.dll / libwhisper.so / libwhisper.dylib)."""
    search_paths = [
        PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Source" / "ThirdParty" / "whisper" / "lib" / "Win64" / "whisper.dll",
        PROJECT_ROOT / "venv" / "Lib" / "site-packages" / "whisper.dll",
        PROJECT_ROOT / "whisper.dll",
        PROJECT_ROOT / "libwhisper.so",
        PROJECT_ROOT / "libwhisper.dylib",
    ]
    # Also check venv for hashed dll name
    venv_site = PROJECT_ROOT / "venv" / "Lib" / "site-packages"
    if venv_site.exists():
        for p in venv_site.glob("whisper*.dll"):
            if p.is_file():
                return p

    for candidate in search_paths:
        if candidate.exists():
            return candidate
    return None

from .download_whisper_models import (
    WHISPER_MODELS,
    normalize_model_name,
    get_available_models,
    download_model
)


class WhisperEngine:
    """
    In-memory Whisper ASR Engine.
    Keeps GGML models resident in RAM for instant 0ms switching and inference.
    """

    def __init__(self, default_model: str = "tiny", auto_download: bool = True):
        self.models_dir = MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.auto_download = auto_download

        self._models_cache: Dict[str, Any] = {}
        self._active_model_name: str = ""

        # Preload default model
        self.load_model(default_model)

    @property
    def active_model(self) -> str:
        """Alias of currently loaded model (e.g. 'ggml-tiny')."""
        return self._active_model_name

    def _resolve_model_path(self, model_name: str) -> Path:
        """Finds or downloads the required GGML model file."""
        norm = normalize_model_name(model_name)
        if norm not in WHISPER_MODELS:
            raise ValueError(f"Unknown model name '{model_name}'. Choose from: {list(WHISPER_MODELS.keys())}")

        filename = WHISPER_MODELS[norm]["filename"]
        model_path = self.models_dir / filename
        expected = WHISPER_MODELS[norm].get("expected_size", 0)

        is_corrupt = (
            not model_path.exists()
            or model_path.stat().st_size == 0
            or (expected > 0 and model_path.stat().st_size < expected * 0.8)
        )

        if is_corrupt:
            if self.auto_download:
                print(f"[ASR Engine] Model {filename} not found or incomplete locally. Auto-downloading...")
                download_model(norm, dest_dir=self.models_dir, force=True)
            else:
                raise FileNotFoundError(f"Whisper model not found or incomplete at {model_path}")

        return model_path

    def load_model(self, model_name: str) -> None:
        """
        Loads specified GGML model into RAM or activates it from in-memory cache.
        """
        norm = normalize_model_name(model_name)
        alias = WHISPER_MODELS[norm]["alias"]

        if alias in self._models_cache:
            self._active_model_name = alias
            return

        try:
            model_path = self._resolve_model_path(norm)
        except Exception as exc:
            # If loading a non-default model (like base) fails, fallback to tiny if available
            if alias != "ggml-tiny" and ("ggml-tiny" in self._models_cache or (self.models_dir / "ggml-tiny.bin").exists()):
                print(f"[ASR Engine Warning] Failed to resolve {alias}: {exc}. Falling back to ggml-tiny.")
                if "ggml-tiny" not in self._models_cache:
                    self.load_model("tiny")
                else:
                    self._active_model_name = "ggml-tiny"
                raise RuntimeError(f"Модель {alias} недоступна ({exc}). Выполнен откат на ggml-tiny.") from exc
            raise

        if HAS_PYWHISPERCPP:
            t0 = time.perf_counter()
            try:
                # redirect_whispercpp_logs_to=False to avoid polluting stdout
                model_instance = PyWhisperModel(
                    model=str(model_path),
                    redirect_whispercpp_logs_to=False,
                    n_threads=max(1, os.cpu_count() or 4)
                )
                load_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[ASR Engine] Model '{alias}' loaded into RAM in {load_ms:.1f} ms.")
                self._models_cache[alias] = model_instance
                self._active_model_name = alias
            except Exception as load_err:
                if alias != "ggml-tiny" and ("ggml-tiny" in self._models_cache or (self.models_dir / "ggml-tiny.bin").exists()):
                    print(f"[ASR Engine Warning] Failed to initialize {alias}: {load_err}. Falling back to ggml-tiny.")
                    self.load_model("tiny")
                    raise RuntimeError(f"Ошибка загрузки модели {alias} ({load_err}). Выполнен откат на ggml-tiny.") from load_err
                raise
        else:
            native_lib = find_native_whisper_library()
            if native_lib is not None:
                # Load via ctypes C-interface fallback
                t0 = time.perf_counter()
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(native_lib.parent))
                dll = ctypes.CDLL(str(native_lib))
                load_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[ASR Engine] Native whisper library '{native_lib.name}' loaded via ctypes in {load_ms:.1f} ms.")
                self._models_cache[alias] = dll
                self._active_model_name = alias
            else:
                raise RuntimeError(
                    "pywhispercpp is not installed and native whisper.dll was not found. "
                    "Install via `pip install pywhispercpp` or compile native whisper.dll into ThirdParty/whisper/lib."
                )

    def switch_model(self, model_name: str) -> Dict[str, Any]:
        """
        Switches active model (tiny <-> base).
        If already cached in memory, switch takes 0 ms.
        """
        t0 = time.perf_counter()
        self.load_model(model_name)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "status": "success",
            "active_model": self._active_model_name,
            "switch_latency_ms": round(elapsed_ms, 2),
            "cached": self._active_model_name in self._models_cache,
        }

    def list_models(self) -> Dict[str, Any]:
        """Returns details about all available models and current active model."""
        statuses = get_available_models(self.models_dir)
        for alias, info in statuses.items():
            info["is_active"] = (alias == self._active_model_name)
            info["in_ram"] = (alias in self._models_cache)
        return {
            "active_model": self._active_model_name,
            "models": statuses,
            "status": "ready" if self._active_model_name else "uninitialized",
        }

    @staticmethod
    def _resample(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
        """Fast high-fidelity 1D linear/spline resampling to target_sr."""
        if orig_sr == target_sr:
            return audio.astype(np.float32)

        try:
            from scipy import signal
            num_samples = int(len(audio) * target_sr / orig_sr)
            resampled = signal.resample(audio, num_samples)
            return resampled.astype(np.float32)
        except Exception:
            duration = len(audio) / orig_sr
            new_length = int(duration * target_sr)
            orig_indices = np.linspace(0, len(audio) - 1, num=len(audio))
            new_indices = np.linspace(0, len(audio) - 1, num=new_length)
            return np.interp(new_indices, orig_indices, audio).astype(np.float32)

    @classmethod
    def parse_audio_data(
        cls,
        audio_data: Union[bytes, bytearray, np.ndarray, str, Path]
    ) -> Tuple[np.ndarray, int, float]:
        """
        Parses diverse audio inputs (WAV file bytes, raw PCM, or numpy array)
        into normalized float32 mono array at 16000 Hz.

        Returns:
            Tuple of (audio_float32_array, sample_rate, duration_seconds)
        """
        target_sr = 16000

        # Handle file paths
        if isinstance(audio_data, (str, Path)):
            path = Path(audio_data)
            if not path.exists():
                raise FileNotFoundError(f"Audio file not found: {path}")
            with open(path, "rb") as fp:
                audio_data = fp.read()

        # Handle numpy arrays directly
        if isinstance(audio_data, np.ndarray):
            arr = audio_data.astype(np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            # Flatten to 1D mono if multidimensional
            if arr.ndim > 1:
                arr = arr.mean(axis=1) if arr.shape[1] < arr.shape[0] else arr.mean(axis=0)

            # If integer PCM range [-32768, 32767], normalize
            max_val = np.abs(arr).max() if len(arr) > 0 else 0.0
            if max_val > 1.0:
                arr = arr / 32768.0

            arr = np.clip(arr, -1.0, 1.0)
            duration = len(arr) / float(target_sr)
            return arr, target_sr, float(duration)

        # Handle bytes (WAV or raw PCM)
        raw_bytes = bytes(audio_data)
        if len(raw_bytes) < 4:
            return np.zeros(0, dtype=np.float32), target_sr, 0.0

        # Check for WAV header 'RIFF' ... 'WAVE'
        if raw_bytes[:4] == b"RIFF" and len(raw_bytes) >= 44:
            try:
                with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                    n_channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    orig_sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    frames = wf.readframes(n_frames)

                    if sampwidth == 2:  # int16
                        audio_arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    elif sampwidth == 1:  # uint8
                        audio_arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                    elif sampwidth == 4:  # float32 or int32
                        try:
                            audio_arr = np.frombuffer(frames, dtype=np.float32).copy()
                        except Exception:
                            audio_arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
                    else:
                        audio_arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

                    if n_channels > 1:
                        audio_arr = audio_arr.reshape(-1, n_channels).mean(axis=1)

                    if orig_sr != target_sr:
                        audio_arr = cls._resample(audio_arr, orig_sr, target_sr)

                    duration = len(audio_arr) / float(target_sr)
                    return np.clip(audio_arr, -1.0, 1.0).astype(np.float32), target_sr, float(duration)
            except Exception as e:
                # Fallback to raw PCM if wave header is slightly irregular
                pass

        # Assume raw int16 or float32 PCM 16 kHz
        # If byte length is multiple of 4, test float32 range
        if len(raw_bytes) % 4 == 0:
            candidate = np.frombuffer(raw_bytes, dtype=np.float32)
            if len(candidate) > 0 and np.all(np.abs(candidate) <= 1.5):
                duration = len(candidate) / float(target_sr)
                return np.clip(candidate, -1.0, 1.0).astype(np.float32), target_sr, float(duration)

        # Default fallback: 16-bit signed PCM
        n_samples = len(raw_bytes) // 2
        trimmed = raw_bytes[: n_samples * 2]
        audio_arr = np.frombuffer(trimmed, dtype=np.int16).astype(np.float32) / 32768.0
        duration = len(audio_arr) / float(target_sr)
        return np.clip(audio_arr, -1.0, 1.0).astype(np.float32), target_sr, float(duration)

    @staticmethod
    def _clean_transcript(text: str) -> str:
        """Removes whisper artifacts, audio tokens, subtitle hallucinations, and trims whitespace."""
        if not text:
            return ""
        # Remove whisper special tokens
        cleaned = re.sub(r"\[.*?\]", "", text)
        cleaned = re.sub(r"\(.*?\)", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Filter out common Whisper YouTube subtitle hallucination artifacts on low-energy speech
        lower = cleaned.lower()
        hallucination_triggers = (
            "редактор субтитров", "корректор", "переводчик субтитров",
            "субтитры подготовил", "субтитры добавил", "подпишитесь на канал",
            "спасибо за просмотр", "до новых встреч"
        )
        for trigger in hallucination_triggers:
            if trigger in lower:
                # If transcript is largely subtitle credits, discard
                cleaned = re.sub(r"(?i)(?:редактор субтитров|корректор|переводчик|субтитры)[^.!?]*[.!?]?", "", cleaned).strip()

        return cleaned

    def transcribe(
        self,
        audio_data: Union[bytes, bytearray, np.ndarray, str, Path],
        language: str = "ru",
        auto_punctuate: bool = True
    ) -> Dict[str, Any]:
        """
        Transcribes speech audio into text using resident GGML whisper model.

        Args:
            audio_data: WAV bytes, raw PCM, or numpy float32 array
            language: "ru" (default), "en", or "auto"
            auto_punctuate: whether to maintain punctuation marks

        Returns:
            Dict conforming to whisper-cpp-voice-plan.md contract:
            {
                "text": str,
                "language": str,
                "latency_ms": float,
                "model": str,
                "sample_rate": int,
                "duration_sec": float
            }
        """
        t0 = time.perf_counter()
        audio_arr, sample_rate, duration_sec = self.parse_audio_data(audio_data)

        # Empty / near-zero length or pure silence check (amplitude < -60 dB)
        max_amp = float(np.max(np.abs(audio_arr))) if len(audio_arr) > 0 else 0.0
        if len(audio_arr) < 800 or duration_sec < 0.05 or max_amp < 1e-3:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "text": "",
                "language": "ru" if language in ("auto", "", None) else language,
                "latency_ms": round(latency_ms, 2),
                "model": self._active_model_name,
                "sample_rate": sample_rate,
                "duration_sec": round(duration_sec, 2),
            }

        alias = self._active_model_name
        model_instance = self._models_cache.get(alias)
        if model_instance is None:
            try:
                self.load_model(alias or "tiny")
                model_instance = self._models_cache[self._active_model_name]
            except Exception as load_err:
                if alias != "ggml-tiny":
                    print(f"[ASR Engine Warning] Failed to load {alias}, falling back to ggml-tiny: {load_err}")
                    self.load_model("tiny")
                    model_instance = self._models_cache[self._active_model_name]
                else:
                    raise

        # Prepare whisper params
        whisper_params: Dict[str, Any] = {
            "n_processors": 1,
        }
        lang_code = language.strip().lower() if language else "ru"
        if lang_code and lang_code != "auto":
            whisper_params["language"] = lang_code
        else:
            # None triggers whisper.cpp auto-detection without 'unknown language auto' log
            whisper_params["language"] = None

        # Execute transcription
        try:
            segments = model_instance.transcribe(audio_arr, **whisper_params)
            raw_text = " ".join(seg.text for seg in segments)
            text = self._clean_transcript(raw_text)

            # Detect language from segments or default
            detected_lang = lang_code
            if detected_lang == "auto":
                # Check for Cyrillic vs Latin characters in text
                has_cyrillic = bool(re.search(r"[\u0400-\u04FF]", text))
                has_latin = bool(re.search(r"[a-zA-Z]", text))
                if has_cyrillic:
                    detected_lang = "ru"
                elif has_latin:
                    detected_lang = "en"
                else:
                    detected_lang = "ru"

            if not auto_punctuate:
                text = re.sub(r"[^\w\s]", "", text)

        except Exception as exc:
            text = ""
            detected_lang = "ru" if lang_code == "auto" else lang_code
            print(f"[ASR Engine Warning] Transcription failed: {exc}")

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "text": text,
            "language": detected_lang,
            "latency_ms": round(latency_ms, 2),
            "model": self._active_model_name,
            "sample_rate": sample_rate,
            "duration_sec": round(duration_sec, 2),
        }


# Global singleton instance
_whisper_engine_instance: Optional[WhisperEngine] = None


def get_whisper_engine(default_model: str = "tiny") -> WhisperEngine:
    """Returns the singleton WhisperEngine instance."""
    global _whisper_engine_instance
    if _whisper_engine_instance is None:
        _whisper_engine_instance = WhisperEngine(default_model=default_model)
    return _whisper_engine_instance
