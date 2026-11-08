"""
NIR ASR (Automatic Speech Recognition) Package powered by whisper.cpp.
Provides ultra-low-latency in-memory speech-to-text inference.
"""

from .whisper_engine import WhisperEngine, get_whisper_engine

__all__ = ["WhisperEngine", "get_whisper_engine"]
