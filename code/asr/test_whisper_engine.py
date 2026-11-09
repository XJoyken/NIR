#!/usr/bin/env python3
"""
Unit and Integration Tests for NIR Whisper.cpp ASR Engine.

Verifies:
  1. GGML model discovery and metadata reporting.
  2. In-memory loading and 0ms cached model switching (tiny <-> base).
  3. Audio ingestion parity: WAV 16 kHz, raw PCM, stereo downmixing, sample rate resampling.
  4. Transcription output contract conformity (text, language, latency_ms, model, sample_rate, duration_sec).
  5. Silent and edge-case audio handling without errors.
"""

import io
import math
import wave
import sys
from pathlib import Path
import pytest
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from asr.whisper_engine import WhisperEngine, get_whisper_engine

from asr.download_whisper_models import get_available_models, normalize_model_name


def generate_sine_wav(
    freq: float = 440.0,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.5
) -> bytes:
    """Generates a binary RIFF WAV in-memory for testing."""
    n_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            sample_bytes = val.to_bytes(2, byteorder="little", signed=True)
            for _ in range(channels):
                frames.extend(sample_bytes)
        wf.writeframes(frames)
    return buf.getvalue()


@pytest.fixture(scope="module")
def engine():
    """Provides a shared in-memory WhisperEngine instance."""
    return get_whisper_engine(default_model="tiny")


def test_available_models_metadata():
    """Verifies available model discovery."""
    models = get_available_models()
    assert "ggml-tiny" in models
    assert "ggml-base" in models
    assert models["ggml-tiny"]["exists"] is True
    assert models["ggml-tiny"]["size_mb"] > 50.0


def test_model_name_normalization():
    """Tests normalization of various aliases."""
    assert normalize_model_name("tiny") == "tiny"
    assert normalize_model_name("ggml-tiny") == "tiny"
    assert normalize_model_name("ggml-tiny.bin") == "tiny"
    assert normalize_model_name("base") == "base"
    assert normalize_model_name("ggml-base") == "base"


def test_in_memory_model_switching(engine: WhisperEngine):
    """Verifies dynamic model switching tiny <-> base with 0ms RAM cache hit."""
    # Ensure tiny is active
    engine.load_model("tiny")
    assert engine.active_model == "ggml-tiny"

    # Switch to base
    res_base = engine.switch_model("base")
    assert res_base["status"] == "success"
    assert res_base["active_model"] == "ggml-base"

    # Switch back to tiny (must be cached in RAM with 0 ms latency)
    res_tiny = engine.switch_model("tiny")
    assert res_tiny["status"] == "success"
    assert res_tiny["active_model"] == "ggml-tiny"
    assert res_tiny["cached"] is True
    assert res_tiny["switch_latency_ms"] < 10.0  # RAM cache hit


def test_audio_parsing_16k_mono(engine: WhisperEngine):
    """Verifies parsing of standard 16 kHz mono WAV."""
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=1.0, sample_rate=16000, channels=1)
    arr, sr, dur = engine.parse_audio_data(wav_bytes)

    assert sr == 16000
    assert 0.99 <= dur <= 1.01
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert np.abs(arr).max() > 0.1


def test_audio_parsing_stereo_resampling(engine: WhisperEngine):
    """Verifies that 44.1 kHz stereo is automatically downmixed to mono 16 kHz."""
    wav_bytes = generate_sine_wav(freq=300.0, duration_sec=0.5, sample_rate=44100, channels=2)
    arr, sr, dur = engine.parse_audio_data(wav_bytes)

    assert sr == 16000
    assert 0.49 <= dur <= 0.51
    assert arr.ndim == 1  # Flattened to mono


def test_audio_parsing_raw_pcm(engine: WhisperEngine):
    """Verifies parsing of raw PCM bytes without RIFF header."""
    raw_int16 = (np.sin(np.linspace(0, 100, 16000)) * 10000).astype(np.int16).tobytes()
    arr, sr, dur = engine.parse_audio_data(raw_int16)

    assert sr == 16000
    assert dur == 1.0
    assert arr.dtype == np.float32


def test_transcribe_silent_buffer(engine: WhisperEngine):
    """Verifies that empty/silent buffer returns empty string without error."""
    silent_audio = np.zeros(16000, dtype=np.float32)
    res = engine.transcribe(silent_audio)

    assert isinstance(res, dict)
    assert res["text"] == ""
    assert res["model"] in ("ggml-tiny", "ggml-base")
    assert res["sample_rate"] == 16000
    assert res["duration_sec"] == 1.0
    assert "latency_ms" in res


def test_transcribe_wav_contract(engine: WhisperEngine):
    """Verifies Section 3.1 REST API response contract."""
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=1.5, sample_rate=16000)
    res = engine.transcribe(wav_bytes, language="ru", auto_punctuate=True)

    assert "text" in res
    assert "language" in res
    assert "latency_ms" in res
    assert "model" in res
    assert "sample_rate" in res
    assert "duration_sec" in res
    assert res["sample_rate"] == 16000
    assert res["duration_sec"] == 1.5
    assert res["latency_ms"] >= 0.0


def test_transcribe_speech_ru_benchmark(engine: WhisperEngine):
    """
    Plan Step 4.1: Tests recognition of Russian speech benchmark audio
    ('Отдай все деньги или я тебя прирежу').
    """
    benchmark_wav = SCRIPT_DIR / "test_data" / "ru_threat.wav"
    assert benchmark_wav.exists(), f"Benchmark WAV missing: {benchmark_wav}"

    res = engine.transcribe(benchmark_wav, language="ru")
    assert isinstance(res, dict)
    assert res["language"] == "ru"
    assert len(res["text"]) > 0
    # Must capture key semantic content
    low_text = res["text"].lower()
    assert any(w in low_text for w in ["деньги", "тебя", "отдай", "прележу", "прилижу", "прирежу"])
    assert res["latency_ms"] > 0.0


def test_transcribe_speech_en_benchmark(engine: WhisperEngine):
    """
    Plan Step 4.1: Tests recognition of English speech benchmark audio
    ('Hello shopkeeper, show me what you have for sale').
    """
    benchmark_wav = SCRIPT_DIR / "test_data" / "en_shop.wav"
    assert benchmark_wav.exists(), f"Benchmark WAV missing: {benchmark_wav}"

    res = engine.transcribe(benchmark_wav, language="en")
    assert isinstance(res, dict)
    assert res["language"] == "en"
    assert len(res["text"]) > 0
    low_text = res["text"].lower()
    assert any(w in low_text for w in ["shopkeeper", "sale", "hello", "shop", "show"])
    assert res["latency_ms"] > 0.0


def test_model_switching_transcription_fidelity(engine: WhisperEngine):
    """
    Verifies that switching between tiny and base produces valid transcriptions with both models.
    """
    benchmark_wav = SCRIPT_DIR / "test_data" / "ru_threat.wav"

    # 1. Transcribe with tiny
    engine.switch_model("tiny")
    res_tiny = engine.transcribe(benchmark_wav, language="ru")
    assert res_tiny["model"] == "ggml-tiny"
    assert len(res_tiny["text"]) > 0

    # 2. Transcribe with base
    engine.switch_model("base")
    res_base = engine.transcribe(benchmark_wav, language="ru")
    assert res_base["model"] == "ggml-base"
    assert len(res_base["text"]) > 0

    # 3. Switch back to tiny (must be cached in RAM)
    res_back = engine.switch_model("tiny")
    assert res_back["cached"] is True


def test_voice_to_decision_e2e_pipeline(engine: WhisperEngine):
    """
    Plan Step 4.3: End-to-end Voice-to-Decision Pipeline test:
      Audio WAV -> Whisper.cpp ASR -> INT8 NLU -> Condition c in R^21 -> 6-step DDIM DDM -> 4-step Trajectory
    Verifies:
      1. Aggressive threat audio generates defensive/flee response for coward merchant.
      2. Friendly trade audio generates trade/conversation gesture.
    """
    from demo_e2e_pipeline import NIRDecisionPipeline
    from ddm.constants import NPCGameState

    pipeline = NIRDecisionPipeline()

    # 1. Threat Voice Input
    ru_wav = SCRIPT_DIR / "test_data" / "ru_threat.wav"
    asr_threat = engine.transcribe(ru_wav, language="ru")
    assert len(asr_threat["text"]) > 0

    state_coward = NPCGameState(
        distance_to_player=2.0,
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=False,
        npc_courage=0.10,
        npc_aggression=0.10,
        npc_sociability=0.50,
        reputation_with_player=-0.50,
    )
    decision_threat = pipeline.generate_decision(asr_threat["text"], state_coward)
    assert decision_threat["detected_sentiment"] == "aggressive"
    threat_actions = [s["action_name"] for s in decision_threat["steps"]]
    assert len(threat_actions) == 4
    assert any(a in threat_actions for a in ["SURRENDER_COWER", "STEP_BACK", "FLEE", "CALL_BACKUP"])

    # 2. Trade Voice Input
    en_wav = SCRIPT_DIR / "test_data" / "en_shop.wav"
    asr_trade = engine.transcribe(en_wav, language="en")
    assert len(asr_trade["text"]) > 0

    state_shopkeeper = NPCGameState(
        distance_to_player=3.0,
        is_player_armed=False,
        is_npc_armed=False,
        in_safe_zone=True,
        npc_courage=0.50,
        npc_aggression=0.10,
        npc_sociability=0.80,
        reputation_with_player=0.50,
    )
    decision_trade = pipeline.generate_decision(asr_trade["text"], state_shopkeeper)
    assert decision_trade["detected_intent"] in ("trade", "lore")
    trade_actions = [s["action_name"] for s in decision_trade["steps"]]
    assert len(trade_actions) == 4
    assert any(a in trade_actions for a in ["LOOK_AT_PLAYER", "AGREE_NOD", "TALK_GESTURE", "IDLE"])


def test_default_transcribe_language_is_ru(engine: WhisperEngine):
    """Verifies that engine.transcribe() defaults to 'ru' (Russian)."""
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=0.5, sample_rate=16000)
    res = engine.transcribe(wav_bytes)
    assert res["language"] == "ru"


def test_fallback_on_unresolvable_model(engine: WhisperEngine):
    """Verifies that attempting to load a non-existent model raises an error and keeps engine active."""
    import pytest
    with pytest.raises(Exception):
        engine.switch_model("non_existent_whisper_xyz")
    assert engine.active_model in ("ggml-tiny", "ggml-base")



