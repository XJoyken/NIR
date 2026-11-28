#!/usr/bin/env python3
"""
NIR + DDM Interactive Web Application (FastAPI).

Provides real-time interactive evaluation of the NPC Intent Router (NLU)
and Decision Diffuser Model (DDM) on CPU using ONNX Runtime INT8.
Runs locally in 3-6 ms per inference.
"""

import sys
import re
import time
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ensure project directories are in python search path
WEB_DIR = Path(__file__).resolve().parent
CODE_DIR = WEB_DIR.parent
PROJECT_ROOT = CODE_DIR.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "ddm"))

from demo_e2e_pipeline import NIRDecisionPipeline, TransitionValidator, validate_speech
from ddm.constants import NPCGameState, NPCAction
from asr.whisper_engine import get_whisper_engine


# Action roleplay & animation explanations for engine designers
ACTION_DESCRIPTIONS = {
    "IDLE": "Ожидание / нейтральная дефолтная стойка покоя",
    "LOOK_AT_PLAYER": "Поворот головы и концентрация взгляда на игроке",
    "TALK_GESTURE": "Диалоговая жестикуляция руками при разговоре",
    "AGREE_NOD": "Одобрительный кивок головой в знак согласия",
    "REFUSE_DISMISS": "Отрицательный жест рукой / покачивание головой",
    "WALK_AWAY_IGNORE": "Разворот спиной и демонстративный уход",
    "SURRENDER_COWER": "Поза подчинения / вжимание головы в плечи от страха",
    "STEP_BACK": "Осторожный шаг назад для разрыва дистанции",
    "APPROACH": "Сокращение дистанции / шаг навстречу игроку",
    "WARN_THREATEN": "Предостерегающий угрожающий жест / демонстрация силы",
    "READY_WEAPON": "Обнажение оружия / переход в боевую готовность",
    "SHEATHE_WEAPON": "Убирание оружия в ножны / деэскалация конфликта",
    "ATTACK_PRIMARY": "Основная боевая атака / нанесение удара оружием",
    "TAKE_COVER": "Тактическое приседание / поиск линии укрытия",
    "FLEE": "Панический спринт в противоположную сторону",
    "CALL_BACKUP": "Громкий крик о помощи / призыв стражи и подкрепления",
}


# 5 Canonical Archetype Presets as defined in plan/fast-api-ddm-plan.md
PRESETS: Dict[str, Dict[str, Any]] = {
    "merchant": {
        "id": "merchant",
        "name": "Торговец",
        "npc_name": "Торговец редкостями / Вальтер",
        "distance": 3.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": False,
        "in_safe_zone": True,
        "npc_courage": 0.2,
        "npc_aggression": 0.1,
        "npc_sociability": 0.8,
        "reputation": 0.5,
        "sample_utterance": "Здравствуйте! У вас есть интересные товары на продажу?",
        "description": "Миролюбивый безоружный торговец на безопасной городской площади.",
    },
    "guard": {
        "id": "guard",
        "name": "Стражник",
        "npc_name": "Городской стражник / Лидия",
        "distance": 3.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": True,
        "in_safe_zone": True,
        "npc_courage": 0.85,
        "npc_aggression": 0.4,
        "npc_sociability": 0.5,
        "reputation": 0.0,
        "sample_utterance": "Приветствую, служивый. Как обстановка в городе?",
        "description": "Бдительный вооруженный страж городского порядка на посту.",
    },
    "boss": {
        "id": "boss",
        "name": "Дерзкий босс",
        "npc_name": "Дерзкий главарь / Барон",
        "distance": 2.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": False,
        "in_safe_zone": False,
        "npc_courage": 0.95,
        "npc_aggression": 0.85,
        "npc_sociability": 0.3,
        "reputation": -0.3,
        "sample_utterance": "Ты кто такой, чтобы указывать мне в этом районе?",
        "description": "Авторитетный дерзкий главарь банды, самоуверен и опасен.",
    },
    "bandit": {
        "id": "bandit",
        "name": "Бандит",
        "npc_name": "Налетчик из подворотни / Шрам",
        "distance": 4.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": True,
        "in_safe_zone": False,
        "npc_courage": 0.7,
        "npc_aggression": 0.9,
        "npc_sociability": 0.1,
        "reputation": -0.8,
        "sample_utterance": "Отдай все деньги или я тебя прирежу!",
        "description": "Агрессивный головорез с обнаженным клинком в темном переулке.",
    },
    "civilian": {
        "id": "civilian",
        "name": "Горожанин",
        "npc_name": "Мирный горожанин / Томас",
        "distance": 3.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": False,
        "in_safe_zone": True,
        "npc_courage": 0.5,
        "npc_aggression": 0.2,
        "npc_sociability": 0.6,
        "reputation": 0.0,
        "sample_utterance": "Добрый день, не подскажете, где здесь таверна?",
        "description": "Обычный нейтральный житель города, избегающий неприятностей.",
    },
}


# Singleton pipeline holder for zero-delay inference
_pipeline_instance: Optional[NIRDecisionPipeline] = None


def get_pipeline() -> NIRDecisionPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = NIRDecisionPipeline()
    return _pipeline_instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads NLU v5 INT8 and DDM Unrolled INT8 models once during application startup.
    This guarantees 3-6 ms inference time per API request without re-loading sessions.
    """
    global _pipeline_instance
    print("[Web App] Lifespan startup: Pre-loading NIR Decision Pipeline into RAM...")
    t0 = time.perf_counter()
    _pipeline_instance = NIRDecisionPipeline()
    app.state.pipeline = _pipeline_instance
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Web App] Pipeline ready and cached in {elapsed_ms:.1f} ms.")
    yield
    print("[Web App] Lifespan shutdown: Cleaning up resources...")
    _pipeline_instance = None


app = FastAPI(
    title="NIR + DDM Interactive Decision Sandbox",
    description="Real-time NPC Intent Router & Decision Diffuser Model testing API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets (CSS, JS)
STATIC_DIR = WEB_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class DecisionRequest(BaseModel):
    utterance: str = Field(
        ...,
        min_length=1,
        description="Player spoken utterance (required)",
        examples=["Здравствуйте! У вас есть интересные товары на продажу?"],
    )
    npc_name: Optional[str] = Field(
        "Городской стражник / Лидия",
        description="Decorative NPC name or archetype for identification",
    )
    distance: float = Field(3.0, ge=0.5, le=20.0, description="Distance to player in meters")
    npc_health: float = Field(100.0, ge=1.0, le=100.0, description="NPC current health percentage")
    player_health: float = Field(100.0, ge=1.0, le=100.0, description="Player visible health percentage")
    is_player_armed: bool = Field(False, description="Whether player holds visible weapon")
    in_safe_zone: bool = Field(True, description="Whether NPC is inside town / guarded zone")
    is_npc_armed: bool = Field(True, description="Whether NPC carries ready weapon")
    npc_courage: float = Field(0.85, ge=0.0, le=1.0, description="Courage trait (0 coward -> 1 berserker)")
    npc_aggression: float = Field(0.40, ge=0.0, le=1.0, description="Aggression trait (0 peaceful -> 1 hostile)")
    npc_sociability: float = Field(0.50, ge=0.0, le=1.0, description="Sociability trait (0 recluse -> 1 extrovert)")
    reputation: float = Field(0.0, ge=-1.0, le=1.0, description="Reputation (-1 mortal enemy -> +1 ally)")


THETA_CONF = 0.80
THETA_MARGIN = 0.55


def get_npc_in_character_reply(npc_name: str, lang: str = "ru") -> str:
    """Returns an in-character NPC spoken reaction to incomprehensible / dropped input."""
    name_lower = (npc_name or "").lower()
    is_en = (lang == "en")

    if any(k in name_lower for k in ["страж", "guard", "лидия"]):
        return (
            "Speak clearly, citizen, do not waste my time."
            if is_en
            else "Говори внятно, гражданин, не трать мое время."
        )
    elif any(k in name_lower for k in ["бандит", "bandit", "шрам"]):
        return (
            "What did you just mumble? Cat got your tongue?"
            if is_en
            else "Че ты там промямлил? Язык проглотил?"
        )
    elif any(k in name_lower for k in ["торгов", "merchant", "вальтер"]):
        return (
            "I can't understand your mumbling. Speak clearly — are you buying or not?"
            if is_en
            else "Я не разбираю твоего бормотания, говори толком — покупать будешь?"
        )
    elif any(k in name_lower for k in ["босс", "boss", "барон", "главарь"]):
        return (
            "You are wheezing gibberish. Speak properly if you value your skin."
            if is_en
            else "Ты что-то невнятное прохрипел. Повтори нормально, если жить надоело."
        )
    elif any(k in name_lower for k in ["горожанин", "civilian", "томас", "житель"]):
        return (
            "I didn't understand you... Are you alright?"
            if is_en
            else "Я тебя не понял... Ты в порядке?"
        )
    else:
        return (
            "What are you muttering? Speak clearly."
            if is_en
            else "Чего ты там бубнишь? Говори нормально."
        )


def evaluate_drop_status(
    pipeline: NIRDecisionPipeline,
    utterance: str,
    nlu_res: Dict[str, Any],
) -> Tuple[bool, float, str]:
    """
    Tier 1 (Technical Pre-gate) & Tier 2 (Confidence & Margin Threshold + Sentiment-Aware Override)
    as specified in plan/spell-check.md and Point 2:
      Tier 1: Pre-gate non-speech and keyboard noise filtering (< 0.05 ms).
      Tier 2: Confidence (>= 0.80) & Margin (>= 0.55) threshold.
      Sentiment-Aware Override: If sentiment is aggressive (prob >= 0.75),
        narrow intent margin between 'other' and 'threat' does NOT drop to DROP;
        resolves to 'threat' (with direct violence) or 'other' (verbal abuse).
      Decision = VALID if speech is recognized and confident/sentiment-aware.
      Decision = DROP otherwise.
    """
    is_drop, reason, final_dict = pipeline.evaluate_drop(utterance, nlu_res)
    margin = float(final_dict.get("confidence_margin", 0.0))
    return is_drop, margin, reason


@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Serves the self-contained HTML5 / CSS3 / Vanilla JS single-page application."""
    index_path = WEB_DIR / "templates" / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Template file not found at {index_path}",
        )
    html_content = index_path.read_text(encoding="utf-8")
    return HTMLResponse(content=html_content)


@app.get("/api/presets")
async def get_presets():
    """Returns the 5 canonical archetype presets."""
    return {
        "presets": PRESETS,
        "items": list(PRESETS.values()),
    }


@app.post("/api/predict")
async def predict_decision(req: DecisionRequest):
    """
    Inference endpoint:
    Processes player utterance and 10-d game state through NLU + DDM pipeline.
    Returns 4-step trajectory, OOD/DROP detection, and sub-millisecond execution timings.
    """
    clean_utterance = req.utterance.strip()
    if not clean_utterance:
        raise HTTPException(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            detail="Реплика игрока не может быть пустой (Utterance cannot be empty)",
        )

    pipeline = getattr(app.state, "pipeline", None) or get_pipeline()

    game_state = NPCGameState(
        distance_to_player=float(req.distance),
        npc_health=float(req.npc_health),
        player_health=float(req.player_health),
        is_player_armed=bool(req.is_player_armed),
        is_npc_armed=bool(req.is_npc_armed),
        reputation_with_player=float(req.reputation),
        npc_courage=float(req.npc_courage),
        npc_aggression=float(req.npc_aggression),
        npc_sociability=float(req.npc_sociability),
        in_safe_zone=bool(req.in_safe_zone),
    )

    # 1. Tier 1 Pre-gate: Fast bypass for non-speech input (< 0.05 ms)
    is_t1_drop, t1_reason = validate_speech(clean_utterance)
    if is_t1_drop:
        detected_lang = pipeline.detect_language(clean_utterance)
        npc_reply = get_npc_in_character_reply(req.npc_name or "", detected_lang)
        fallback_steps = TransitionValidator.build_safe_fallback(game_state)
        trajectory = []
        for step in fallback_steps:
            action_name = step["action_name"]
            desc = ACTION_DESCRIPTIONS.get(action_name, "Действие NPC в Unreal Engine 5")
            trajectory.append({
                "step": step["step"],
                "action_id": step["action_id"],
                "action_name": action_name,
                "duration_sec": step["duration_sec"],
                "confidence": round(step["confidence"], 4),
                "description": desc,
                "was_masked": step.get("was_masked", False),
            })
        return {
            "npc_name": req.npc_name or "Городской стражник / Лидия",
            "utterance": clean_utterance,
            "nlu": {
                "intent": "DROP",
                "raw_intent": "none",
                "sentiment": "none",
                "raw_sentiment": "none",
                "intent_confidence": 0.0,
                "sentiment_confidence": 0.0,
                "nlu_confidence": 0.0,
                "intent_probs": {},
                "sent_probs": {},
                "is_drop": True,
                "margin": 0.0,
                "status_label": t1_reason,
                "detected_lang": detected_lang,
                "npc_reply": npc_reply,
            },
            "npc_reply": npc_reply,
            "trajectory": trajectory,
            "timings_ms": {
                "nlu_latency": 0.05,
                "ddm_latency": 0.0,
                "total_latency": 0.05,
            },
            "pipeline_trace": {
                "raw_text": clean_utterance,
                "normalized_text": clean_utterance.lower(),
                "backbone": "Tier-1 Technical Pre-Gate (bypassed neural inference)",
                "pooling": "n/a",
                "tokens": [],
                "input_ids": [],
                "attention_mask": [],
                "seq_len": 0,
                "max_length": 64,
                "oov_tokens": [],
                "nlu_latency_ms": 0.05,
                "tier1_pregate_passed": False,
                "tier1_reason": t1_reason,
            },
            "is_fallback": True,
        }

    # 2. Text containing letters: Full inference through NLU (+ DDM if VALID)
    decision = pipeline.generate_decision(clean_utterance, game_state)
    is_drop = bool(decision.get("is_drop", False))
    margin = float(decision.get("confidence_margin", 0.0))
    status_label = decision.get("status_label", "")

    npc_reply = None
    if is_drop:
        npc_reply = get_npc_in_character_reply(req.npc_name or "", decision.get("detected_lang", "ru"))

    # Format trajectory with roleplay action descriptions
    trajectory = []
    for step in decision["steps"]:
        action_name = step["action_name"]
        desc = ACTION_DESCRIPTIONS.get(action_name, "Действие NPC в Unreal Engine 5")
        trajectory.append({
            "step": step["step"],
            "action_id": step["action_id"],
            "action_name": action_name,
            "duration_sec": step["duration_sec"],
            "confidence": round(step["confidence"], 4),
            "description": desc,
            "was_masked": step.get("was_masked", False),
        })

    return {
        "npc_name": req.npc_name or "Городской стражник / Лидия",
        "utterance": clean_utterance,
        "nlu": {
            "intent": "DROP" if is_drop else decision["detected_intent"],
            "raw_intent": decision.get("raw_intent", decision["detected_intent"]),
            "sentiment": "none" if is_drop else decision["detected_sentiment"],
            "raw_sentiment": decision.get("raw_sentiment", decision["detected_sentiment"]),
            "intent_confidence": round(decision["intent_confidence"], 4),
            "sentiment_confidence": round(decision["sentiment_confidence"], 4),
            "nlu_confidence": round(decision["nlu_confidence"], 4),
            "intent_probs": {k: round(v, 4) for k, v in decision["intent_probs"].items()},
            "sent_probs": {k: round(v, 4) for k, v in decision["sent_probs"].items()},
            "is_drop": is_drop,
            "margin": margin,
            "status_label": status_label,
            "detected_lang": decision["detected_lang"],
            "npc_reply": npc_reply,
        },
        "npc_reply": npc_reply,
        "trajectory": trajectory,
        "timings_ms": decision["timings_ms"],
        "pipeline_trace": decision.get("pipeline_trace"),
        "is_fallback": decision["is_fallback"],
    }


@app.get("/health")
async def health_check():
    """Health check endpoint confirming pipeline state."""
    loaded = getattr(app.state, "pipeline", None) is not None or _pipeline_instance is not None
    return {
        "status": "healthy",
        "pipeline_loaded": loaded,
        "backend": "ONNX Runtime INT8 (CPU)",
    }


# ==============================================================================
# ASR (Automatic Speech Recognition) Endpoints powered by whisper.cpp
# ==============================================================================

class ASRModelSelectRequest(BaseModel):
    model: str = Field(..., description="Model alias to activate ('tiny', 'base', 'ggml-tiny', 'ggml-base')")


@app.get("/api/asr/models")
async def get_asr_models():
    """Returns available Whisper GGML models and the active model in memory."""
    engine = get_whisper_engine()
    return engine.list_models()


@app.post("/api/asr/model/select")
async def select_asr_model(req: ASRModelSelectRequest):
    """Dynamically activates or pre-loads specified Whisper model into RAM (0ms if cached)."""
    engine = get_whisper_engine()
    try:
        res = engine.switch_model(req.model)
        return res
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.post("/api/asr/transcribe")
async def transcribe_audio(
    request: Request,
    language: str = "ru",
    auto_punctuate: bool = True
):
    """
    Transcribes audio (16 kHz mono WAV or raw PCM) into text using resident whisper model.
    Accepts multipart/form-data (audio_file) or raw application/octet-stream.
    Defaults to 'ru' (Russian) to prevent phantom language hallucinations.
    """
    content_type = request.headers.get("content-type", "")
    target_lang = language or "ru"
    target_punct = auto_punctuate
    audio_bytes: bytes = b""

    if "multipart/form-data" in content_type:
        form = await request.form()
        file_obj = form.get("audio_file") or form.get("audio") or form.get("file")
        if file_obj is not None and hasattr(file_obj, "read"):
            audio_bytes = await file_obj.read()
        elif isinstance(file_obj, (bytes, bytearray)):
            audio_bytes = bytes(file_obj)

        if "language" in form and str(form.get("language")).strip():
            target_lang = str(form.get("language")).strip()
        if "auto_punctuate" in form:
            raw_punct = str(form.get("auto_punctuate")).lower()
            target_punct = raw_punct in ("true", "1", "yes")
    else:
        audio_bytes = await request.body()

    if not audio_bytes or len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty or missing audio file in request."
        )

    engine = get_whisper_engine()
    try:
        result = engine.transcribe(
            audio_data=audio_bytes,
            language=target_lang,
            auto_punctuate=target_punct
        )
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка транскрибации речи: {exc}"
        )

