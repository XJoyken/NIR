#!/usr/bin/env python3
"""
NIR + DDM Interactive Web Application (FastAPI).

Provides real-time interactive evaluation of the NPC Intent Router (NLU)
and Decision Diffuser Model (DDM) on CPU using ONNX Runtime INT8.
Runs locally in 3-6 ms per inference.
"""

import sys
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

from demo_e2e_pipeline import NIRDecisionPipeline, TransitionValidator
from ddm.constants import NPCGameState, NPCAction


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


def evaluate_drop_status(
    pipeline: NIRDecisionPipeline,
    utterance: str,
    nlu_res: Dict[str, Any],
) -> Tuple[bool, float, str]:
    """
    Determines if input is Out-Of-Domain (OOD) / gibberish (DROP)
    using character composition, classification confidence, margin between top 2 classes,
    and subword fragmentation.
    """
    clean_text = utterance.strip()
    
    # 1. Punctuation / symbol-only check (e.g. "???", "!...", "---")
    if not any(c.isalnum() for c in clean_text):
        return True, 0.0, "DROP: Непонятная речь (только знаки препинания / символы)"

    # 2. Stray single non-word character check (e.g. "1", "z", "ж")
    valid_single_chars = {"я", "и", "а", "о", "у", "в", "с", "к", "i", "a"}
    if len(clean_text) == 1 and clean_text.lower() not in valid_single_chars:
        return True, 0.0, "DROP: Непонятная речь (одиночный символ без контекста)"

    intent_probs = nlu_res.get("intent_probs", {})
    sent_probs = nlu_res.get("sent_probs", {})
    
    sorted_intent_probs = sorted(intent_probs.values(), reverse=True) if intent_probs else [1.0, 0.0]
    margin = float(sorted_intent_probs[0] - sorted_intent_probs[1]) if len(sorted_intent_probs) > 1 else 1.0
    top_intent_prob = sorted_intent_probs[0] if sorted_intent_probs else 1.0
    top_sent_prob = max(sent_probs.values()) if sent_probs else 1.0
    min_nlu_conf = min(top_intent_prob, top_sent_prob)

    lang = nlu_res.get("detected_lang") or nlu_res.get("lang") or pipeline.detect_language(clean_text)
    tok = pipeline.tokenizers.get(lang)
    is_gibberish = False
    has_unk = False

    if tok is not None:
        enc = tok.encode(clean_text)
        content_tokens = [t for t in enc.tokens if t not in ("[CLS]", "[SEP]", "<s>", "</s>")]
        has_unk = any(t in ("[UNK]", "<unk>") for t in content_tokens)
        words = clean_text.split()
        subwords = [t for t in content_tokens if t.startswith("##") or len(t) == 1]
        if (
            len(words) <= 2
            and len(clean_text) > 5
            and len(subwords) >= 3
            and (len(subwords) / max(len(content_tokens), 1)) > 0.6
        ):
            is_gibberish = True

    is_drop = False
    if min_nlu_conf < 0.45 or margin < 0.20:
        is_drop = True
        status_label = "DROP: Непонятная речь (низкая уверенность NLU)"
    elif has_unk:
        is_drop = True
        status_label = "DROP: Неизвестные токены / OOV (NPC переспросит игрока)"
    elif is_gibberish:
        is_drop = True
        status_label = "DROP: Непонятная речь (NPC переспросит игрока)"
    else:
        status_label = f"Внятная речь (VALID, уверенность {min_nlu_conf * 100:.1f}%)"

    return is_drop, round(margin, 4), status_label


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
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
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

    # 1. Full E2E inference through the INT8 pipeline (single forward pass)
    decision_raw = pipeline.generate_decision(clean_utterance, game_state)

    # 2. DROP / OOD analysis
    is_drop, margin, status_label = evaluate_drop_status(pipeline, clean_utterance, decision_raw)

    # If speech is gibberish/OOD, transition validator forces fallback behavior
    is_fallback = decision_raw["is_fallback"] or is_drop
    raw_steps = decision_raw["steps"]
    if is_drop and not decision_raw["is_fallback"]:
        fallback_steps = TransitionValidator.build_safe_fallback(game_state)
        raw_steps = fallback_steps
        is_fallback = True

    # 3. Format trajectory with roleplay action descriptions
    trajectory = []
    for step in raw_steps:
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
            "intent": decision_raw["detected_intent"],
            "sentiment": decision_raw["detected_sentiment"],
            "intent_confidence": round(decision_raw["intent_confidence"], 4),
            "sentiment_confidence": round(decision_raw["sentiment_confidence"], 4),
            "nlu_confidence": round(decision_raw["nlu_confidence"], 4),
            "intent_probs": {k: round(v, 4) for k, v in decision_raw["intent_probs"].items()},
            "sent_probs": {k: round(v, 4) for k, v in decision_raw["sent_probs"].items()},
            "is_drop": is_drop,
            "margin": margin,
            "status_label": status_label,
            "detected_lang": decision_raw["detected_lang"],
        },
        "trajectory": trajectory,
        "timings_ms": decision_raw["timings_ms"],
        "is_fallback": is_fallback,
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
