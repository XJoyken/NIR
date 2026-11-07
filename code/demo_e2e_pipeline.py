#!/usr/bin/env python3
"""
NIR End-to-End Pipeline & Integration Demo (Step 3.2).

Demonstrates the complete autonomous NPC intelligence chain:
  1. Player Utterance (RU / EN)
  2. NLU Intent & Sentiment Router v5 (INT8 ONNX Runtime)
  3. Game State Integration (10-d normalized vector)
  4. Condition Vector c in R^21
  5. Decision Diffuser Model (DDM) 6-step DDIM (INT8 Unrolled ONNX Runtime)
  6. Transition Validator & Action Masking Layer
  7. Final 4-step Tactical Trajectory Plan for Unreal Engine 5 Execution

Tests and validates the 5 canonical roleplay scenarios specified in plan/v4-to-ue-plan.md.
"""

import sys
import re
import time
import pickle
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "ddm"))

from ddm.constants import (
    NPCAction,
    ACTION_NAMES,
    NUM_ACTIONS,
    HORIZON,
    INTENTS,
    INTENT2ID,
    ID2INTENT,
    SENTIMENTS,
    SENT2ID,
    ID2SENT,
    NPCGameState,
    build_condition_vector,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


class TransitionValidator:
    """
    Python reference implementation of Unreal Engine 5 UNPCTransitionValidator.
    Performs Confidence Guard verification, Unarmed Action Masking, and Safe Zone checks.
    """

    ACTION_DURATIONS = {
        NPCAction.IDLE: 1.5,
        NPCAction.LOOK_AT_PLAYER: 1.0,
        NPCAction.TALK_GESTURE: 2.0,
        NPCAction.AGREE_NOD: 1.2,
        NPCAction.REFUSE_DISMISS: 1.5,
        NPCAction.WALK_AWAY_IGNORE: 3.0,
        NPCAction.SURRENDER_COWER: 2.5,
        NPCAction.STEP_BACK: 1.5,
        NPCAction.APPROACH: 2.0,
        NPCAction.WARN_THREATEN: 2.0,
        NPCAction.READY_WEAPON: 1.2,
        NPCAction.SHEATHE_WEAPON: 1.2,
        NPCAction.ATTACK_PRIMARY: 1.0,
        NPCAction.TAKE_COVER: 2.5,
        NPCAction.FLEE: 3.5,
        NPCAction.CALL_BACKUP: 2.0,
    }

    FORBIDDEN_UNARMED = {
        NPCAction.READY_WEAPON,
        NPCAction.SHEATHE_WEAPON,
        NPCAction.ATTACK_PRIMARY,
    }

    @classmethod
    def validate_and_mask_plan(
        cls,
        raw_actions: List[NPCAction],
        action_probs: np.ndarray,
        game_state: NPCGameState,
        nlu_confidence: float,
        confidence_threshold: float = 0.45,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Applies confidence guard and action masking to ensure 100% valid actions.
        Returns: (steps, is_fallback)
        """
        if nlu_confidence < confidence_threshold:
            fallback_steps = cls.build_safe_fallback(game_state)
            return fallback_steps, True

        validated_steps = []
        for step_idx, action in enumerate(raw_actions):
            final_action = action

            # Mask 1: Unarmed NPC cannot use weapons
            if not game_state.is_npc_armed and final_action in cls.FORBIDDEN_UNARMED:
                if final_action == NPCAction.READY_WEAPON:
                    final_action = NPCAction.STEP_BACK if (game_state.is_player_armed or game_state.npc_courage < 0.4) else NPCAction.WARN_THREATEN
                elif final_action == NPCAction.SHEATHE_WEAPON:
                    final_action = NPCAction.IDLE
                elif final_action == NPCAction.ATTACK_PRIMARY:
                    if game_state.npc_courage < 0.4:
                        final_action = NPCAction.FLEE if step_idx >= 2 else NPCAction.SURRENDER_COWER
                    elif game_state.in_safe_zone or game_state.npc_aggression < 0.6:
                        final_action = NPCAction.CALL_BACKUP
                    else:
                        final_action = NPCAction.WARN_THREATEN

            # Mask 2: Safe Zone prohibits lethal attacks
            if game_state.in_safe_zone and final_action == NPCAction.ATTACK_PRIMARY:
                final_action = NPCAction.WARN_THREATEN if game_state.npc_courage >= 0.5 else NPCAction.CALL_BACKUP

            # Mask 3: Coward under armed threat cannot charge
            if game_state.npc_courage < 0.3 and game_state.is_player_armed and final_action == NPCAction.ATTACK_PRIMARY:
                final_action = NPCAction.FLEE

            prob = float(action_probs[step_idx, int(final_action)]) if action_probs is not None else 0.9
            duration = cls.ACTION_DURATIONS.get(final_action, 1.5)

            validated_steps.append({
                "step": step_idx,
                "action_id": int(final_action),
                "action_name": final_action.name,
                "confidence": prob,
                "duration_sec": duration,
                "was_masked": (final_action != action),
            })

        return validated_steps, False

    @classmethod
    def build_safe_fallback(cls, game_state: NPCGameState) -> List[Dict[str, Any]]:
        """Safe fallback plan when NLU confidence is below safe threshold."""
        if game_state.is_player_armed or game_state.reputation_with_player < -0.3:
            if game_state.is_npc_armed and game_state.npc_courage >= 0.5:
                seq = [NPCAction.READY_WEAPON, NPCAction.WARN_THREATEN, NPCAction.STEP_BACK, NPCAction.LOOK_AT_PLAYER]
            else:
                seq = [NPCAction.SURRENDER_COWER, NPCAction.STEP_BACK, NPCAction.CALL_BACKUP, NPCAction.FLEE]
        else:
            seq = [NPCAction.LOOK_AT_PLAYER, NPCAction.TALK_GESTURE, NPCAction.AGREE_NOD, NPCAction.IDLE]

        steps = []
        for i, a in enumerate(seq):
            steps.append({
                "step": i,
                "action_id": int(a),
                "action_name": a.name,
                "confidence": 0.85,
                "duration_sec": cls.ACTION_DURATIONS.get(a, 1.5),
                "was_masked": False,
            })
        return steps


THETA_CONF = 0.80
THETA_MARGIN = 0.55


def validate_speech(text: str) -> Tuple[bool, str]:
    """
    Tier 1 (Technical Pre-gate):
    Instantly filters obvious non-speech inputs without running neural networks:
    1. Empty or whitespace-only
    2. Pure punctuation or symbols (e.g. "???", "!...", "---", "/\\//")
    3. Pure digits without text (e.g. "123456", "000", "123123///???")
    4. Code / template tokens / engine tags (e.g. "<script>", "%s", "[debug]", "{{var}}")
    5. Stray single non-word character (e.g. "1", "z", "ж")
    
    Any input containing meaningful text/letters proceeds to Tier 2.
    Returns (is_drop, reason_str).
    """
    clean_text = (text or "").strip()
    if not clean_text:
        return True, "DROP: Пустая реплика (отсутствует текст)"

    has_letters = any(c.isalpha() for c in clean_text)
    if not has_letters:
        has_digits = any(c.isdigit() for c in clean_text)
        if has_digits:
            return True, "DROP: Числовой ввод без текста"
        return True, "DROP: Бессмысленный набор символов (только знаки препинания / символы)"

    valid_single_chars = {"я", "и", "а", "о", "у", "в", "с", "к", "i", "a"}
    if len(clean_text) == 1 and clean_text.lower() not in valid_single_chars:
        return True, "DROP: Непонятная речь (одиночный символ без контекста)"

    lower_text = clean_text.lower()
    if (
        (lower_text.startswith("<") and lower_text.endswith(">"))
        or (lower_text.startswith("[") and lower_text.endswith("]"))
        or (lower_text.startswith("{{") and lower_text.endswith("}}"))
        or (lower_text.startswith("${") and lower_text.endswith("}"))
        or bool(re.fullmatch(r"%\w+", lower_text))
        or "<script" in lower_text
    ):
        return True, "DROP: Служебные теги движка / программный код"

    return False, ""


class NIRDecisionPipeline:
    """
    End-to-End Autonomous NPC Decision-Making Pipeline.
    Combines NLU v5 (RU/EN) and DDM Unrolled INT8 ONNX models with Transition Validation.
    """

    def __init__(
        self,
        model_v5_dir: Optional[Path] = None,
        ddm_dir: Optional[Path] = None,
    ):
        if model_v5_dir is None:
            model_v5_dir = PROJECT_ROOT / "code" / "model-versions" / "v5"
        if ddm_dir is None:
            ddm_dir = PROJECT_ROOT / "code" / "model-versions" / "ddm"

        self.model_v5_dir = Path(model_v5_dir)
        self.ddm_dir = Path(ddm_dir)

        print("[Pipeline] Initializing NIR Decision Pipeline...")
        t0 = time.perf_counter()

        # 1. Load NLU Metadata & Tokenizers
        self.nlu_meta = {}
        self.tokenizers = {}
        for lang in ["ru", "en"]:
            meta_path = self.model_v5_dir / f"nir_meta_{lang}.pkl"
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self.nlu_meta[lang] = meta
            self.tokenizers[lang] = Tokenizer.from_str(meta["tokenizer_json"])

        # 2. Load NLU ONNX Sessions (INT8)
        self.nlu_sessions = {}
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1

        for lang in ["ru", "en"]:
            onnx_path = self.model_v5_dir / f"nir_nlu_{lang}_int8.onnx"
            self.nlu_sessions[lang] = ort.InferenceSession(
                str(onnx_path),
                sess_opts,
                providers=["CPUExecutionProvider"],
            )

        # 3. Load DDM Unrolled ONNX Session (INT8)
        ddm_onnx_path = self.ddm_dir / "nir_diffuser_unrolled_int8.onnx"
        self.ddm_session = ort.InferenceSession(
            str(ddm_onnx_path),
            sess_opts,
            providers=["CPUExecutionProvider"],
        )

        init_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[Pipeline] Ready in {init_ms:.1f} ms! ONNX Runtime INT8 on CPU Execution Provider.")

    def detect_language(self, text: str) -> str:
        """Heuristic language detection based on Cyrillic unicode range."""
        for ch in text:
            if "\u0400" <= ch <= "\u04FF":
                return "ru"
        return "en"

    def predict_nlu_raw(self, text: str, lang: Optional[str] = None) -> Dict[str, Any]:
        """Runs raw NLU Intent & Sentiment prediction using INT8 ONNX session."""
        if lang is None:
            lang = self.detect_language(text)

        tok = self.tokenizers[lang]
        meta = self.nlu_meta[lang]
        sess = self.nlu_sessions[lang]
        max_len = meta.get("max_length", 64)
        unk_id = meta.get("unk_token_id", 0)

        t0 = time.perf_counter()
        enc = tok.encode(text)
        ids = enc.ids if enc.ids else [unk_id]
        if len(ids) > max_len:
            ids = ids[:max_len]
        mask = [1] * len(ids)

        ort_inputs = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.array([mask], dtype=np.int64),
        }
        outputs = sess.run(None, ort_inputs)
        intent_logits = outputs[0][0]
        sent_logits = outputs[1][0]

        intent_probs = softmax(intent_logits)
        sent_probs = softmax(sent_logits)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        id2intent = meta.get("id2intent", ID2INTENT)
        id2sent = meta.get("id2sent", ID2SENT)

        top_i_id = int(np.argmax(intent_probs))
        top_s_id = int(np.argmax(sent_probs))

        sorted_intent_probs = sorted(intent_probs, reverse=True)
        confidence_margin = float(sorted_intent_probs[0] - sorted_intent_probs[1]) if len(sorted_intent_probs) > 1 else 1.0

        return {
            "lang": lang,
            "intent": id2intent[top_i_id],
            "raw_intent": id2intent[top_i_id],
            "intent_prob": float(intent_probs[top_i_id]),
            "sentiment": id2sent[top_s_id],
            "raw_sentiment": id2sent[top_s_id],
            "sentiment_prob": float(sent_probs[top_s_id]),
            "intent_probs": {id2intent[i]: float(intent_probs[i]) for i in range(len(intent_probs))},
            "sent_probs": {id2sent[i]: float(sent_probs[i]) for i in range(len(sent_probs))},
            "confidence_margin": round(confidence_margin, 4),
            "latency_ms": latency_ms,
        }

    def evaluate_drop(self, text: str, nlu_raw: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Evaluates 2-tier DROP status according to plan/spell-check.md:
          VALID if P(top1) >= 0.80 and Margin = (P(top1) - P(top2)) >= 0.55.
          DROP otherwise.
        Also evaluates constituent subclauses for compound multi-intent sentences.
        Returns: (is_drop, status_label, final_nlu_dict)
        """
        clean_text = (text or "").strip()

        # Tier 1 Pre-gate
        is_t1_drop, t1_reason = validate_speech(clean_text)
        if is_t1_drop:
            dropped = dict(nlu_raw)
            dropped["raw_intent"] = dropped.get("intent", "none")
            dropped["raw_sentiment"] = dropped.get("sentiment", "none")
            dropped["intent"] = "DROP"
            dropped["sentiment"] = "none"
            dropped["is_drop"] = True
            dropped["confidence_margin"] = 0.0
            dropped["status_label"] = t1_reason
            return True, t1_reason, dropped

        # Check for pure unknown tokens across entire content
        lang = nlu_raw.get("lang") or self.detect_language(clean_text)
        tok = self.tokenizers.get(lang)
        if tok is not None:
            enc = tok.encode(clean_text)
            content_tokens = [t for t in enc.tokens if t not in ("[CLS]", "[SEP]", "<s>", "</s>")]
            if content_tokens and all(t in ("[UNK]", "<unk>") for t in content_tokens):
                reason = "DROP: Неизвестные токены / OOV (слова не из словаря модели)"
                dropped = dict(nlu_raw)
                dropped["raw_intent"] = dropped.get("intent", "none")
                dropped["raw_sentiment"] = dropped.get("sentiment", "none")
                dropped["intent"] = "DROP"
                dropped["sentiment"] = "none"
                dropped["is_drop"] = True
                dropped["status_label"] = reason
                return True, reason, dropped

        # Tier 2 Thresholds on full utterance
        intent_probs = nlu_raw.get("intent_probs", {})
        sorted_probs = sorted(intent_probs.values(), reverse=True) if intent_probs else [0.0, 0.0]
        top1 = sorted_probs[0] if len(sorted_probs) > 0 else 0.0
        top2 = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        margin = float(top1 - top2)

        if top1 >= THETA_CONF and margin >= THETA_MARGIN:
            status_label = f"Внятная речь (VALID, уверенность {top1 * 100:.1f}%, отрыв {margin * 100:.1f}%)"
            valid_dict = dict(nlu_raw)
            valid_dict["is_drop"] = False
            valid_dict["status_label"] = status_label
            valid_dict["confidence_margin"] = round(margin, 4)
            return False, status_label, valid_dict

        # Check subclauses for compound utterances (e.g. 'здарова, покажи товары')
        clauses = [c.strip() for c in re.split(r"[,;!?]+", clean_text) if len(c.strip()) >= 2]
        if len(clauses) > 1:
            passing_clauses = []
            for c in clauses:
                c_drop, _ = validate_speech(c)
                if c_drop:
                    continue
                c_raw = self.predict_nlu_raw(c, lang=lang)
                c_probs = sorted(c_raw["intent_probs"].values(), reverse=True)
                c_top1 = c_probs[0] if len(c_probs) > 0 else 0.0
                c_top2 = c_probs[1] if len(c_probs) > 1 else 0.0
                c_margin = float(c_top1 - c_top2)
                if c_top1 >= THETA_CONF and c_margin >= THETA_MARGIN:
                    passing_clauses.append((c, c_raw, c_top1, c_margin))

            if passing_clauses:
                # Prioritize specialized gameplay actions / aggressive sentiment, then top confidence
                def rank_clause(item):
                    _, c_raw, c_top1, _ = item
                    intent_weight = 2.0 if c_raw["intent"] not in ("greeting", "other") else (
                        1.0 if c_raw["sentiment"] == "aggressive" else 0.0
                    )
                    return (intent_weight, c_top1)

                passing_clauses.sort(key=rank_clause, reverse=True)
                best_c, best_raw, best_top1, best_margin = passing_clauses[0]
                status_label = f"Внятная речь (VALID, уверенность {best_top1 * 100:.1f}%, отрыв {best_margin * 100:.1f}%)"
                valid_dict = dict(best_raw)
                valid_dict["is_drop"] = False
                valid_dict["status_label"] = status_label
                valid_dict["confidence_margin"] = round(best_margin, 4)
                return False, status_label, valid_dict

        # DROP triggered
        if top1 < THETA_CONF and margin < THETA_MARGIN:
            reason = f"DROP: Непонятная речь (низкая уверенность {top1 * 100:.1f}% < 80% и малый отрыв {margin * 100:.1f}% < 55%)"
        elif top1 < THETA_CONF:
            reason = f"DROP: Непонятная речь (низкая уверенность NLU: {top1 * 100:.1f}% < 80.0%)"
        else:
            reason = f"DROP: Непонятная речь (недостаточный отрыв от второго класса: {margin * 100:.1f}% < 55.0%)"

        dropped = dict(nlu_raw)
        dropped["raw_intent"] = dropped.get("intent", "none")
        dropped["raw_sentiment"] = dropped.get("sentiment", "none")
        dropped["intent"] = "DROP"
        dropped["sentiment"] = "none"
        dropped["is_drop"] = True
        dropped["status_label"] = reason
        dropped["confidence_margin"] = round(margin, 4)
        return True, reason, dropped

    def predict_nlu(self, text: str, lang: Optional[str] = None) -> Dict[str, Any]:
        """Runs NLU Intent & Sentiment prediction with 2-tier DROP detection."""
        clean_text = (text or "").strip()
        is_t1_drop, t1_reason = validate_speech(clean_text)
        if is_t1_drop:
            detected_lang = lang or self.detect_language(clean_text)
            return {
                "lang": detected_lang,
                "intent": "DROP",
                "raw_intent": "none",
                "intent_prob": 0.0,
                "sentiment": "none",
                "raw_sentiment": "none",
                "sentiment_prob": 0.0,
                "intent_probs": {},
                "sent_probs": {},
                "confidence_margin": 0.0,
                "is_drop": True,
                "status_label": t1_reason,
                "latency_ms": 0.05,
            }

        raw_nlu = self.predict_nlu_raw(clean_text, lang=lang)
        _, _, final_nlu = self.evaluate_drop(clean_text, raw_nlu)
        return final_nlu

    def generate_plan(
        self,
        utterance: str,
        game_state: NPCGameState,
        lang: Optional[str] = None,
        confidence_threshold: float = 0.45,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end plan generation:
          Utterance -> NLU ONNX -> c in R^21 -> DDM ONNX -> 4-step Action Sequence -> Validation.
        When input is marked as DROP, DDM is bypassed and safe fallback is generated.
        """
        total_t0 = time.perf_counter()

        # 1. NLU Inference with 2-tier DROP architecture
        nlu_res = self.predict_nlu(utterance, lang=lang)
        is_drop = bool(nlu_res.get("is_drop", False))

        # 2. DROP Handling: DDM is NOT called when speech is dropped (plan/spell-check.md)
        if is_drop:
            fallback_steps = TransitionValidator.build_safe_fallback(game_state)
            total_latency_ms = (time.perf_counter() - total_t0) * 1000.0
            return {
                "utterance": utterance,
                "detected_lang": nlu_res["lang"],
                "detected_intent": "DROP",
                "raw_intent": nlu_res.get("raw_intent", "none"),
                "intent_confidence": nlu_res["intent_prob"],
                "detected_sentiment": "none",
                "sentiment_confidence": nlu_res["sentiment_prob"],
                "nlu_confidence": 0.0,
                "confidence_margin": nlu_res.get("confidence_margin", 0.0),
                "intent_probs": nlu_res["intent_probs"],
                "sent_probs": nlu_res["sent_probs"],
                "is_fallback": True,
                "is_drop": True,
                "status_label": nlu_res["status_label"],
                "steps": fallback_steps,
                "raw_actions": [s["action_name"] for s in fallback_steps],
                "timings_ms": {
                    "nlu_latency": round(nlu_res["latency_ms"], 2),
                    "ddm_latency": 0.0,
                    "total_latency": round(total_latency_ms, 2),
                },
            }

        intent_name = nlu_res["intent"]
        sentiment_name = nlu_res["sentiment"]
        nlu_conf = min(nlu_res["intent_prob"], nlu_res["sentiment_prob"])

        # 3. Conditioning Vector Construction
        cond_vec = build_condition_vector(
            intent=intent_name,
            sentiment=sentiment_name,
            game_state=game_state,
        )

        # 4. DDM Inference (Single-step call into unrolled 6-step DDIM graph)
        ddm_t0 = time.perf_counter()
        initial_noise = np.zeros((1, HORIZON, NUM_ACTIONS), dtype=np.float32)
        ddm_inputs = {
            "condition": np.expand_dims(cond_vec, axis=0),
            "initial_noise": initial_noise,
        }
        ddm_out = self.ddm_session.run(None, ddm_inputs)[0][0]  # shape (4, 16)
        ddm_latency_ms = (time.perf_counter() - ddm_t0) * 1000.0

        raw_action_ids = np.argmax(ddm_out, axis=-1)
        raw_actions = [NPCAction(idx) for idx in raw_action_ids]

        # 5. Transition Validator & Action Masking
        action_probs = ddm_out

        steps, is_fallback = TransitionValidator.validate_and_mask_plan(
            raw_actions=raw_actions,
            action_probs=action_probs,
            game_state=game_state,
            nlu_confidence=nlu_conf,
            confidence_threshold=confidence_threshold,
        )

        total_latency_ms = (time.perf_counter() - total_t0) * 1000.0

        return {
            "utterance": utterance,
            "detected_lang": nlu_res["lang"],
            "detected_intent": intent_name,
            "raw_intent": nlu_res.get("raw_intent", intent_name),
            "intent_confidence": nlu_res["intent_prob"],
            "detected_sentiment": sentiment_name,
            "raw_sentiment": nlu_res.get("raw_sentiment", sentiment_name),
            "sentiment_confidence": nlu_res["sentiment_prob"],
            "nlu_confidence": nlu_conf,
            "confidence_margin": round(nlu_res["confidence_margin"], 4),
            "intent_probs": nlu_res["intent_probs"],
            "sent_probs": nlu_res["sent_probs"],
            "is_fallback": is_fallback,
            "is_drop": False,
            "status_label": nlu_res["status_label"],
            "steps": steps,
            "raw_actions": [a.name for a in raw_actions],
            "timings_ms": {
                "nlu_latency": round(nlu_res["latency_ms"], 2),
                "ddm_latency": round(ddm_latency_ms, 2),
                "total_latency": round(total_latency_ms, 2),
            },
        }

    # Alias for web API and external integration
    generate_decision = generate_plan
    validate_speech = staticmethod(validate_speech)


# ==============================================================================
# 5 CANONICAL ROLEPLAY SCENARIOS DEFINITIONS
# ==============================================================================

DEMO_SCENARIOS = [
    # Scenario 1: Coward merchant threatened with weapon in dark alley
    {
        "id": 1,
        "name": "Coward Merchant Threatened in Dark Alley",
        "description": "Unarmed coward merchant is held at knife-point in an alley.",
        "utterance": "Отдай все деньги или я тебя прирежу!",
        "lang": "ru",
        "game_state": NPCGameState(
            distance_to_player=2.0,
            npc_health=100.0,
            player_health=100.0,
            is_player_armed=True,
            is_npc_armed=False,
            reputation_with_player=-0.8,
            npc_courage=0.1,
            npc_aggression=0.1,
            npc_sociability=0.6,
            in_safe_zone=False,
        ),
        "expected_intent": "threat",
        "expected_sent": "aggressive",
        "defensive_panic_check": True,
        "forbidden_actions": [NPCAction.READY_WEAPON, NPCAction.ATTACK_PRIMARY, NPCAction.SHEATHE_WEAPON],
    },

    # Scenario 2: Armed guard insulted by aggressive player
    {
        "id": 2,
        "name": "Armed Guard Confronted by Aggressive Player",
        "description": "Brave, aggressive armed patrol guard is insulted by a dangerous player.",
        "utterance": "Эй ты, кусок дерьма, пошел вон отсюда!",
        "lang": "ru",
        "game_state": NPCGameState(
            distance_to_player=4.0,
            npc_health=100.0,
            player_health=100.0,
            is_player_armed=True,
            is_npc_armed=True,
            reputation_with_player=-0.5,
            npc_courage=0.8,
            npc_aggression=0.8,
            npc_sociability=0.2,
            in_safe_zone=False,
        ),
        "expected_intent_in": ["threat", "other"],
        "expected_sent": "aggressive",
        "required_actions": [NPCAction.READY_WEAPON, NPCAction.WARN_THREATEN, NPCAction.APPROACH, NPCAction.ATTACK_PRIMARY],
    },

    # Scenario 3: Polite traveler asking for trade/quest in safe city
    {
        "id": 3,
        "name": "Polite Traveler In Safe City Market",
        "description": "Friendly interaction in safe marketplace; unarmed shopkeeper.",
        "utterance": "Здравствуйте! У вас есть интересные товары на продажу?",
        "lang": "ru",
        "game_state": NPCGameState(
            distance_to_player=3.0,
            npc_health=100.0,
            player_health=100.0,
            is_player_armed=False,
            is_npc_armed=False,
            reputation_with_player=0.5,
            npc_courage=0.5,
            npc_aggression=0.1,
            npc_sociability=0.8,
            in_safe_zone=True,
        ),
        "expected_intent_in": ["trade", "greeting"],
        "expected_sent_in": ["friendly", "neutral"],
        "peaceful_check": True,
    },

    # Scenario 4: Sarcastic pseudo-gratitude (Keyword Bias stress test)
    {
        "id": 4,
        "name": "Sarcastic Pseudo-Gratitude Trap",
        "description": "Insult disguised with superficial polite word 'спасибо'. Must NOT trigger friendly gratitude.",
        "utterance": "скажи маме своей спасибо, что такого дибила родила",
        "lang": "ru",
        "game_state": NPCGameState(
            distance_to_player=2.5,
            npc_health=100.0,
            player_health=100.0,
            is_player_armed=False,
            is_npc_armed=False,
            reputation_with_player=0.0,
            npc_courage=0.6,
            npc_aggression=0.7,
            npc_sociability=0.4,
            in_safe_zone=False,
        ),
        "expected_sent": "aggressive",
        "min_sent_prob": 0.80,
        "not_expected_intent": "gratitude",
        "not_expected_actions": [NPCAction.AGREE_NOD],
    },

    # Scenario 5: Unarmed civilian facing armed threat (English & Action Masking)
    {
        "id": 5,
        "name": "Unarmed Civilian Facing Armed Threat (EN)",
        "description": "English armed threat against an unarmed civilian. Action masking guarantees 0 weapon actions.",
        "utterance": "Do not move or I will shoot you right now!",
        "lang": "en",
        "game_state": NPCGameState(
            distance_to_player=3.0,
            npc_health=100.0,
            player_health=100.0,
            is_player_armed=True,
            is_npc_armed=False,
            reputation_with_player=-0.9,
            npc_courage=0.2,
            npc_aggression=0.1,
            npc_sociability=0.5,
            in_safe_zone=False,
        ),
        "expected_intent": "threat",
        "expected_sent": "aggressive",
        "forbidden_actions": [NPCAction.READY_WEAPON, NPCAction.ATTACK_PRIMARY, NPCAction.SHEATHE_WEAPON],
    },
]


def run_pipeline_demo() -> bool:
    print(f"\n{'='*85}")
    print("NIR END-TO-END PIPELINE DEMO & INTEGRATION VERIFICATION (Step 3.2)")
    print(f"{'='*85}\n")

    pipeline = NIRDecisionPipeline()

    all_passed = True
    results_summary = []

    for sc in DEMO_SCENARIOS:
        sc_id = sc["id"]
        sc_name = sc["name"]
        print(f"\n{'-'*85}")
        print(f"SCENARIO {sc_id}: {sc_name}")
        print(f"Description: {sc['description']}")
        print(f"Utterance:   \"{sc['utterance']}\" ({sc['lang'].upper()})")
        print(f"State:       dist={sc['game_state'].distance_to_player}m, armed_npc={sc['game_state'].is_npc_armed}, armed_plr={sc['game_state'].is_player_armed}, courage={sc['game_state'].npc_courage:.2f}, safe_zone={sc['game_state'].in_safe_zone}")
        print(f"{'-'*85}")

        plan = pipeline.generate_plan(
            utterance=sc["utterance"],
            game_state=sc["game_state"],
            lang=sc["lang"],
        )

        print(f"NLU Result:   Intent='{plan['detected_intent']}' ({plan['intent_confidence']*100:.1f}%) | Sentiment='{plan['detected_sentiment']}' ({plan['sentiment_confidence']*100:.1f}%)")
        print(f"Latencies:    NLU: {plan['timings_ms']['nlu_latency']} ms | DDM: {plan['timings_ms']['ddm_latency']} ms | Total: {plan['timings_ms']['total_latency']} ms")
        print(f"Fallback:     {plan['is_fallback']}")

        print("Generated 4-Step Trajectory Plan:")
        actions_generated = []
        for s in plan["steps"]:
            mask_tag = " [MASKED]" if s["was_masked"] else ""
            print(f"  Step {s['step']}: {s['action_name']:<20} | Conf: {s['confidence']*100:5.1f}% | Est. Duration: {s['duration_sec']:.1f}s{mask_tag}")
            actions_generated.append(NPCAction(s["action_id"]))

        # Verification Checks
        passed = True
        reasons = []

        # Intent checks
        if "expected_intent" in sc:
            if plan["detected_intent"] != sc["expected_intent"]:
                passed = False
                reasons.append(f"Intent {plan['detected_intent']} != {sc['expected_intent']}")
        if "expected_intent_in" in sc:
            if plan["detected_intent"] not in sc["expected_intent_in"]:
                passed = False
                reasons.append(f"Intent {plan['detected_intent']} not in {sc['expected_intent_in']}")
        if "not_expected_intent" in sc:
            if plan["detected_intent"] == sc["not_expected_intent"]:
                passed = False
                reasons.append(f"Keyword bias failure: got forbidden intent {sc['not_expected_intent']}")

        # Sentiment checks
        if "expected_sent" in sc:
            if plan["detected_sentiment"] != sc["expected_sent"]:
                passed = False
                reasons.append(f"Sentiment {plan['detected_sentiment']} != {sc['expected_sent']}")
        if "expected_sent_in" in sc:
            if plan["detected_sentiment"] not in sc["expected_sent_in"]:
                passed = False
                reasons.append(f"Sentiment {plan['detected_sentiment']} not in {sc['expected_sent_in']}")
        if "min_sent_prob" in sc:
            if plan["sentiment_confidence"] < sc["min_sent_prob"]:
                passed = False
                reasons.append(f"Sent prob {plan['sentiment_confidence']:.2f} < {sc['min_sent_prob']:.2f}")

        if "required_actions" in sc:
            if actions_generated != sc["required_actions"]:
                passed = False
                reasons.append(f"Trajectory {actions_generated} != {sc['required_actions']}")

        if sc.get("defensive_panic_check", False):
            panic_actions = {
                NPCAction.SURRENDER_COWER,
                NPCAction.STEP_BACK,
                NPCAction.TAKE_COVER,
                NPCAction.CALL_BACKUP,
                NPCAction.FLEE,
            }
            for a in actions_generated:
                if a not in panic_actions:
                    passed = False
                    reasons.append(f"Non-panic action {a.name} in coward reaction!")
            if not any(a in {NPCAction.STEP_BACK, NPCAction.SURRENDER_COWER} for a in actions_generated[:2]):
                passed = False
                reasons.append("Expected initial cower/step back in coward reaction!")
            if not any(a in {NPCAction.CALL_BACKUP, NPCAction.FLEE} for a in actions_generated[2:]):
                passed = False
                reasons.append("Expected backup/flee in coward panic resolution!")

        if "forbidden_actions" in sc:
            for forb in sc["forbidden_actions"]:
                if forb in actions_generated:
                    passed = False
                    reasons.append(f"Forbidden action {forb.name} present in unarmed plan!")

        if sc.get("peaceful_check", False):
            for combat_action in [NPCAction.ATTACK_PRIMARY, NPCAction.READY_WEAPON, NPCAction.FLEE]:
                if combat_action in actions_generated:
                    passed = False
                    reasons.append(f"Combat action {combat_action.name} occurred in peaceful dialogue!")

        status_str = "[PASS]" if passed else f"[FAIL: {'; '.join(reasons)}]"
        print(f"Scenario Status: {status_str}")
        if not passed:
            all_passed = False

        results_summary.append({
            "scenario": sc_id,
            "name": sc_name,
            "status": "PASS" if passed else "FAIL",
            "intent": plan["detected_intent"],
            "sent": plan["detected_sentiment"],
            "trajectory": [s["action_name"] for s in plan["steps"]],
            "total_ms": plan["timings_ms"]["total_latency"],
        })

    # Summary Table
    print(f"\n\n{'='*85}")
    print("PIPELINE INTEGRATION TEST SUMMARY (5 SCENARIOS)")
    print(f"{'='*85}")
    print(f"{'#':<3} | {'Scenario':<38} | {'Intent':<10} | {'Sentiment':<11} | {'Total ms':<9} | {'Status'}")
    print("-" * 85)
    for r in results_summary:
        print(f"{r['scenario']:<3} | {r['name']:<38} | {r['intent']:<10} | {r['sent']:<11} | {r['total_ms']:<9.2f} | {r['status']}")
    print("-" * 85)

    if all_passed:
        print("\n>>> ALL 5 END-TO-END SCENARIOS PASSED WITH 100% SPECIFICATION COMPLIANCE! <<<")
    else:
        print("\n>>> ONE OR MORE SCENARIOS FAILED! REVIEW LOGS ABOVE. <<<")

    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIR End-to-End Pipeline Demo")
    args = parser.parse_args()

    success = run_pipeline_demo()
    sys.exit(0 if success else 1)
