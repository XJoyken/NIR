#!/usr/bin/env python3
"""
Test Suite for Points 1 & 2:
  Point 1: Audit and clean of data/adversarial_hard_cases.csv
  Point 2: Pre-gate keyboard noise filtering & Sentiment-aware DROP in demo_e2e_pipeline and web/app.
"""

import sys
import time
from pathlib import Path
import pytest
import pandas as pd
from fastapi.testclient import TestClient

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "ddm"))

from demo_e2e_pipeline import validate_speech, NIRDecisionPipeline, NPCGameState, NPCAction
from web.app import app, evaluate_drop_status


# ==============================================================================
# POINT 1 TESTS: Audit and Clean of adversarial_hard_cases.csv
# ==============================================================================

def test_point1_adversarial_dataset_structure_and_volume():
    """Verifies that data/adversarial_hard_cases.csv exists, is clean and well-formed."""
    csv_path = PROJECT_ROOT / "data" / "adversarial_hard_cases.csv"
    assert csv_path.exists(), f"File {csv_path} does not exist!"

    df = pd.read_csv(csv_path, sep="|")
    expected_cols = [
        "sub_id", "english", "russian", "sentiment_pred", "intent_pred",
        "p_intent", "p_sent", "needs_review", "rule_reason"
    ]
    assert list(df.columns) == expected_cols, f"Unexpected columns: {list(df.columns)}"
    assert len(df) >= 700, f"Expected at least 700 samples, got {len(df)}"
    assert not df["russian"].isna().any(), "Found NaN in russian column"
    assert not df["english"].isna().any(), "Found NaN in english column"


def test_point1_no_third_person_book_narratives_in_false_alarms():
    """
    Verifies that 3rd-person book narrative phrases (e.g. 'Капитан стражи чуть не умер...',
    'Лекарь зарезал барана...', 'Купец до смерти напугал кота...') are completely excised.
    """
    csv_path = PROJECT_ROOT / "data" / "adversarial_hard_cases.csv"
    df = pd.read_csv(csv_path, sep="|")
    fa_df = df[df["rule_reason"] == "false_alarm_danger_words"]

    forbidden_book_patterns = [
        "Капитан стражи",
        "Лекарь зарезал",
        "Купец до смерти",
        "Купец зарезал цены",
        "Староста",
        "бабушка зарезала свежий каравай",
        "шеф-повар разделал тушу",
    ]
    for pattern in forbidden_book_patterns:
        matches = fa_df[fa_df["russian"].str.contains(pattern, case=False, na=False)]
        assert len(matches) == 0, f"Found forbidden 3rd-person book narrative '{pattern}' in false alarms: {matches['russian'].tolist()}"


def test_point1_direct_insults_and_profanities_present():
    """
    Verifies that direct insults and profanities are present, strictly labeled as:
      intent: other, sentiment: aggressive.
    """
    csv_path = PROJECT_ROOT / "data" / "adversarial_hard_cases.csv"
    df = pd.read_csv(csv_path, sep="|")
    insults = df[df["rule_reason"] == "direct_insult_profanity"]

    assert len(insults) >= 150, f"Expected at least 150 direct insults, got {len(insults)}"
    assert (insults["intent_pred"] == "other").all(), "All direct insults must have intent: other!"
    assert (insults["sentiment_pred"] == "aggressive").all(), "All direct insults must have sentiment: aggressive!"

    # Verify key specification anchors exist
    russian_texts = " ".join(insults["russian"].tolist()).lower()
    english_texts = " ".join(insults["english"].tolist()).lower()

    assert "пидорас" in russian_texts
    assert "мать ебал" in russian_texts
    assert "пошел нахуй" in russian_texts
    assert "fuck you" in english_texts
    assert "piece of shit" in english_texts


def test_point1_real_lore_questions_present():
    """
    Verifies that real lore questions to NPCs are present, strictly labeled as:
      intent: lore, sentiment: neutral.
    """
    csv_path = PROJECT_ROOT / "data" / "adversarial_hard_cases.csv"
    df = pd.read_csv(csv_path, sep="|")
    lore_q = df[df["rule_reason"] == "real_lore_question"]

    assert len(lore_q) >= 100, f"Expected at least 100 lore questions, got {len(lore_q)}"
    assert (lore_q["intent_pred"] == "lore").all(), "All lore questions must have intent: lore!"
    assert (lore_q["sentiment_pred"] == "neutral").all(), "All lore questions must have sentiment: neutral!"

    russian_texts = " ".join(lore_q["russian"].tolist()).lower()
    assert "кто правит этим городом" in russian_texts
    assert "что расскажешь про стражу" in russian_texts
    assert "кто заправляет этим районом" in russian_texts


# ==============================================================================
# POINT 2 TESTS: Pre-gate Keyboard Noise & Gibberish Protection
# ==============================================================================

def test_point2_pregate_embedded_punctuation_drops_fast():
    """Rule 1: Drops tokens with punctuation/symbols inside letters without space."""
    bad_inputs = [
        "w;olejfoj;pew",
        "asdf/ghjk",
        "test\\word",
        "foo_bar",
        "alpha~beta",
        "word|pipe",
        r"\ЗЦШНУЕфяьыс",
        "hello;world",
    ]
    for inp in bad_inputs:
        t0 = time.perf_counter()
        is_drop, reason = validate_speech(inp)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assert is_drop is True, f"Expected DROP for '{inp}'"
        assert "спецсимволы внутри слова" in reason or "Клавиатурный мусор" in reason
        assert latency_ms < 0.5, f"Pre-gate latency {latency_ms:.4f} ms exceeded threshold!"


def test_point2_pregate_vowelless_words_longer_than_5_drop_fast():
    """Rule 2: Drops words longer than 5 characters without a single vowel."""
    vowelless_inputs = [
        "фвпрлдтс",
        "brrrrr",
        "qwrtpsdfg",
        "впрсмт",
        "кплджт",
    ]
    for inp in vowelless_inputs:
        t0 = time.perf_counter()
        is_drop, reason = validate_speech(inp)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assert is_drop is True, f"Expected DROP for '{inp}'"
        assert "без гласных" in reason
        assert latency_ms < 0.5, f"Pre-gate latency {latency_ms:.4f} ms exceeded threshold!"


def test_point2_pregate_lexical_anchor_drops_pure_mash_fast():
    """Rule 3: Drops pure keyboard noise (no recognized dictionary words or Levenshtein <= 1 roots)."""
    pure_mash = [
        "asdfghjk",
        "qwertyuiop",
        "lkjhgfdsa",
        "zxcvbnm",
    ]
    for inp in pure_mash:
        t0 = time.perf_counter()
        is_drop, reason = validate_speech(inp)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assert is_drop is True, f"Expected DROP for pure noise '{inp}'"
        assert "Клавиатурный мусор" in reason or "лексические якоря" in reason
        assert latency_ms < 0.5, f"Pre-gate latency {latency_ms:.4f} ms exceeded threshold!"


def test_point2_pregate_natural_typos_pass_instantly():
    """Natural human typos with Levenshtein <= 1 and slang must pass pre-gate."""
    valid_human_inputs = [
        "првет",
        "здарова",
        "сдрасте",
        "ривет",
        "сдесь",
        "првет, как дела?",
        "здарова, покажи товары",
        "покажи тавары",
        "здравствуйте",
        "hello",
        "helo",
        "пидорас, где ты был",
        "Do not move or I will shoot you right now!",
    ]
    for inp in valid_human_inputs:
        t0 = time.perf_counter()
        is_drop, reason = validate_speech(inp)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        assert is_drop is False, f"Unexpected DROP for valid speech '{inp}': {reason}"
        assert latency_ms < 0.5, f"Latency {latency_ms:.4f} ms exceeded threshold!"


def test_point2_pregate_roleplay_asterisks_pass():
    """Roleplay emotes with asterisks (*actions*) must pass pre-gate without false dropping."""
    rp_inputs = [
        "*смотрит* привет",
        "*улыбается* Добрый день, путник!",
        "*достает меч* Ты покойник!",
        "*вздыхает* Что расскажешь про стражу?",
    ]
    for inp in rp_inputs:
        is_drop, reason = validate_speech(inp)
        assert is_drop is False, f"Unexpected DROP for roleplay '{inp}': {reason}"


# ==============================================================================
# POINT 2 TESTS: Sentiment-Aware DROP (evaluate_drop)
# ==============================================================================

@pytest.fixture(scope="module")
def pipeline():
    return NIRDecisionPipeline()


def test_point2_sentiment_aware_drop_prevents_drop_on_aggressive_insults(pipeline: NIRDecisionPipeline):
    """
    Verifies that when sentiment is aggressive with high confidence (>= 0.75),
    an input is NOT dropped even if intent margin between other and threat is narrow!
    Oscillation between other and threat prioritizes 'other' for insults/swearing.
    """
    # Mock NLU output with narrow margin between other and threat
    mock_nlu = {
        "lang": "ru",
        "intent": "other",
        "intent_prob": 0.52,
        "sentiment": "aggressive",
        "sentiment_prob": 0.95,
        "intent_probs": {
            "other": 0.52,
            "threat": 0.44,
            "greeting": 0.02,
            "trade": 0.01,
            "quest": 0.01,
        },
        "sent_probs": {
            "aggressive": 0.95,
            "neutral": 0.03,
            "friendly": 0.02,
        },
        "confidence_margin": 0.08,
        "latency_ms": 0.5,
    }

    text = "пидорас, где ты был"
    is_drop, reason, final_dict = pipeline.evaluate_drop(text, mock_nlu)

    assert is_drop is False, f"Expected VALID, but got DROP: {reason}"
    assert final_dict["intent"] == "other", f"Expected intent 'other', got {final_dict['intent']}"
    assert final_dict["sentiment"] == "aggressive"
    assert "Внятная речь (Агрессивный ввод:" in reason


def test_point2_sentiment_aware_drop_prioritizes_threat_when_violence_words_present(pipeline: NIRDecisionPipeline):
    """
    Verifies that when direct physical violence words are present in aggressive speech,
    the intent is resolved to 'threat'.
    """
    mock_nlu = {
        "lang": "ru",
        "intent": "other",
        "intent_prob": 0.51,
        "sentiment": "aggressive",
        "sentiment_prob": 0.94,
        "intent_probs": {
            "other": 0.51,
            "threat": 0.45,
            "greeting": 0.02,
            "trade": 0.01,
            "quest": 0.01,
        },
        "sent_probs": {
            "aggressive": 0.94,
            "neutral": 0.03,
            "friendly": 0.03,
        },
        "confidence_margin": 0.06,
        "latency_ms": 0.5,
    }

    # Single-clause text to verify Sentiment-Aware Override directly
    for threat_text in [
        "я тебя прирежу прямо сейчас ублюдок",
        "я тебя задушу собственными руками",
        "я тебе череп проломлю за такие слова",
    ]:
        is_drop, reason, final_dict = pipeline.evaluate_drop(threat_text, mock_nlu)
        assert is_drop is False, f"Expected VALID for '{threat_text}', got DROP: {reason}"
        assert final_dict["intent"] == "threat", f"Expected intent 'threat', got {final_dict['intent']}"
        assert final_dict["sentiment"] == "aggressive"
        assert "угроза" in reason


def test_point2_sentiment_aware_drop_preserves_gameplay_intent_for_aggressive_trade(pipeline: NIRDecisionPipeline):
    """
    Verifies that when an aggressive input has a dominant non-threat/non-other gameplay intent (e.g. trade),
    it is NOT blindly overwritten to 'other', but keeps the intended gameplay intent.
    """
    mock_nlu = {
        "lang": "ru",
        "intent": "trade",
        "intent_prob": 0.70,
        "sentiment": "aggressive",
        "sentiment_prob": 0.88,
        "intent_probs": {
            "trade": 0.70,
            "other": 0.20,
            "threat": 0.05,
            "quest": 0.03,
            "greeting": 0.02,
        },
        "sent_probs": {
            "aggressive": 0.88,
            "neutral": 0.08,
            "friendly": 0.04,
        },
        "confidence_margin": 0.50,
        "latency_ms": 0.5,
    }

    text = "покажи свои товары, живо!"
    is_drop, reason, final_dict = pipeline.evaluate_drop(text, mock_nlu)

    assert is_drop is False, f"Expected VALID, but got DROP: {reason}"
    assert final_dict["intent"] == "trade", f"Expected intent 'trade', got {final_dict['intent']}"
    assert final_dict["sentiment"] == "aggressive"


def test_point2_peaceful_low_confidence_remains_drop(pipeline: NIRDecisionPipeline):
    """Verifies that non-aggressive inputs with low confidence still trigger safe DROP."""
    mock_nlu = {
        "lang": "ru",
        "intent": "trade",
        "intent_prob": 0.50,
        "sentiment": "neutral",
        "sentiment_prob": 0.55,
        "intent_probs": {
            "trade": 0.50,
            "quest": 0.45,
            "other": 0.05,
        },
        "sent_probs": {
            "neutral": 0.55,
            "friendly": 0.40,
            "aggressive": 0.05,
        },
        "confidence_margin": 0.05,
        "latency_ms": 0.5,
    }

    text = "что-то там невнятное про монеты и дорогу"
    is_drop, reason, final_dict = pipeline.evaluate_drop(text, mock_nlu)

    assert is_drop is True, "Expected DROP for ambiguous peaceful input"
    assert "DROP:" in reason
    assert final_dict["intent"] == "DROP"


# ==============================================================================
# FASTAPI WEB API INTEGRATION TESTS WITH NEW PRE-GATE & DROP
# ==============================================================================

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_web_api_pregate_filters_noise_fast(client: TestClient):
    """Verifies POST /api/predict handles all noise types through fast pre-gate."""
    noise_payloads = [
        "w;olejfoj;pew",
        "фвпрлдтс",
        "asdfghjk",
    ]
    for noise in noise_payloads:
        resp = client.post("/api/predict", json={"utterance": noise, "npc_name": "Городской стражник / Лидия"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["nlu"]["is_drop"] is True, f"Expected DROP for '{noise}'"
        assert data["nlu"]["intent"] == "DROP"
        assert "DROP:" in data["nlu"]["status_label"]
        assert data["is_fallback"] is True
        assert data["npc_reply"] is not None


def test_web_api_sentiment_aware_direct_insults(client: TestClient):
    """Verifies POST /api/predict does NOT drop aggressive verbal insults."""
    for insult in ["я твою мать ебал", "ты конченый дебил", "пошел нахуй отсюда"]:
        resp = client.post("/api/predict", json={
            "utterance": insult,
            "npc_name": "Городской стражник / Лидия",
            "in_safe_zone": False,
            "npc_courage": 0.8,
            "npc_aggression": 0.8,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["nlu"]["is_drop"] is False, f"Direct insult '{insult}' dropped! Reason: {data['nlu']['status_label']}"
        assert data["nlu"]["sentiment"] == "aggressive"
        assert data["nlu"]["intent"] == "other"
        assert data["is_fallback"] is False
        assert len(data["trajectory"]) == 4


def test_web_api_real_lore_question_handled_properly(client: TestClient):
    """Verifies POST /api/predict correctly routes real lore questions."""
    resp = client.post("/api/predict", json={
        "utterance": "Кто правит этим городом?",
        "npc_name": "Городской стражник / Лидия",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["nlu"]["is_drop"] is False
    assert data["nlu"]["intent"] == "lore"
    assert data["is_fallback"] is False


def test_web_app_evaluate_drop_status_helper(pipeline: NIRDecisionPipeline):
    """Verifies web/app.py evaluate_drop_status helper directly."""
    mock_nlu = {
        "lang": "ru",
        "intent": "other",
        "intent_prob": 0.52,
        "sentiment": "aggressive",
        "sentiment_prob": 0.95,
        "intent_probs": {"other": 0.52, "threat": 0.44},
        "sent_probs": {"aggressive": 0.95, "neutral": 0.05},
        "confidence_margin": 0.08,
    }
    is_drop, margin, reason = evaluate_drop_status(pipeline, "ты урод и мразь", mock_nlu)
    assert is_drop is False
    assert "Внятная речь" in reason
    assert margin == 0.55
