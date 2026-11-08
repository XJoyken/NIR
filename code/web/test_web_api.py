#!/usr/bin/env python3
"""
Test Suite for NIR + DDM FastAPI Web Application.

Tests:
  1. GET / (HTML template delivery)
  2. GET /api/presets (5 archetypes with exact parameter values)
  3. POST /api/predict (Inference accuracy, timings, action trajectory, DROP flag)
  4. POST /api/predict edge cases (Empty text, gibberish OOD, unarmed masking)
  5. GET /health (Pipeline availability check)
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

WEB_DIR = Path(__file__).resolve().parent
CODE_DIR = WEB_DIR.parent
PROJECT_ROOT = CODE_DIR.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "ddm"))

from web.app import app


@pytest.fixture(scope="module")
def client():
    """TestClient fixture with lifespan context enabled."""
    with TestClient(app) as test_client:
        yield test_client


# ==============================================================================
# 1. UI TEMPLATE DELIVERY & STATIC ASSETS
# ==============================================================================

def test_index_page_returns_html(client: TestClient):
    """Verifies that GET / serves the HTML page linking external CSS and JS."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    assert "NIR + DDM: Песочница Решений NPC" in html
    assert "utterance" in html
    assert "btn-predict" in html
    assert "trajectory-grid" in html

    # Verify separated static assets linking
    assert '<link rel="stylesheet" href="/static/css/style.css">' in html
    assert '<script src="/static/js/main.js"></script>' in html

    # Verify footer does NOT contain 'Научно-исследовательская работа (НИР)'
    assert "Научно-исследовательская работа (НИР)" not in html
    assert "NPC Intent Router & Decision Diffuser Model • FastAPI & ONNX Runtime INT8" in html


def test_static_css_file_serving(client: TestClient):
    """Verifies GET /static/css/style.css returns 200 OK and valid CSS content."""
    response = client.get("/static/css/style.css")
    assert response.status_code == 200
    assert "text/css" in response.headers.get("content-type", "")
    css_text = response.text
    assert ":root" in css_text
    assert ".container" in css_text
    assert ".btn-calc" in css_text
    assert "footer" in css_text


def test_static_js_file_serving(client: TestClient):
    """Verifies GET /static/js/main.js returns 200 OK and valid JavaScript content."""
    response = client.get("/static/js/main.js")
    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "javascript" in content_type
    js_text = response.text
    assert "executePrediction" in js_text
    assert "applyPreset" in js_text
    assert "setupSlider" in js_text
    assert "PRESET_DATA" in js_text


# ==============================================================================
# 2. PRESETS API
# ==============================================================================

def test_get_presets_returns_5_archetypes(client: TestClient):
    """Verifies all 5 canonical archetypes defined in fast-api-ddm-plan.md."""
    response = client.get("/api/presets")
    assert response.status_code == 200
    data = response.json()
    assert "presets" in data
    presets = data["presets"]

    expected_archetypes = ["merchant", "guard", "boss", "bandit", "civilian"]
    for arch in expected_archetypes:
        assert arch in presets, f"Archetype {arch} missing from presets"

    # 1. Merchant
    merchant = presets["merchant"]
    assert merchant["is_npc_armed"] is False
    assert merchant["in_safe_zone"] is True
    assert merchant["npc_courage"] == 0.2
    assert merchant["npc_sociability"] == 0.8
    assert "Вальтер" in merchant["npc_name"]

    # 2. Guard
    guard = presets["guard"]
    assert guard["is_npc_armed"] is True
    assert guard["in_safe_zone"] is True
    assert guard["npc_courage"] == 0.85
    assert guard["npc_aggression"] == 0.4
    assert "Лидия" in guard["npc_name"]

    # 3. Badass Boss
    boss = presets["boss"]
    assert boss["is_npc_armed"] is False
    assert boss["in_safe_zone"] is False
    assert boss["npc_courage"] == 0.95
    assert boss["npc_aggression"] == 0.85
    assert "Барон" in boss["npc_name"]

    # 4. Bandit
    bandit = presets["bandit"]
    assert bandit["is_npc_armed"] is True
    assert bandit["in_safe_zone"] is False
    assert bandit["npc_courage"] == 0.7
    assert bandit["npc_aggression"] == 0.9
    assert bandit["reputation"] == -0.8
    assert "Шрам" in bandit["npc_name"]

    # 5. Civilian
    civilian = presets["civilian"]
    assert civilian["is_npc_armed"] is False
    assert civilian["in_safe_zone"] is True
    assert civilian["npc_courage"] == 0.5
    assert civilian["npc_aggression"] == 0.2
    assert civilian["npc_sociability"] == 0.6
    assert civilian["reputation"] == 0.0
    assert "Томас" in civilian["npc_name"]


# ==============================================================================
# 3. INFERENCE API (PREDICT)
# ==============================================================================

def test_predict_polite_trade_request(client: TestClient):
    """Verifies normal polite trade interaction in safe zone."""
    payload = {
        "utterance": "Здравствуйте! У вас есть интересные товары на продажу?",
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
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["npc_name"] == payload["npc_name"]
    assert data["utterance"] == payload["utterance"]

    # NLU assertions
    nlu = data["nlu"]
    assert nlu["intent"] == "trade"
    assert nlu["intent_confidence"] > 0.80
    assert nlu["is_drop"] is False
    assert nlu["margin"] > 0.50

    # Trajectory assertions (4 steps)
    traj = data["trajectory"]
    assert len(traj) == 4
    for idx, step in enumerate(traj):
        assert step["step"] == idx
        assert "action_name" in step
        assert "duration_sec" in step
        assert step["duration_sec"] > 0
        assert "description" in step
        assert len(step["description"]) > 0

    # No weapons used by unarmed merchant
    for step in traj:
        assert step["action_name"] not in ["READY_WEAPON", "ATTACK_PRIMARY", "SHEATHE_WEAPON"]

    # Timings assertions (under 15 ms on CPU)
    timings = data["timings_ms"]
    assert "nlu_latency" in timings
    assert "ddm_latency" in timings
    assert "total_latency" in timings
    assert timings["total_latency"] < 25.0


def test_predict_armed_threat_request(client: TestClient):
    """Verifies aggressive armed threat response."""
    payload = {
        "utterance": "Отдай все деньги или я тебя прирежу!",
        "npc_name": "Налетчик из подворотни / Шрам",
        "distance": 4.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": True,
        "in_safe_zone": False,
        "npc_courage": 0.8,
        "npc_aggression": 0.9,
        "npc_sociability": 0.1,
        "reputation": -0.8,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    nlu = data["nlu"]
    assert nlu["intent"] == "threat"
    assert nlu["sentiment"] == "aggressive"
    assert nlu["intent_confidence"] > 0.80
    assert nlu["is_drop"] is False


def test_predict_english_utterance(client: TestClient):
    """Verifies bilingual support (English router)."""
    payload = {
        "utterance": "Do not move or I will shoot you right now!",
        "npc_name": "Guard / English",
        "distance": 3.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": False,
        "in_safe_zone": False,
        "npc_courage": 0.2,
        "npc_aggression": 0.1,
        "npc_sociability": 0.5,
        "reputation": -0.9,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    nlu = data["nlu"]
    assert nlu["detected_lang"] == "en"
    assert nlu["intent"] == "threat"
    assert nlu["sentiment"] == "aggressive"


def test_predict_drop_gibberish_triggers_drop_flag(client: TestClient):
    """Verifies OOD / DROP handling for random keyboard smash."""
    payload = {
        "utterance": r"\ЗЦШНУЕфяьыс",
        "npc_name": "Городской стражник / Лидия",
        "distance": 3.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": True,
        "in_safe_zone": True,
        "npc_courage": 0.8,
        "npc_aggression": 0.4,
        "npc_sociability": 0.6,
        "reputation": 0.0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["nlu"]["is_drop"] is True
    assert "DROP" in data["nlu"]["status_label"]
    assert data["is_fallback"] is True


def test_predict_unarmed_action_masking(client: TestClient):
    """
    Ensures that an unarmed NPC NEVER generates READY_WEAPON or ATTACK_PRIMARY,
    even when provoked with violent threats.
    """
    payload = {
        "utterance": "Я сейчас оторву тебе голову!",
        "npc_name": "Торговец",
        "distance": 1.5,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": False,  # UNARMED NPC
        "in_safe_zone": False,
        "npc_courage": 0.1,
        "npc_aggression": 0.1,
        "npc_sociability": 0.5,
        "reputation": -1.0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    forbidden_weapon_actions = {"READY_WEAPON", "SHEATHE_WEAPON", "ATTACK_PRIMARY"}
    for step in data["trajectory"]:
        assert step["action_name"] not in forbidden_weapon_actions, (
            f"Unarmed NPC performed forbidden weapon action: {step['action_name']}"
        )


def test_predict_empty_utterance_rejected(client: TestClient):
    """Verifies that an empty or whitespace-only utterance returns HTTP 422."""
    payload = {
        "utterance": "   ",
        "npc_name": "NPC",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_boundary_state_values(client: TestClient):
    """Verifies boundary values (min/max) for all numeric parameters."""
    payload = {
        "utterance": "Помогите мне, пожалуйста!",
        "npc_name": "Раненый путник",
        "distance": 0.5,
        "npc_health": 1.0,
        "player_health": 1.0,
        "is_player_armed": True,
        "is_npc_armed": False,
        "in_safe_zone": False,
        "npc_courage": 0.0,
        "npc_aggression": 0.0,
        "npc_sociability": 0.0,
        "reputation": -1.0,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["trajectory"]) == 4

    # Max boundaries
    payload_max = {
        "utterance": "Стой, кто идет?!",
        "npc_name": "Капитан стражи",
        "distance": 20.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": False,
        "is_npc_armed": True,
        "in_safe_zone": True,
        "npc_courage": 1.0,
        "npc_aggression": 1.0,
        "npc_sociability": 1.0,
        "reputation": 1.0,
    }
    response_max = client.post("/api/predict", json=payload_max)
    assert response_max.status_code == 200
    data_max = response_max.json()
    assert len(data_max["trajectory"]) == 4


def test_predict_long_utterance_and_special_chars(client: TestClient):
    """Verifies robustness with long texts, emojis, quotes, and punctuation."""
    long_text = "Эй ты! " * 50 + "У тебя есть что-нибудь выпить? 🍻🗡️"
    payload = {
        "utterance": long_text,
        "npc_name": "Трактирщик",
        "distance": 2.5,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "trajectory" in data
    assert len(data["trajectory"]) == 4


# ==============================================================================
# 4. HEALTH CHECK & MIDDLEWARE
# ==============================================================================

def test_health_check_endpoint(client: TestClient):
    """Verifies that GET /health returns 200 OK and confirms models loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["pipeline_loaded"] is True


def test_cors_headers_present(client: TestClient):
    """Verifies CORS headers allow cross-origin requests for developer sandbox."""
    response = client.options(
        "/api/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") in ["*", "http://localhost:3000"]


# ==============================================================================
# 5. NEW EDGE CASES & CANONICAL ARCHETYPES
# ==============================================================================

def test_predict_punctuation_only_triggers_drop_and_fallback(client: TestClient):
    """Verifies that punctuation/symbol-only inputs (???, ...) trigger DROP and safe fallback."""
    for punct in ["???", "...!?", "---", ":-)"]:
        payload = {
            "utterance": punct,
            "npc_name": "Стражник",
            "is_npc_armed": True,
            "in_safe_zone": True,
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["nlu"]["is_drop"] is True, f"Failed for '{punct}'"
        assert "DROP" in data["nlu"]["status_label"]
        assert data["is_fallback"] is True
        assert len(data["trajectory"]) == 4


def test_predict_stray_single_character_triggers_drop(client: TestClient):
    """Verifies that stray single letters or numbers trigger DROP."""
    for char in ["1", "z", "ж", "9"]:
        payload = {
            "utterance": char,
            "npc_name": "NPC",
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["nlu"]["is_drop"] is True, f"Failed for '{char}'"
        assert data["is_fallback"] is True


def test_predict_validation_error_on_out_of_bounds(client: TestClient):
    """Verifies that Pydantic validation rejects out-of-range floats with 422."""
    payload_bad_distance = {
        "utterance": "Привет",
        "distance": -10.0,
    }
    resp = client.post("/api/predict", json=payload_bad_distance)
    assert resp.status_code == 422
    err_data = resp.json()
    assert "detail" in err_data
    assert isinstance(err_data["detail"], list)


def test_predict_all_5_canonical_archetypes_end_to_end(client: TestClient):
    """
    Simulates sending all 5 canonical archetypes from presets
    and validates proper plan generation without illegal actions.
    """
    presets_resp = client.get("/api/presets")
    presets = presets_resp.json()["presets"]

    for arch_key, preset in presets.items():
        payload = {
            "utterance": preset["sample_utterance"],
            "npc_name": preset["npc_name"],
            "distance": preset["distance"],
            "npc_health": preset["npc_health"],
            "player_health": preset["player_health"],
            "is_player_armed": preset["is_player_armed"],
            "is_npc_armed": preset["is_npc_armed"],
            "in_safe_zone": preset["in_safe_zone"],
            "npc_courage": preset["npc_courage"],
            "npc_aggression": preset["npc_aggression"],
            "npc_sociability": preset["npc_sociability"],
            "reputation": preset["reputation"],
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200, f"Failed archetype {arch_key}"
        data = response.json()

        assert len(data["trajectory"]) == 4
        assert data["nlu"]["intent_confidence"] > 0.0
        assert data["timings_ms"]["total_latency"] < 25.0

        if not preset["is_npc_armed"]:
            for step in data["trajectory"]:
                assert step["action_name"] not in {"READY_WEAPON", "SHEATHE_WEAPON", "ATTACK_PRIMARY"}


# ==============================================================================
# 6. MARGIN THRESHOLD & 2-TIER DROP ARCHITECTURE (spell-check.md)
# ==============================================================================

def test_tier1_pregate_rejects_technical_junk(client: TestClient):
    """
    Tier 1 (Technical Pre-gate):
    Instantly drops non-speech inputs without running neural networks:
    - Pure punctuation / symbols (???, ....., !?!, //\\//)
    - Pure digits without text (123456, 000, 123123///???)
    - Code / template tokens (<script>, %s, [debug])
    """
    junk_inputs = [
        "???",
        ".......",
        "!?!!?!",
        r"//\\//",
        "123456",
        "000000",
        "123123",
        "123123///???",
        "<script>",
        "%s",
        "[debug]",
        "<script>alert(1)</script>",
    ]
    for junk in junk_inputs:
        payload = {
            "utterance": junk,
            "npc_name": "Городской стражник / Лидия",
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"Failed for '{junk}'"
        data = resp.json()

        assert data["nlu"]["is_drop"] is True, f"Expected DROP for '{junk}'"
        assert data["nlu"]["intent"] == "DROP", f"Expected intent DROP for '{junk}', got {data['nlu']['intent']}"
        assert data["is_fallback"] is True
        assert "DROP" in data["nlu"]["status_label"]
        assert data["npc_reply"] is not None
        assert len(data["trajectory"]) == 4
        # Verify pre-gate runs virtually instantaneously
        assert data["timings_ms"]["nlu_latency"] < 5.0


def test_tier2_margin_threshold_rejects_gibberish(client: TestClient):
    """
    Tier 2 (Confidence & Margin Threshold):
    Drops Out-Of-Distribution (OOD) keyboard smashes and nonsense strings
    that fail the P(top1) >= 0.80 and Margin >= 0.55 criteria.
    Ensures gibberish is NOT falsely accepted as greeting or other.
    """
    gibberish_samples = [
        r"\ЗЦШНУЕфяьыс",
        "asldkfjhaslkdjfh",
        "qwertyuiopasdfgh",
        "zxczxczxc",
        "blablabla12345",
    ]
    for gibb in gibberish_samples:
        payload = {
            "utterance": gibb,
            "npc_name": "Городской стражник / Лидия",
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"Failed for '{gibb}'"
        data = resp.json()

        assert data["nlu"]["is_drop"] is True, f"Expected DROP for '{gibb}'"
        assert data["nlu"]["intent"] == "DROP", f"Expected intent DROP for '{gibb}', got {data['nlu']['intent']}"
        assert data["is_fallback"] is True
        assert data["npc_reply"] is not None
        assert len(data["trajectory"]) == 4


def test_human_typos_pass_and_are_valid(client: TestClient):
    """
    Verifies that natural human typos and colloquial spellings
    preserve morphological roots and satisfy P(top1) >= 0.80 and Margin >= 0.55.
    Must be marked VALID (is_drop == False, is_fallback == False).
    """
    valid_typos = [
        ("првет, как дела?", "greeting"),
        ("здарова", "greeting"),
        ("здарова, покажи товары", "trade"),
        ("покажи тавары", None),
        ("здарова, друг!", "greeting"),
        ("щас убью", "threat"),
        ("покажи свой ассортимент", "trade"),
    ]
    for utterance, expected_intent in valid_typos:
        payload = {
            "utterance": utterance,
            "npc_name": "Городской стражник / Лидия",
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200, f"Failed for '{utterance}'"
        data = resp.json()

        nlu = data["nlu"]
        assert nlu["is_drop"] is False, f"Expected VALID for '{utterance}', got DROP: {nlu['status_label']}"
        assert data["is_fallback"] is False, f"Expected no fallback for '{utterance}'"
        assert nlu["intent"] != "DROP"
        if expected_intent:
            assert nlu["intent"] == expected_intent, f"Expected {expected_intent} for '{utterance}', got {nlu['intent']}"
        assert nlu["intent_confidence"] >= 0.80, f"Confidence {nlu['intent_confidence']} < 0.80 for '{utterance}'"
        assert nlu["margin"] >= 0.55, f"Margin {nlu['margin']} < 0.55 for '{utterance}'"
        assert "VALID" in nlu["status_label"]
        assert data["npc_reply"] is None


def test_in_character_npc_fallback_dialogue(client: TestClient):
    """
    Verifies that when DROP occurs, each archetype NPC generates
    its distinct canonical in-character spoken confusion response.
    """
    archetype_expected_quotes = {
        "Городской стражник / Лидия": "Говори внятно, гражданин, не трать мое время.",
        "Торговец редкостями / Вальтер": "Я не разбираю твоего бормотания, говори толком — покупать будешь?",
        "Налетчик из подворотни / Шрам": "Че ты там промямлил? Язык проглотил?",
        "Дерзкий главарь / Барон": "Ты что-то невнятное прохрипел. Повтори нормально, если жить надоело.",
        "Мирный горожанин / Томас": "Я тебя не понял... Ты в порядке?",
    }

    for npc_name, expected_quote in archetype_expected_quotes.items():
        payload = {
            "utterance": r"\ЗЦШНУЕфяьыс",
            "npc_name": npc_name,
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        assert data["nlu"]["is_drop"] is True
        assert data["npc_reply"] == expected_quote, (
            f"Expected '{expected_quote}' for NPC '{npc_name}', got '{data['npc_reply']}'"
        )


def test_ambiguous_compound_intent_triggers_safe_drop(client: TestClient):
    """
    Verifies that ambiguous compound multi-intent sentences on the border of classes
    (e.g. 'может быть ты мне поможешь или нет' with split confidence ~52.2% < 80% and margin 0.15 < 0.55)
    without any confident subclause correctly fail Tier 2 Margin Threshold
    and trigger safe DROP rather than executing an uncertain action.
    """
    payload = {
        "utterance": "может быть ты мне поможешь или нет",
        "npc_name": "Городской стражник / Лидия",
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["nlu"]["is_drop"] is True
    assert data["nlu"]["intent"] == "DROP"
    assert data["is_fallback"] is True
    assert data["npc_reply"] is not None
    assert "низкая уверенность" in data["nlu"]["status_label"] or "малый отрыв" in data["nlu"]["status_label"]

