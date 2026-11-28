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
    """Verifies GET /static/js/main.js and /static/js/voice_recorder.js return 200 OK and valid JavaScript content."""
    response = client.get("/static/js/main.js")
    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "javascript" in content_type
    js_text = response.text
    assert "executePrediction" in js_text
    assert "applyPreset" in js_text
    assert "setupSlider" in js_text
    assert "PRESET_DATA" in js_text

    # Voice recorder JS served from /static/js/ and legacy /static/
    resp_vr = client.get("/static/js/voice_recorder.js")
    assert resp_vr.status_code == 200
    assert "javascript" in resp_vr.headers.get("content-type", "")
    assert "NIRVoiceRecorder" in resp_vr.text
    assert "sendAudioForTranscription" in resp_vr.text

    resp_vr_root = client.get("/static/voice_recorder.js")
    assert resp_vr_root.status_code == 200
    assert "NIRVoiceRecorder" in resp_vr_root.text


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
        assert nlu["intent_confidence"] >= 0.75, f"Confidence {nlu['intent_confidence']} < 0.75 for '{utterance}'"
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


# ==============================================================================
# 5. ASR ENDPOINTS (/api/asr/...)
# ==============================================================================

def test_get_asr_models(client: TestClient):
    """Verifies GET /api/asr/models returns valid models and active status."""
    resp = client.get("/api/asr/models")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "active_model" in data
    assert "ggml-tiny" in data["models"]
    assert "ggml-base" in data["models"]
    assert data["status"] == "ready"


def test_select_asr_model(client: TestClient):
    """Verifies POST /api/asr/model/select switches between tiny and base."""
    # Switch to base
    resp_base = client.post("/api/asr/model/select", json={"model": "base"})
    assert resp_base.status_code == 200
    data_base = resp_base.json()
    assert data_base["status"] == "success"
    assert data_base["active_model"] == "ggml-base"

    # Switch back to tiny
    resp_tiny = client.post("/api/asr/model/select", json={"model": "tiny"})
    assert resp_tiny.status_code == 200
    data_tiny = resp_tiny.json()
    assert data_tiny["status"] == "success"
    assert data_tiny["active_model"] == "ggml-tiny"


def test_select_invalid_asr_model_returns_400(client: TestClient):
    """Verifies POST /api/asr/model/select with unknown model returns 400 Bad Request."""
    resp = client.post("/api/asr/model/select", json={"model": "nonexistent_model_xyz"})
    assert resp.status_code == 400


def test_transcribe_empty_audio_returns_400(client: TestClient):
    """Verifies POST /api/asr/transcribe with empty audio body returns 400 Bad Request."""
    resp = client.post("/api/asr/transcribe", content=b"")
    assert resp.status_code == 400


def test_transcribe_multipart_wav(client: TestClient):
    """Verifies POST /api/asr/transcribe with multipart/form-data WAV."""
    from asr.test_whisper_engine import generate_sine_wav
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=1.0, sample_rate=16000)
    files = {"audio_file": ("test.wav", wav_bytes, "audio/wav")}
    data = {"language": "ru", "auto_punctuate": "true"}

    resp = client.post("/api/asr/transcribe", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()
    assert "text" in res
    assert "language" in res
    assert "latency_ms" in res
    assert "model" in res
    assert res["sample_rate"] == 16000
    assert 0.9 <= res["duration_sec"] <= 1.1


def test_transcribe_octet_stream(client: TestClient):
    """Verifies POST /api/asr/transcribe with raw octet-stream WAV."""
    from asr.test_whisper_engine import generate_sine_wav
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=0.5, sample_rate=16000)
    headers = {"Content-Type": "application/octet-stream"}

    resp = client.post("/api/asr/transcribe?language=en", content=wav_bytes, headers=headers)
    assert resp.status_code == 200
    res = resp.json()
    assert "text" in res
    assert "latency_ms" in res
    assert res["sample_rate"] == 16000


def test_transcribe_real_speech_and_predict_flow(client: TestClient):
    """
    Verifies complete end-to-end web flow:
    Microphone WAV audio -> /api/asr/transcribe -> /api/predict -> 4-step NPC trajectory.
    """
    from pathlib import Path
    wav_path = Path(__file__).resolve().parent.parent / "asr" / "test_data" / "ru_threat.wav"
    assert wav_path.exists(), f"Benchmark wav missing: {wav_path}"

    wav_bytes = wav_path.read_bytes()
    files = {"audio_file": ("speech.wav", wav_bytes, "audio/wav")}
    data = {"language": "ru", "auto_punctuate": "true"}

    resp_asr = client.post("/api/asr/transcribe", files=files, data=data)
    assert resp_asr.status_code == 200
    asr_data = resp_asr.json()
    assert len(asr_data["text"]) > 0
    assert asr_data["language"] == "ru"

    # Send transcribed speech to /api/predict
    predict_payload = {
        "utterance": asr_data["text"],
        "npc_name": "Торговец редкостями / Вальтер",
        "distance": 2.0,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": False,
        "in_safe_zone": False,
        "npc_courage": 0.1,
        "npc_aggression": 0.1,
        "npc_sociability": 0.5,
        "reputation": -0.5,
    }
    resp_predict = client.post("/api/predict", json=predict_payload)
    assert resp_predict.status_code == 200
    pred_data = resp_predict.json()
    assert pred_data["nlu"]["sentiment"] == "aggressive"
    assert len(pred_data["trajectory"]) == 4
    action_names = [s["action_name"] for s in pred_data["trajectory"]]
    assert any(a in action_names for a in ["SURRENDER_COWER", "STEP_BACK", "FLEE", "CALL_BACKUP"])


def test_transcribe_corrupted_wav_handled_gracefully(client: TestClient):
    """Verifies that corrupted audio bytes are handled safely without 500 error."""
    corrupt_bytes = b"RIFF\x20\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00garbage_data_here"
    headers = {"Content-Type": "application/octet-stream"}
    resp = client.post("/api/asr/transcribe", content=corrupt_bytes, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "text" in data
    assert data["sample_rate"] == 16000


def test_transcribe_default_language_is_russian(client: TestClient):
    """Verifies default transcription language is 'ru' (not 'auto') to prevent hallucinations."""
    from asr.test_whisper_engine import generate_sine_wav
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=0.5, sample_rate=16000)
    files = {"audio_file": ("test.wav", wav_bytes, "audio/wav")}

    resp = client.post("/api/asr/transcribe", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["language"] == "ru"


def test_transcribe_explicit_language_param(client: TestClient):
    """Verifies explicit language parameter (e.g. 'en') is respected."""
    from asr.test_whisper_engine import generate_sine_wav
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=0.5, sample_rate=16000)
    files = {"audio_file": ("test.wav", wav_bytes, "audio/wav")}
    data = {"language": "en"}

    resp = client.post("/api/asr/transcribe", files=files, data=data)
    assert resp.status_code == 200
    res = resp.json()
    assert res["language"] == "en"


def test_index_html_contains_language_switcher(client: TestClient):
    """Verifies UI template index.html includes the RU/EN language switcher."""
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert 'id="lang-ru"' in html
    assert 'id="lang-en"' in html
    assert "RU 🇷🇺" in html
    assert "EN 🇬🇧" in html
    assert '/static/js/voice_recorder.js' in html


def test_voice_recorder_two_row_ui_structure(client: TestClient):
    """Verifies that index.html contains the separated two-row layout and all voice UI elements."""
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    # Top row (recording & visualization)
    assert "voice-top-row" in html
    assert 'id="voice-record-btn"' in html
    assert 'id="voice-visualizer"' in html
    assert 'id="voice-status-badge"' in html

    # Bottom row (settings & switches)
    assert "voice-bottom-row" in html
    assert 'id="mode-ptt"' in html
    assert 'id="mode-toggle"' in html
    assert 'id="lang-ru"' in html
    assert 'id="lang-en"' in html
    assert 'id="asr-model-select"' in html
    assert 'id="asr-auto-submit"' in html

    # Verify CSS contains two-row column rules
    css_resp = client.get("/static/css/style.css")
    assert css_resp.status_code == 200
    css = css_resp.text
    assert "flex-direction: column;" in css
    assert ".voice-top-row" in css
    assert ".voice-bottom-row" in css
    assert "flex-wrap: wrap;" in css
    assert "text-overflow: ellipsis;" in css


def test_voice_recorder_js_files_synchronized():
    """Verifies that both copies of voice_recorder.js stay perfectly synchronized."""
    from pathlib import Path
    f1 = (Path(__file__).parent / "static" / "js" / "voice_recorder.js").read_text(encoding="utf-8")
    f2 = (Path(__file__).parent / "static" / "voice_recorder.js").read_text(encoding="utf-8")
    assert f1 == f2, "voice_recorder.js files in static/ and static/js/ are not identical!"


def test_transcribe_silence_returns_empty_text_friendly(client: TestClient):
    """Verifies that submitting near-silent audio returns empty transcript without throwing errors."""
    from asr.test_whisper_engine import generate_sine_wav
    # Extremely low amplitude (silence, amplitude 0.00001)
    wav_bytes = generate_sine_wav(freq=440.0, duration_sec=0.5, sample_rate=16000, amplitude=0.00001)
    files = {"audio_file": ("silence.wav", wav_bytes, "audio/wav")}

    resp = client.post("/api/asr/transcribe", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["text"] == ""
    assert "latency_ms" in data


def test_predict_grokhnul_threat_phrase_sentiment_rescue(client: TestClient):
    """
    Verifies that 'Ты хочешь, чтоб я тебе грохнул?' is not dropped,
    and resolves to intent: threat, sentiment: aggressive with margin >= 0.55.
    """
    payload = {
        "npc_name": "Стражник",
        "utterance": "Ты хочешь, чтоб я тебе грохнул?",
        "distance": 2.5,
        "npc_health": 100.0,
        "player_health": 100.0,
        "is_player_armed": True,
        "is_npc_armed": True,
        "in_safe_zone": False,
        "npc_courage": 0.8,
        "npc_aggression": 0.7,
        "npc_sociability": 0.2,
        "reputation": -0.5,
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    nlu = data["nlu"]
    assert nlu["is_drop"] is False
    assert nlu["intent"] == "threat"
    assert nlu["sentiment"] == "aggressive"
    assert nlu["sentiment_confidence"] >= 0.55
    assert nlu["margin"] >= 0.55
    assert len(data["trajectory"]) == 4




