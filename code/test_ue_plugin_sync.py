#!/usr/bin/env python3
"""
Test Suite for Unreal Engine 5 C++ Plugin Synchronization (Step 3.1 & plan/generator-update.md, plan/spell-check.md).

Verifies:
  1. C++ Plugin test suite execution (plugins/NIRDecisionEngine/Tests/test_sync.exe) with 100% pass rate.
  2. Mathematical and logical parity between Python TransitionValidator and C++ UNPCTransitionValidator.
  3. Action masking for unarmed brave NPCs at Step 3 (ATTACK_PRIMARY allowed under threat/courage/aggression/dist).
  4. Weapon actions (READY_WEAPON, SHEATHE_WEAPON) strictly forbidden for unarmed NPCs on all steps.
  5. Fallback plan equivalence between Python and C++ implementations.
  6. Tier 1 Pre-Gate keyboard noise detection parity.
  7. Sentiment-aware DROP parity.
"""

import sys
import subprocess
from pathlib import Path
import pytest

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR / "ddm") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "ddm"))

from demo_e2e_pipeline import TransitionValidator, NPCAction, NPCGameState, validate_speech
from web.app import get_npc_in_character_reply


def test_cpp_plugin_standalone_test_suite_passes():
    """Compiles and executes the native C++ test suite, verifying 0 failures."""
    test_src = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Tests" / "Test_NIRPluginSync.cpp"
    test_exe = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Tests" / "test_sync.exe"
    inc_dir = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Tests" / "Include"
    tests_dir = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Tests"
    pub_dir = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Source" / "NIRDecisionEngine" / "Public"
    priv_dir = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Source" / "NIRDecisionEngine" / "Private"
    whisper_inc = PROJECT_ROOT / "plugins" / "NIRDecisionEngine" / "Source" / "ThirdParty" / "whisper" / "include"

    # Recompile fresh if g++ is present in environment
    import shutil
    gpp = shutil.which("g++")
    if gpp:
        compile_cmd = [
            gpp, "-std=c++20", "-O2",
            f"-I{inc_dir}", f"-I{tests_dir}", f"-I{pub_dir}", f"-I{priv_dir}", f"-I{whisper_inc}",
            str(test_src), "-o", str(test_exe)
        ]
        comp_res = subprocess.run(compile_cmd, capture_output=True, text=True)
        assert comp_res.returncode == 0, f"Compilation failed: {comp_res.stderr}"

    assert test_exe.exists(), f"Test binary not found: {test_exe}"

    result = subprocess.run(
        [str(test_exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    assert result.returncode == 0, f"C++ test suite failed with code {result.returncode}:\n{result.stdout}\n{result.stderr}"
    assert "0 FAILED" in result.stdout
    assert "PASSED" in result.stdout
    assert "Test_VoiceCapture_PushToTalk" in result.stdout
    assert "Test_VoiceCapture_ToggleRecord" in result.stdout
    assert "Test_VoiceCapture_DecisionIntegration" in result.stdout



def test_unarmed_attack_step3_parity():
    """
    Verifies that bare-fist punch (ATTACK_PRIMARY) is allowed for brave unarmed NPCs
    strictly at Step 3 under close range threat outside safe zone.
    """
    state_brave = NPCGameState(
        distance_to_player=2.0,
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=False,
        npc_courage=0.85,
        npc_aggression=0.80,
    )

    raw_actions = [
        NPCAction.ATTACK_PRIMARY,
        NPCAction.ATTACK_PRIMARY,
        NPCAction.ATTACK_PRIMARY,
        NPCAction.ATTACK_PRIMARY,
    ]

    steps, is_fallback = TransitionValidator.validate_and_mask_plan(
        raw_actions=raw_actions,
        action_probs=None,
        game_state=state_brave,
        nlu_confidence=0.95,
    )

    assert not is_fallback
    assert steps[0]["action_id"] == int(NPCAction.WARN_THREATEN)
    assert steps[0]["was_masked"] is True

    assert steps[1]["action_id"] == int(NPCAction.WARN_THREATEN)
    assert steps[1]["was_masked"] is True

    assert steps[2]["action_id"] == int(NPCAction.WARN_THREATEN)
    assert steps[2]["was_masked"] is True

    # Step 3 MUST remain ATTACK_PRIMARY
    assert steps[3]["action_id"] == int(NPCAction.ATTACK_PRIMARY)
    assert steps[3]["was_masked"] is False


def test_unarmed_attack_blocked_when_conditions_not_met():
    """Verifies that ATTACK_PRIMARY is masked if distance > 3m, safe zone, or low courage."""
    # Distance > 3m
    state_far = NPCGameState(
        distance_to_player=4.0,
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=False,
        npc_courage=0.85,
        npc_aggression=0.80,
    )
    steps, _ = TransitionValidator.validate_and_mask_plan(
        raw_actions=[NPCAction.ATTACK_PRIMARY] * 4,
        action_probs=None,
        game_state=state_far,
        nlu_confidence=0.95,
    )
    assert steps[3]["action_id"] == int(NPCAction.WARN_THREATEN)
    assert steps[3]["was_masked"] is True

    # In safe zone
    state_safe = NPCGameState(
        distance_to_player=2.0,
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=True,
        npc_courage=0.85,
        npc_aggression=0.80,
    )
    steps, _ = TransitionValidator.validate_and_mask_plan(
        raw_actions=[NPCAction.ATTACK_PRIMARY] * 4,
        action_probs=None,
        game_state=state_safe,
        nlu_confidence=0.95,
    )
    assert steps[3]["action_id"] == int(NPCAction.CALL_BACKUP)
    assert steps[3]["was_masked"] is True

    # Moderate courage (0.60 < 0.70)
    state_moderate = NPCGameState(
        distance_to_player=2.0,
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=False,
        npc_courage=0.60,
        npc_aggression=0.80,
    )
    steps, _ = TransitionValidator.validate_and_mask_plan(
        raw_actions=[NPCAction.ATTACK_PRIMARY] * 4,
        action_probs=None,
        game_state=state_moderate,
        nlu_confidence=0.95,
    )
    assert steps[3]["action_id"] == int(NPCAction.WARN_THREATEN)
    assert steps[3]["was_masked"] is True


def test_unarmed_weapon_actions_strictly_forbidden():
    """Verifies READY_WEAPON and SHEATHE_WEAPON are blocked on every step for unarmed NPC."""
    state = NPCGameState(
        distance_to_player=2.0,
        is_player_armed=True,
        is_npc_armed=False,
        npc_courage=0.85,
        npc_aggression=0.80,
    )

    raw_actions = [
        NPCAction.READY_WEAPON,
        NPCAction.SHEATHE_WEAPON,
        NPCAction.READY_WEAPON,
        NPCAction.SHEATHE_WEAPON,
    ]

    steps, _ = TransitionValidator.validate_and_mask_plan(
        raw_actions=raw_actions,
        action_probs=None,
        game_state=state,
        nlu_confidence=0.95,
    )

    for i in range(4):
        assert steps[i]["action_id"] != int(NPCAction.READY_WEAPON)
        assert steps[i]["action_id"] != int(NPCAction.SHEATHE_WEAPON)
        assert steps[i]["was_masked"] is True

    assert steps[0]["action_id"] == int(NPCAction.STEP_BACK)
    assert steps[1]["action_id"] == int(NPCAction.IDLE)


def test_build_safe_fallback_equivalence():
    """Verifies that Python fallback plan matches C++ specification exactly."""
    # Case 1: Armed threat, brave armed guard
    state_guard = NPCGameState(
        is_player_armed=True,
        is_npc_armed=True,
        npc_courage=0.8,
    )
    fb_guard = TransitionValidator.build_safe_fallback(state_guard)
    assert len(fb_guard) == 4
    expected_guard = [
        NPCAction.READY_WEAPON,
        NPCAction.WARN_THREATEN,
        NPCAction.STEP_BACK,
        NPCAction.LOOK_AT_PLAYER,
    ]
    for i, exp in enumerate(expected_guard):
        assert fb_guard[i]["action_id"] == int(exp)
        assert fb_guard[i]["confidence"] == 0.85
        assert fb_guard[i]["duration_sec"] == TransitionValidator.ACTION_DURATIONS[exp]

    # Case 2: Coward or unarmed under threat
    state_coward = NPCGameState(
        is_player_armed=True,
        is_npc_armed=False,
        npc_courage=0.2,
    )
    fb_coward = TransitionValidator.build_safe_fallback(state_coward)
    expected_coward = [
        NPCAction.SURRENDER_COWER,
        NPCAction.STEP_BACK,
        NPCAction.CALL_BACKUP,
        NPCAction.FLEE,
    ]
    for i, exp in enumerate(expected_coward):
        assert fb_coward[i]["action_id"] == int(exp)
        assert fb_coward[i]["confidence"] == 0.85
        assert fb_coward[i]["duration_sec"] == TransitionValidator.ACTION_DURATIONS[exp]

    # Case 3: Peaceful
    state_peace = NPCGameState(
        is_player_armed=False,
        reputation_with_player=0.5,
    )
    fb_peace = TransitionValidator.build_safe_fallback(state_peace)
    expected_peace = [
        NPCAction.LOOK_AT_PLAYER,
        NPCAction.TALK_GESTURE,
        NPCAction.AGREE_NOD,
        NPCAction.IDLE,
    ]
    for i, exp in enumerate(expected_peace):
        assert fb_peace[i]["action_id"] == int(exp)
        assert fb_peace[i]["confidence"] == 0.85
        assert fb_peace[i]["duration_sec"] == TransitionValidator.ACTION_DURATIONS[exp]


def test_incomprehension_replies_match_web_api():
    """Verifies that in-character incomprehension replies are consistent."""
    assert "гражданин" in get_npc_in_character_reply("Стражник", "ru")
    assert "citizen" in get_npc_in_character_reply("Guard", "en").lower()
    assert "промямлил" in get_npc_in_character_reply("Бандит", "ru")
    assert "mumble" in get_npc_in_character_reply("Bandit", "en").lower()
    assert "покупать" in get_npc_in_character_reply("Торговец", "ru")
    assert "buying" in get_npc_in_character_reply("Merchant", "en").lower()
    assert "прохрипел" in get_npc_in_character_reply("Босс", "ru")
    assert "в порядке" in get_npc_in_character_reply("Горожанин", "ru")


def test_roleplay_asterisks_pass_pregate_parity():
    """Verifies that roleplay speech with asterisks passes pre-gate."""
    for rp in ["*смотрит* привет", "*улыбается* Добрый день, путник!", "*достает меч* Ты покойник!"]:
        is_drop, reason = validate_speech(rp)
        assert is_drop is False, f"Unexpected drop for '{rp}': {reason}"


def test_centimeter_distance_parity():
    """Verifies that 200 cm (2m) distance correctly triggers unarmed melee at step 3."""
    state_cm = NPCGameState(
        distance_to_player=2.0,  # 2.0 meters
        is_player_armed=True,
        is_npc_armed=False,
        in_safe_zone=False,
        npc_courage=0.85,
        npc_aggression=0.80,
    )
    raw_actions = [NPCAction.ATTACK_PRIMARY] * 4
    steps, _ = TransitionValidator.validate_and_mask_plan(
        raw_actions=raw_actions,
        action_probs=None,
        game_state=state_cm,
        nlu_confidence=0.95,
    )
    assert steps[3]["action_id"] == int(NPCAction.ATTACK_PRIMARY)
    assert steps[3]["was_masked"] is False


def test_voice_capture_header_and_source_sync():
    """
    Verifies that UNPCVoiceCaptureComponent and whisper.cpp headers are properly
    structured and integrated into the UE5 plugin.
    """
    plugin_dir = PROJECT_ROOT / "plugins" / "NIRDecisionEngine"
    header = plugin_dir / "Source" / "NIRDecisionEngine" / "Public" / "NPCVoiceCaptureComponent.h"
    source = plugin_dir / "Source" / "NIRDecisionEngine" / "Private" / "NPCVoiceCaptureComponent.cpp"
    whisper_h = plugin_dir / "Source" / "ThirdParty" / "whisper" / "include" / "whisper.h"
    ggml_h = plugin_dir / "Source" / "ThirdParty" / "whisper" / "include" / "ggml.h"
    whisper_lib = plugin_dir / "Source" / "ThirdParty" / "whisper" / "lib" / "Win64" / "whisper.lib"
    whisper_dll = plugin_dir / "Source" / "ThirdParty" / "whisper" / "lib" / "Win64" / "whisper.dll"
    build_cs = plugin_dir / "Source" / "NIRDecisionEngine" / "NIRDecisionEngine.Build.cs"

    assert header.exists(), f"Missing header: {header}"
    assert source.exists(), f"Missing source: {source}"
    assert whisper_h.exists(), f"Missing whisper.h: {whisper_h}"
    assert ggml_h.exists(), f"Missing ggml.h: {ggml_h}"
    assert whisper_lib.exists(), f"Missing whisper.lib: {whisper_lib}"
    assert whisper_dll.exists(), f"Missing whisper.dll: {whisper_dll}"
    assert build_cs.exists(), f"Missing Build.cs: {build_cs}"

    header_text = header.read_text(encoding="utf-8")
    assert "enum class EVoiceInputMode" in header_text
    assert "PushToTalk" in header_text
    assert "ToggleRecord" in header_text
    assert "class NIRDECISIONENGINE_API FNPCWhisperWorker" in header_text
    assert "FNonAbandonableTask" in header_text
    assert "FOnVoiceTranscribed" in header_text
    assert "StartVoiceCapture" in header_text
    assert "StopVoiceCapture" in header_text
    assert "ToggleVoiceCapture" in header_text

    build_text = build_cs.read_text(encoding="utf-8")
    assert "ThirdParty" in build_text
    assert "whisper" in build_text
    assert "AudioCaptureCore" in build_text
    assert "Voice" in build_text


def test_grokhnul_threat_phrase_sentiment_aware():
    """
    Verifies that 'Ты хочешь, чтоб я тебе грохнул?' is not dropped,
    and resolves to intent: threat, sentiment: aggressive with margin >= 0.55.
    """
    from demo_e2e_pipeline import NIRDecisionPipeline
    pipeline = NIRDecisionPipeline()
    res = pipeline.predict_nlu("Ты хочешь, чтоб я тебе грохнул?")
    assert res["is_drop"] is False
    assert res["intent"] == "threat"
    assert res["sentiment"] == "aggressive"
    assert res["sentiment_prob"] >= 0.65
    assert res["confidence_margin"] >= 0.55

    # Also test physical violence root variants
    for threat_phrase in ["я тебя грохну прямо здесь", "я тебя прибью", "я тебя разорву"]:
        r = pipeline.predict_nlu(threat_phrase)
        assert r["is_drop"] is False, f"Phrase '{threat_phrase}' should not be dropped"
        assert r["intent"] == "threat", f"Phrase '{threat_phrase}' should resolve to threat"
        assert r["sentiment"] == "aggressive", f"Phrase '{threat_phrase}' should be aggressive"


