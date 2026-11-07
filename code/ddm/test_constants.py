#!/usr/bin/env python3
"""
Unit test for DDM Constants and Data Contracts (Step 2.1).
"""

import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import (
    NPCAction,
    ACTION_NAMES,
    NUM_ACTIONS,
    HORIZON,
    INTENTS,
    SENTIMENTS,
    STATE_DIM,
    COND_DIM,
    NPCGameState,
    build_condition_vector,
    parse_condition_vector,
)


def test_action_space_dimensions():
    assert NUM_ACTIONS == 16, f"Expected 16 actions, got {NUM_ACTIONS}"
    assert HORIZON == 4, f"Expected horizon 4, got {HORIZON}"
    assert len(ACTION_NAMES) == 16
    assert NPCAction.IDLE == 0
    assert NPCAction.CALL_BACKUP == 15
    assert NPCAction.ATTACK_PRIMARY == 12


def test_game_state_serialization():
    gs = NPCGameState(
        distance_to_player=10.0,
        npc_health=75.0,
        player_health=100.0,
        is_player_armed=True,
        is_npc_armed=False,
        reputation_with_player=-0.5,
        npc_courage=0.8,
        npc_aggression=0.9,
        npc_sociability=0.2,
        in_safe_zone=True,
    )
    vec = gs.to_vector()
    assert vec.shape == (STATE_DIM,)
    assert vec.dtype == np.float32

    # Check normalization
    assert np.isclose(vec[0], 0.5)   # 10m / 20m
    assert np.isclose(vec[1], 0.75)  # 75 / 100
    assert np.isclose(vec[2], 1.0)   # 100 / 100
    assert vec[3] == 1.0
    assert vec[4] == 0.0
    assert np.isclose(vec[5], -0.5)
    assert np.isclose(vec[6], 0.8)
    assert np.isclose(vec[7], 0.9)
    assert np.isclose(vec[8], 0.2)
    assert vec[9] == 1.0

    # Test round trip
    gs2 = NPCGameState.from_vector(vec)
    assert np.isclose(gs2.distance_to_player, gs.distance_to_player)
    assert np.isclose(gs2.npc_health, gs.npc_health)
    assert gs2.is_player_armed == gs.is_player_armed
    assert gs2.is_npc_armed == gs.is_npc_armed
    assert np.isclose(gs2.reputation_with_player, gs.reputation_with_player)


def test_condition_vector_building():
    gs = NPCGameState(distance_to_player=5.0)
    c = build_condition_vector("threat", "aggressive", gs)

    assert c.shape == (COND_DIM,)
    assert c.dtype == np.float32
    assert COND_DIM == 21

    parsed = parse_condition_vector(c)
    assert parsed["intent_name"] == "threat"
    assert parsed["sentiment_name"] == "aggressive"
    assert np.isclose(parsed["game_state"].distance_to_player, 5.0)


if __name__ == "__main__":
    test_action_space_dimensions()
    test_game_state_serialization()
    test_condition_vector_building()
    print("[PASS] All DDM constants and data contract tests passed successfully!")
