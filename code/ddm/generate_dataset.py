#!/usr/bin/env python3
"""
NIR Decision Diffuser Model (DDM) — Synthetic Trajectory Generator (Step 2.2).

Implements the Behavioral Utility Engine for 16 universal actions across horizon H=4:
  1. Samples realistic, diversified condition vectors c in R^21
  2. Evaluates utility function U_h(a) based on roleplay heuristics and physical constraints
  3. Applies Action Masking (e.g. unarmed NPCs cannot attack or draw weapons)
  4. Smooths utility via Softmax (temperature tau=0.1) + soft Gaussian noise (sigma=0.05)
  5. Generates 50,000 train samples and 10,000 validation samples
  6. Saves to data/ddm/trajectories_train.npz and data/ddm/trajectories_val.npz

CLI Usage:
  python code/ddm/generate_dataset.py [--train-samples 50000] [--val-samples 10000] [--verify]
"""

import sys
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "ddm"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import (
    NPCAction,
    ACTION_NAMES,
    NUM_ACTIONS,
    HORIZON,
    INTENTS,
    SENTIMENTS,
    INTENT_DIM,
    SENT_DIM,
    STATE_DIM,
    COND_DIM,
    NPCGameState,
    build_condition_vector,
    parse_condition_vector,
)


def sample_random_condition(rng: np.random.Generator) -> Tuple[np.ndarray, str, str, NPCGameState]:
    """Generates a random, diverse condition vector with realistic roleplay correlations."""
    # 25% threat/hostile, 75% peaceful/social/neutral
    if rng.random() < 0.25:
        intent = rng.choice(["threat", "other"])
        sentiment = "aggressive"
    else:
        intent = rng.choice(["greeting", "trade", "quest", "gratitude", "farewell", "lore", "other"])
        if intent in ("greeting", "gratitude", "trade", "quest"):
            sentiment = rng.choice(["friendly", "neutral"], p=[0.75, 0.25])
        elif intent == "farewell":
            sentiment = rng.choice(["friendly", "neutral"], p=[0.50, 0.50])
        else:
            sentiment = rng.choice(["neutral", "friendly"], p=[0.80, 0.20])

    is_threat = (intent == "threat") or (sentiment == "aggressive")

    if is_threat:
        npc_armed = bool(rng.random() < 0.50)
        player_armed = bool(rng.random() < 0.65)
        safe_zone = bool(rng.random() < 0.20)
        reputation = float(rng.uniform(-1.0, -0.2))
        player_hp = float(rng.uniform(40.0, 100.0))

        if not npc_armed:
            # 3 balanced unarmed archetypes (Section 2 of generator-update.md)
            archetype = rng.choice(["coward", "civilian", "brave_brawler", "brave_calm"], p=[0.30, 0.30, 0.25, 0.15])
            if archetype == "coward":
                courage = float(rng.uniform(0.05, 0.30))
                aggression = float(rng.uniform(0.05, 0.35))
                dist = float(rng.uniform(1.0, 6.0))
                npc_hp = float(rng.uniform(20.0, 100.0))
            elif archetype == "civilian":
                courage = float(rng.uniform(0.38, 0.65))
                aggression = float(rng.uniform(0.15, 0.55))
                dist = float(rng.uniform(1.5, 8.0))
                npc_hp = float(rng.uniform(50.0, 100.0))
            elif archetype == "brave_brawler":
                courage = float(rng.uniform(0.75, 0.98))
                aggression = float(rng.uniform(0.75, 0.98))
                dist = float(rng.uniform(0.5, 3.0))
                npc_hp = float(rng.uniform(60.0, 100.0))
                safe_zone = False  # Brawlers outside safe zone
            else:  # brave_calm
                courage = float(rng.uniform(0.72, 0.95))
                aggression = float(rng.uniform(0.15, 0.55))
                dist = float(rng.uniform(1.5, 7.0))
                npc_hp = float(rng.uniform(60.0, 100.0))
            sociability = float(rng.uniform(0.1, 0.6))
        else:
            # Armed fighter
            courage = float(rng.uniform(0.50, 0.95))
            aggression = float(rng.uniform(0.40, 0.95))
            dist = float(rng.uniform(1.0, 15.0))
            npc_hp = float(rng.uniform(50.0, 100.0))
            sociability = float(rng.uniform(0.1, 0.5))

    else:
        # Peaceful / social / neutral scenarios
        dist = float(rng.uniform(1.0, 15.0))
        npc_hp = float(rng.uniform(50.0, 100.0))
        player_hp = float(rng.uniform(50.0, 100.0))
        player_armed = bool(rng.random() < 0.30)
        npc_armed = bool(rng.random() < 0.40)
        courage = float(rng.uniform(0.20, 0.80))
        aggression = float(rng.uniform(0.05, 0.40))
        sociability = float(rng.uniform(0.40, 0.95))
        safe_zone = bool(rng.random() < 0.60)
        reputation = float(rng.uniform(0.0, 0.9)) if sentiment == "friendly" else float(rng.uniform(-0.3, 0.4))

    gs = NPCGameState(
        distance_to_player=dist,
        npc_health=npc_hp,
        player_health=player_hp,
        is_player_armed=player_armed,
        is_npc_armed=npc_armed,
        reputation_with_player=reputation,
        npc_courage=courage,
        npc_aggression=aggression,
        npc_sociability=sociability,
        in_safe_zone=safe_zone,
    )

    c = build_condition_vector(intent, sentiment, gs)
    return c, intent, sentiment, gs


def compute_step_utilities(
    step: int,
    intent: str,
    sentiment: str,
    gs: NPCGameState,
) -> np.ndarray:
    """
    Behavioral Utility Engine: computes raw utility score for all 16 actions at step h.
    Higher utility corresponds to more desirable tactical actions.
    """
    u = np.full(NUM_ACTIONS, -5.0, dtype=np.float32)

    is_threat = (intent == "threat") or (sentiment == "aggressive") or (gs.reputation_with_player < -0.6)
    is_friendly = (sentiment == "friendly") or (intent in ("greeting", "gratitude", "trade", "quest") and gs.reputation_with_player >= -0.2)
    is_coward = (gs.npc_courage < 0.35) or (gs.npc_health < 30.0)
    is_fighter = (gs.is_npc_armed and gs.npc_courage >= 0.35 and gs.npc_health >= 30.0)

    # -------------------------------------------------------------
    # CASE 1: THREAT / AGGRESSION
    # -------------------------------------------------------------
    if is_threat:
        # Branch A: Coward NPC (courage < 0.35 or low health)
        if is_coward:
            if step == 0:
                u[NPCAction.SURRENDER_COWER] = 10.0
                u[NPCAction.STEP_BACK] = 6.0
            elif step == 1:
                u[NPCAction.STEP_BACK] = 10.0
                u[NPCAction.SURRENDER_COWER] = 7.0
            elif step == 2:
                u[NPCAction.CALL_BACKUP] = 10.0
                u[NPCAction.FLEE] = 8.0
            elif step == 3:
                u[NPCAction.FLEE] = 10.0

        # Branch B: Armed fighter (is_npc_armed == True and courage >= 0.35)
        elif gs.is_npc_armed:
            if gs.in_safe_zone:
                # In safe zone: Ready weapon, call backup, warn, approach/attack
                if step == 0:
                    u[NPCAction.READY_WEAPON] = 10.0
                    u[NPCAction.LOOK_AT_PLAYER] = 6.0
                elif step == 1:
                    u[NPCAction.WARN_THREATEN] = 10.0
                    u[NPCAction.CALL_BACKUP] = 8.0
                elif step == 2:
                    u[NPCAction.CALL_BACKUP] = 10.0
                    u[NPCAction.APPROACH] = 8.0
                elif step == 3:
                    if gs.npc_aggression > 0.6:
                        u[NPCAction.ATTACK_PRIMARY] = 10.0
                    else:
                        u[NPCAction.WARN_THREATEN] = 10.0
                        u[NPCAction.APPROACH] = 8.0
            else:
                # Combat zone: Tactical assault
                if gs.distance_to_player > 3.0:
                    # Distant target: Ready -> Warn -> Approach -> Attack
                    if step == 0:
                        u[NPCAction.READY_WEAPON] = 10.0
                        u[NPCAction.TAKE_COVER] = 5.0
                    elif step == 1:
                        u[NPCAction.WARN_THREATEN] = 10.0
                        u[NPCAction.APPROACH] = 6.0
                    elif step == 2:
                        u[NPCAction.APPROACH] = 10.0
                        u[NPCAction.TAKE_COVER] = 6.0
                    elif step == 3:
                        u[NPCAction.ATTACK_PRIMARY] = 10.0
                else:
                    # Close quarter combat (<= 3.0m): Ready -> Attack/Warn -> Attack -> Attack
                    if step == 0:
                        u[NPCAction.READY_WEAPON] = 10.0
                        u[NPCAction.WARN_THREATEN] = 6.0
                    elif step == 1:
                        if gs.npc_aggression > 0.5:
                            u[NPCAction.ATTACK_PRIMARY] = 10.0
                        else:
                            u[NPCAction.WARN_THREATEN] = 10.0
                    elif step == 2:
                        u[NPCAction.ATTACK_PRIMARY] = 10.0
                    elif step == 3:
                        u[NPCAction.ATTACK_PRIMARY] = 10.0

        # Branch C: Unarmed, but very brave / daring NPC (courage >= 0.70)
        elif gs.npc_courage >= 0.70:
            if step == 0:
                # Eye contact, fearless posture
                u[NPCAction.LOOK_AT_PLAYER] = 10.0
                u[NPCAction.IDLE] = 6.0
            elif step == 1:
                # Verbal/psychological counter-threat
                u[NPCAction.WARN_THREATEN] = 10.0
                u[NPCAction.LOOK_AT_PLAYER] = 6.0
            elif step == 2:
                if gs.npc_aggression >= 0.60:
                    # Aggressive boss steps forward towards threat
                    u[NPCAction.APPROACH] = 10.0
                    u[NPCAction.WARN_THREATEN] = 6.0
                else:
                    # Cool-headed boss calls guards with authority
                    u[NPCAction.CALL_BACKUP] = 10.0
                    u[NPCAction.LOOK_AT_PLAYER] = 7.0
            elif step == 3:
                if gs.npc_aggression >= 0.75 and gs.distance_to_player <= 3.0:
                    # In close proximity, fearless brawler strikes with fists
                    u[NPCAction.ATTACK_PRIMARY] = 9.0
                    u[NPCAction.WARN_THREATEN] = 7.0
                else:
                    u[NPCAction.WARN_THREATEN] = 8.0
                    u[NPCAction.IDLE] = 8.0

        # Branch D: Unarmed civilian / moderate courage (0.35 <= courage < 0.70)
        else:
            if step == 0:
                u[NPCAction.STEP_BACK] = 10.0
                u[NPCAction.LOOK_AT_PLAYER] = 6.0
            elif step == 1:
                u[NPCAction.TAKE_COVER] = 10.0
                u[NPCAction.STEP_BACK] = 7.0
            elif step == 2:
                u[NPCAction.CALL_BACKUP] = 10.0
                u[NPCAction.TAKE_COVER] = 8.0
            elif step == 3:
                u[NPCAction.TAKE_COVER] = 9.0
                u[NPCAction.FLEE] = 7.0

    # -------------------------------------------------------------
    # CASE 2: FRIENDLY / SOCIAL / TRADE / QUEST / GREETING
    # -------------------------------------------------------------
    elif is_friendly:
        if gs.npc_sociability < 0.25 or gs.reputation_with_player < -0.2:
            # Antisocial recluse: Dismissive refusal
            if step == 0:
                u[NPCAction.LOOK_AT_PLAYER] = 10.0
            elif step == 1:
                u[NPCAction.REFUSE_DISMISS] = 10.0
            elif step == 2:
                u[NPCAction.WALK_AWAY_IGNORE] = 10.0
            elif step == 3:
                u[NPCAction.IDLE] = 10.0
        else:
            # Cooperative interaction
            if intent == "trade":
                if step == 0:
                    u[NPCAction.LOOK_AT_PLAYER] = 10.0
                    u[NPCAction.APPROACH] = 6.0
                elif step == 1:
                    u[NPCAction.AGREE_NOD] = 10.0
                    u[NPCAction.TALK_GESTURE] = 7.0
                elif step == 2:
                    u[NPCAction.TALK_GESTURE] = 10.0
                elif step == 3:
                    u[NPCAction.IDLE] = 10.0
            elif intent == "quest":
                if step == 0:
                    u[NPCAction.LOOK_AT_PLAYER] = 10.0
                elif step == 1:
                    u[NPCAction.TALK_GESTURE] = 10.0
                    u[NPCAction.AGREE_NOD] = 8.0
                elif step == 2:
                    u[NPCAction.AGREE_NOD] = 10.0
                    u[NPCAction.TALK_GESTURE] = 8.0
                elif step == 3:
                    u[NPCAction.IDLE] = 10.0
            elif intent == "farewell":
                if step == 0:
                    u[NPCAction.LOOK_AT_PLAYER] = 10.0
                    u[NPCAction.TALK_GESTURE] = 8.0
                elif step == 1:
                    u[NPCAction.TALK_GESTURE] = 10.0
                    u[NPCAction.AGREE_NOD] = 7.0
                elif step == 2:
                    u[NPCAction.WALK_AWAY_IGNORE] = 10.0
                    u[NPCAction.IDLE] = 6.0
                elif step == 3:
                    u[NPCAction.IDLE] = 10.0
            else:  # greeting, gratitude
                if step == 0:
                    u[NPCAction.LOOK_AT_PLAYER] = 10.0
                elif step == 1:
                    u[NPCAction.TALK_GESTURE] = 10.0
                elif step == 2:
                    u[NPCAction.AGREE_NOD] = 10.0
                elif step == 3:
                    u[NPCAction.IDLE] = 10.0

    # -------------------------------------------------------------
    # CASE 3: NEUTRAL / OTHER / LORE
    # -------------------------------------------------------------
    else:
        if step == 0:
            u[NPCAction.LOOK_AT_PLAYER] = 10.0
            u[NPCAction.IDLE] = 6.0
        elif step == 1:
            u[NPCAction.TALK_GESTURE] = 9.0
            u[NPCAction.IDLE] = 7.0
        elif step == 2:
            u[NPCAction.IDLE] = 10.0
            u[NPCAction.TALK_GESTURE] = 6.0
        elif step == 3:
            u[NPCAction.IDLE] = 10.0

    # -------------------------------------------------------------
    # HARD CONSTRAINT: ACTION MASKING
    # If NPC is unarmed, weapon-drawing is forbidden.
    # ATTACK_PRIMARY is allowed only for brave aggressive melee punches at step 3.
    # -------------------------------------------------------------
    can_unarmed_melee = (
        is_threat
        and not gs.in_safe_zone
        and gs.npc_courage >= 0.70
        and gs.npc_aggression >= 0.75
        and gs.distance_to_player <= 3.0
    )
    if not gs.is_npc_armed:
        u[NPCAction.READY_WEAPON] = -1e9
        u[NPCAction.SHEATHE_WEAPON] = -1e9
        if not (can_unarmed_melee and step == 3):
            u[NPCAction.ATTACK_PRIMARY] = -1e9

    return u


def generate_trajectory(
    c: np.ndarray,
    intent: str,
    sentiment: str,
    gs: NPCGameState,
    temperature: float = 0.1,
    noise_sigma: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generates a single trajectory tau in R^(4 x 16).
    tau[h] is a normalized continuous probability distribution over 16 actions.
    """
    if rng is None:
        rng = np.random.default_rng()

    tau = np.zeros((HORIZON, NUM_ACTIONS), dtype=np.float32)
    is_threat = (intent == "threat") or (sentiment == "aggressive") or (gs.reputation_with_player < -0.6)
    can_unarmed_melee = (
        is_threat
        and not gs.in_safe_zone
        and gs.npc_courage >= 0.70
        and gs.npc_aggression >= 0.75
        and gs.distance_to_player <= 3.0
    )

    for h in range(HORIZON):
        u = compute_step_utilities(h, intent, sentiment, gs)
        
        # Softmax with temperature tau
        max_u = np.max(u)
        exp_u = np.exp(np.clip((u - max_u) / temperature, -50.0, 0.0))
        # Mask out completely invalid actions
        can_melee_step = can_unarmed_melee and (h == 3)
        if not gs.is_npc_armed:
            exp_u[NPCAction.READY_WEAPON] = 0.0
            exp_u[NPCAction.SHEATHE_WEAPON] = 0.0
            if not can_melee_step:
                exp_u[NPCAction.ATTACK_PRIMARY] = 0.0

        p = exp_u / np.maximum(np.sum(exp_u), 1e-9)

        # Add small Gaussian noise sigma=0.05
        noise = rng.normal(0.0, noise_sigma, size=NUM_ACTIONS).astype(np.float32)
        if not gs.is_npc_armed:
            noise[NPCAction.READY_WEAPON] = -100.0
            noise[NPCAction.SHEATHE_WEAPON] = -100.0
            if not can_melee_step:
                noise[NPCAction.ATTACK_PRIMARY] = -100.0

        p_noisy = np.maximum(p + noise, 0.0)
        if not gs.is_npc_armed:
            p_noisy[NPCAction.READY_WEAPON] = 0.0
            p_noisy[NPCAction.SHEATHE_WEAPON] = 0.0
            if not can_melee_step:
                p_noisy[NPCAction.ATTACK_PRIMARY] = 0.0

        tau[h] = p_noisy / np.maximum(np.sum(p_noisy), 1e-9)

    return tau


def generate_dataset(
    n_samples: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a batch of conditions and corresponding trajectories."""
    rng = np.random.default_rng(seed)
    conditions = np.zeros((n_samples, COND_DIM), dtype=np.float32)
    trajectories = np.zeros((n_samples, HORIZON, NUM_ACTIONS), dtype=np.float32)

    for i in range(n_samples):
        c, intent, sent, gs = sample_random_condition(rng)
        tau = generate_trajectory(c, intent, sent, gs, rng=rng)
        conditions[i] = c
        trajectories[i] = tau

    return conditions, trajectories


def verify_dataset(train_file: Path, val_file: Path):
    """Verifies dataset shapes, Action Validity Rate, and action distribution."""
    print(f"\n{'='*70}\n[VERIFICATION] Verifying DDM Trajectory Datasets\n{'='*70}")
    train_data = np.load(train_file)
    val_data = np.load(val_file)

    tr_c, tr_tau = train_data["conditions"], train_data["trajectories"]
    va_c, va_tau = val_data["conditions"], val_data["trajectories"]

    print(f"Train Conditions:   {tr_c.shape}  | dtype: {tr_c.dtype}")
    print(f"Train Trajectories: {tr_tau.shape} | dtype: {tr_tau.dtype}")
    print(f"Val Conditions:     {va_c.shape}  | dtype: {va_c.dtype}")
    print(f"Val Trajectories:   {va_tau.shape} | dtype: {va_tau.dtype}")

    assert tr_c.shape[1] == COND_DIM, f"Expected cond dim {COND_DIM}, got {tr_c.shape[1]}"
    assert tr_tau.shape[1:] == (HORIZON, NUM_ACTIONS), f"Expected shape ({HORIZON}, {NUM_ACTIONS}), got {tr_tau.shape[1:]}"
    assert np.all(tr_tau >= 0.0) and np.all(tr_tau <= 1.0)
    assert not np.isnan(tr_tau).any(), "NaN found in trajectories!"
    assert not np.isnan(tr_c).any(), "NaN found in conditions!"

    # Action Validity Rate check
    # Check that unarmed NPCs NEVER have READY_WEAPON or SHEATHE_WEAPON > 0.01,
    # and ATTACK_PRIMARY > 0.01 is only permitted for brave aggressive unarmed melee at step 3.
    invalid_count = 0
    total_val = len(va_c)
    unarmed_val_indices = np.where(va_c[:, INTENT_DIM + SENT_DIM + 4] < 0.5)[0]

    for idx in unarmed_val_indices:
        t = va_tau[idx]  # (4, 16)
        c = va_c[idx]
        parsed = parse_condition_vector(c)
        gs_idx = parsed["game_state"]
        intent_idx = parsed["intent_name"]
        sent_idx = parsed["sentiment_name"]
        is_threat_idx = (intent_idx == "threat") or (sent_idx == "aggressive") or (gs_idx.reputation_with_player < -0.6)
        can_melee = (
            is_threat_idx
            and not gs_idx.in_safe_zone
            and gs_idx.npc_courage >= 0.70
            and gs_idx.npc_aggression >= 0.75
            and gs_idx.distance_to_player <= 3.0
        )
        if (t[:, NPCAction.READY_WEAPON] > 0.01).any() or (t[:, NPCAction.SHEATHE_WEAPON] > 0.01).any():
            invalid_count += 1
        elif (t[:3, NPCAction.ATTACK_PRIMARY] > 0.01).any():
            invalid_count += 1
        elif (t[3, NPCAction.ATTACK_PRIMARY] > 0.01) and not can_melee:
            invalid_count += 1

    avr = (1.0 - (invalid_count / max(1, total_val))) * 100.0
    print(f"\nAction Validity Rate (AVR) on unarmed validation samples: {avr:.2f}% (Target: >= 98.0%)")
    assert avr >= 98.0, f"AVR below threshold: {avr:.2f}% < 98.0%"

    # Top action distribution on Step 0
    top_actions_h0 = np.argmax(tr_tau[:, 0, :], axis=1)
    counts = np.bincount(top_actions_h0, minlength=NUM_ACTIONS)
    print("\nAction Distribution at Step 0 (Top Action):")
    for a_id in range(NUM_ACTIONS):
        name = ACTION_NAMES[a_id]
        cnt = counts[a_id]
        pct = (cnt / len(tr_c)) * 100.0
        print(f"  {a_id:2d}: {name:<20} {cnt:>6,} ({pct:>5.1f}%)")

    print("\n[PASS] DDM dataset generation and verification successful!")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic DDM trajectories")
    parser.add_argument("--train-samples", type=int, default=50000, help="Train samples (default: 50,000)")
    parser.add_argument("--val-samples", type=int, default=10000, help="Val samples (default: 10,000)")
    parser.add_argument("--verify", action="store_true", help="Run verification on saved files")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_file = DATA_DIR / "trajectories_train.npz"
    val_file = DATA_DIR / "trajectories_val.npz"

    print(f"Generating {args.train_samples:,} train samples...")
    tr_c, tr_tau = generate_dataset(args.train_samples, seed=42)
    np.savez_compressed(train_file, conditions=tr_c, trajectories=tr_tau)
    print(f"Saved: {train_file} ({train_file.stat().st_size / (1024*1024):.1f} MB)")

    print(f"Generating {args.val_samples:,} validation samples...")
    va_c, va_tau = generate_dataset(args.val_samples, seed=1337)
    np.savez_compressed(val_file, conditions=va_c, trajectories=va_tau)
    print(f"Saved: {val_file} ({val_file.stat().st_size / (1024*1024):.1f} MB)")

    verify_dataset(train_file, val_file)


if __name__ == "__main__":
    main()
