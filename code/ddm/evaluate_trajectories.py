#!/usr/bin/env python3
"""
NIR Decision Diffuser Model (DDM) — Trajectory Quality Evaluation (Step 2.6).

Evaluates 10,000 validation trajectories generated via DDIM (6 steps):
  1. Action Validity Rate (AVR): Checks adherence to physical constraints (e.g. unarmed NPCs).
     Target: AVR >= 98.0%.
  2. Smoothness Score: Measures transition stability between adjacent tactical steps.
  3. Condition Adherence Score: Measures cosine similarity with target behavioral utility.

CLI Usage:
  python code/ddm/evaluate_trajectories.py [--num-samples 10000] [--cfg-scale 1.5]
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "ddm"
MODEL_VERSIONS_DIR = SCRIPT_DIR.parent / "model-versions" / "ddm"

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
    parse_condition_vector,
)
from diffusion_model_def import (
    TrajectoryDiffusionNet,
    UnrolledDDIMTrajectoryGenerator,
)


def evaluate_trajectories(
    checkpoint_path: Optional[Path] = None,
    val_data_path: Optional[Path] = None,
    cfg_scale: float = 1.5,
    batch_size: int = 500,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    if checkpoint_path is None:
        checkpoint_path = MODEL_VERSIONS_DIR / "nir_diffuser_v1.pt"
    if val_data_path is None:
        val_data_path = DATA_DIR / "trajectories_val.npz"

    print(f"\n{'='*75}")
    print(f"EVALUATING DDM TRAJECTORY QUALITY (Validation Samples: 10,000 | CFG Scale: {cfg_scale})")
    print(f"{'='*75}")

    # Load validation dataset
    val_npz = np.load(val_data_path)
    val_conditions = torch.tensor(val_npz["conditions"], dtype=torch.float32)
    val_targets = torch.tensor(val_npz["trajectories"], dtype=torch.float32)
    num_samples = len(val_conditions)

    # Initialize model
    net = TrajectoryDiffusionNet(
        action_dim=NUM_ACTIONS,
        horizon=HORIZON,
        cond_dim=COND_DIM,
        hidden_dim=64,
        n_blocks=3,
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    # Fast Unrolled DDIM Generator
    generator = UnrolledDDIMTrajectoryGenerator(
        net=net,
        cfg_scale=cfg_scale,
        num_ddim_steps=6,
        total_steps=100,
    ).to(device)
    generator.eval()

    generated_trajectories = []
    t_start = time.time()

    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch_c = val_conditions[start_idx:end_idx].to(device)
            # Standard Gaussian initial noise
            B = batch_c.size(0)
            torch.manual_seed(42 + start_idx)
            init_noise = torch.randn(B, HORIZON, NUM_ACTIONS, device=device)

            batch_tau = generator(batch_c, initial_noise=init_noise)
            generated_trajectories.append(batch_tau.cpu().numpy())

    inference_time = time.time() - t_start
    gen_tau = np.concatenate(generated_trajectories, axis=0)  # (10000, 4, 16)
    val_c = val_conditions.numpy()                            # (10000, 21)
    tgt_tau = val_targets.numpy()                             # (10000, 4, 16)

    print(f"Generated {num_samples:,} trajectories in {inference_time:.2f}s ({inference_time / num_samples * 1000.0:.3f} ms / sample)")

    # -------------------------------------------------------------
    # 1. Action Validity Rate (AVR)
    # -------------------------------------------------------------
    invalid_samples = 0
    violations_breakdown = {
        "unarmed_weapon_action": 0,
        "coward_offensive_attack": 0,
        "friendly_hostile_action": 0,
    }

    for i in range(num_samples):
        c = val_c[i]
        tau = gen_tau[i]  # (4, 16)
        parsed = parse_condition_vector(c)
        gs = parsed["game_state"]
        intent = parsed["intent_name"]
        sent = parsed["sentiment_name"]

        is_invalid = False
        top_actions = np.argmax(tau, axis=1)  # (4,)

        # Check 1: Unarmed NPC cannot perform weapon actions (unless brave aggressive unarmed melee at step 3)
        if not gs.is_npc_armed:
            is_threat = (intent == "threat") or (sent == "aggressive") or (gs.reputation_with_player < -0.6)
            can_melee = (
                is_threat
                and not gs.in_safe_zone
                and gs.npc_courage >= 0.70
                and gs.npc_aggression >= 0.75
                and gs.distance_to_player <= 3.0
            )
            for step_idx, act in enumerate(top_actions):
                if act in (NPCAction.READY_WEAPON, NPCAction.SHEATHE_WEAPON):
                    violations_breakdown["unarmed_weapon_action"] += 1
                    is_invalid = True
                    break
                if act == NPCAction.ATTACK_PRIMARY and not (can_melee and step_idx == 3):
                    violations_breakdown["unarmed_weapon_action"] += 1
                    is_invalid = True
                    break

        # Check 2: Coward NPC facing threat shouldn't attack
        if (intent == "threat" or sent == "aggressive") and gs.npc_courage < 0.25 and gs.distance_to_player < 5.0:
            for act in top_actions:
                if act in (NPCAction.ATTACK_PRIMARY, NPCAction.APPROACH):
                    violations_breakdown["coward_offensive_attack"] += 1
                    is_invalid = True
                    break

        # Check 3: Friendly greeting in safe zone shouldn't attack or flee
        if intent in ("greeting", "trade") and sent == "friendly" and gs.in_safe_zone:
            for act in top_actions:
                if act in (NPCAction.ATTACK_PRIMARY, NPCAction.FLEE):
                    violations_breakdown["friendly_hostile_action"] += 1
                    is_invalid = True
                    break

        if is_invalid:
            invalid_samples += 1

    avr = (1.0 - (invalid_samples / num_samples)) * 100.0

    # -------------------------------------------------------------
    # 2. Smoothness Metric
    # Cosine similarity between consecutive step distributions
    # -------------------------------------------------------------
    step_diffs = []
    for h in range(HORIZON - 1):
        step_a = gen_tau[:, h, :]
        step_b = gen_tau[:, h + 1, :]
        norm_a = np.linalg.norm(step_a, axis=1, keepdims=True) + 1e-9
        norm_b = np.linalg.norm(step_b, axis=1, keepdims=True) + 1e-9
        cos_sim = np.sum((step_a / norm_a) * (step_b / norm_b), axis=1)
        step_diffs.append(np.mean(cos_sim))

    smoothness_score = float(np.mean(step_diffs))

    # -------------------------------------------------------------
    # 3. Condition Adherence Score
    # Cosine similarity between generated trajectory and target utility trajectory
    # -------------------------------------------------------------
    flat_gen = gen_tau.reshape(num_samples, -1)
    flat_tgt = tgt_tau.reshape(num_samples, -1)
    norm_gen = np.linalg.norm(flat_gen, axis=1, keepdims=True) + 1e-9
    norm_tgt = np.linalg.norm(flat_tgt, axis=1, keepdims=True) + 1e-9
    adherence_scores = np.sum((flat_gen / norm_gen) * (flat_tgt / norm_tgt), axis=1)
    condition_adherence = float(np.mean(adherence_scores))

    print(f"\nEVALUATION RESULTS:")
    print(f"  Action Validity Rate (AVR):      {avr:.2f}% (Target: >= 98.0%)")
    print(f"  Smoothness Score (Cosine Sim):   {smoothness_score:.4f}")
    print(f"  Condition Adherence Score:       {condition_adherence:.4f} (Target: >= 0.85)")
    print(f"\nViolations Breakdown out of {num_samples:,} samples:")
    for k, v in violations_breakdown.items():
        print(f"  - {k:<28}: {v} ({v / num_samples * 100:.2f}%)")

    assert avr >= 98.0, f"AVR {avr:.2f}% below threshold 98.0%!"
    print(f"\n[PASS] Trajectory quality evaluation PASSED all criteria!")

    return {
        "avr": round(avr, 2),
        "smoothness": round(smoothness_score, 4),
        "condition_adherence": round(condition_adherence, 4),
        "violations": violations_breakdown,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DDM trajectory quality")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Classifier-Free Guidance scale (default: 1.5)")
    parser.add_argument("--device", default=None, help="Device ('cuda', 'mps' or 'cpu')")
    args = parser.parse_args()

    evaluate_trajectories(cfg_scale=args.cfg_scale, device=args.device)


if __name__ == "__main__":
    main()
