#!/usr/bin/env python3
"""
Unit test for DDM Diffusion Network and DDIM Unrolled Module (Step 2.3 & 2.4).
"""

import sys
from pathlib import Path
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import NUM_ACTIONS, HORIZON, COND_DIM
from diffusion_model_def import (
    SinusoidalPosEmb,
    ConditionMLP,
    TrajectoryDiffusionNet,
    UnrolledDDIMTrajectoryGenerator,
)


def test_pos_emb():
    emb = SinusoidalPosEmb(dim=64)
    t = torch.tensor([0.0, 50.0, 99.0])
    out = emb(t)
    assert out.shape == (3, 64, 1)
    assert not torch.isnan(out).any()


def test_condition_mlp():
    mlp = ConditionMLP(in_dim=COND_DIM, out_dim=64)
    c = torch.randn(4, COND_DIM)
    out = mlp(c)
    assert out.shape == (4, 64, 1)
    assert not torch.isnan(out).any()


def test_diffuser_forward_and_backward():
    net = TrajectoryDiffusionNet(
        action_dim=NUM_ACTIONS,
        horizon=HORIZON,
        cond_dim=COND_DIM,
        hidden_dim=64,
        n_blocks=3,
    )
    B = 8
    tau = torch.randn(B, HORIZON, NUM_ACTIONS, requires_grad=True)
    t = torch.randint(0, 100, (B,), dtype=torch.float32)
    c = torch.randn(B, COND_DIM)

    # Forward pass
    eps_pred = net(tau, t, c)
    assert eps_pred.shape == (B, HORIZON, NUM_ACTIONS)
    assert not torch.isnan(eps_pred).any()

    # Backward gradient flow check
    loss = (eps_pred ** 2).mean()
    loss.backward()
    assert tau.grad is not None
    assert not torch.isnan(tau.grad).any()


def test_unrolled_ddim_generator():
    net = TrajectoryDiffusionNet(
        action_dim=NUM_ACTIONS,
        horizon=HORIZON,
        cond_dim=COND_DIM,
        hidden_dim=64,
        n_blocks=2,
    )
    unrolled = UnrolledDDIMTrajectoryGenerator(
        net=net,
        cfg_scale=1.5,
        num_ddim_steps=6,
        total_steps=100,
    )
    unrolled.eval()

    B = 4
    c = torch.randn(B, COND_DIM)
    # Set unarmed flag for sample 0 (index 15)
    c[0, 15] = 0.0
    c[1, 15] = 1.0

    init_noise = torch.randn(B, HORIZON, NUM_ACTIONS)
    with torch.no_grad():
        trajectory = unrolled(c, initial_noise=init_noise)

    assert trajectory.shape == (B, HORIZON, NUM_ACTIONS)
    assert not torch.isnan(trajectory).any()
    # Check probabilities sum to 1 across actions
    sums = trajectory.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)

    # Check that sample 0 (unarmed) has exactly 0 for weapon actions (10, 11, 12)
    assert torch.all(trajectory[0, :, 10] == 0.0)
    assert torch.all(trajectory[0, :, 11] == 0.0)
    assert torch.all(trajectory[0, :, 12] == 0.0)

    # Set safe zone flag for sample 1 (index 20) with armed NPC (index 15)
    c[1, 15] = 1.0
    c[1, 20] = 1.0
    with torch.no_grad():
        trajectory_sz = unrolled(c, initial_noise=init_noise)
    # Check that sample 1 (safe zone) has exactly 0 for attack action (12)
    assert torch.all(trajectory_sz[1, :, 12] == 0.0)


if __name__ == "__main__":
    test_pos_emb()
    test_condition_mlp()
    test_diffuser_forward_and_backward()
    test_unrolled_ddim_generator()
    print("[PASS] DDM model definition and unrolled generator tests passed successfully!")
