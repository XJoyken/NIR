"""
NIR Decision Diffuser Model (DDM) — PyTorch Architecture & Fast DDIM Sampler (Step 2.3 & 2.4).

Architecture:
  - SinusoidalPosEmb: Positional sinusoidal embedding for continuous diffusion timesteps
  - ConditionMLP: Projects conditioning vector c in R^21 to latent embedding space
  - TemporalResidualBlock1D: Residual 1D convolutions over planning horizon H=4
  - TrajectoryDiffusionNet: Denoising network predicting epsilon_theta
  - DDIM Schedule: 6-step deterministic denoising with Classifier-Free Guidance (CFG)
  - UnrolledDDIMTrajectoryGenerator: Fully unrolled PyTorch nn.Module for 1-call ONNX inference
"""

import math
from typing import Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from constants import (
    NUM_ACTIONS,
    HORIZON,
    COND_DIM,
)


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for diffusion timestep t."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        emb_scale = math.log(10000.0) / max(1, half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb_scale)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        emb = t.float() * self.freqs.unsqueeze(0)
        out = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return out.unsqueeze(-1)  # (B, dim, 1)


class ConditionMLP(nn.Module):
    """Projects conditioning vector c in R^21 into feature embedding space via 1x1 Conv1D."""
    def __init__(self, in_dim: int = COND_DIM, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, out_dim, kernel_size=1),
            nn.Mish(),
            nn.Conv1d(out_dim, out_dim, kernel_size=1),
            nn.Mish(),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        if c.dim() == 2:
            c = c.unsqueeze(-1)  # (B, in_dim, 1)
        return self.net(c)       # (B, out_dim, 1)


class TemporalResidualBlock1D(nn.Module):
    """
    1D Temporal Residual Block over horizon H=4.
    Applies Conv1d(Kernel=3, Padding=1) + condition and time injection + residual skip.
    """
    def __init__(self, channels: int, time_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.time_proj = nn.Conv1d(time_dim, channels, kernel_size=1)
        self.cond_proj = nn.Conv1d(time_dim, channels, kernel_size=1)
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.act = nn.Mish()

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, channels, H=4)
        residual = x
        h = self.conv1(self.act(self.norm1(x)))
        
        # Inject time and condition (project (B, time_dim, 1) -> (B, channels, 1) and broadcast over H=4)
        t_inject = self.time_proj(time_emb)
        c_inject = self.cond_proj(cond_emb)
        h = h + t_inject + c_inject

        h = self.conv2(self.act(self.norm2(h)))
        return h + residual


class TrajectoryDiffusionNet(nn.Module):
    """
    Denoising Backbone for Trajectory Diffusion.
    Input:
      - tau_t: (B, Horizon=4, ActionDim=16)
      - timestep: (B,) or (B, 1) in [0, 100]
      - condition: (B, CondDim=21)
    Output:
      - epsilon_pred: (B, Horizon=4, ActionDim=16)
    """
    def __init__(
        self,
        action_dim: int = NUM_ACTIONS,
        horizon: int = HORIZON,
        cond_dim: int = COND_DIM,
        hidden_dim: int = 64,
        n_blocks: int = 3,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.Mish(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
        )

        self.cond_mlp = ConditionMLP(in_dim=cond_dim, out_dim=hidden_dim)

        # Input projection: (B, action_dim, H) -> (B, hidden_dim, H)
        self.input_proj = nn.Conv1d(action_dim, hidden_dim, kernel_size=1)

        # Residual Temporal Blocks
        self.blocks = nn.ModuleList([
            TemporalResidualBlock1D(hidden_dim, hidden_dim) for _ in range(n_blocks)
        ])

        # Output projection: (B, hidden_dim, H) -> (B, action_dim, H)
        self.output_proj = nn.Sequential(
            nn.GroupNorm(4, hidden_dim),
            nn.Mish(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=1),
        )

    def forward_with_emb(
        self,
        tau_t: torch.Tensor,
        timestep: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        # tau_t: (B, 4, 16) -> permute to (B, 16, 4)
        x = tau_t.transpose(1, 2)
        time_emb = self.time_mlp(timestep)       # (B, hidden_dim)

        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, time_emb, cond_emb)

        out = self.output_proj(h)                # (B, 16, 4)
        return out.transpose(1, 2)              # (B, 4, 16)

    def forward(
        self,
        tau_t: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        cond_emb = self.cond_mlp(condition)
        return self.forward_with_emb(tau_t, timestep, cond_emb)


def make_beta_schedule(
    n_timesteps: int = 100,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates linear beta schedule and precomputes alpha bars."""
    betas = torch.linspace(beta_start, beta_end, n_timesteps, dtype=torch.float32)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


class UnrolledDDIMTrajectoryGenerator(nn.Module):
    """
    Fast 6-Step DDIM Sampler unrolled into a single static computation graph.
    Exportable to ONNX Runtime for 1-call CPU inference.

    Inputs:
      - condition: (B, 21)
      - initial_noise: (B, 4, 16) [Optional, standard Gaussian noise]
    Output:
      - trajectory: (B, 4, 16) normalized action probability distribution
    """
    def __init__(
        self,
        net: TrajectoryDiffusionNet,
        cfg_scale: float = 1.5,
        num_ddim_steps: int = 6,
        total_steps: int = 100,
    ):
        super().__init__()
        self.net = net
        self.cfg_scale = cfg_scale
        self.num_ddim_steps = num_ddim_steps
        self.total_steps = total_steps

        # Compute DDIM sub-sequence of timesteps
        _, _, alphas_cumprod = make_beta_schedule(total_steps)
        step_stride = (total_steps - 1) // (num_ddim_steps - 1)
        timesteps = [min(total_steps - 1, i * step_stride) for i in reversed(range(num_ddim_steps))]
        # timesteps: [99, 79, 59, 39, 19, 0] or similar

        # Register schedule buffers for the unrolled steps
        alphas_bar_t = []
        alphas_bar_prev = []
        t_values = []

        for i in range(num_ddim_steps):
            t_curr = timesteps[i]
            t_prev = timesteps[i + 1] if i + 1 < num_ddim_steps else 0
            a_curr = float(alphas_cumprod[t_curr])
            a_prev = float(alphas_cumprod[t_prev]) if i + 1 < num_ddim_steps else 1.0

            alphas_bar_t.append(a_curr)
            alphas_bar_prev.append(a_prev)
            t_values.append(float(t_curr))

        self.register_buffer("alphas_bar_t", torch.tensor(alphas_bar_t, dtype=torch.float32))
        self.register_buffer("alphas_bar_prev", torch.tensor(alphas_bar_prev, dtype=torch.float32))
        self.register_buffer("t_values", torch.tensor(t_values, dtype=torch.float32))

        # Static action masking buffers
        allow_always = torch.ones((1, 1, NUM_ACTIONS), dtype=torch.float32)
        allow_always[:, :, 10] = 0.0
        allow_always[:, :, 11] = 0.0
        allow_always[:, :, 12] = 0.0
        self.register_buffer("allow_always", allow_always)

        weapon_draw_actions = torch.zeros((1, 1, NUM_ACTIONS), dtype=torch.float32)
        weapon_draw_actions[:, :, 10] = 1.0
        weapon_draw_actions[:, :, 11] = 1.0
        self.register_buffer("weapon_draw_actions", weapon_draw_actions)

        attack_action = torch.zeros((1, 1, NUM_ACTIONS), dtype=torch.float32)
        attack_action[:, :, 12] = 1.0
        self.register_buffer("attack_action", attack_action)

        step3_attack_action = torch.zeros((1, HORIZON, NUM_ACTIONS), dtype=torch.float32)
        step3_attack_action[:, 3, 12] = 1.0
        self.register_buffer("step3_attack_action", step3_attack_action)

    def forward(
        self,
        condition: torch.Tensor,
        initial_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if initial_noise is None:
            tau = torch.zeros_like(condition[:, :1]).unsqueeze(-1).expand(-1, HORIZON, NUM_ACTIONS)
        else:
            tau = initial_noise

        # Precompute condition embeddings ONCE before DDIM loop
        cond_emb = self.net.cond_mlp(condition)
        if self.cfg_scale > 1.0:
            uncond = torch.zeros_like(condition)
            uncond_emb = self.net.cond_mlp(uncond)
        else:
            uncond_emb = cond_emb

        # Unrolled 6 DDIM steps
        for step_idx in range(self.num_ddim_steps):
            t_val = self.t_values[step_idx]
            a_t = self.alphas_bar_t[step_idx]
            a_prev = self.alphas_bar_prev[step_idx]

            t_tensor = condition[:, 0] * 0.0 + t_val

            # Predict conditional noise
            eps_cond = self.net.forward_with_emb(tau, t_tensor, cond_emb)

            # Apply Classifier-Free Guidance (CFG)
            if self.cfg_scale > 1.0:
                eps_uncond = self.net.forward_with_emb(tau, t_tensor, uncond_emb)
                eps = eps_uncond + self.cfg_scale * (eps_cond - eps_uncond)
            else:
                eps = eps_cond

            # Invert DDIM: predict x0
            sqrt_at = torch.sqrt(a_t)
            sqrt_one_minus_at = torch.sqrt(1.0 - a_t)
            pred_x0 = (tau - sqrt_one_minus_at * eps) / sqrt_at.clamp(min=1e-5)

            # Deterministic DDIM step (sigma_t = 0)
            sqrt_a_prev = torch.sqrt(a_prev)
            dir_xt = torch.sqrt((1.0 - a_prev).clamp(min=0.0)) * eps
            tau = sqrt_a_prev * pred_x0 + dir_xt

        # Final step: Softmax over 16 actions to ensure valid probability simplex
        tau_out = F.softmax(tau / 0.2, dim=-1)

        # Masking unarmed NPC weapon drawing: condition[:, 15:16] is is_npc_armed
        is_armed = (condition[:, 15:16] > 0.5).float().unsqueeze(1)  # (B, 1, 1)

        # Unarmed melee punch is allowed ONLY at step 3 if threat, brave, aggressive, and close (<= 3.0m)
        is_threat = torch.clamp((condition[:, 4:5] > 0.5).float() + (condition[:, 10:11] > 0.5).float() + (condition[:, 16:17] < -0.6).float(), 0.0, 1.0)
        is_brave = (condition[:, 17:18] >= 0.70).float()
        is_aggressive = (condition[:, 18:19] >= 0.75).float()
        is_close = (condition[:, 11:12] <= (3.0 / 20.0 + 1e-5)).float()
        can_melee = (is_threat * is_brave * is_aggressive * is_close).unsqueeze(1)  # (B, 1, 1)

        allow_draw = is_armed * self.weapon_draw_actions  # (B, 1, 16)
        # Armed NPCs can attack across steps; unarmed can ONLY melee punch at step 3:
        allow_attack = is_armed * self.attack_action + (1.0 - is_armed) * can_melee * self.step3_attack_action  # (B, 4, 16)

        # Masking safe zone attacks: condition[:, 20:21] is in_safe_zone
        in_safe_zone = (condition[:, 20:21] > 0.5).float().unsqueeze(1)  # (B, 1, 1)
        safe_mask = 1.0 - in_safe_zone * self.attack_action             # (B, 1, 16)

        mask = (self.allow_always + allow_draw + allow_attack) * safe_mask

        masked_tau = tau_out * mask
        norm_tau = masked_tau / masked_tau.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return norm_tau
