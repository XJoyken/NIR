#!/usr/bin/env python3
"""
NIR Decision Diffuser Model (DDM) — Training Pipeline (Step 2.5).

Trains TrajectoryDiffusionNet on 50,000 synthetic trajectories:
  - Objective: Denoising MSE loss L = ||epsilon - eps_theta(tau_t, t, c)||^2
  - Condition Dropout: 10% condition masking for Classifier-Free Guidance (CFG)
  - Optimizer: AdamW (lr=1e-3, weight_decay=1e-4) + CosineAnnealingLR
  - Checkpoint: code/model-versions/ddm/nir_diffuser_v1.pt
"""

import os
import sys
import time
import json
import random
import platform
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "ddm"
MODEL_VERSIONS_DIR = SCRIPT_DIR.parent / "model-versions" / "ddm"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from constants import NUM_ACTIONS, HORIZON, COND_DIM
from diffusion_model_def import (
    TrajectoryDiffusionNet,
    make_beta_schedule,
)


def load_datasets(
    train_path: Path,
    val_path: Path,
    batch_size: int = 256,
) -> Tuple[DataLoader, DataLoader]:
    """Loads conditions and trajectories from .npz files into PyTorch DataLoaders."""
    print(f"Loading train data from: {train_path}")
    tr = np.load(train_path)
    tr_c = torch.tensor(tr["conditions"], dtype=torch.float32)
    tr_tau = torch.tensor(tr["trajectories"], dtype=torch.float32)

    print(f"Loading val data from: {val_path}")
    va = np.load(val_path)
    va_c = torch.tensor(va["conditions"], dtype=torch.float32)
    va_tau = torch.tensor(va["trajectories"], dtype=torch.float32)

    tr_loader = DataLoader(TensorDataset(tr_c, tr_tau), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(va_c, va_tau), batch_size=batch_size, shuffle=False)
    return tr_loader, va_loader


def train_diffuser(
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    cond_dropout: float = 0.10,
    hidden_dim: int = 64,
    n_blocks: int = 3,
    total_timesteps: int = 100,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    MODEL_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODEL_VERSIONS_DIR / "nir_diffuser_v1.pt"
    meta_path = MODEL_VERSIONS_DIR / "nir_diffuser_meta.json"

    train_file = DATA_DIR / "trajectories_train.npz"
    val_file = DATA_DIR / "trajectories_val.npz"
    tr_loader, va_loader = load_datasets(train_file, val_file, batch_size=batch_size)

    # Initialize model
    net = TrajectoryDiffusionNet(
        action_dim=NUM_ACTIONS,
        horizon=HORIZON,
        cond_dim=COND_DIM,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
    ).to(device)
    total_params = int(sum(p.numel() for p in net.parameters()))
    trainable_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))

    # Diffusion schedules
    _, _, alphas_cumprod = make_beta_schedule(total_timesteps)
    alphas_cumprod = alphas_cumprod.to(device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    print(f"\n{'='*70}")
    print(f"Training Decision Diffuser (DDM) on {device} ({epochs} epochs, {len(tr_loader.dataset):,} samples)")
    print(f"{'='*70}")

    # Measure true baseline loss of untrained network
    net.eval()
    init_loss_accum = 0.0
    with torch.no_grad():
        for i, (cond, tau0) in enumerate(va_loader):
            if i >= 10:
                break
            cond = cond.to(device)
            tau0 = tau0.to(device)
            B = tau0.size(0)
            t = torch.randint(0, total_timesteps, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(tau0)
            a_t = sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
            sig_t = sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
            tau_t = a_t * tau0 + sig_t * noise
            noise_pred = net(tau_t, t.float(), cond)
            init_loss_accum += loss_fn(noise_pred, noise).item()
    initial_loss = init_loss_accum / 10.0
    print(f"Untrained Initial Loss: {initial_loss:.6f}\n")

    best_val_loss = float("inf")
    best_epoch = 1
    history = []
    t_start = time.time()

    for epoch in range(epochs):
        t_ep = time.time()
        net.train()
        train_loss = 0.0
        current_lr = float(optimizer.param_groups[0]["lr"])

        for cond, tau0 in tr_loader:
            cond = cond.to(device)
            tau0 = tau0.to(device)
            B = tau0.size(0)

            # Sample random timesteps t in [0, total_timesteps - 1]
            t = torch.randint(0, total_timesteps, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(tau0)

            # Diffuse: tau_t = sqrt_alphabar * tau0 + sqrt(1 - alphabar) * noise
            a_t = sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
            sig_t = sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
            tau_t = a_t * tau0 + sig_t * noise

            # Condition dropout for Classifier-Free Guidance
            if cond_dropout > 0.0:
                drop_mask = (torch.rand(B, 1, device=device) < cond_dropout).float()
                cond_input = cond * (1.0 - drop_mask)
            else:
                cond_input = cond

            optimizer.zero_grad(set_to_none=True)
            noise_pred = net(tau_t, t.float(), cond_input)
            loss = loss_fn(noise_pred, noise)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        avg_train_loss = train_loss / len(tr_loader)

        # Validation pass
        net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for cond, tau0 in va_loader:
                cond = cond.to(device)
                tau0 = tau0.to(device)
                B = tau0.size(0)

                t = torch.randint(0, total_timesteps, (B,), device=device, dtype=torch.long)
                noise = torch.randn_like(tau0)

                a_t = sqrt_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
                sig_t = sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1).unsqueeze(-1)
                tau_t = a_t * tau0 + sig_t * noise

                noise_pred = net(tau_t, t.float(), cond)
                vloss = loss_fn(noise_pred, noise)
                val_loss += vloss.item()

        avg_val_loss = val_loss / len(va_loader)
        dt = time.time() - t_ep
        print(f"Epoch {epoch+1:2d}/{epochs:2d} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | {dt:.1f}s")

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 6),
            "val_loss": round(avg_val_loss, 6),
            "lr": round(current_lr, 8),
            "time_sec": round(dt, 2),
        })

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            torch.save(net.state_dict(), checkpoint_path)

    total_time = time.time() - t_start
    loss_reduction = initial_loss / max(1e-8, best_val_loss)

    print(f"\nTraining completed in {total_time:.1f}s.")
    print(f"Initial Train Loss: {initial_loss:.6f} -> Best Val Loss: {best_val_loss:.6f} (epoch {best_epoch})")
    print(f"Loss Reduction Factor: {loss_reduction:.2f}x (Target: >= 8.0x)")
    assert loss_reduction >= 8.0, f"Loss reduction {loss_reduction:.2f}x below target 8.0x"

    gpu_name = torch.cuda.get_device_name(0) if (device == "cuda" and torch.cuda.is_available()) else None
    checkpoint_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 4)

    # Save metadata (backward-compatible + full convergence history for defense plots)
    meta = {
        "model_type": "decision_diffuser",
        "action_dim": NUM_ACTIONS,
        "horizon": HORIZON,
        "cond_dim": COND_DIM,
        "hidden_dim": hidden_dim,
        "n_blocks": n_blocks,
        "total_timesteps": total_timesteps,
        "cond_dropout": cond_dropout,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_samples": int(len(tr_loader.dataset)),
        "val_samples": int(len(va_loader.dataset)),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "checkpoint_size_mb": checkpoint_size_mb,
        "initial_loss": round(initial_loss, 6),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "loss_reduction": round(loss_reduction, 2),
        "total_time_sec": round(total_time, 1),
        "checkpoint_file": str(checkpoint_path.name),
        "hardware": {
            "device": device,
            "gpu_name": gpu_name,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
        },
        "history": history,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved DDM checkpoint to: {checkpoint_path}")
    print(f"Saved DDM metadata to:   {meta_path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train NIR Decision Diffuser")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs (default: 20)")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--device", default=None, help="Device ('cuda', 'mps' or 'cpu')")
    args = parser.parse_args()

    train_diffuser(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
