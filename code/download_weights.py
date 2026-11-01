#!/usr/bin/env python3
"""
NIR Dialogue Classification — Model Weights Downloader from Hugging Face Hub.

Downloads pretrained and fine-tuned checkpoints and metadata from Hugging Face
repository (default: 'XJoyken/nir-classification-models') into 'code/model-versions/'.

Usage:
  # Download all missing model versions (v1, v2, v3, v4):
  python download_weights.py

  # Download a specific version:
  python download_weights.py --version 1
  python download_weights.py -v 2
  python download_weights.py -v 4

  # Download all versions explicitly:
  python download_weights.py --all

  # Force re-download even if files already exist:
  python download_weights.py --version 1 --force

  # Download only Russian or only English models:
  python download_weights.py --lang ru
"""

import sys
import argparse
from pathlib import Path
from typing import List, Optional

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("[ERROR] 'huggingface_hub' is required. Install it via: pip install huggingface_hub", file=sys.stderr)
    sys.exit(1)

DEFAULT_REPO_ID = "XJoyken/nir-classification-models"
SCRIPT_DIR = Path(__file__).resolve().parent
TARGET_DIR = SCRIPT_DIR / "model-versions"
AVAILABLE_VERSIONS = ["v1", "v2", "v3", "v4"]


def normalize_version_tag(ver_str: str) -> str:
    """Normalizes '1', 'v1', 'version 1' into 'v1'."""
    s = str(ver_str).strip().lower().replace("version", "").strip()
    if not s.startswith("v"):
        s = f"v{s}"
    return s


def download_file(
    repo_id: str,
    relative_path: str,
    local_dir: Path,
    force: bool = False,
) -> Path:
    """Downloads a single file from the HF repo into local_dir if missing or force=True."""
    destination = local_dir / relative_path
    if destination.exists() and not force:
        size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"  [EXISTS] {relative_path} ({size_mb:.2f} MB) — skipping.")
        return destination

    print(f"  [DOWNLOADING] {relative_path} from '{repo_id}'...")
    destination.parent.mkdir(parents=True, exist_ok=True)
    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=relative_path,
        local_dir=str(local_dir),
        force_download=force,
    )
    size_mb = Path(downloaded_path).stat().st_size / (1024 * 1024)
    print(f"  [OK] Saved to {destination} ({size_mb:.2f} MB)")
    return Path(downloaded_path)


def download_version(
    version: str,
    repo_id: str = DEFAULT_REPO_ID,
    lang: str = "both",
    force: bool = False,
    local_dir: Optional[Path] = None,
) -> List[Path]:
    """Downloads weights and metadata for a specific version ('v1', 'v2', etc.)."""
    if local_dir is None:
        local_dir = TARGET_DIR

    v_tag = normalize_version_tag(version)
    if v_tag not in AVAILABLE_VERSIONS:
        raise ValueError(f"Unknown version '{version}'. Available versions: {AVAILABLE_VERSIONS}")

    target_langs = []
    l_clean = str(lang).strip().lower()
    if l_clean in ("both", "all"):
        target_langs = ["ru", "en"]
    elif l_clean in ("ru", "russian", "rus"):
        target_langs = ["ru"]
    elif l_clean in ("en", "english", "eng"):
        target_langs = ["en"]
    else:
        raise ValueError(f"Invalid language choice '{lang}'. Choose 'ru', 'en', or 'both'.")

    downloaded = []
    print(f"\n=== Downloading {v_tag.upper()} ({', '.join(target_langs).upper()}) ===")
    for l in target_langs:
        # 1. Weights (.pt)
        pt_rel = f"{v_tag}/nir_model_{l}.pt"
        downloaded.append(download_file(repo_id, pt_rel, local_dir, force=force))

        # 2. Metadata (.pkl)
        pkl_rel = f"{v_tag}/nir_meta_{l}.pkl"
        downloaded.append(download_file(repo_id, pkl_rel, local_dir, force=force))

    return downloaded


def download_all(
    repo_id: str = DEFAULT_REPO_ID,
    lang: str = "both",
    force: bool = False,
    local_dir: Optional[Path] = None,
) -> List[Path]:
    """Downloads all available versions (v1, v2, v3, v4)."""
    if local_dir is None:
        local_dir = TARGET_DIR

    all_downloaded = []
    for v in AVAILABLE_VERSIONS:
        all_downloaded.extend(download_version(v, repo_id=repo_id, lang=lang, force=force, local_dir=local_dir))
    return all_downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download NIR Dialogue Classification model weights from Hugging Face Hub."
    )
    parser.add_argument(
        "-v", "--version",
        default=None,
        help="Target version to download (e.g. 1, 2, 3, 4, v1, v2, v3, v4, or 'all'). Default: all missing.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all available versions (v1 through v4).",
    )
    parser.add_argument(
        "-l", "--lang",
        default="both",
        choices=["ru", "en", "both", "russian", "english", "all"],
        help="Target language model to download ('ru', 'en', or 'both'). Default: 'both'.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and overwrite existing files.",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face repository ID. Default: '{DEFAULT_REPO_ID}'.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("NIR Dialogue Classification — Hugging Face Weights Downloader")
    print(f"Repository : https://huggingface.co/{args.repo}")
    print(f"Target dir : {TARGET_DIR}")
    print("=" * 70)

    if args.all or (args.version is not None and args.version.strip().lower() in ("all", "both")):
        download_all(repo_id=args.repo, lang=args.lang, force=args.force)
    elif args.version is not None:
        download_version(args.version, repo_id=args.repo, lang=args.lang, force=args.force)
    else:
        # By default, check all versions and download missing ones
        print("\nChecking and downloading all missing model versions...")
        download_all(repo_id=args.repo, lang=args.lang, force=args.force)

    print("\n[SUCCESS] Model weights are ready in 'code/model-versions/'.")


if __name__ == "__main__":
    main()

