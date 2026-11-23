#!/usr/bin/env python3
"""
GGML Whisper Model Downloader for NIR ASR Engine.
Downloads official GGML quantized Whisper models (ggml-tiny.bin, ggml-base.bin)
from Hugging Face into code/model-versions/whisper/.
"""

import os
import sys
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, Any, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "code" / "model-versions" / "whisper"

WHISPER_MODELS: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "alias": "ggml-tiny",
        "filename": "ggml-tiny.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        "expected_size": 77691713,
        "description": "Whisper Tiny Multilingual (~75 MB, ultra-fast CPU inference ~120-200ms)",
    },
    "base": {
        "alias": "ggml-base",
        "filename": "ggml-base.bin",
        "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        "expected_size": 147964211,
        "description": "Whisper Base Multilingual (~140 MB, high accuracy on conversational speech)",
    },
    "silero-vad": {
        "alias": "ggml-silero-v5.1.2",
        "filename": "ggml-silero-v5.1.2.bin",
        "url": "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin",
        "expected_size": 885000,
        "description": "Silero VAD v5.1.2 GGML (~860 KB, neural Voice Activity Detection for whisper.cpp 1.8+)",
    },
}


def normalize_model_name(name: str) -> str:
    """Normalizes model identifier (e.g. 'ggml-tiny' or 'tiny' -> 'tiny')."""
    cleaned = name.strip().lower()
    if cleaned.startswith("ggml-"):
        cleaned = cleaned[5:]
    if cleaned.endswith(".bin"):
        cleaned = cleaned[:-4]
    if cleaned in ("silero-v5.1.2", "silero_v5.1.2", "silero", "vad"):
        return "silero-vad"
    return cleaned


def download_model(
    model_name: str = "tiny",
    dest_dir: Optional[Path] = None,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """
    Downloads the requested GGML model if not already present.

    Args:
        model_name: "tiny", "base", "ggml-tiny", or "ggml-base"
        dest_dir: Output directory (defaults to code/model-versions/whisper/)
        force: If True, redownload even if file already exists
        timeout: Network timeout in seconds

    Returns:
        Path to the downloaded/existing .bin model file.
    """
    norm_name = normalize_model_name(model_name)
    if norm_name not in WHISPER_MODELS:
        valid_keys = ", ".join(WHISPER_MODELS.keys())
        raise ValueError(f"Unknown Whisper model '{model_name}'. Valid options: {valid_keys}")

    meta = WHISPER_MODELS[norm_name]
    target_dir = Path(dest_dir) if dest_dir else DEFAULT_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / meta["filename"]

    if target_file.exists() and not force:
        file_size = target_file.stat().st_size
        expected = meta.get("expected_size", 0)
        if expected > 0 and file_size < expected * 0.8:
            print(f"[ASR Downloader] Warning: Model file {target_file} is truncated ({file_size} < {expected} bytes). Re-downloading...")
            target_file.unlink()
        elif file_size > 0:
            print(f"[ASR Downloader] Model already exists: {target_file} ({file_size / 1024 / 1024:.1f} MB). Skipping download.")
            return target_file

    print(f"[ASR Downloader] Downloading {meta['alias']} from {meta['url']} ...")
    temp_file = target_file.with_suffix(".tmp")
    try:
        req = urllib.request.Request(
            meta["url"],
            headers={"User-Agent": "NIR-Whisper-Downloader/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as response, open(temp_file, "wb") as out_fp:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            block_size = 1024 * 1024  # 1 MB blocks

            while True:
                chunk = response.read(block_size)
                if not chunk:
                    break
                out_fp.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\r[ASR Downloader] Progress: {downloaded / 1024 / 1024:.1f}/{total_size / 1024 / 1024:.1f} MB ({percent:.1f}%)", end="", flush=True)

        print()
        if temp_file.exists():
            if target_file.exists():
                target_file.unlink()
            temp_file.rename(target_file)
            print(f"[ASR Downloader] Successfully saved {meta['alias']} to {target_file}")
            return target_file
        else:
            raise RuntimeError(f"Download completed but temp file missing: {temp_file}")

    except Exception as exc:
        if temp_file.exists():
            temp_file.unlink()
        raise RuntimeError(f"Failed to download Whisper model '{norm_name}': {exc}") from exc


def get_available_models(models_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Returns status of all supported models in the model directory."""
    target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    status = {}
    for key, meta in WHISPER_MODELS.items():
        file_path = target_dir / meta["filename"]
        exists = file_path.exists() and file_path.stat().st_size > 0
        size_mb = (file_path.stat().st_size / (1024 * 1024)) if exists else 0.0
        status[meta["alias"]] = {
            "name": meta["alias"],
            "key": key,
            "filename": meta["filename"],
            "path": str(file_path),
            "exists": exists,
            "size_mb": round(size_mb, 2),
            "description": meta["description"],
        }
    return status


def main():
    parser = argparse.ArgumentParser(description="Download GGML Whisper models for NIR project")
    parser.add_argument(
        "--model",
        type=str,
        default="tiny",
        choices=["tiny", "base", "silero-vad", "all", "ggml-tiny", "ggml-base", "ggml-silero-v5.1.2"],
        help="Model to download (default: tiny)"
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Destination directory"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force redownload even if file exists"
    )
    args = parser.parse_args()

    if args.model == "all":
        for m in ["tiny", "base"]:
            download_model(m, dest_dir=args.dest, force=args.force)
    else:
        download_model(args.model, dest_dir=args.dest, force=args.force)


if __name__ == "__main__":
    main()
