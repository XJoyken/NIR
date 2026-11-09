#!/usr/bin/env python3
"""
NIR Dialogue Classification & Decision Diffuser Model (DDM) — Weights Downloader.

Downloads pretrained and fine-tuned checkpoints, metadata, and ONNX models from
Hugging Face repository (default: 'XJoyken/nir-classification-models') into 'code/model-versions/'.

Supported model versions and components:
  - Classification models: v1, v2, v3, v4 (.pt + .pkl)
  - NLU v5 models: v5 (.pt, .pkl, INT8 ONNX, and optional FP32 ONNX)
  - Decision Diffuser Model: ddm (.pt, .json, INT8 ONNX, and optional FP32 ONNX)
  - GGML Whisper models: whisper (ggml-tiny.bin, ggml-base.bin via ASR module)

Usage:
  # Download all missing model versions (v1..v5, ddm):
  python download_weights.py

  # Download a specific version:
  python download_weights.py --version 5
  python download_weights.py -v v5
  python download_weights.py -v ddm
  python download_weights.py -v whisper
  python download_weights.py -v 1,2,ddm

  # Download all versions explicitly including FP32 ONNX:
  python download_weights.py --all

  # Download only ONNX models (skip PyTorch weights and metadata):
  python download_weights.py --onnx-only -v v5
  python download_weights.py --onnx-only -v ddm

  # Download only PyTorch weights and metadata (skip ONNX):
  python download_weights.py --no-onnx -v v5

  # Include full-precision FP32 ONNX models in addition to INT8:
  python download_weights.py -v v5 --fp32

  # Also include Whisper speech recognition models:
  python download_weights.py --all --include-whisper

  # Force re-download even if files already exist:
  python download_weights.py --version 5 --force

  # Download only Russian or only English models:
  python download_weights.py --lang ru
"""

import sys
import os
import argparse
from pathlib import Path
from typing import List, Optional, Union

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError, HfHubHTTPError
except ImportError:
    try:
        from huggingface_hub import hf_hub_download
        EntryNotFoundError = Exception
        RepositoryNotFoundError = Exception
        HfHubHTTPError = Exception
    except ImportError:
        print("[ERROR] 'huggingface_hub' is required. Install it via: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

DEFAULT_REPO_ID = "XJoyken/nir-classification-models"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TARGET_DIR = SCRIPT_DIR / "model-versions"

# Ensure script directory and project root are in sys.path
for _p in [str(SCRIPT_DIR), str(PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

CLASSIFICATION_VERSIONS = ["v1", "v2", "v3", "v4", "v5"]
DEFAULT_ALL_VERSIONS = ["v1", "v2", "v3", "v4", "v5", "ddm"]
AVAILABLE_VERSIONS = [
    "v1", "v2", "v3", "v4", "v5", "ddm",
    "whisper", "whisper:tiny", "whisper:base"
]


def normalize_version_tag(ver_str: Union[str, int]) -> str:
    """
    Normalizes version identifier into canonical tag ('v1', 'v5', 'ddm', 'whisper', etc.).
    Examples:
      - 1, '1', 'v1', 'version 1' -> 'v1'
      - 5, '5', 'v5', 'version 5' -> 'v5'
      - 'ddm', 'DDM', 'v_ddm', 'diffuser', 'decision_diffuser' -> 'ddm'
      - 'whisper', 'WHISPER', 'asr' -> 'whisper'
      - 'whisper-tiny', 'tiny' -> 'whisper:tiny'
      - 'whisper-base', 'base' -> 'whisper:base'
      - 'all', 'both' -> 'all'
    """
    if ver_str is None:
        raise ValueError("Version identifier cannot be None.")
    s = str(ver_str).strip().lower().replace("version", "").strip()
    if s in ("ddm", "diffuser", "vddm", "v_ddm", "decision_diffuser", "decision-diffuser"):
        return "ddm"
    if s in ("whisper", "asr", "vwhisper", "v_whisper", "whisper-all", "whisper_all", "whisper:all"):
        return "whisper"
    if s in ("whisper-tiny", "whisper_tiny", "whisper:tiny", "tiny"):
        return "whisper:tiny"
    if s in ("whisper-base", "whisper_base", "whisper:base", "base"):
        return "whisper:base"
    if s in ("all", "both"):
        return "all"
    if s.startswith("v") and s[1:].isdigit():
        return f"v{int(s[1:])}"
    if s.isdigit():
        return f"v{int(s)}"
    if not s.startswith("v"):
        return f"v{s}"
    return s


def download_file(
    repo_id: str,
    relative_path: str,
    local_dir: Path,
    force: bool = False,
    raise_on_missing: bool = False,
) -> Optional[Path]:
    """
    Downloads a single file from the Hugging Face repo into local_dir if missing or force=True.

    Handles missing files on remote repository gracefully without crashing violently,
    logging an explanatory warning unless raise_on_missing=True.

    Returns:
        Path to local file if successfully downloaded or already existing, or None if missing.
    """
    # Ensure POSIX-style forward slashes for Hugging Face Hub filename
    remote_filename = str(relative_path).replace("\\", "/")
    destination = Path(local_dir) / relative_path

    # Check for empty / corrupt files
    if destination.is_file() and not force:
        size = destination.stat().st_size
        if size == 0:
            print(f"  [CORRUPTED] {relative_path} is 0 bytes (empty/incomplete) — re-downloading...")
            try:
                destination.unlink()
            except OSError:
                pass
        else:
            size_mb = size / (1024 * 1024)
            print(f"  [EXISTS] {relative_path} ({size_mb:.2f} MB) — skipping.")
            return destination

    print(f"  [DOWNLOADING] {remote_filename} from '{repo_id}'...")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        downloaded_path = Path(hf_hub_download(
            repo_id=repo_id,
            filename=remote_filename,
            local_dir=str(local_dir),
            force_download=force,
        ))
        size_mb = downloaded_path.stat().st_size / (1024 * 1024) if downloaded_path.exists() else 0.0
        print(f"  [OK] Saved to {destination} ({size_mb:.2f} MB)")
        return downloaded_path
    except EntryNotFoundError as exc:
        print(
            f"  [NOT FOUND ON HF] File '{remote_filename}' was not found in repo '{repo_id}'.\n"
            f"                    - If this is a new model, generate or train it locally:\n"
            f"                      * NLU v5: python code/train.py\n"
            f"                      * DDM:    python code/ddm/train_diffuser.py && python code/ddm/export_onnx.py\n"
            f"                    - To publish to HF Hub:\n"
            f"                      huggingface-cli upload {repo_id} <local_file> {remote_filename}",
            file=sys.stderr,
        )
        if raise_on_missing:
            raise
        return None
    except RepositoryNotFoundError as exc:
        print(
            f"  [REPO NOT FOUND] Hugging Face repository '{repo_id}' was not found or is private.\n"
            f"                   (Please check repository ID or configure HF_TOKEN token.)",
            file=sys.stderr,
        )
        if raise_on_missing:
            raise
        return None
    except Exception as exc:
        print(
            f"  [DOWNLOAD FAILED] Could not download '{remote_filename}' from '{repo_id}': {exc}",
            file=sys.stderr,
        )
        if raise_on_missing:
            raise
        return None


def download_ddm(
    repo_id: str = DEFAULT_REPO_ID,
    force: bool = False,
    local_dir: Optional[Path] = None,
    include_onnx: bool = True,
    onnx_only: bool = False,
    include_fp32: bool = False,
    raise_on_missing: bool = False,
) -> List[Path]:
    """
    Downloads Decision Diffuser Model (DDM) weights, metadata, and ONNX models.

    Files:
      - PyTorch weights: ddm/nir_diffuser_v1.pt
      - Metadata: ddm/nir_diffuser_meta.json
      - INT8 ONNX: ddm/nir_diffuser_unrolled_int8.onnx
      - FP32 ONNX (if include_fp32): ddm/nir_diffuser_unrolled.onnx
    """
    if local_dir is None:
        local_dir = TARGET_DIR

    print(f"\n=== Downloading DDM (Decision Diffuser Model) ===")
    downloaded: List[Path] = []

    # 1. Weights (.pt) and Metadata (.json)
    if not onnx_only:
        p = download_file(repo_id, "ddm/nir_diffuser_v1.pt", local_dir, force=force, raise_on_missing=raise_on_missing)
        if p:
            downloaded.append(p)
        p = download_file(repo_id, "ddm/nir_diffuser_meta.json", local_dir, force=force, raise_on_missing=raise_on_missing)
        if p:
            downloaded.append(p)

    # 2. ONNX models
    if include_onnx or onnx_only:
        p = download_file(
            repo_id, "ddm/nir_diffuser_unrolled_int8.onnx", local_dir, force=force, raise_on_missing=raise_on_missing
        )
        if p:
            downloaded.append(p)
        if include_fp32:
            p = download_file(
                repo_id, "ddm/nir_diffuser_unrolled.onnx", local_dir, force=force, raise_on_missing=raise_on_missing
            )
            if p:
                downloaded.append(p)

    return downloaded


def download_whisper(
    model_name: str = "all",
    force: bool = False,
    local_dir: Optional[Path] = None,
    raise_on_missing: bool = False,
) -> List[Path]:
    """
    Downloads official GGML Whisper models via code/asr/download_whisper_models.py.
    Models:
      - 'tiny': ggml-tiny.bin (~75 MB)
      - 'base': ggml-base.bin (~140 MB)
      - 'all': both tiny and base
    """
    target_dir = (
        local_dir / "whisper"
        if (local_dir and local_dir.name != "whisper")
        else (local_dir or TARGET_DIR / "whisper")
    )

    try:
        try:
            from asr.download_whisper_models import download_model as asr_download_model
        except ImportError:
            from code.asr.download_whisper_models import download_model as asr_download_model
    except ImportError as err:
        print(f"  [WARNING] Cannot import 'code/asr/download_whisper_models.py': {err}", file=sys.stderr)
        if raise_on_missing:
            raise
        return []

    models = ["tiny", "base"] if model_name in ("all", "both") else [model_name]
    downloaded: List[Path] = []
    print(f"\n=== Downloading WHISPER GGML Models ({', '.join(models).upper()}) ===")
    for m in models:
        try:
            p = asr_download_model(m, dest_dir=target_dir, force=force)
            if p and Path(p).exists():
                downloaded.append(Path(p))
        except Exception as exc:
            print(f"  [WARNING] Failed to download Whisper model '{m}': {exc}", file=sys.stderr)
            if raise_on_missing:
                raise
    return downloaded


def download_version(
    version: Union[str, int],
    repo_id: str = DEFAULT_REPO_ID,
    lang: str = "both",
    force: bool = False,
    local_dir: Optional[Path] = None,
    include_onnx: bool = True,
    onnx_only: bool = False,
    include_fp32: bool = False,
    raise_on_missing: bool = False,
) -> List[Path]:
    """
    Downloads weights, metadata, and optional ONNX models for a specific version.

    Supported versions:
      - 'v1', 'v2', 'v3', 'v4': .pt and .pkl for RU and/or EN
      - 'v5': .pt, .pkl, and INT8 ONNX (plus FP32 if include_fp32=True)
      - 'ddm': Decision Diffuser Model (.pt, .json, and ONNX)
      - 'whisper': GGML Whisper speech models
      - 'all': All versions and components
    """
    if local_dir is None:
        local_dir = TARGET_DIR

    v_tag = normalize_version_tag(version)

    if v_tag == "all":
        return download_all(
            repo_id=repo_id,
            lang=lang,
            force=force,
            local_dir=local_dir,
            include_onnx=include_onnx,
            onnx_only=onnx_only,
            include_fp32=include_fp32,
            raise_on_missing=raise_on_missing,
        )

    if v_tag == "ddm":
        return download_ddm(
            repo_id=repo_id,
            force=force,
            local_dir=local_dir,
            include_onnx=include_onnx,
            onnx_only=onnx_only,
            include_fp32=include_fp32,
            raise_on_missing=raise_on_missing,
        )

    if v_tag.startswith("whisper"):
        sub_model = "all"
        if ":" in v_tag:
            sub_model = v_tag.split(":", 1)[1]
        return download_whisper(
            model_name=sub_model,
            force=force,
            local_dir=local_dir,
            raise_on_missing=raise_on_missing,
        )

    if v_tag not in AVAILABLE_VERSIONS:
        raise ValueError(f"Unknown version '{version}'. Available versions: {AVAILABLE_VERSIONS}")

    if onnx_only and v_tag in ["v1", "v2", "v3", "v4"]:
        print(f"  [INFO] Version '{v_tag}' has no ONNX models; skipping PyTorch weights because --onnx-only was requested.")
        return []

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
    tag_display = v_tag.upper()
    print(f"\n=== Downloading {tag_display} ({', '.join(target_langs).upper()}) ===")

    for l in target_langs:
        # 1. Weights (.pt) and Metadata (.pkl)
        if not onnx_only:
            pt_rel = f"{v_tag}/nir_model_{l}.pt"
            p = download_file(repo_id, pt_rel, local_dir, force=force, raise_on_missing=raise_on_missing)
            if p:
                downloaded.append(p)

            pkl_rel = f"{v_tag}/nir_meta_{l}.pkl"
            p = download_file(repo_id, pkl_rel, local_dir, force=force, raise_on_missing=raise_on_missing)
            if p:
                downloaded.append(p)

        # 2. ONNX models (v5)
        if v_tag == "v5" and (include_onnx or onnx_only):
            onnx_rel = f"v5/nir_nlu_{l}_int8.onnx"
            p = download_file(repo_id, onnx_rel, local_dir, force=force, raise_on_missing=raise_on_missing)
            if p:
                downloaded.append(p)

            if include_fp32:
                onnx_fp32_rel = f"v5/nir_nlu_{l}.onnx"
                p = download_file(repo_id, onnx_fp32_rel, local_dir, force=force, raise_on_missing=raise_on_missing)
                if p:
                    downloaded.append(p)

    return downloaded


def download_all(
    repo_id: str = DEFAULT_REPO_ID,
    lang: str = "both",
    force: bool = False,
    local_dir: Optional[Path] = None,
    include_onnx: bool = True,
    onnx_only: bool = False,
    include_fp32: bool = True,
    include_whisper: bool = False,
    raise_on_missing: bool = False,
) -> List[Path]:
    """
    Downloads all available versions (v1, v2, v3, v4, v5, and ddm; whisper if requested).
    Note: include_fp32 defaults to True for download_all per project specification.
    """
    if local_dir is None:
        local_dir = TARGET_DIR

    all_downloaded = []

    # 1. Classification versions v1..v5
    for v in CLASSIFICATION_VERSIONS:
        all_downloaded.extend(
            download_version(
                v,
                repo_id=repo_id,
                lang=lang,
                force=force,
                local_dir=local_dir,
                include_onnx=include_onnx,
                onnx_only=onnx_only,
                include_fp32=include_fp32,
                raise_on_missing=raise_on_missing,
            )
        )

    # 2. Decision Diffuser Model
    all_downloaded.extend(
        download_ddm(
            repo_id=repo_id,
            force=force,
            local_dir=local_dir,
            include_onnx=include_onnx,
            onnx_only=onnx_only,
            include_fp32=include_fp32,
            raise_on_missing=raise_on_missing,
        )
    )

    # 3. Whisper ASR models (if requested)
    if include_whisper:
        all_downloaded.extend(
            download_whisper(
                model_name="all",
                force=force,
                local_dir=local_dir,
                raise_on_missing=raise_on_missing,
            )
        )

    return all_downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download NIR Dialogue Classification and DDM model weights from Hugging Face Hub."
    )
    parser.add_argument(
        "-v", "--version",
        default=None,
        help="Target version to download (e.g. 1..5, v1..v5, ddm, whisper, or comma-separated 'v5,ddm', or 'all'). Default: all missing.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all available versions (v1 through v5 and ddm).",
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
        "--onnx",
        dest="include_onnx",
        action="store_true",
        default=True,
        help="Include ONNX models for v5 and DDM (default: True).",
    )
    parser.add_argument(
        "--no-onnx",
        dest="include_onnx",
        action="store_false",
        help="Skip downloading ONNX models.",
    )
    parser.add_argument(
        "--onnx-only",
        action="store_true",
        help="Download only ONNX models (skip PyTorch weights and metadata).",
    )
    parser.add_argument(
        "--fp32", "--include-fp32",
        dest="fp32",
        action="store_true",
        help="Include full-precision FP32 ONNX models in addition to INT8.",
    )
    parser.add_argument(
        "--include-whisper",
        action="store_true",
        help="Also download Whisper GGML models via code/asr/download_whisper_models.py.",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face repository ID. Default: '{DEFAULT_REPO_ID}'.",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=TARGET_DIR,
        help=f"Target directory for models. Default: '{TARGET_DIR}'.",
    )

    args = parser.parse_args()

    # Reject mutually contradictory arguments
    if args.onnx_only and not args.include_onnx:
        parser.error("Mutually exclusive options: cannot combine '--onnx-only' with '--no-onnx'.")

    print("=" * 70)
    print("NIR Dialogue Classification & DDM — Hugging Face Weights Downloader")
    print(f"Repository : https://huggingface.co/{args.repo}")
    print(f"Target dir : {args.dir}")
    print("=" * 70)

    is_all_version = False
    if args.version is not None:
        raw_parts = [v.strip() for v in str(args.version).split(",") if v.strip()]
        for p in raw_parts:
            try:
                if normalize_version_tag(p) == "all":
                    is_all_version = True
                    break
            except Exception:
                pass

    is_all_requested = args.all or is_all_version
    include_fp32 = args.fp32 or is_all_requested
    downloaded = []

    try:
        if is_all_requested:
            downloaded = download_all(
                repo_id=args.repo,
                lang=args.lang,
                force=args.force,
                local_dir=args.dir,
                include_onnx=args.include_onnx,
                onnx_only=args.onnx_only,
                include_fp32=include_fp32,
                include_whisper=args.include_whisper,
            )
        elif args.version is not None:
            raw_versions = [v.strip() for v in str(args.version).split(",") if v.strip()]
            unique_versions = []
            seen_normalized = set()
            whisper_in_versions = False

            for raw in raw_versions:
                norm = normalize_version_tag(raw)
                if norm.startswith("whisper"):
                    whisper_in_versions = True
                if norm not in seen_normalized:
                    seen_normalized.add(norm)
                    unique_versions.append(raw)

            for ver in unique_versions:
                downloaded.extend(
                    download_version(
                        ver,
                        repo_id=args.repo,
                        lang=args.lang,
                        force=args.force,
                        local_dir=args.dir,
                        include_onnx=args.include_onnx,
                        onnx_only=args.onnx_only,
                        include_fp32=include_fp32,
                    )
                )

            if args.include_whisper and not whisper_in_versions:
                downloaded.extend(
                    download_whisper(
                        model_name="all",
                        force=args.force,
                        local_dir=args.dir,
                    )
                )
        else:
            # By default, check all versions and download missing ones
            print("\nChecking and downloading all missing model versions...")
            downloaded = download_all(
                repo_id=args.repo,
                lang=args.lang,
                force=args.force,
                local_dir=args.dir,
                include_onnx=args.include_onnx,
                onnx_only=args.onnx_only,
                include_fp32=args.fp32,
                include_whisper=args.include_whisper,
            )

        print("\n" + "=" * 70)
        if downloaded:
            print(f"[SUCCESS] Finished! {len(downloaded)} file(s) ready in '{args.dir}'.")
        else:
            print(f"[WARNING] No files were downloaded or found ready in '{args.dir}'.")
            print("          If new models have not yet been uploaded to Hugging Face Hub,")
            print("          generate them locally via training scripts or upload them to HF Hub.")
        print("=" * 70)

    except ValueError as val_err:
        print(f"\n[ERROR] Configuration error: {val_err}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error during download: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
