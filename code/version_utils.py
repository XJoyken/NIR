import os
import re
import pickle
import shutil
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import torch

try:
    from model_def import MultiHeadTextModel
except ImportError:
    from .model_def import MultiHeadTextModel


def get_code_dir() -> Path:
    """Returns the code directory containing scripts and model assets."""
    return Path(__file__).resolve().parent


def get_model_versions_dir() -> Path:
    """Returns the directory containing versioned models."""
    d = get_code_dir() / "model-versions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_available_versions(only_valid: bool = True) -> List[int]:
    """
    Scans model-versions/ and returns a sorted list of integer version numbers.
    E.g. if v1 and v2 exist, returns [1, 2].
    
    If only_valid is True, requires both npc_model.pt and npc_meta.pkl to exist.
    """
    vdir = get_model_versions_dir()
    versions = []
    if vdir.exists():
        for entry in vdir.iterdir():
            if entry.is_dir():
                m = re.match(r"^v(\d+)$", entry.name, re.IGNORECASE)
                if m:
                    if only_valid:
                        if (entry / "npc_model.pt").exists() and (entry / "npc_meta.pkl").exists():
                            versions.append(int(m.group(1)))
                    else:
                        versions.append(int(m.group(1)))
    return sorted(versions)


def get_latest_version() -> str:
    """
    Returns the latest available valid version string (e.g. 'v2').
    Raises FileNotFoundError if no valid version folders exist.
    """
    versions = list_available_versions(only_valid=True)
    if not versions:
        raise FileNotFoundError(f"No valid model versions found in {get_model_versions_dir()}")
    return f"v{max(versions)}"


def get_next_version() -> str:
    """
    Determines the next version number based on currently existing directories.
    E.g. if v1 and v2 exist, returns 'v3'.
    If v3 directory is deleted by the user, this rolls back and returns 'v3'.
    """
    versions = list_available_versions(only_valid=False)
    if not versions:
        return "v1"
    return f"v{max(versions) + 1}"


def normalize_version(version_arg: Optional[Any]) -> str:
    """
    Normalizes a version argument (e.g. 1, '1', 'v1', 'V1', 'version 1', None, 'latest', 'auto',
    or a path string/Path like 'model-versions/v2' or legacy 'code/npc_model.pt')
    into a canonical version string like 'v1', 'v2', etc.
    """
    if version_arg is None:
        return get_latest_version()

    s = str(version_arg).strip().strip("/\\")
    s_clean = s.lower().replace("\\", "/")

    if s_clean in ("", "latest", "default"):
        return get_latest_version()

    if s_clean in ("auto", "next"):
        return get_next_version()

    # Legacy root weights/metadata references resolve directly to latest version
    if s_clean.endswith("npc_model.pt") or s_clean.endswith("npc_meta.pkl"):
        parent_name = Path(s).parent.name
        m_parent = re.match(r"^(?:version\s*|v)?(\d+)$", parent_name, re.IGNORECASE)
        if m_parent:
            return f"v{int(m_parent.group(1))}"
        return get_latest_version()

    # If it is a directory path like 'model-versions/v2' or 'code/model-versions/v2'
    path_name = Path(s).name
    m_name = re.match(r"^(?:version\s*|v)?(\d+)$", path_name, re.IGNORECASE)
    if m_name:
        return f"v{int(m_name.group(1))}"

    m = re.match(r"^(?:version\s*|v)?(\d+)$", s_clean, re.IGNORECASE)
    if m:
        return f"v{int(m.group(1))}"

    # If passed as custom string
    return s if s.startswith("v") else f"v{s}"


def resolve_model_paths(version: Optional[Any] = None) -> Tuple[Path, Path, str]:
    """
    Resolves model weights path, metadata path, and version name directly from
    model-versions/v{version}/ (defaulting to latest available).
    Root duplicates in code/ are neither expected nor used.

    Returns:
        (model_path, meta_path, version_name)
    """
    # If version points directly to an existing file or directory
    if isinstance(version, (str, Path)):
        try:
            p = Path(version).resolve()
            if p.is_file() and p.name in ("npc_model.pt", "npc_meta.pkl") and p.exists():
                vdir = p.parent
                return vdir / "npc_model.pt", vdir / "npc_meta.pkl", vdir.name
            if p.is_dir() and (p / "npc_model.pt").exists() and (p / "npc_meta.pkl").exists():
                return p / "npc_model.pt", p / "npc_meta.pkl", p.name
        except Exception:
            pass

    ver = normalize_version(version)
    vdir = get_model_versions_dir() / ver
    model_path = vdir / "npc_model.pt"
    meta_path = vdir / "npc_meta.pkl"

    if not model_path.exists() or not meta_path.exists():
        available = [f"v{v}" for v in list_available_versions(only_valid=True)]
        available_str = ", ".join(available) if available else "none"
        raise FileNotFoundError(
            f"Model version '{ver}' not found at {vdir}.\n"
            f"Available valid versions in {get_model_versions_dir()}: [{available_str}]"
        )

    return model_path, meta_path, ver


def sync_root_alias(version: Optional[Any] = None) -> Tuple[Path, Path]:
    """
    Deprecated / No-op: Root aliases are no longer copied into code/ to avoid clutter and duplicates.
    Directly returns the resolved versioned paths without creating root files.
    """
    mpath, metapath, _ = resolve_model_paths(version)
    return mpath, metapath


def load_model_and_meta(
    version: Optional[Any] = None,
    device: Optional[str] = None
) -> Tuple[MultiHeadTextModel, Dict[str, Any], str]:
    """
    Loads MultiHeadTextModel and its associated metadata (vocab, intent2id, sent2id)
    for the specified version (or latest if None).

    Returns:
        (model, meta_dict, version_name)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path, meta_path, ver = resolve_model_paths(version)

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]

    state = torch.load(model_path, map_location=device, weights_only=True)

    emb_dim = state["embedding.weight"].shape[1] if "embedding.weight" in state else 300
    if "lstm.weight_ih_l0" in state:
        hidden = state["lstm.weight_ih_l0"].shape[0] // 4
        encoder = "lstm"
    elif "convs.0.weight" in state:
        encoder = "cnn"
        hidden = 128
    else:
        encoder = "lstm"
        hidden = 128

    model = MultiHeadTextModel(
        vocab_size=len(vocab),
        n_intent=len(intent2id),
        n_sent=len(sent2id),
        emb_dim=emb_dim,
        hidden=hidden,
        encoder=encoder
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return model, meta, ver


def save_model_version(
    model_or_state: Any,
    meta_dict: Dict[str, Any],
    version: Optional[Any] = None,
    keep_root_alias: bool = False
) -> Tuple[str, Path, Path]:
    """
    Saves a newly trained model checkpoint and metadata dictionary strictly into
    model-versions/v{N}/. Root copies are not created.

    If version is None or 'auto', automatically uses get_next_version().

    Returns:
        (version_name, saved_model_path, saved_meta_path)
    """
    if version is None or str(version).strip().lower() in ("auto", "next", ""):
        ver = get_next_version()
    else:
        ver = normalize_version(version)

    target_dir = get_model_versions_dir() / ver
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "npc_model.pt"
    meta_path = target_dir / "npc_meta.pkl"

    state_dict = (
        model_or_state.state_dict()
        if hasattr(model_or_state, "state_dict")
        else model_or_state
    )

    torch.save(state_dict, model_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta_dict, f)

    return ver, model_path, meta_path

