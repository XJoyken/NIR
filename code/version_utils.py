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


def normalize_lang(lang: Optional[str]) -> str:
    """
    Normalizes a language identifier to canonical 'ru' or 'en'.
    Accepts: 'ru', 'en', 'russian', 'english', 'rus', 'eng' (case-insensitive).
    Defaults to 'ru' if lang is None or empty.
    """
    if lang is None:
        return "ru"
    s = str(lang).strip().lower()
    if s in ("", "ru", "russian", "rus"):
        return "ru"
    if s in ("en", "english", "eng"):
        return "en"
    raise ValueError(f"Unsupported language '{lang}'. Supported languages are 'ru' and 'en'.")


def list_available_versions(only_valid: bool = True, lang: Optional[str] = "ru") -> List[int]:
    """
    Scans model-versions/ and returns a sorted list of integer version numbers.
    E.g. if v1 and v2 exist, returns [1, 2].

    If only_valid is True:
      - If lang is specified (e.g. 'ru' or 'en'), requires nir_model_{lang}.pt and nir_meta_{lang}.pkl to exist.
        (For 'ru', legacy npc_model.pt and npc_meta.pkl are accepted as fallback).
      - If lang is None, returns versions that have at least one valid language model.
    """
    vdir = get_model_versions_dir()
    versions = []
    if vdir.exists():
        for entry in vdir.iterdir():
            if entry.is_dir():
                m = re.match(r"^v(\d+)$", entry.name, re.IGNORECASE)
                if m:
                    ver_num = int(m.group(1))
                    if not only_valid:
                        versions.append(ver_num)
                        continue

                    if lang is not None:
                        l = normalize_lang(lang)
                        has_nir = (entry / f"nir_model_{l}.pt").exists() and (entry / f"nir_meta_{l}.pkl").exists()
                        has_legacy_ru = (l == "ru") and (entry / "npc_model.pt").exists() and (entry / "npc_meta.pkl").exists()
                        if has_nir or has_legacy_ru:
                            versions.append(ver_num)
                    else:
                        has_ru = (entry / "nir_model_ru.pt").exists() and (entry / "nir_meta_ru.pkl").exists()
                        has_en = (entry / "nir_model_en.pt").exists() and (entry / "nir_meta_en.pkl").exists()
                        has_legacy = (entry / "npc_model.pt").exists() and (entry / "npc_meta.pkl").exists()
                        if has_ru or has_en or has_legacy:
                            versions.append(ver_num)
    return sorted(versions)


def get_latest_version(lang: Optional[str] = "ru") -> str:
    """
    Returns the latest available valid version string (e.g. 'v2') for the given language.
    Raises FileNotFoundError if no valid version folders exist.
    """
    lang_norm = normalize_lang(lang) if lang is not None else None
    versions = list_available_versions(only_valid=True, lang=lang_norm)
    if not versions:
        # Fallback to any valid version
        versions = list_available_versions(only_valid=True, lang=None)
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


def normalize_version(version_arg: Optional[Any], default_lang: Optional[str] = "ru") -> str:
    """
    Normalizes a version argument (e.g. 1, '1', 'v1', 'V1', 'version 1', None, 'latest', 'auto',
    or a path string/Path like 'model-versions/v2' or legacy 'code/npc_model.pt')
    into a canonical version string like 'v1', 'v2', etc.
    """
    norm_lang = normalize_lang(default_lang) if default_lang is not None else "ru"
    if version_arg is None:
        return get_latest_version(lang=norm_lang)

    s = str(version_arg).strip().strip("/\\")
    s_clean = s.lower().replace("\\", "/")

    if s_clean in ("", "latest", "default"):
        return get_latest_version(lang=norm_lang)

    if s_clean in ("auto", "next"):
        return get_next_version()

    # Legacy or direct weights/metadata references resolve directly to version
    for fname in ("nir_model_ru.pt", "nir_model_en.pt", "nir_meta_ru.pkl", "nir_meta_en.pkl", "npc_model.pt", "npc_meta.pkl"):
        if s_clean.endswith(fname):
            parent_name = Path(s).parent.name
            m_parent = re.match(r"^(?:version\s*|v)?(\d+)$", parent_name, re.IGNORECASE)
            if m_parent:
                return f"v{int(m_parent.group(1))}"
            return get_latest_version(lang=norm_lang)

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


def resolve_model_paths(version: Optional[Any] = None, lang: str = "ru") -> Tuple[Path, Path, str]:
    """
    Resolves model weights path, metadata path, and version name directly from
    model-versions/v{version}/ (defaulting to latest available).
    Root duplicates in code/ are neither expected nor used.

    Returns:
        (model_path, meta_path, version_name)
    """
    lang = normalize_lang(lang)

    # If version points directly to an existing file or directory
    if isinstance(version, (str, Path)):
        try:
            p = Path(version).resolve()
            if p.is_file():
                # Detect language from filename if possible
                if "_en." in p.name:
                    file_lang = "en"
                elif "_ru." in p.name or "npc_" in p.name:
                    file_lang = "ru"
                else:
                    file_lang = lang

                vdir = p.parent
                cand_model = vdir / f"nir_model_{file_lang}.pt"
                cand_meta = vdir / f"nir_meta_{file_lang}.pkl"
                if not cand_model.exists() and file_lang == "ru":
                    cand_model = vdir / "npc_model.pt"
                if not cand_meta.exists() and file_lang == "ru":
                    cand_meta = vdir / "npc_meta.pkl"

                if cand_model.exists() and cand_meta.exists():
                    return cand_model, cand_meta, vdir.name

            if p.is_dir():
                cand_model = p / f"nir_model_{lang}.pt"
                cand_meta = p / f"nir_meta_{lang}.pkl"
                if not cand_model.exists() and lang == "ru":
                    cand_model = p / "npc_model.pt"
                if not cand_meta.exists() and lang == "ru":
                    cand_meta = p / "npc_meta.pkl"
                if cand_model.exists() and cand_meta.exists():
                    return cand_model, cand_meta, p.name
        except Exception:
            pass

    ver = normalize_version(version, default_lang=lang)
    vdir = get_model_versions_dir() / ver

    model_path = vdir / f"nir_model_{lang}.pt"
    meta_path = vdir / f"nir_meta_{lang}.pkl"

    # Fallback to legacy npc_ if ru
    if not model_path.exists() and lang == "ru" and (vdir / "npc_model.pt").exists():
        model_path = vdir / "npc_model.pt"
    if not meta_path.exists() and lang == "ru" and (vdir / "npc_meta.pkl").exists():
        meta_path = vdir / "npc_meta.pkl"

    if not model_path.exists() or not meta_path.exists():
        try:
            try:
                from download_weights import download_version
            except ImportError:
                from .download_weights import download_version
            print(f"[INFO] Model version '{ver}' ({lang.upper()}) not found locally. Auto-downloading from Hugging Face...")
            download_version(ver, lang=lang)
        except Exception:
            pass

    if not model_path.exists() or not meta_path.exists():
        available = [f"v{v}" for v in list_available_versions(only_valid=True, lang=lang)]
        available_str = ", ".join(available) if available else "none"
        raise FileNotFoundError(
            f"Model version '{ver}' for language '{lang}' not found at {vdir}.\n"
            f"Expected files: {model_path.name} and {meta_path.name}\n"
            f"Available valid versions for '{lang}' in {get_model_versions_dir()}: [{available_str}]"
        )

    return model_path, meta_path, ver


def sync_root_alias(version: Optional[Any] = None, lang: str = "ru") -> Tuple[Path, Path]:
    """
    Deprecated / No-op: Root aliases are no longer copied into code/ to avoid clutter and duplicates.
    Directly returns the resolved versioned paths without creating root files.
    """
    lang = normalize_lang(lang)
    mpath, metapath, _ = resolve_model_paths(version, lang=lang)
    return mpath, metapath


def load_model_and_meta(
    version: Optional[Any] = None,
    lang: str = "ru",
    device: Optional[str] = None
) -> Tuple[Any, Dict[str, Any], str]:
    """
    Loads model (MultiHeadTextModel or MultiHeadTransformer) and its associated metadata
    (vocab, intent2id, sent2id, and optional architecture/tokenizer metadata)
    for the specified version and language (or latest ru if None).

    Returns:
        (model, meta_dict, version_name)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    lang = normalize_lang(lang)
    model_path, meta_path, ver = resolve_model_paths(version, lang=lang)

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]

    state = torch.load(model_path, map_location=device, weights_only=True)

    arch = meta.get("arch", None)
    is_transformer = (
        arch == "transformer"
        or any(k.startswith("encoder.embeddings.") for k in state.keys())
    )

    if is_transformer:
        try:
            from transformer_model_def import MultiHeadTransformer, get_hf_cache_dir
        except ImportError:
            from .transformer_model_def import MultiHeadTransformer, get_hf_cache_dir

        default_hf = (
            "cointegrated/rubert-tiny2"
            if lang == "ru"
            else "sentence-transformers/all-MiniLM-L6-v2"
        )
        hf_model_name = meta.get("hf_model_name", default_hf)
        hf_config = meta.get("hf_config", None)
        pooling = meta.get("pooling", "cls")
        dropout = float(meta.get("dropout", 0.2))

        model = MultiHeadTransformer(
            model_name=hf_model_name,
            n_intent=len(intent2id),
            n_sent=len(sent2id),
            dropout=dropout,
            pooling=pooling,
            hf_config=hf_config,
            from_pretrained=(hf_config is None),
            cache_dir=get_hf_cache_dir(),
        )
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        # Attach tokenizer for seamless inference
        model._tokenizer_type = "transformer"
        model._max_length = int(meta.get("max_length", 64))
        tok_json = meta.get("tokenizer_json", None)
        if tok_json is not None:
            from tokenizers import Tokenizer
            tok_obj = Tokenizer.from_str(tok_json)
            tok_obj.no_padding()
            tok_obj.enable_truncation(max_length=model._max_length)
            model._tokenizer_obj = tok_obj
            model._unk_token_id = int(meta.get("unk_token_id", vocab.get("[UNK]", 100)))
        else:
            from transformers import AutoTokenizer
            cache_dir = get_hf_cache_dir()
            try:
                hf_tok = AutoTokenizer.from_pretrained(
                    hf_model_name, cache_dir=cache_dir, local_files_only=True
                )
            except Exception:
                hf_tok = AutoTokenizer.from_pretrained(
                    hf_model_name, cache_dir=cache_dir
                )
            tok_obj = hf_tok.backend_tokenizer
            tok_obj.no_padding()
            tok_obj.enable_truncation(max_length=model._max_length)
            model._tokenizer_obj = tok_obj
            model._unk_token_id = int(hf_tok.unk_token_id or 100)

        return model, meta, ver

    emb_dim = state["embedding.weight"].shape[1] if "embedding.weight" in state else 300
    use_attention = bool(
        meta.get("use_attention", False)
        or arch in ("bilstm_attn", "lstm_attn")
        or ("attention.proj.weight" in state)
    )
    attn_dim = (
        state["attention.proj.weight"].shape[0]
        if "attention.proj.weight" in state
        else int(meta.get("attn_dim", 64))
    )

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
        encoder=encoder,
        use_attention=use_attention,
        attn_dim=attn_dim,
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    tokenizer_type = meta.get("tokenizer_type", "word")
    model._tokenizer_type = tokenizer_type
    if tokenizer_type == "bpe" and "tokenizer_json" in meta:
        from tokenizers import Tokenizer
        tok_obj = Tokenizer.from_str(meta["tokenizer_json"])
        tok_obj.no_padding()
        model._tokenizer_obj = tok_obj
    else:
        model._tokenizer_obj = None

    return model, meta, ver



def save_model_version(
    model_or_state: Any,
    meta_dict: Dict[str, Any],
    version: Optional[Any] = None,
    lang: str = "ru",
    keep_root_alias: bool = False
) -> Tuple[str, Path, Path]:
    """
    Saves a newly trained model checkpoint and metadata dictionary strictly into
    model-versions/v{N}/ as nir_model_{lang}.pt and nir_meta_{lang}.pkl.
    Root copies are not created.

    If version is None or 'auto', automatically uses get_next_version().

    Returns:
        (version_name, saved_model_path, saved_meta_path)
    """
    lang = normalize_lang(lang)
    if version is None or str(version).strip().lower() in ("auto", "next", ""):
        ver = get_next_version()
    else:
        ver = normalize_version(version, default_lang=lang)

    target_dir = get_model_versions_dir() / ver
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / f"nir_model_{lang}.pt"
    meta_path = target_dir / f"nir_meta_{lang}.pkl"

    state_dict = (
        model_or_state.state_dict()
        if hasattr(model_or_state, "state_dict")
        else model_or_state
    )

    torch.save(state_dict, model_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta_dict, f)

    return ver, model_path, meta_path
