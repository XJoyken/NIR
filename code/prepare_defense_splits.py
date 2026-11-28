#!/usr/bin/env python3
"""
NIR Defense — Leak-Free Canonical 3-Way Split Builder (Train / Val / Test).

Eliminates the data leakage present in legacy gold-ds-v5.csv (where oversampling
and source duplicates occurred before train_test_split) by:
  1. Loading code/gold-ds.csv (with clean_noisy_farewell_labels),
     data/adversarial_hard_cases.csv, and data/voice_colloquial_cases.csv,
     annotating each row with its `source`.
  2. Performing exact text normalization and deduplication BEFORE splitting,
     with curated source priority (voice_colloquial > adversarial > gold_ds).
  3. Grouping punctuation-only variants (canonical alphanumeric key) so that
     neither exact duplicates nor punctuation-only clones can cross split boundaries.
  4. Performing a stratified 70% / 15% / 15% Train / Val / Test split by
     (intent_pred, sentiment_pred) with fixed seed=42 (independently per language
     so each language model has 0.00% text leakage in its own input space).
  5. Applying class rebalancing (other downsampling + adversarial 3x +
     voice_colloquial 4x) STRICTLY INSIDE Train after splitting; Val and Test
     remain 100% deduplicated and untouched.
  6. Auditing exact raw overlap, normalized overlap, punctuation-stripped overlap
     (asserting 0 across all pairs), plus TF-IDF cosine near-duplicate rate.
  7. Preparing an external zero-overlap holdout set from fine-tuning/model/test_clean.csv.

Outputs:
  - data/splits/nlu_{ru,en}_{train,val,test}.csv
  - data/splits/external_holdout_{ru,en}.csv
  - results/defense/splits_summary.json

CLI Usage:
  python code/prepare_defense_splits.py [--config configs/nlu_v5_defense.json]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCRIPT_DIR / "data_synthesis") not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR / "data_synthesis"))

from rebalance_dataset import clean_noisy_farewell_labels

TYPO_REPLACEMENTS = [
    ("\u2026", "..."), ("\u2014", "-"), ("\u2013", "-"), ("\u2012", "-"),
    ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u2019", "'"), ("\u2018", "'"),
    ("\u00df", "ss"), ("\u1e9e", "SS"), ("\u0142", "l"), ("\u0141", "L"),
    ("\u017e", "z"), ("\u017d", "Z"), ("\u011b", "e"), ("\u011a", "E"),
    ("\u00fc", "u"), ("\u00dc", "U"), ("\u00f6", "o"), ("\u00d6", "O"),
    ("\u00e4", "a"), ("\u00c4", "A"), ("\u0151", "o"), ("\u0171", "u"),
]

VALID_INTENTS = {
    "farewell", "gratitude", "greeting", "lore", "other", "quest", "threat", "trade"
}
VALID_SENTIMENTS = {"aggressive", "friendly", "neutral"}

SOURCE_PRIORITY = {
    "voice_colloquial": 0,
    "adversarial": 1,
    "gold_ds": 2,
}


def normalize_text(text: Any) -> str:
    """Typographic & whitespace normalization matching the tokenizer pipeline."""
    s = str(text) if text is not None else ""
    for a, b in TYPO_REPLACEMENTS:
        s = s.replace(a, b)
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def canonical_alnum_key(text: Any) -> str:
    """Alphanumeric-only normalized key to catch punctuation-only clones across splits."""
    norm = normalize_text(text)
    alnum = re.sub(r"[^\w\s]", " ", norm, flags=re.UNICODE)
    alnum = re.sub(r"\s+", " ", alnum).strip()
    return alnum if alnum else norm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_merged_corpus(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Loads gold-ds, adversarial, and voice_colloquial datasets with source annotations."""
    data_cfg = cfg["data"]
    gold_path = PROJECT_ROOT / data_cfg["gold_csv"]
    adv_path = PROJECT_ROOT / data_cfg["adversarial_csv"]
    voice_path = PROJECT_ROOT / data_cfg["voice_colloquial_csv"]

    raw_counts: Dict[str, int] = {}

    df_gold = pd.read_csv(gold_path, sep="|", low_memory=False)
    raw_counts["gold_ds_raw"] = int(len(df_gold))
    df_gold = clean_noisy_farewell_labels(df_gold)
    df_gold["source"] = "gold_ds"

    parts = [df_gold]

    if adv_path.exists():
        df_adv = pd.read_csv(adv_path, sep="|", low_memory=False)
        raw_counts["adversarial_raw"] = int(len(df_adv))
        df_adv["source"] = "adversarial"
        parts.append(df_adv)
    else:
        raw_counts["adversarial_raw"] = 0

    if voice_path.exists():
        df_voice = pd.read_csv(voice_path, sep="|", low_memory=False)
        raw_counts["voice_colloquial_raw"] = int(len(df_voice))
        df_voice["source"] = "voice_colloquial"
        parts.append(df_voice)
    else:
        raw_counts["voice_colloquial_raw"] = 0

    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["russian", "english", "intent_pred", "sentiment_pred"]).copy()
    df["intent_pred"] = df["intent_pred"].astype(str).str.strip().str.lower()
    df["sentiment_pred"] = df["sentiment_pred"].astype(str).str.strip().str.lower()
    df = df[
        df["intent_pred"].isin(VALID_INTENTS) & df["sentiment_pred"].isin(VALID_SENTIMENTS)
    ].copy()
    df["_src_prio"] = df["source"].map(SOURCE_PRIORITY).fillna(99).astype(int)
    df = df.sort_values(by=["_src_prio"], kind="mergesort").reset_index(drop=True)
    raw_counts["merged_valid_rows"] = int(len(df))
    return df, raw_counts


def compute_near_duplicate_rate(
    train_texts: List[str],
    eval_texts: List[str],
    threshold: float = 0.95,
    max_eval_sample: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Audits high-similarity near-duplicates (char_wb 3-5 TF-IDF cosine >= threshold)
    between eval_texts and unique train_texts.
    """
    unique_train = list(dict.fromkeys(train_texts))
    rng = np.random.default_rng(seed)
    if len(eval_texts) > max_eval_sample:
        idx = rng.choice(len(eval_texts), size=max_eval_sample, replace=False)
        sampled_eval = [eval_texts[i] for i in idx]
    else:
        sampled_eval = list(eval_texts)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=50000)
    x_tr = vec.fit_transform(unique_train)
    x_ev = vec.transform(sampled_eval)

    # Batched sparse dot product (rows are L2-normalized by TfidfVectorizer)
    near_dup_count = 0
    batch_sz = 256
    for start in range(0, x_ev.shape[0], batch_sz):
        sim = x_ev[start : start + batch_sz] @ x_tr.T
        max_sim = np.asarray(sim.max(axis=1).todense()).ravel()
        near_dup_count += int(np.sum(max_sim >= threshold))

    rate = float(near_dup_count / max(1, len(sampled_eval)))
    return {
        "threshold_cosine": threshold,
        "evaluated_samples": int(len(sampled_eval)),
        "near_duplicate_count": int(near_dup_count),
        "near_duplicate_rate_pct": round(rate * 100.0, 3),
    }


def distribution_dict(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "rows": int(len(df)),
        "intent": {str(k): int(v) for k, v in df["intent_pred"].value_counts().sort_index().items()},
        "sentiment": {str(k): int(v) for k, v in df["sentiment_pred"].value_counts().sort_index().items()},
        "source": {str(k): int(v) for k, v in df["source"].value_counts().sort_index().items()},
    }


def build_language_splits(
    df_all: pd.DataFrame,
    lang: str,
    cfg: Dict[str, Any],
    splits_dir: Path,
) -> Dict[str, Any]:
    """Builds leak-free Train / Val / Test splits for a single language (ru or en)."""
    text_col = "russian" if lang == "ru" else "english"
    seed = int(cfg["primary_seed"])
    ratios = cfg["data"]["split_ratios"]
    bal_cfg = cfg["data"]["train_balancing"]

    train_ratio = float(ratios["train"])
    val_ratio = float(ratios["val"])
    test_ratio = float(ratios["test"])
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    work = df_all[["sub_id", "english", "russian", "intent_pred", "sentiment_pred", "source", "_src_prio"]].copy()
    work[text_col] = work[text_col].astype(str).str.strip()
    work = work[work[text_col].str.len() > 0].copy()

    before_dedup = int(len(work))
    work["_norm"] = work[text_col].map(normalize_text)
    work["_alnum"] = work[text_col].map(canonical_alnum_key)
    work = work[work["_norm"].str.len() > 0].copy()

    # Step 1: Exact normalized deduplication BEFORE splitting (highest-priority source wins)
    work = work.drop_duplicates(subset=["_norm"], keep="first").reset_index(drop=True)
    after_exact_dedup = int(len(work))
    exact_dups_removed = before_dedup - after_exact_dedup

    # Step 2: Group by canonical alphanumeric key so punctuation-only clones never split across sets
    groups = (
        work.groupby("_alnum", sort=False, as_index=False)
        .first()[["_alnum", "intent_pred", "sentiment_pred", "source"]]
        .copy()
    )
    groups["_strat"] = groups["intent_pred"] + "__" + groups["sentiment_pred"]
    strat_counts = groups["_strat"].value_counts()
    rare_strata = set(strat_counts[strat_counts < 20].index)
    if rare_strata:
        rare_intents = {s.split("__")[0] for s in rare_strata}
        # Only collapse strata that are rare; if collapsing creates a singleton intent-only bucket,
        # collapse all strata of that intent together.
        groups.loc[groups["_strat"].isin(rare_strata), "_strat"] = groups.loc[
            groups["_strat"].isin(rare_strata), "intent_pred"
        ]
        re_counts = groups["_strat"].value_counts()
        still_rare = {s.split("__")[0] for s in re_counts[re_counts < 20].index}
        if still_rare:
            groups.loc[groups["intent_pred"].isin(still_rare), "_strat"] = groups.loc[
                groups["intent_pred"].isin(still_rare), "intent_pred"
            ]

    # Step 3: Stratified 70% / 15% / 15% group split
    tr_keys, temp_keys = train_test_split(
        groups,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=groups["_strat"],
    )
    # Re-check strata counts inside temp_keys before 50/50 val/test split
    temp_strat = temp_keys["_strat"].copy()
    t_counts = temp_strat.value_counts()
    rare_temp_intents = {s.split("__")[0] for s in t_counts[t_counts < 2].index}
    if rare_temp_intents:
        mask_rare = temp_keys["intent_pred"].isin(rare_temp_intents)
        temp_strat.loc[mask_rare] = temp_keys.loc[mask_rare, "intent_pred"]

    va_keys, te_keys = train_test_split(
        temp_keys,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed,
        stratify=temp_strat,
    )

    tr_key_set = set(tr_keys["_alnum"])
    va_key_set = set(va_keys["_alnum"])
    te_key_set = set(te_keys["_alnum"])

    assert len(tr_key_set & va_key_set) == 0
    assert len(tr_key_set & te_key_set) == 0
    assert len(va_key_set & te_key_set) == 0

    df_train_unique = work[work["_alnum"].isin(tr_key_set)].copy().reset_index(drop=True)
    # Keep 1 canonical representative per alnum key in Val and Test so evaluation has zero clone inflation
    df_val = (
        work[work["_alnum"].isin(va_key_set)]
        .drop_duplicates(subset=["_alnum"], keep="first")
        .copy()
        .reset_index(drop=True)
    )
    df_test = (
        work[work["_alnum"].isin(te_key_set)]
        .drop_duplicates(subset=["_alnum"], keep="first")
        .copy()
        .reset_index(drop=True)
    )

    # Step 4: Apply rebalancing STRICTLY INSIDE TRAIN ONLY
    downsample_rate = float(bal_cfg["other_downsample_rate"])
    adv_factor = int(bal_cfg["adversarial_oversample_factor"])
    voice_factor = int(bal_cfg["voice_colloquial_oversample_factor"])

    is_gold_other = (df_train_unique["source"] == "gold_ds") & (df_train_unique["intent_pred"] == "other")
    tr_gold_other = df_train_unique[is_gold_other].copy()
    tr_rest = df_train_unique[~is_gold_other].copy()

    n_keep_other = int(round(len(tr_gold_other) * (1.0 - downsample_rate)))
    tr_gold_other_ds = tr_gold_other.sample(n=n_keep_other, random_state=seed)

    tr_adv = df_train_unique[df_train_unique["source"] == "adversarial"].copy()
    tr_voice = df_train_unique[df_train_unique["source"] == "voice_colloquial"].copy()

    train_parts = [tr_gold_other_ds, tr_rest]
    if adv_factor > 1 and len(tr_adv) > 0:
        train_parts.extend([tr_adv] * (adv_factor - 1))
    if voice_factor > 1 and len(tr_voice) > 0:
        train_parts.extend([tr_voice] * (voice_factor - 1))

    df_train_final = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    # Step 5: Strict Leakage Audit across final splits
    def _sets(frame: pd.DataFrame):
        raw_s = set(frame[text_col].astype(str))
        norm_s = set(frame["_norm"].astype(str))
        alnum_s = set(frame["_alnum"].astype(str))
        return raw_s, norm_s, alnum_s

    tr_raw, tr_norm, tr_alnum = _sets(df_train_final)
    va_raw, va_norm, va_alnum = _sets(df_val)
    te_raw, te_norm, te_alnum = _sets(df_test)

    leakage_audit = {
        "train_val_exact_raw_overlap": len(tr_raw & va_raw),
        "train_test_exact_raw_overlap": len(tr_raw & te_raw),
        "val_test_exact_raw_overlap": len(va_raw & te_raw),
        "train_val_exact_norm_overlap": len(tr_norm & va_norm),
        "train_test_exact_norm_overlap": len(tr_norm & te_norm),
        "val_test_exact_norm_overlap": len(va_norm & te_norm),
        "train_val_alnum_overlap": len(tr_alnum & va_alnum),
        "train_test_alnum_overlap": len(tr_alnum & te_alnum),
        "val_test_alnum_overlap": len(va_alnum & te_alnum),
    }
    for k, v in leakage_audit.items():
        assert v == 0, f"[{lang.upper()}] LEAKAGE DETECTED in {k}: {v}"

    near_dup_val = compute_near_duplicate_rate(
        df_train_unique["_norm"].tolist(), df_val["_norm"].tolist(), threshold=0.95, seed=seed
    )
    near_dup_test = compute_near_duplicate_rate(
        df_train_unique["_norm"].tolist(), df_test["_norm"].tolist(), threshold=0.95, seed=seed
    )
    leakage_audit["near_duplicate_train_vs_val"] = near_dup_val
    leakage_audit["near_duplicate_train_vs_test"] = near_dup_test

    # Save canonical split CSVs
    out_cols = ["sub_id", "english", "russian", "intent_pred", "sentiment_pred", "source"]
    train_path = splits_dir / f"nlu_{lang}_train.csv"
    val_path = splits_dir / f"nlu_{lang}_val.csv"
    test_path = splits_dir / f"nlu_{lang}_test.csv"

    df_train_final[out_cols].to_csv(train_path, sep="|", index=False)
    df_val[out_cols].to_csv(val_path, sep="|", index=False)
    df_test[out_cols].to_csv(test_path, sep="|", index=False)

    print(f"\n[{lang.upper()}] Leak-Free 3-Way Split Summary:")
    print(f"  Raw rows: {before_dedup:,} -> After exact dedup: {after_exact_dedup:,} (removed {exact_dups_removed:,} exact duplicates)")
    print(f"  Unique canonical groups: {len(groups):,}")
    print(f"  Train (unique before balancing): {len(df_train_unique):,} -> Train (balanced): {len(df_train_final):,}")
    print(f"  Val (100% clean/deduped):        {len(df_val):,}")
    print(f"  Test (100% clean held-out):      {len(df_test):,}")
    print(f"  Exact & punctuation overlap:     0 across all split pairs [PASS]")
    print(f"  Near-dup cosine>=0.95 (Test):    {near_dup_test['near_duplicate_rate_pct']:.3f}% ({near_dup_test['near_duplicate_count']}/{near_dup_test['evaluated_samples']})")

    return {
        "text_column": text_col,
        "rows_before_dedup": before_dedup,
        "exact_duplicates_removed": exact_dups_removed,
        "rows_after_exact_dedup": after_exact_dedup,
        "unique_alnum_groups": int(len(groups)),
        "train_unique_before_balancing": distribution_dict(df_train_unique),
        "train_balanced": distribution_dict(df_train_final),
        "val": distribution_dict(df_val),
        "test": distribution_dict(df_test),
        "leakage_audit": leakage_audit,
        "files": {
            "train": {"path": str(train_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(train_path)},
            "val": {"path": str(val_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(val_path)},
            "test": {"path": str(test_path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(test_path)},
        },
        "_train_norm_set": tr_norm,
        "_train_alnum_set": tr_alnum,
    }


def build_external_holdout(
    cfg: Dict[str, Any],
    lang_summaries: Dict[str, Dict[str, Any]],
    splits_dir: Path,
) -> Dict[str, Any]:
    """Prepares zero-overlap external holdout datasets from fine-tuning/model/test_clean.csv."""
    ext_path = PROJECT_ROOT / cfg["data"]["external_holdout_csv"]
    if not ext_path.exists():
        print(f"Warning: external holdout file not found at {ext_path}")
        return {}

    df_ext = pd.read_csv(ext_path, sep="|", low_memory=False)
    total_raw = int(len(df_ext))

    # Normalize column names to match canonical schema
    if "intent" in df_ext.columns and "intent_pred" not in df_ext.columns:
        df_ext = df_ext.rename(columns={"intent": "intent_pred"})
    if "sentiment" in df_ext.columns and "sentiment_pred" not in df_ext.columns:
        df_ext = df_ext.rename(columns={"sentiment": "sentiment_pred"})

    df_ext["intent_pred"] = df_ext["intent_pred"].astype(str).str.strip().str.lower()
    df_ext["sentiment_pred"] = df_ext["sentiment_pred"].astype(str).str.strip().str.lower()
    df_ext = df_ext[
        df_ext["intent_pred"].isin(VALID_INTENTS) & df_ext["sentiment_pred"].isin(VALID_SENTIMENTS)
    ].copy()
    valid_after_drop_filter = int(len(df_ext))
    df_ext["source"] = "external_test_clean"

    ext_summary: Dict[str, Any] = {
        "source_file": cfg["data"]["external_holdout_csv"],
        "raw_rows": total_raw,
        "rows_after_removing_drop_none": valid_after_drop_filter,
        "languages": {},
    }

    out_cols = ["sub_id", "english", "russian", "intent_pred", "sentiment_pred", "source"]
    for lang in ("ru", "en"):
        text_col = "russian" if lang == "ru" else "english"
        sub = df_ext.dropna(subset=[text_col]).copy()
        sub[text_col] = sub[text_col].astype(str).str.strip()
        sub = sub[sub[text_col].str.len() > 0].copy()
        sub["_norm"] = sub[text_col].map(normalize_text)
        sub["_alnum"] = sub[text_col].map(canonical_alnum_key)
        sub = sub.drop_duplicates(subset=["_alnum"], keep="first")

        tr_norm = lang_summaries[lang]["_train_norm_set"]
        tr_alnum = lang_summaries[lang]["_train_alnum_set"]
        overlap_mask = sub["_norm"].isin(tr_norm) | sub["_alnum"].isin(tr_alnum)
        n_overlap = int(overlap_mask.sum())
        clean_ext = sub[~overlap_mask].copy().reset_index(drop=True)

        assert len(set(clean_ext["_norm"]) & tr_norm) == 0
        assert len(set(clean_ext["_alnum"]) & tr_alnum) == 0

        out_path = splits_dir / f"external_holdout_{lang}.csv"
        clean_ext[out_cols].to_csv(out_path, sep="|", index=False)

        ext_summary["languages"][lang] = {
            "overlap_with_train_removed": n_overlap,
            "clean_rows": int(len(clean_ext)),
            "distribution": distribution_dict(clean_ext),
            "path": str(out_path.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(out_path),
        }
        print(
            f"[EXT-{lang.upper()}] External holdout: {len(clean_ext):,} clean rows "
            f"(removed {n_overlap} overlapping with train; 0% overlap verified)"
        )

    return ext_summary


def main():
    parser = argparse.ArgumentParser(description="Prepare leak-free 3-way defense splits (Train/Val/Test)")
    parser.add_argument(
        "--config",
        default="configs/nlu_v5_defense.json",
        help="Path to experiment config JSON",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    splits_dir = PROJECT_ROOT / cfg["data"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    summary_path = PROJECT_ROOT / cfg["data"]["summary_json"]
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NIR DEFENSE — PREPARING LEAK-FREE 3-WAY SPLITS (70% / 15% / 15%)")
    print("=" * 72)

    df_all, raw_counts = load_merged_corpus(cfg)
    print(f"Loaded merged corpus: {raw_counts}")

    lang_summaries: Dict[str, Dict[str, Any]] = {}
    for lang in ("ru", "en"):
        lang_summaries[lang] = build_language_splits(df_all, lang, cfg, splits_dir)

    ext_summary = build_external_holdout(cfg, lang_summaries, splits_dir)

    # Strip internal sets before JSON serialization
    clean_lang_summaries = {}
    for lang, d in lang_summaries.items():
        clean_lang_summaries[lang] = {k: v for k, v in d.items() if not k.startswith("_")}

    manifest = {
        "experiment_name": cfg["experiment_name"],
        "seed": cfg["primary_seed"],
        "split_ratios": cfg["data"]["split_ratios"],
        "train_balancing": cfg["data"]["train_balancing"],
        "raw_corpus_counts": raw_counts,
        "languages": clean_lang_summaries,
        "external_holdout": ext_summary,
        "reproduce_command": f"python code/prepare_defense_splits.py --config {args.config}",
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"[PASS] Leak-free splits & manifest saved to: {summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
