#!/usr/bin/env python3
"""
NIR Data Synthesis — Rebalance Dataset and Create Gold-DS v5 (Step 1.2).

Performs:
  1. Downsamples dominant 'other' intent by 28% (retaining all rare classes: threat, trade, etc.)
  2. Merges with adversarial hard cases from data/adversarial_hard_cases.csv
  3. Verifies schema integrity, no missing values, and checks stratified train/val distribution
  4. Saves output to code/gold-ds-v5.csv (pipe-separated)

CLI Usage:
  python code/data_synthesis/rebalance_dataset.py [--verify]
"""

import sys
import re
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = PROJECT_ROOT / "code"
DATA_DIR = PROJECT_ROOT / "data"

INPUT_GOLD_DS = CODE_DIR / "gold-ds.csv"
INPUT_ADVERSARIAL = DATA_DIR / "adversarial_hard_cases.csv"
INPUT_VOICE_COLLOQUIAL = DATA_DIR / "voice_colloquial_cases.csv"
OUTPUT_GOLD_DS_V5 = CODE_DIR / "gold-ds-v5.csv"


def clean_noisy_farewell_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes known auto-labeling noise in 'farewell' where Russian 'пока' is a temporal conjunction or threat."""
    df = df.copy()
    if "rule_reason" in df.columns:
        df["rule_reason"] = df["rule_reason"].fillna("").astype(str)
    ru = df["russian"].fillna("").astype(str)
    is_farewell = df["intent_pred"] == "farewell"

    # Real explicit farewell markers that should remain farewell even if 'пока' also appears
    real_farewell_cue = re.compile(
        r"(?:увидимся|до\s+свидания|до\s+встречи|до\s+завтра|до\s+скорого|прощай|бывай|счастливо|удачи|береги\s+себя)",
        re.IGNORECASE,
    )

    # Pattern 1: aggressive expulsion/threat with 'пока' ("Вали отсюда, пока я тебя не убила")
    agg_expulsion = re.compile(
        r"(?:вали|убирайся|проваливай|сгинь|пош[её]л\s+вон|уходи|иди\s+отсюда|беги\s+давай).{0,40}\bпока\b",
        re.IGNORECASE,
    )
    mask_agg = is_farewell & ru.str.contains(agg_expulsion, regex=True) & ~ru.str.contains(real_farewell_cue, regex=True)
    n_agg = int(mask_agg.sum())
    if n_agg > 0:
        df.loc[mask_agg, "intent_pred"] = "other"
        df.loc[mask_agg, "sentiment_pred"] = "aggressive"
        df.loc[mask_agg, "rule_reason"] = "clean_noisy_farewell_agg"

    # Pattern 2: temporal conjunction 'пока' ("А пока помогаю...", "Пока не знаю...", "Пока ничего...")
    is_farewell = df["intent_pred"] == "farewell"
    conj_pat = re.compile(
        r"\b(?:а\s+пока|пока\s+(?:не|что|я|ты|он|она|мы|вы|они|тут|здесь|там|нет|ничего|можно|есть|ещ[её]|жив|жива|могу|можем|ид[её]т|работа|прогрев|отдыха|помога))\b",
        re.IGNORECASE,
    )
    mask_conj = is_farewell & ru.str.contains(conj_pat, regex=True) & ~ru.str.contains(real_farewell_cue, regex=True)
    n_conj = int(mask_conj.sum())
    if n_conj > 0:
        df.loc[mask_conj, "intent_pred"] = "other"
        df.loc[mask_conj, "rule_reason"] = "clean_noisy_farewell_conj"

    print(f"Cleaned noisy farewell labels -> aggressive relabeled: {n_agg}, 'пока'-conjunction relabeled: {n_conj}")
    return df


def rebalance_dataset(
    gold_path: Path = INPUT_GOLD_DS,
    adversarial_path: Path = INPUT_ADVERSARIAL,
    voice_colloquial_path: Path = INPUT_VOICE_COLLOQUIAL,
    output_path: Path = OUTPUT_GOLD_DS_V5,
    downsample_rate: float = 0.28,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Cleans noisy labels, downsamples 'other', merges adversarial + colloquial voice samples, and saves gold-ds-v5."""
    print(f"Loading original dataset from: {gold_path}")
    df_orig = pd.read_csv(gold_path, sep="|", low_memory=False)
    print(f"Original dataset rows: {len(df_orig):,}")

    # 1. Fix noisy auto-labels in source dataset before splitting/downsampling
    df_orig = clean_noisy_farewell_labels(df_orig)

    # 2. Separate 'other' and minority classes
    is_other = df_orig["intent_pred"] == "other"
    df_other = df_orig[is_other].copy()
    df_minority = df_orig[~is_other].copy()

    n_keep_other = int(len(df_other) * (1.0 - downsample_rate))
    print(f"Downsampling 'other': {len(df_other):,} -> {n_keep_other:,} (reduced by {downsample_rate*100:.1f}%)")
    df_other_downsampled = df_other.sample(n=n_keep_other, random_state=random_seed)

    # Combine original kept rows
    df_rebalanced = pd.concat([df_other_downsampled, df_minority], ignore_index=True)
    print(f"Rebalanced base size: {len(df_rebalanced):,}")

    parts = [df_rebalanced]

    # 3. Merge adversarial hard cases (boosted 3x)
    if adversarial_path.exists():
        df_adv = pd.read_csv(adversarial_path, sep="|", low_memory=False)
        print(f"Merging {len(df_adv):,} adversarial hard cases (boosted 3x) from: {adversarial_path}")
        parts.append(pd.concat([df_adv] * 3, ignore_index=True))
    else:
        print(f"Warning: adversarial file not found at {adversarial_path}, skipping merge.")

    # 4. Merge colloquial live-voice cases (boosted 4x so short spoken phrases dominate noise)
    if voice_colloquial_path.exists():
        df_voice = pd.read_csv(voice_colloquial_path, sep="|", low_memory=False)
        print(f"Merging {len(df_voice):,} colloquial voice cases (boosted 4x) from: {voice_colloquial_path}")
        parts.append(pd.concat([df_voice] * 4, ignore_index=True))
    else:
        print(f"Warning: voice colloquial file not found at {voice_colloquial_path}, skipping merge.")

    df_v5 = pd.concat(parts, ignore_index=True)

    # Drop any nulls in essential text and label columns
    df_v5 = df_v5.dropna(subset=["russian", "english", "intent_pred", "sentiment_pred"]).copy()
    df_v5 = df_v5.reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_v5.to_csv(output_path, sep="|", index=False)
    print(f"Saved Gold Dataset v5 to: {output_path} ({len(df_v5):,} rows)")
    return df_v5


def verify_dataset(v5_path: Path = OUTPUT_GOLD_DS_V5):
    """Verifies dataset distribution, stratification, and integrity."""
    print(f"\n{'='*65}\n[VERIFICATION] Verifying Gold-DS v5 at: {v5_path}\n{'='*65}")
    df = pd.read_csv(v5_path, sep="|", low_memory=False)
    print(f"Total rows: {len(df):,}")

    print("\nIntent Class Distribution:")
    intent_counts = df["intent_pred"].value_counts()
    for name, cnt in intent_counts.items():
        pct = (cnt / len(df)) * 100
        print(f"  {name:<12}: {cnt:>6,} ({pct:>5.1f}%)")

    print("\nSentiment Class Distribution:")
    sent_counts = df["sentiment_pred"].value_counts()
    for name, cnt in sent_counts.items():
        pct = (cnt / len(df)) * 100
        print(f"  {name:<12}: {cnt:>6,} ({pct:>5.1f}%)")

    # Stratified split test
    strat = df["intent_pred"]
    tr, va = train_test_split(df, test_size=0.2, random_state=42, stratify=strat)
    print(f"\nStratified 80/20 Split -> Train: {len(tr):,} | Val: {len(va):,}")

    # Check that critical adversarial + colloquial voice phrases are present
    key_phrases = [
        "скажи маме своей спасибо, что такого дибила родила",
        "привет, скоро буду тебя убивать",
        "hello, i'm going to kill you soon",
        "say thanks to your mom for giving birth to such an idiot",
        "Ну давай пока!",
        "Куда побежал? Иди сюда ко мне.",
        "Отдавай кошелёк!",
    ]
    print("\nChecking Presence of Critical Stress Trap Phrases:")
    for phrase in key_phrases:
        found_ru = (df["russian"].str.contains(phrase, regex=False, na=False)).any()
        found_en = (df["english"].str.contains(phrase, regex=False, na=False)).any()
        status = "FOUND" if (found_ru or found_en) else "MISSING!"
        print(f"  [{status}] {phrase}")
        assert found_ru or found_en, f"Missing critical phrase: {phrase}"

    print(f"\n[PASS] Gold-DS v5 verification successful!")


def main():
    parser = argparse.ArgumentParser(description="Rebalance dataset and create gold-ds-v5.csv")
    parser.add_argument("--verify", action="store_true", help="Run verification checks")
    parser.add_argument("--downsample-rate", type=float, default=0.28, help="Fraction to downsample 'other' class")
    args = parser.parse_args()

    rebalance_dataset(downsample_rate=args.downsample_rate)
    if args.verify or True:
        verify_dataset()


if __name__ == "__main__":
    main()

