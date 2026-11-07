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
OUTPUT_GOLD_DS_V5 = CODE_DIR / "gold-ds-v5.csv"


def rebalance_dataset(
    gold_path: Path = INPUT_GOLD_DS,
    adversarial_path: Path = INPUT_ADVERSARIAL,
    output_path: Path = OUTPUT_GOLD_DS_V5,
    downsample_rate: float = 0.28,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Downsamples 'other' intent, merges adversarial samples, and saves gold-ds-v5."""
    print(f"Loading original dataset from: {gold_path}")
    df_orig = pd.read_csv(gold_path, sep="|", low_memory=False)
    print(f"Original dataset rows: {len(df_orig):,}")

    # Separate 'other' and minority classes
    is_other = df_orig["intent_pred"] == "other"
    df_other = df_orig[is_other].copy()
    df_minority = df_orig[~is_other].copy()

    n_keep_other = int(len(df_other) * (1.0 - downsample_rate))
    print(f"Downsampling 'other': {len(df_other):,} -> {n_keep_other:,} (reduced by {downsample_rate*100:.1f}%)")
    df_other_downsampled = df_other.sample(n=n_keep_other, random_state=random_seed)

    # Combine original kept rows
    df_rebalanced = pd.concat([df_other_downsampled, df_minority], ignore_index=True)
    print(f"Rebalanced base size: {len(df_rebalanced):,}")

    # Load adversarial hard cases
    if adversarial_path.exists():
        df_adv = pd.read_csv(adversarial_path, sep="|", low_memory=False)
        print(f"Merging {len(df_adv):,} adversarial hard cases (boosted 3x) from: {adversarial_path}")
        df_adv_boosted = pd.concat([df_adv] * 3, ignore_index=True)
        df_v5 = pd.concat([df_rebalanced, df_adv_boosted], ignore_index=True)
    else:
        print(f"Warning: adversarial file not found at {adversarial_path}, skipping merge.")
        df_v5 = df_rebalanced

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

    # Check that critical adversarial phrases are present
    key_phrases = [
        "скажи маме своей спасибо, что такого дибила родила",
        "привет, скоро буду тебя убивать",
        "hello, i'm going to kill you soon",
        "say thanks to your mom for giving birth to such an idiot"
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

