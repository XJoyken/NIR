"""
sample.py — Randomly sample N rows from subs_clean.csv.

Output: subs_sample.csv (same format: sub_id|english|russian|sentiment|intent)
"""

import csv
import random
from pathlib import Path

HERE        = Path(__file__).parent
INPUT_CSV   = HERE / "subs_clean.csv"
OUTPUT_CSV  = HERE / "subs_sample.csv"
SAMPLE_SIZE = 6001
SEED        = 42
DELIMITER   = "|"


def main() -> None:
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")

    with open(INPUT_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=DELIMITER)
        header = next(reader)
        rows = list(reader)

    total = len(rows)
    print(f"Total rows in input: {total:,}")

    if SAMPLE_SIZE > total:
        raise ValueError(f"SAMPLE_SIZE ({SAMPLE_SIZE}) > total rows ({total})")

    random.seed(SEED)
    sample = random.sample(rows, SAMPLE_SIZE)

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=DELIMITER, lineterminator="\n",
                            quoting=csv.QUOTE_MINIMAL)
        writer.writerow(header)
        writer.writerows(sample)

    print(f"Sampled : {SAMPLE_SIZE:,} rows -> {OUTPUT_CSV.name}")


if __name__ == "__main__":
    main()
