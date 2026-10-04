#!/usr/bin/env python3
"""
filter.py — Clean subs.csv from garbage rows and duplicates.

Removes:
  1. Duplicate sub_id rows (keeps first occurrence)
  2. Duplicate english text rows (case-insensitive, keeps first occurrence)
  3. [db_db] / [en_us] tag rows — internal game engine labels, not dialogue
  4. XML / kiroshi / mothertongue markup rows — raw game XML, not subtitles
  5. Rows where english is purely a [bracket] action tag with no real speech
  6. Rows where english is empty, whitespace-only, or only punctuation/digits
  7. Rows with garbled encoding in russian (high ratio of non-Cyrillic, non-ASCII chars)
  8. Rows where english contains raw template/code tokens (%s, {0}, {VAR}, <VAR>)

Output: subs_clean.csv (same format: sub_id|english|russian|sentiment|intent)
"""

import csv
import re
import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
INPUT_CSV = HERE / "subs.csv"
OUTPUT_CSV = HERE / "subs_clean.csv"

DELIMITER = "|"

# ── helper patterns ────────────────────────────────────────────────────────────

# Internal game-engine / debug tags
RE_DB_DB = re.compile(r'\[db_db\]', re.IGNORECASE)
RE_EN_US = re.compile(r'\[en_us\]', re.IGNORECASE)

# XML markup rows (kiroshi Japanese TTS, mothertongue foreign-lang, generic XML)
RE_XML_MARKUP = re.compile(r'^\s*<[a-zA-Z][\w]*\s', re.IGNORECASE)

# English is purely one or more [bracket] tags with no spoken text outside them
RE_PURE_BRACKET = re.compile(r'^\s*(\[[^\]]*\]\s*)+\s*$')

# Meaningful alphanumeric content — used to detect "empty" english after
# stripping punctuation/digits/whitespace
RE_ALPHA = re.compile(r'[A-Za-z\u0400-\u04FF]')

# Raw code/template tokens that should never appear in real dialogue
RE_CODE_TOKENS = re.compile(
    r'%[sd]'                         # printf %s %d
    r'|{\d+}'                        # {0}, {1}
    r'|\{[A-Z_]{2,}\}'              # {PLAYER_NAME}, {VARNAME}
    r'|<[A-Z_]{2,}>'                # <VAR>, <NAME>
    r'|\$[A-Z_]{2,}\$'             # $VAR$
)


def is_garbled_russian(russian: str, threshold: float = 0.25) -> bool:
    """True if the russian field has too high a ratio of exotic (non-Cyrillic,
    non-ASCII, non-punctuation) characters — a sign of broken encoding or
    raw markup / Japanese injected into the field."""
    if not russian or len(russian) < 12:
        return False
    exotic = sum(
        1 for c in russian
        if c != ' '
        and not ('\u0400' <= c <= '\u04FF')   # Cyrillic
        and not c.isascii()
        and c not in '.,!?;:—–-()[]{}<>«»""\'`'
    )
    return (exotic / len(russian)) > threshold


def should_drop(sub_id: str, english: str, russian: str) -> tuple[bool, str]:
    """Return (True, reason) if the row is garbage, else (False, '')."""

    # 1. [db_db] internal debug label
    if RE_DB_DB.search(english) or RE_DB_DB.search(russian):
        return True, "db_db_tag"

    # 2. XML / kiroshi / mothertongue markup in english
    if RE_XML_MARKUP.match(english):
        return True, "xml_markup"

    # 3. [en_us] tag in russian (signals untranslated / placeholder)
    if RE_EN_US.search(russian):
        return True, "en_us_tag"

    # 4. English is purely bracket action tags — no spoken text
    if RE_PURE_BRACKET.match(english):
        return True, "pure_bracket_tag"

    # 5. English is empty or has no alphabetic content
    stripped = english.strip()
    if not stripped or not RE_ALPHA.search(stripped):
        return True, "empty_or_no_alpha"

    # 6. Raw code / template tokens in english
    if RE_CODE_TOKENS.search(english):
        return True, "code_tokens"

    # 7. Garbled encoding in russian (Japanese chars, broken encoding)
    if is_garbled_russian(russian):
        return True, "garbled_encoding"

    return False, ""


def main() -> None:
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")

    seen_sub_ids: set[str] = set()
    seen_english: dict[str, str] = {}   # normalized_text → sub_id of first keeper

    total_rows = 0
    kept_rows = 0

    drop_reasons: dict[str, int] = {}

    with (
        open(INPUT_CSV, "r", encoding="utf-8", errors="replace", newline="") as fin,
        open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as fout,
    ):
        reader = csv.reader(fin, delimiter=DELIMITER)
        writer = csv.writer(fout, delimiter=DELIMITER, lineterminator="\n",
                            quoting=csv.QUOTE_MINIMAL)

        # header
        header = next(reader)
        writer.writerow(header)

        for row in reader:
            total_rows += 1

            if len(row) < 3:
                drop_reasons["malformed_row"] = drop_reasons.get("malformed_row", 0) + 1
                continue

            sub_id  = row[0].strip()
            english = row[1]          # keep original whitespace for output
            russian = row[2]

            # ── duplicate sub_id ──────────────────────────────────────────────
            if sub_id in seen_sub_ids:
                drop_reasons["dup_sub_id"] = drop_reasons.get("dup_sub_id", 0) + 1
                continue
            seen_sub_ids.add(sub_id)

            # ── content-based garbage filters ─────────────────────────────────
            drop, reason = should_drop(sub_id, english, russian)
            if drop:
                drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
                continue

            # ── duplicate english text (case-insensitive, collapsed whitespace) ─
            norm_en = re.sub(r'\s+', ' ', english.strip().lower())
            if norm_en in seen_english:
                drop_reasons["dup_english_text"] = drop_reasons.get("dup_english_text", 0) + 1
                continue
            seen_english[norm_en] = sub_id

            # ── keep ──────────────────────────────────────────────────────────
            writer.writerow(row)
            kept_rows += 1

    # ── report ────────────────────────────────────────────────────────────────
    dropped_total = total_rows - kept_rows
    print()
    print(f"Total input rows : {total_rows:>8,}")
    print(f"Rows kept        : {kept_rows:>8,}  ({kept_rows/total_rows*100:.1f}%)")
    print(f"Rows dropped     : {dropped_total:>8,}  ({dropped_total/total_rows*100:.1f}%)")
    print()
    print("Drop reasons:")
    for reason, count in sorted(drop_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:<25} {count:>7,}")


if __name__ == "__main__":
    main()

