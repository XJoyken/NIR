#!/usr/bin/env python3
"""
NIR Dialogue Classification — Interactive and CLI Inference Tool.

Supports loading model checkpoints by language (--lang ru|en) and version (--version 1, 2, latest),
defaulting to the latest available Russian version in code/model-versions/.

Usage:
  # Interactive mode with latest Russian model (default):
  python nir-classification.py

  # Interactive mode with English model:
  python nir-classification.py --lang en
  python nir-classification.py en 2

  # Single phrase classification (non-interactive):
  python nir-classification.py --phrase "Куда делся лорд?"
  python nir-classification.py en "How much does this sword cost?" --version 2

  # List all available model versions and language support:
  python nir-classification.py --list-versions

  # Run built-in demo phrases:
  python nir-classification.py --demo
  python nir-classification.py --lang en --demo
"""

import sys
import re
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import torch
import torch.nn.functional as F

# Ensure safe UTF-8 / replacement stream handling on Windows
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# Ensure current script directory is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model_def import MultiHeadTextModel
from version_utils import (
    list_available_versions,
    get_latest_version,
    resolve_model_paths,
    load_model_and_meta,
    get_model_versions_dir,
    normalize_lang,
)


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase word tokens."""
    return re.findall(r"\w+", str(text).lower())


def predict_phrase(
    phrase: str,
    model: Any,
    vocab: Dict[str, int],
    id2intent: Dict[int, str],
    id2sent: Dict[int, str],
    device: str,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Predicts intent and sentiment for a single phrase across word, BPE, and transformer models.

    Returns a dictionary containing:
        phrase, tokens, oov_tokens,
        intent, intent_prob, top_intents,
        sentiment, sent_prob, top_sentiments
    """
    tok_type = getattr(model, "_tokenizer_type", "word")
    tok_obj = getattr(model, "_tokenizer_obj", None)
    max_length = int(getattr(model, "_max_length", 64) or 64)
    normalized_text = str(phrase).strip()
    raw_tokens: List[str] = []
    attn_mask: List[int] = []

    t_start = time.perf_counter()
    model.eval()
    if tok_type == "transformer" and tok_obj is not None:
        phrase_str = str(phrase)
        try:
            if getattr(tok_obj, "normalizer", None) is not None:
                normalized_text = tok_obj.normalizer.normalize_str(phrase_str)
        except Exception:
            normalized_text = phrase_str.strip().lower()
        enc = tok_obj.encode(phrase_str)
        token_ids = list(enc.ids) if enc.ids else [getattr(model, "_unk_token_id", 100)]
        attn_mask = list(enc.attention_mask) if enc.attention_mask else [1] * len(token_ids)
        raw_tokens = list(enc.tokens) if enc.tokens else ["[UNK]"]
        offsets = getattr(enc, "offsets", None) or [(0, 0)] * len(raw_tokens)
        unk_id = getattr(model, "_unk_token_id", 100)
        special_set = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}
        tokens = [t for t in raw_tokens if t not in special_set] or ["[UNK]"]
        oov_tokens = []
        for t, tid, (s_off, e_off) in zip(raw_tokens, token_ids, offsets):
            if tid == unk_id:
                span = phrase_str[s_off:e_off].strip() if (0 <= s_off < e_off <= len(phrase_str)) else ""
                oov_tokens.append(span if span else t)

        x = torch.tensor([token_ids], dtype=torch.long, device=device)
        m_tensor = torch.tensor([attn_mask], dtype=torch.long, device=device)
        with torch.no_grad():
            intent_logits, sent_logits = model(x, m_tensor)
            intent_probs = F.softmax(intent_logits, dim=-1)[0].cpu()
            sent_probs = F.softmax(sent_logits, dim=-1)[0].cpu()
    elif tok_type == "bpe" and tok_obj is not None:
        clean_words = re.findall(r"\w+", str(phrase).lower())
        clean_text = " ".join(clean_words)
        normalized_text = clean_text
        if clean_text:
            enc = tok_obj.encode(clean_text)
            tokens = list(enc.tokens) if enc.tokens else ["<unk>"]
            token_ids = list(enc.ids) if enc.ids else [1]
        else:
            tokens = ["<unk>"]
            token_ids = [1]
        raw_tokens = list(tokens)
        attn_mask = [1] * len(token_ids)
        oov_tokens = [t for t, tid in zip(tokens, token_ids) if tid == 1]

        x = torch.tensor([token_ids], dtype=torch.long)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long)
        if x.size(1) < 4:
            x = F.pad(x, (0, 4 - x.size(1)), value=0)
        x = x.to(device)
        with torch.no_grad():
            intent_logits, sent_logits = model(x, lengths)
            intent_probs = F.softmax(intent_logits, dim=-1)[0].cpu()
            sent_probs = F.softmax(sent_logits, dim=-1)[0].cpu()
    else:
        tokens = tokenize(phrase)
        normalized_text = " ".join(tokens)
        if not tokens:
            tokens = ["<unk>"]

        oov_tokens = [w for w in tokens if w not in vocab]
        token_ids = [vocab.get(w, 1) for w in tokens]  # 1 is <unk>
        raw_tokens = list(tokens)
        attn_mask = [1] * len(token_ids)

        x = torch.tensor([token_ids], dtype=torch.long)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long)

        # Pad to length 4 if shorter (matches training collation requirement)
        if x.size(1) < 4:
            x = F.pad(x, (0, 4 - x.size(1)), value=0)

        x = x.to(device)
        with torch.no_grad():
            intent_logits, sent_logits = model(x, lengths)
            intent_probs = F.softmax(intent_logits, dim=-1)[0].cpu()
            sent_probs = F.softmax(sent_logits, dim=-1)[0].cpu()

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    # Top predictions
    k_intent = min(top_k, len(intent_probs))
    top_i_vals, top_i_idx = intent_probs.topk(k_intent)
    top_intents = [
        (id2intent[idx.item()], top_i_vals[i].item())
        for i, idx in enumerate(top_i_idx)
    ]

    k_sent = min(top_k, len(sent_probs))
    top_s_vals, top_s_idx = sent_probs.topk(k_sent)
    top_sentiments = [
        (id2sent[idx.item()], top_s_vals[i].item())
        for i, idx in enumerate(top_s_idx)
    ]

    intent_margin = (top_intents[0][1] - top_intents[1][1]) if len(top_intents) > 1 else 1.0
    top1_i, top1_p = top_intents[0]
    top1_s, top1_sp = top_sentiments[0]
    sent_override = (top1_s == "aggressive" and top1_sp >= 0.75 and (top1_i in ("other", "threat") or top1_p >= 0.40))
    tier2_pass = (top1_p >= 0.75 and intent_margin >= 0.45) or sent_override
    gate_status = "VALID (Sentiment-Aware Override)" if (sent_override and not (top1_p >= 0.75 and intent_margin >= 0.45)) else ("VALID" if tier2_pass else "DROP (Low Confidence/Margin)")

    return {
        "phrase": phrase,
        "normalized_text": normalized_text,
        "tokens": tokens,
        "raw_tokens": raw_tokens,
        "token_ids": token_ids,
        "attention_mask": attn_mask,
        "seq_len": len(token_ids),
        "max_length": max_length,
        "oov_tokens": oov_tokens,
        "intent": top_intents[0][0],
        "intent_prob": top_intents[0][1],
        "intent_margin": intent_margin,
        "top_intents": top_intents,
        "sentiment": top_sentiments[0][0],
        "sentiment_prob": top_sentiments[0][1],
        "top_sentiments": top_sentiments,
        "gate_status": gate_status,
        "latency_ms": round(latency_ms, 2),
    }


def format_prediction_result(result: Dict[str, Any], explain: bool = False) -> str:
    """Formats prediction output into human-readable string (with optional Section 2.6 inspection trace)."""
    if explain:
        lines = [
            f"[1] Raw Input        : \"{result['phrase']}\"",
            f"[2] Normalized Text  : \"{result.get('normalized_text', result['phrase'])}\"",
            f"[3] WordPiece Tokens : {result.get('raw_tokens', result['tokens'])} (len={result.get('seq_len', len(result['tokens']))}/{result.get('max_length', 64)})",
            f"[4] input_ids        : {result.get('token_ids', [])}",
            f"[5] attention_mask   : {result.get('attention_mask', [])}",
            f"[6] Intent (Top-3)   : " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_intents"]),
            f"    -> Selected      : {result['intent']} (conf={result['intent_prob']*100:.1f}%, margin={result.get('intent_margin', 0.0)*100:.1f}%)",
            f"[7] Sentiment (Top-3): " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_sentiments"]),
            f"    -> Selected      : {result['sentiment']} (conf={result['sentiment_prob']*100:.1f}%)",
            f"[8] Tier-2 Gate      : {result.get('gate_status', 'VALID')}",
            f"[9] Latency          : {result.get('latency_ms', 0.0):.2f} ms",
        ]
        if result["oov_tokens"]:
            lines.append(f"    OOV Tokens (<unk>): {result['oov_tokens']}")
        return "\n".join(lines)

    lines = [
        f"Phrase: \"{result['phrase']}\"",
        f"  Intent    : {result['intent']:<12s} ({result['intent_prob']*100:5.1f}%)",
        f"  Sentiment : {result['sentiment']:<12s} ({result['sentiment_prob']*100:5.1f}%)",
        "  Top Intents    : " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_intents"]),
        "  Top Sentiments : " + " | ".join(f"{name} ({p*100:.1f}%)" for name, p in result["top_sentiments"]),
    ]
    if result["oov_tokens"]:
        lines.append(f"  OOV Tokens (<unk>): {result['oov_tokens']}")
    return "\n".join(lines)


def run_interactive_repl(
    model: MultiHeadTextModel,
    meta: Dict[str, Any],
    version_name: str,
    lang: str,
    device: str,
    top_k: int = 3,
    explain: bool = False,
):
    """Runs interactive console loop for testing phrases with in-REPL version & language switching."""
    vocab = meta["vocab"]
    intent2id = meta["intent2id"]
    sent2id = meta["sent2id"]
    id2intent = {i: n for n, i in intent2id.items()}
    id2sent = {i: n for n, i in sent2id.items()}
    active_lang = lang.lower()
    explain_mode = bool(explain)

    print("\n" + "=" * 65)
    print("NIR Dialogue Classification - Interactive Testing Console")
    print("=" * 65)
    print(f"  Active Version  : {version_name}")
    print(f"  Active Language : {active_lang.upper()}")
    print(f"  Vocabulary Size : {len(vocab):,} tokens")
    print(f"  Intent Classes  : {len(intent2id)} ({', '.join(sorted(intent2id.keys()))})")
    print(f"  Sentiment Head  : {len(sent2id)} ({', '.join(sorted(sent2id.keys()))})")
    print(f"  Inference Device: {device}")
    print(f"  Explain Mode    : {'ON (tokens/IDs/mask/gate)' if explain_mode else 'OFF'}")
    print("-" * 65)
    print("Commands:")
    print("  Type any dialogue phrase and press Enter to classify.")
    print("  :v <num>        - Switch model version (e.g. ':v 1', ':v 2')")
    print("  :lang <ru|en>   - Switch language model (e.g. ':lang en', ':l ru')")
    print("  :explain [on|off] - Toggle tokenization/IDs/mask inspection mode")
    print("  :list           - Show installed model versions and language support")
    print("  :info           - Show active model details")
    print("  'q' or 'exit'   - Exit console")
    print("=" * 65 + "\n")

    while True:
        try:
            phrase = input(f"[{active_lang.upper()}:{version_name}] Phrase > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not phrase:
            continue

        if phrase.lower() in ("q", "quit", "exit", "exit()", "stop", ":q", "выход", "конец"):
            print("Exiting.")
            break

        # In-REPL command: list versions
        if phrase.lower() in (":list", ":versions", ":ls", ":vlist"):
            vdir = get_model_versions_dir()
            all_vers = list_available_versions(only_valid=False)
            latest_ru = get_latest_version(lang="ru") if list_available_versions(only_valid=True, lang="ru") else "none"
            latest_en = get_latest_version(lang="en") if list_available_versions(only_valid=True, lang="en") else "none"
            print("\nAvailable model versions:")
            for v in all_vers:
                v_str = f"v{v}"
                v_entry = vdir / v_str
                has_ru = (v_entry / "nir_model_ru.pt").exists() or (v_entry / "npc_model.pt").exists()
                has_en = (v_entry / "nir_model_en.pt").exists()
                langs_str = []
                if has_ru:
                    langs_str.append("RU" + (" [latest]" if v_str == latest_ru else ""))
                if has_en:
                    langs_str.append("EN" + (" [latest]" if v_str == latest_en else ""))
                status = ", ".join(langs_str) if langs_str else "incomplete"
                current = "  <-- [ACTIVE]" if v_str == version_name else ""
                print(f"  - {v_str}: [{status}]{current}")
            print()
            continue

        # In-REPL command: info
        if phrase.lower() in (":info", ":status"):
            print(f"\nModel Information:")
            print(f"  Version: {version_name} | Language: {active_lang.upper()} | Vocab: {len(vocab):,} | Device: {device}")
            print(f"  Intents: {list(intent2id.keys())}")
            print(f"  Sentiments: {list(sent2id.keys())}\n")
            continue

        # In-REPL command: help
        if phrase.lower() in (":help", ":h", "?"):
            print("\nInteractive Commands:")
            print("  :v <num>     - Switch active model version (e.g. :v 1, :v 2, :v1)")
            print("  :lang <ru|en>- Switch language model (e.g. :lang en, :l ru, :len)")
            print("  :list        - Show all installed model versions and supported languages")
            print("  :info        - Show info about current active model")
            print("  q / exit     - Exit console\n")
            continue

        # In-REPL command: switch or query version
        m_ver = re.match(r"^:v(?:ersion)?(?:\s*[:=]\s*|\s+)?(\S*)$", phrase, re.IGNORECASE)
        if m_ver and (phrase.startswith(":v ") or phrase.startswith(":version ") or re.match(r"^:v(?:ersion)?(?:\d+|[:=]|$)", phrase, re.IGNORECASE)):
            target = m_ver.group(1).strip()
            if not target:
                print(f"[INFO] Active model version is '{version_name}' ({active_lang.upper()}). Usage: ':v <num>' (e.g. :v 1, :v 2, :v1)\n")
                continue
            try:
                new_model, new_meta, new_ver = load_model_and_meta(target, lang=active_lang, device=device)
                model, meta, version_name = new_model, new_meta, new_ver
                vocab = meta["vocab"]
                intent2id = meta["intent2id"]
                sent2id = meta["sent2id"]
                id2intent = {i: n for n, i in intent2id.items()}
                id2sent = {i: n for n, i in sent2id.items()}
                print(f"[SWITCH] Switched active model to version: {version_name} ({active_lang.upper()}, Vocab: {len(vocab):,})\n")
            except Exception as err:
                print(f"[ERROR] Could not switch version: {err}\n")
            continue

        # In-REPL command: switch or query language
        m_lang = None
        if phrase.lower().startswith(":lang") or phrase.lower().startswith(":l"):
            m_lang_full = re.match(r"^:lang(?:\s*[:=]\s*|\s+)?(\S*)$", phrase, re.IGNORECASE)
            m_l_short = re.match(r"^:l(?:\s*[:=]\s*|\s+)(\S+)$", phrase, re.IGNORECASE)
            m_l_concat = re.match(r"^:l(en|ru|english|russian|eng|rus)$", phrase, re.IGNORECASE)
            m_l_query = re.match(r"^:l$", phrase, re.IGNORECASE)

            if m_lang_full:
                m_lang = m_lang_full.group(1).strip()
            elif m_l_short:
                m_lang = m_l_short.group(1).strip()
            elif m_l_concat:
                m_lang = m_l_concat.group(1).strip()
            elif m_l_query:
                m_lang = ""

        if m_lang is not None:
            if not m_lang:
                print(f"[INFO] Active language is '{active_lang.upper()}'. Usage: ':lang <ru|en>' (e.g. ':lang en', ':l ru', ':len')\n")
                continue
            try:
                target_lang = normalize_lang(m_lang)
            except ValueError:
                print(f"[ERROR] Unsupported language '{m_lang}'. Choose 'ru' or 'en'.\n")
                continue

            try:
                new_model, new_meta, new_ver = load_model_and_meta(version_name, lang=target_lang, device=device)
                model, meta, version_name, active_lang = new_model, new_meta, new_ver, target_lang
                vocab = meta["vocab"]
                intent2id = meta["intent2id"]
                sent2id = meta["sent2id"]
                id2intent = {i: n for n, i in intent2id.items()}
                id2sent = {i: n for n, i in sent2id.items()}
                print(f"[SWITCH] Switched active language to: {active_lang.upper()} (Version: {version_name}, Vocab: {len(vocab):,})\n")
            except Exception as err:
                print(f"[ERROR] Could not switch language: {err}\n")
            continue

        # In-REPL command: toggle explain / inspection mode
        if phrase.lower().startswith(":explain"):
            parts = phrase.lower().split()
            if len(parts) == 1:
                explain_mode = not explain_mode
            elif parts[1] in ("on", "1", "true", "yes"):
                explain_mode = True
            elif parts[1] in ("off", "0", "false", "no"):
                explain_mode = False
            print(f"[INFO] Pipeline inspection mode (--explain): {'ON' if explain_mode else 'OFF'}\n")
            continue

        try:
            res = predict_phrase(phrase, model, vocab, id2intent, id2sent, device, top_k)
            print("-" * 65)
            print(format_prediction_result(res, explain=explain_mode))
            print("-" * 65 + "\n")
        except Exception as e:
            print(f"[ERROR] Inference failed: {e}\n")


def run_demo(
    model: MultiHeadTextModel,
    meta: Dict[str, Any],
    version_name: str,
    lang: str,
    device: str,
    top_k: int = 3,
    explain: bool = False,
):
    """Runs prediction on representative demo phrases for the chosen language."""
    vocab = meta["vocab"]
    id2intent = {i: n for n, i in meta["intent2id"].items()}
    id2sent = {i: n for n, i in meta["sent2id"].items()}

    ru_demo = [
        "Привет, путник! Как дела?",
        "Куда делся верховный лорд?",
        "Сколько стоит этот заколдованный меч?",
        "Отдай кошелек или я перережу тебе глотку!",
        "Спасибо за помощь в шахте, ты спас нас.",
        "Мне нужно найти пропавший свиток.",
        "До встречи в трактире завтра утром.",
        "Кажется, сегодня собирается дождь.",
        "Тебе нужно ограбить ювелирку в городе.",
    ]

    en_demo = [
        "Hello traveler! How are you doing?",
        "Where did the high lord disappear to?",
        "How much does this enchanted sword cost?",
        "Give me your purse or I'll slit your throat!",
        "Thank you for helping in the mine, you saved us.",
        "I need to find the missing ancient scroll.",
        "See you in the tavern tomorrow morning.",
        "It looks like rain today.",
        "You need to rob the jewelry store in the city.",
    ]

    phrases = en_demo if lang.lower() == "en" else ru_demo

    print("\n" + "=" * 65)
    print(f"Running NIR Dialogue Classification Demo (Version: {version_name}, Lang: {lang.upper()})")
    print("=" * 65 + "\n")

    for p in phrases:
        res = predict_phrase(p, model, vocab, id2intent, id2sent, device, top_k)
        print(format_prediction_result(res, explain=explain))
        print("-" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="NIR Dialogue Classification Testing & REPL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "pos_args",
        nargs="*",
        default=[],
        help="Optional positional language ('ru', 'en'), version ('1', '2', 'v2', 'latest') and/or phrase to classify.",
    )
    parser.add_argument(
        "-l", "--lang",
        dest="lang",
        default=None,
        choices=["ru", "en", "russian", "english", "rus", "eng"],
        help="Language model to load ('ru' or 'en'). Default is 'ru'.",
    )
    parser.add_argument(
        "-v", "--version",
        dest="version",
        default=None,
        help="Model version to load (e.g. 1, 2, v1, v2, latest). Defaults to latest version.",
    )
    parser.add_argument(
        "-p", "--phrase", "--text",
        dest="phrase",
        default=None,
        help="Single phrase to classify (non-interactive mode).",
    )
    parser.add_argument(
        "-k", "--top",
        dest="top_k",
        type=int,
        default=3,
        help="Number of top classes to display.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run predefined test phrases.",
    )
    parser.add_argument(
        "--list-versions",
        action="store_true",
        help="List all available model versions and exit.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show full NLP pipeline inspection trace (normalized text, WordPiece tokens, input_ids, attention_mask, margin, gate, latency).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device ('cpu', 'cuda', 'mps', etc.). Defaults to cuda/mps if available.",
    )

    args = parser.parse_args()

    if args.list_versions:
        vdir = get_model_versions_dir()
        all_vers = list_available_versions(only_valid=False)
        latest_ru = get_latest_version(lang="ru") if list_available_versions(only_valid=True, lang="ru") else "none"
        latest_en = get_latest_version(lang="en") if list_available_versions(only_valid=True, lang="en") else "none"
        print("Available model versions:")
        if not all_vers:
            print("  (none found)")
        for v in all_vers:
            v_str = f"v{v}"
            v_entry = vdir / v_str
            has_ru = (v_entry / "nir_model_ru.pt").exists() or (v_entry / "npc_model.pt").exists()
            has_en = (v_entry / "nir_model_en.pt").exists()
            status_parts = []
            if has_ru:
                status_parts.append("RU" + (" [latest]" if v_str == latest_ru else ""))
            if has_en:
                status_parts.append("EN" + (" [latest]" if v_str == latest_en else ""))
            status = ", ".join(status_parts) if status_parts else "incomplete"
            print(f"  - {v_str}: [{status}]")
        return

    phrase = args.phrase
    version = args.version
    lang = args.lang

    # Intelligently parse positional arguments
    # Combinations:
    #   nir-classification.py en
    #   nir-classification.py 1
    #   nir-classification.py en 2
    #   nir-classification.py 2 en
    #   nir-classification.py "Привет"
    #   nir-classification.py en "Hello"
    #   nir-classification.py 1 "Привет"
    #   nir-classification.py en 2 "Hello"
    if args.pos_args:
        remaining_tokens = []
        for token in args.pos_args:
            t = token.strip()
            t_low = t.lower()
            if t_low in ("ru", "russian", "rus") and (lang is None):
                lang = "ru"
            elif t_low in ("en", "english", "eng") and (lang is None):
                lang = "en"
            elif version is None and (
                re.match(r"^(?:version\s*|v)?\d+$", t, re.IGNORECASE)
                or t_low in ("latest", "default")
                or (t_low.startswith("v") and re.match(r"^v\d+$", t_low, re.IGNORECASE))
            ):
                version = t
            else:
                remaining_tokens.append(t)

        if remaining_tokens and phrase is None:
            phrase = " ".join(remaining_tokens)

    # Normalize lang (default is 'ru')
    lang = normalize_lang(lang or "ru")

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"

    try:
        model, meta, ver_name = load_model_and_meta(version, lang=lang, device=device)
    except FileNotFoundError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Loaded model version: {ver_name} ({lang.upper()}) on {device}")

    if args.demo:
        run_demo(model, meta, ver_name, lang, device, top_k=args.top_k, explain=args.explain)
    elif phrase is not None:
        id2intent = {i: n for n, i in meta["intent2id"].items()}
        id2sent = {i: n for n, i in meta["sent2id"].items()}
        res = predict_phrase(
            phrase, model, meta["vocab"], id2intent, id2sent, device, top_k=args.top_k
        )
        print(format_prediction_result(res, explain=args.explain))
    else:
        run_interactive_repl(model, meta, ver_name, lang, device, top_k=args.top_k, explain=args.explain)


if __name__ == "__main__":
    main()
