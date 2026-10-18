"""Общий код: метки, правила для очевидного drop, модель, токенизация, предсказание."""
import os
import re
from pathlib import Path

_HF_CACHE = Path(__file__).parent.parent.parent / ".hf_cache"
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
if (_HF_CACHE / "hub" / "models--xlm-roberta-base").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

SEP = "|"
INTENTS = ["drop", "farewell", "gratitude", "greeting", "lore", "other", "quest", "threat", "trade"]
SENTS = ["friendly", "aggressive", "neutral"]
I2ID = {k: i for i, k in enumerate(INTENTS)}
S2ID = {k: i for i, k in enumerate(SENTS)}
MODEL_NAME = "xlm-roberta-base"
MAX_LEN = 128


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()


def empty_cache(device=DEVICE):
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def read(path):
    return pd.read_csv(path, sep=SEP, keep_default_na=False,
                       dtype={"sub_id": str, "english": str, "russian": str})


def clean_text(df):
    for c in ("english", "russian"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    return df


def encode(df):
    df["intent_id"] = df["intent"].map(I2ID)
    df["sent_id"] = df["sentiment"].map(S2ID).fillna(-100).astype(int)
    return df


_MARKS = re.compile(r"\[[^\]]*\]|<[^>]*>|\([^)]*\)|\*[^*]*\*")
_SERV = r"(?i)please ignore|placeholder|do not translate|\bTBD\b"
_LID = None


def residual(s):
    s = _MARKS.sub(" ", str(s))
    return re.sub(r"\s+", " ", s).strip(" .,!?…-—–\"'«»")

_LID_PATH = Path(__file__).parent / "lid.176.bin"
_LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
def _lid(path=_LID_PATH):
    global _LID
    if _LID is None:
        if not os.path.exists(path):
            import urllib.request
            print(f"Скачиваю {path.name} из {_LID_URL}...")
            urllib.request.urlretrieve(_LID_URL, str(path))
        import fasttext
        _LID = fasttext.load_model(str(path))
    return _LID


def detect(s, min_words=3):
    lid = _lid()
    if lid is None:
        return "na", 0.0
    t = re.sub(r"\s+", " ", _MARKS.sub(" ", str(s))).strip()
    if len(t.split()) < min_words:
        return "und", 0.0
    p, l = lid.f.predict(t, 1, 0.0, "strict")[0]
    return l.replace("__label__", ""), float(p)


def add_rules(df):
    """Добавляет rule_drop / rule_reason. Нужен lid.176.bin рядом для правила 'foreign'."""
    en, ru = df["english"], df["russian"]
    r_marks = (en.map(residual) == "") | (ru.map(residual) == "")
    r_tag = en.str.contains(r"^\s*\[[a-z]{2}_[A-Za-z]{2}\]", regex=True)
    r_serv = en.str.contains(_SERV, regex=True) | ru.str.contains(_SERV, regex=True)
    r_for = pd.Series(False, index=df.index)
    df["lang_en"] = "na"
    det = en.map(detect)
    df["lang_en"] = det.map(lambda x: x[0])
    r_for = det.map(lambda x: x[0] not in ("en", "und", "na") and x[1] > 0.8)
    reason = np.select([r_marks, r_tag, r_serv, r_for],
                       ["only_marks", "lang_tag", "service", "foreign"], default="")
    df["rule_reason"] = reason
    df["rule_drop"] = reason != ""
    return df


class MT(nn.Module):
    """Один энкодер, две головы: intent (9) и sentiment (3)."""

    def __init__(self, name=MODEL_NAME, pretrained=True):
        super().__init__()
        if pretrained:
            self.enc = AutoModel.from_pretrained(name)
        else:
            self.enc = AutoModel.from_config(AutoConfig.from_pretrained(name))
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.h_int = nn.Linear(h, len(INTENTS))
        self.h_sent = nn.Linear(h, len(SENTS))

    def forward(self, input_ids, attention_mask):
        x = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        x = (x * m).sum(1) / m.sum(1).clamp(min=1)
        x = self.drop(x)
        return self.h_int(x), self.h_sent(x)


def tokenize(tok, df):
    """Пара 'english </s></s> russian'."""
    enc = tok(list(df["english"]), list(df["russian"]), truncation=True, max_length=MAX_LEN)
    return enc["input_ids"]


def collate(batch, pad_id):
    L = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b[0])] = torch.tensor(b[0])
        att[i, :len(b[0])] = 1
    yi = torch.tensor([b[1] for b in batch], dtype=torch.long)
    ys = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return ids, att, yi, ys


@torch.no_grad()
def predict(model, ids_list, pad_id, bs=256, device=DEVICE):
    model.eval()
    order = np.argsort([len(x) for x in ids_list])
    Pi = np.zeros((len(ids_list), len(INTENTS)), np.float32)
    Ps = np.zeros((len(ids_list), len(SENTS)), np.float32)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        ids, att, _, _ = collate([(ids_list[i], 0, 0) for i in idx], pad_id)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            li, ls = model(ids.to(device), att.to(device))
        Pi[idx] = torch.softmax(li.float(), -1).cpu().numpy()
        Ps[idx] = torch.softmax(ls.float(), -1).cpu().numpy()
    return Pi, Ps