import os, re, copy, time, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import compress_fasttext
from gensim.models import FastText

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from version_utils import get_next_version, normalize_version, save_model_version

def main(version="auto", csv_path=None, epochs=10, subset=None, skip_grid=False):
    if version is None or str(version).strip().lower() in ("auto", "next", ""):
        version = get_next_version()
    else:
        version = normalize_version(version)

    if csv_path is None:
        csv_path = SCRIPT_DIR / "gold-ds.csv"
    else:
        csv_path = Path(csv_path)
        if not csv_path.exists() and (SCRIPT_DIR / csv_path.name).exists():
            csv_path = SCRIPT_DIR / csv_path.name

    SEP = "|"
    TEXT_COL = "russian"
    FT_PATH = SCRIPT_DIR / "geowac_small.bin"
    if not FT_PATH.exists():
        FT_PATH = Path("geowac_small.bin")
    if not FT_PATH.exists():
        print(f"Downloading FastText model to {FT_PATH}...")
        import urllib.request
        FT_URL = "https://github.com/avidale/compress-fasttext/releases/download/gensim-4-draft/geowac_tokens_sg_300_5_2020-100K-20K-100.bin"
        urllib.request.urlretrieve(FT_URL, str(FT_PATH))

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"=== Starting NIR Classification Training ({version}) on {device} ===")
    print(f"Loading dataset: {csv_path}")

    df = pd.read_csv(csv_path, sep=SEP, low_memory=False)
    df = df.dropna(subset=[TEXT_COL, "intent_pred", "sentiment_pred"]).reset_index(drop=True)
    if subset is not None and subset < len(df):
        print(f"Subsetting dataset to {subset:,} rows for fast verification run")
        df = df.sample(subset, random_state=42).reset_index(drop=True)

    intent2id = {n: i for i, n in enumerate(sorted(df.intent_pred.unique()))}
    sent2id   = {n: i for i, n in enumerate(sorted(df.sentiment_pred.unique()))}
    id2intent = {i: n for n, i in intent2id.items()}
    id2sent   = {i: n for n, i in sent2id.items()}

    print(f"Dataset total rows: {len(df)}")
    print(f"Intent classes ({len(intent2id)}): {intent2id}")
    print(f"Sentiment classes ({len(sent2id)}): {sent2id}")

    strat = df.intent_pred if df.intent_pred.value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=strat)
    print(f"Split sizes -> Train: {len(train_df)} | Val: {len(val_df)}")

    print("\n--- Intent distribution in dataset ---")
    print(df.intent_pred.value_counts())
    print("\n--- Sentiment distribution in dataset ---")
    print(df.sentiment_pred.value_counts())

    # FastText
    print(f"\nLoading FastText vectors from {FT_PATH}...")
    wv = compress_fasttext.models.CompressedFastTextKeyedVectors.load(str(FT_PATH))
    EMB_DIM = wv.vector_size

    def tokenize(s):
        return re.findall(r"\w+", str(s).lower())

    def build_vocab(texts, min_freq=2):
        from collections import Counter
        cnt = Counter(w for t in texts for w in tokenize(t))
        v = {"<pad>": 0, "<unk>": 1}
        for w, c in cnt.items():
            if c >= min_freq:
                v[w] = len(v)
        return v

    def fasttext_matrix(vocab, keyed_vectors):
        m = np.zeros((len(vocab), keyed_vectors.vector_size), dtype="float32")
        for w, i in vocab.items():
            if i > 1:
                m[i] = keyed_vectors[w]
        return torch.tensor(m)

    VOCAB = build_vocab(train_df[TEXT_COL])
    print(f"Vocab size (min_freq=2): {len(VOCAB)}")

    t0 = time.time()
    READY_MATRIX = fasttext_matrix(VOCAB, wv)
    print(f"Built Ready FastText matrix in {time.time()-t0:.2f}s")

    # Own FastText
    t0 = time.time()
    sentences = [tokenize(s) for s in df[TEXT_COL]]
    own = FastText(sentences=sentences, vector_size=EMB_DIM, window=5, min_count=1,
                   min_n=3, max_n=6, epochs=10, workers=4, seed=0)
    OWN_MATRIX = fasttext_matrix(VOCAB, own.wv)
    print(f"Own FastText trained in {time.time()-t0:.2f}s")

    PRE = {
        "random": None,
        "ready_frozen": READY_MATRIX,
        "ready_ft": READY_MATRIX,
        "own_frozen": OWN_MATRIX,
        "own_ft": OWN_MATRIX
    }

    # TF-IDF Baseline
    print("\n=== Running TF-IDF + LogisticRegression Baseline ===")
    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    Xtr = vec.fit_transform(train_df[TEXT_COL])
    Xva = vec.transform(val_df[TEXT_COL])

    tfidf_results = {}
    for col in ["intent_pred", "sentiment_pred"]:
        clf = LogisticRegression(max_iter=2000).fit(Xtr, train_df[col])
        preds = clf.predict(Xva)
        f1 = f1_score(val_df[col], preds, average="macro", zero_division=0)
        acc = (val_df[col] == preds).mean()
        tfidf_results[col] = {"macro_f1": f1, "accuracy": acc}
        print(f"TF-IDF baseline | {col:15s} macro-F1: {f1:.4f} | accuracy: {acc:.4f}")
    print(f"TF-IDF baseline completed in {time.time()-t0:.2f}s")

    # Model definitions
    class MultiHeadTextModel(nn.Module):
        def __init__(self, vocab_size, n_intent, n_sent, emb_dim=300, hidden=128,
                     encoder="lstm", pad_idx=0, pretrained=None, dropout=0.3):
            super().__init__()
            self.encoder_type = encoder
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
            if pretrained is not None:
                self.embedding.weight.data.copy_(pretrained)

            if encoder == "lstm":
                self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
                feat_dim = hidden * 2
            else:
                self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, k) for k in (2, 3, 4)])
                feat_dim = 64 * 3

            self.dropout = nn.Dropout(dropout)
            self.intent_head = nn.Linear(feat_dim, n_intent)
            self.sent_head = nn.Linear(feat_dim, n_sent)

        def encode(self, x, lengths):
            e = self.dropout(self.embedding(x))
            if self.encoder_type == "lstm":
                packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
                _, (h_n, _) = self.lstm(packed)
                return torch.cat([h_n[-2], h_n[-1]], dim=1)
            e = e.transpose(1, 2)
            feats = [F.relu(c(e)).max(dim=2).values for c in self.convs]
            return torch.cat(feats, dim=1)

        def forward(self, x, lengths):
            h = self.dropout(self.encode(x, lengths))
            return self.intent_head(h), self.sent_head(h)

    def make_loader(d, vocab, batch_size, shuffle):
        items = []
        for text, i, s in zip(d[TEXT_COL], d.intent_pred, d.sentiment_pred):
            ids = [vocab.get(w, 1) for w in tokenize(text)] or [1]
            items.append((torch.tensor(ids), intent2id[i], sent2id[s]))

        def collate(batch):
            seqs, yi, ys = zip(*batch)
            lengths = torch.tensor([len(s) for s in seqs])
            x = pad_sequence(seqs, batch_first=True, padding_value=0)
            x = F.pad(x, (0, max(0, 4 - x.size(1))))
            return x, lengths, torch.tensor(yi), torch.tensor(ys)

        return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    ce_intent = nn.CrossEntropyLoss()
    ce_sent = nn.CrossEntropyLoss()

    def evaluate(model, loader):
        model.eval()
        pi, ps, ti, ts = [], [], [], []
        with torch.no_grad():
            for x, L, yi, ys in loader:
                il, sl = model(x.to(device), L)
                pi += il.argmax(1).cpu().tolist(); ps += sl.argmax(1).cpu().tolist()
                ti += yi.tolist(); ts += ys.tolist()
        if not ti:
            return 0.0, 0.0
        f_i = f1_score(ti, pi, average="macro", zero_division=0)
        f_s = f1_score(ts, ps, average="macro", zero_division=0)
        return f_i, f_s

    def run_training(variant, encoder, seed, epochs=10, batch_size=256, train_data=None, val_data=None, verbose=True):
        train_data = train_df if train_data is None else train_data
        val_data = val_df if val_data is None else val_data
        torch.manual_seed(seed); np.random.seed(seed)

        vocab, pre = VOCAB, PRE[variant]
        tr = make_loader(train_data, vocab, batch_size, shuffle=True)
        va = make_loader(val_data, vocab, batch_size, shuffle=False)

        model = MultiHeadTextModel(len(vocab), len(intent2id), len(sent2id),
                                   emb_dim=EMB_DIM, encoder=encoder, pretrained=pre).to(device)
        if variant.endswith("_frozen"):
            model.embedding.weight.requires_grad = False
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)

        best = {"score": -1}
        for ep in range(epochs):
            t_ep = time.time()
            model.train()
            total_loss = 0.0
            for x, L, yi, ys in tr:
                il, sl = model(x.to(device), L)
                loss = ce_intent(il, yi.to(device)) + ce_sent(sl, ys.to(device))
                opt.zero_grad(); loss.backward(); opt.step()
                total_loss += loss.item()

            f_i, f_s = evaluate(model, va)
            if verbose:
                print(f"epoch {ep+1:2d} loss {total_loss/len(tr):.4f} | intent F1 {f_i:.4f} | sent F1 {f_s:.4f} | {time.time()-t_ep:.1f}s")
            if f_i + f_s > best["score"]:
                best = {"score": f_i + f_s, "intent_f1": f_i, "sent_f1": f_s, "epoch": ep + 1,
                        "state": copy.deepcopy(model.state_dict())}

        model.load_state_dict(best["state"])
        best.pop("state")
        best.update(model=model, vocab=vocab)
        return best

    # Variant exploration on 50k / 20k subset
    grid_rows = []
    if not skip_grid:
        print("\n=== Running Architectural Variants Grid (50k train / 20k val, 8 epochs) ===")
        sub_train = train_df.sample(min(50_000, len(train_df)), random_state=0)
        sub_val = val_df.sample(min(20_000, len(val_df)), random_state=0)
        for variant in ["random", "ready_frozen", "ready_ft", "own_frozen", "own_ft"]:
            for encoder in ["lstm", "cnn"]:
                t0 = time.time()
                r = run_training(variant, encoder, 0, epochs=8, batch_size=256, train_data=sub_train, val_data=sub_val, verbose=False)
                dt = time.time() - t0
                grid_rows.append({
                    "variant": variant,
                    "encoder": encoder,
                    "intent_f1": round(r["intent_f1"], 4),
                    "sent_f1": round(r["sent_f1"], 4),
                    "epoch": r["epoch"],
                    "time_sec": round(dt, 1)
                })
                print(f"{variant:13s} {encoder:4s} | intent F1: {r['intent_f1']:.4f} | sent F1: {r['sent_f1']:.4f} | best epoch: {r['epoch']} | {dt:.1f}s")
    else:
        print("\n=== Skipping Architectural Variants Grid (--skip-grid) ===")

    # Full Model Training
    print(f"\n=== Training Full Model (ready_ft + Bi-LSTM, {epochs} epochs, Full Data) ===")
    t0 = time.time()
    full = run_training("ready_ft", "lstm", 0, epochs=epochs, batch_size=256, verbose=True)
    full_train_time = time.time() - t0
    print(f"Full training finished in {full_train_time:.1f}s | Best epoch: {full['epoch']}")

    # Detailed Evaluation
    print("\n=== Evaluating Full Model on Full Validation Set ===")
    va = make_loader(val_df, full["vocab"], batch_size=256, shuffle=False)
    m = full["model"]
    m.eval()
    pi, ps, ti, ts, conf_i, conf_s = [], [], [], [], [], []
    with torch.no_grad():
        for x, L, yi, ys in va:
            il, sl = m(x.to(device), L)
            prob_i = il.softmax(1)
            prob_s = sl.softmax(1)
            pi += prob_i.argmax(1).cpu().tolist()
            ps += prob_s.argmax(1).cpu().tolist()
            conf_i += prob_i.max(1).values.cpu().tolist()
            conf_s += prob_s.max(1).values.cpu().tolist()
            ti += yi.tolist()
            ts += ys.tolist()

    intent_rep = classification_report(ti, pi, labels=list(range(len(id2intent))),
                                       target_names=[id2intent[i] for i in range(len(id2intent))],
                                       digits=4, output_dict=True, zero_division=0)
    sent_rep = classification_report(ts, ps, labels=list(range(len(id2sent))),
                                     target_names=[id2sent[i] for i in range(len(id2sent))],
                                     digits=4, output_dict=True, zero_division=0)

    print("\n--- INTENT CLASSIFICATION REPORT ---")
    print(classification_report(ti, pi, labels=list(range(len(id2intent))),
                                target_names=[id2intent[i] for i in range(len(id2intent))],
                                digits=4, zero_division=0))

    print("\n--- SENTIMENT CLASSIFICATION REPORT ---")
    print(classification_report(ts, ps, labels=list(range(len(id2sent))),
                                target_names=[id2sent[i] for i in range(len(id2sent))],
                                digits=4, zero_division=0))

    ti_arr, pi_arr, conf_i_arr = np.array(ti), np.array(pi), np.array(conf_i)
    thresh_rows = []
    print("\n--- INTENT ACCURACY AT CONFIDENCE THRESHOLDS ---")
    for th in (0.0, 0.5, 0.7, 0.9):
        mask = conf_i_arr >= th
        coverage = float(mask.mean() * 100)
        acc = float(np.mean(ti_arr[mask] == pi_arr[mask])) if mask.sum() > 0 else 0.0
        thresh_rows.append({"threshold": th, "coverage_pct": round(coverage, 2), "accuracy": round(acc, 4)})
        print(f"Confidence >= {th:.1f} | Coverage: {coverage:5.1f}% | Accuracy: {acc:.4f}")

    # OOV Analysis
    mask_unk = val_df[TEXT_COL].map(lambda t: any(w not in full["vocab"] for w in tokenize(t)))
    unk_pct = float(mask_unk.mean() * 100)
    f_i_unk, f_s_unk = evaluate(m, make_loader(val_df[mask_unk], full["vocab"], 256, False))
    f_i_nounk, f_s_nounk = evaluate(m, make_loader(val_df[~mask_unk], full["vocab"], 256, False))
    print(f"\n--- OOV (<unk>) Analysis ---")
    print(f"Val rows with <unk>: {mask_unk.sum()} ({unk_pct:.1f}%)")
    print(f"With <unk>    -> Intent F1: {f_i_unk:.4f} | Sent F1: {f_s_unk:.4f}")
    print(f"Without <unk> -> Intent F1: {f_i_nounk:.4f} | Sent F1: {f_s_nounk:.4f}")

    # Save artifacts strictly into versioned folder (no root copy)
    meta_dict = {"vocab": full["vocab"], "intent2id": intent2id, "sent2id": sent2id}
    saved_ver, model_save_path, meta_save_path = save_model_version(
        full["model"], meta_dict, version=version, keep_root_alias=False
    )
    print(f"\nSaved model weights to {model_save_path}")
    print(f"Saved metadata to {meta_save_path}")

    # Compile result bundle
    results = {
        "version": version,
        "dataset_path": str(csv_path),
        "total_rows": len(df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "vocab_size": len(full["vocab"]),
        "tfidf": tfidf_results,
        "grid": grid_rows,
        "best_epoch": full["epoch"],
        "train_time_sec": round(full_train_time, 1),
        "intent_report": intent_rep,
        "sent_report": sent_rep,
        "thresholds": thresh_rows,
        "oov": {
            "unk_pct": round(unk_pct, 2),
            "unk_count": int(mask_unk.sum()),
            "nounk_count": int((~mask_unk).sum()),
            "unk_intent_f1": round(f_i_unk, 4),
            "unk_sent_f1": round(f_s_unk, 4),
            "nounk_intent_f1": round(f_i_nounk, 4),
            "nounk_sent_f1": round(f_s_nounk, 4)
        }
    }

    out_dir = SCRIPT_DIR / "versions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"results_{version}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        import json
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved full results JSON to {out_json}")
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run NIR dialogue classification training experiment")
    parser.add_argument(
        "pos_version",
        nargs="?",
        default=None,
        help="Optional positional target version (e.g. 3, v3). Overridden by -v/--version if provided."
    )
    parser.add_argument(
        "pos_csv",
        nargs="?",
        default=None,
        help="Optional positional path to gold dataset CSV. Overridden by --csv if provided."
    )
    parser.add_argument(
        "-v", "--version",
        default=None,
        help="Target version to save (e.g. 'auto' for next number, or 3, v3). Default is auto (+1 from max existing)."
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to training gold dataset CSV."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs for full model training (default: 10)."
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Subsample dataset to N rows for fast verification/testing."
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Skip the 10-configuration architectural grid search and proceed directly to full model training."
    )

    args = parser.parse_args()
    target_version = args.version or args.pos_version or "auto"
    target_csv = args.csv or args.pos_csv
    main(
        version=target_version,
        csv_path=target_csv,
        epochs=args.epochs,
        subset=args.subset,
        skip_grid=args.skip_grid
    )



