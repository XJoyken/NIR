import argparse
import os
import time

from common import *
from sklearn.metrics import classification_report, f1_score
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--head_lr", type=float, default=5e-4)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--smooth", type=float, default=0.1)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default="xlmr")
args = ap.parse_args()

dev = DEVICE
print(f"device: {dev}")
os.makedirs(Path(__file__).parent / "models", exist_ok=True)
tv = encode(clean_text(read(Path(__file__).parent / "trainval_clean.csv")))
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
pad = tok.pad_token_id
ids = tokenize(tok, tv)

N = len(tv)
yi, ys = tv.intent_id.values, tv.sent_id.values
rule = tv.rule_drop.values.astype(bool)
folds = tv.fold.values.astype(int)
is_mined = tv.is_mined.values.astype(bool) if "is_mined" in tv.columns else np.zeros(N, bool)
OOF_I, OOF_S = np.zeros((N, len(INTENTS)), np.float32), np.zeros((N, len(SENTS)), np.float32)
done = np.zeros(N, bool)

for f in [int(x) for x in args.folds.split(",")]:
    t0 = time.time()
    torch.manual_seed(args.seed + f)
    rng = np.random.default_rng(args.seed + f)
    tr = np.where((folds != f) & ~rule)[0] 
    va = np.where(folds == f)[0]

    cnt = np.bincount(yi[tr], minlength=len(INTENTS)).astype(float)
    w = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5       # корень из обратной частоты
    w = w / (w * cnt / cnt.sum()).sum()
    loss_i = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev),
                                 label_smoothing=args.smooth)
    loss_s = nn.CrossEntropyLoss(label_smoothing=args.smooth)

    model = MT().to(dev)
    no_decay = ("bias", "LayerNorm.weight")
    enc_p = [(n, p) for n, p in model.named_parameters() if n.startswith("enc.")]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([
        {"params": [p for n, p in enc_p if not any(k in n for k in no_decay)], "lr": args.lr, "weight_decay": 0.01},
        {"params": [p for n, p in enc_p if any(k in n for k in no_decay)], "lr": args.lr, "weight_decay": 0.0},
        {"params": head_p, "lr": args.head_lr, "weight_decay": 0.01},
    ])
    steps = args.epochs * int(np.ceil(len(tr) / args.bs))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, best_state, best_P = -1, None, None
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), args.bs):
            b = perm[s:s + args.bs]
            x, att, yib, ysb = collate([(ids[i], yi[i], ys[i]) for i in b], pad)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16):
                li, ls = model(x.to(dev), att.to(dev))
            loss = loss_i(li.float(), yib.to(dev))
            m = ysb != -100                           # sentiment только там, где он определён
            if m.any():
                loss = loss + loss_s(ls.float()[m.to(dev)], ysb[m].to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        Pi, Ps = predict(model, [ids[i] for i in va], pad, device=dev)
        ev = ~rule[va]
        ev_orig = ev & ~is_mined[va]
        f_i = f1_score(yi[va][ev], Pi[ev].argmax(1), average="macro")
        ms = ev & (ys[va] >= 0)
        f_s = f1_score(ys[va][ms], Ps[ms].argmax(1), average="macro") if ms.any() else 0.0

        if ev_orig.any():
            f_i_orig = f1_score(yi[va][ev_orig], Pi[ev_orig].argmax(1), average="macro")
            ms_orig = ev_orig & (ys[va] >= 0)
            f_s_orig = f1_score(ys[va][ms_orig], Ps[ms_orig].argmax(1), average="macro") if ms_orig.any() else 0.0
            score = f_i_orig + f_s_orig
            print(f"fold {f} ep {ep + 1}: orig intent F1 {f_i_orig:.3f} | orig sent F1 {f_s_orig:.3f} (all: {f_i:.3f}/{f_s:.3f}) | {time.time() - t0:.0f}s")
        else:
            score = f_i + f_s
            print(f"fold {f} ep {ep + 1}: intent F1 {f_i:.3f} | sent F1 {f_s:.3f} | {time.time() - t0:.0f}s")
        if score > best:
            best, best_P = score, (Pi, Ps)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(best_state, Path(__file__).parent / f"models/{args.tag}_fold{f}.pt")
    OOF_I[va], OOF_S[va] = best_P
    done[va] = True
    del model, opt, best_state
    empty_cache(dev)

np.save(Path(__file__).parent / f"oof_{args.tag}_int.npy", OOF_I)
np.save(Path(__file__).parent / f"oof_{args.tag}_sent.npy", OOF_S)

m = done & ~rule
m_orig = m & ~is_mined
if m_orig.any() and m_orig.sum() < m.sum():
    print("\n=== OOF: ORIGINAL TrainVal (без rule_drop строк - сопоставимо с v2) ===")
    print(f"intent macro-F1: {f1_score(yi[m_orig], OOF_I[m_orig].argmax(1), average='macro'):.3f}")
    print(classification_report(yi[m_orig], OOF_I[m_orig].argmax(1), target_names=INTENTS, digits=3))
    ms_orig = m_orig & (ys >= 0)
    print(f"sentiment macro-F1: {f1_score(ys[ms_orig], OOF_S[ms_orig].argmax(1), average='macro'):.3f}")
    print(classification_report(ys[ms_orig], OOF_S[ms_orig].argmax(1), target_names=SENTS, digits=3))

print("\n=== OOF: ALL rows (Original + Mined, без rule_drop строк) ===")
print(f"intent macro-F1: {f1_score(yi[m], OOF_I[m].argmax(1), average='macro'):.3f}")
print(classification_report(yi[m], OOF_I[m].argmax(1), target_names=INTENTS, digits=3))
ms = m & (ys >= 0)
if ms.any():
    print(f"sentiment macro-F1: {f1_score(ys[ms], OOF_S[ms].argmax(1), average='macro'):.3f}")
    print(classification_report(ys[ms], OOF_S[ms].argmax(1), target_names=SENTS, digits=3))
print("Примечание: эпоха выбрана по тому же фолду, поэтому цифры слегка оптимистичны.")