"""Fine-tune LiLT (text + layout, MIT) for token classification on the SROIE train split.

  python scripts/finetune_sroie.py                # 8 epochs, auto device (MPS / CUDA / CPU)
  python scripts/finetune_sroie.py --epochs 3

Split: SROIE train (626 docs) -> 85 % fit / 15 % dev (seed 0). Dev selects the best epoch and is
later used to fit the confidence calibrator; SROIE test is never touched here.
Output: models/lilt-sroie/ (git-ignored weights) + evals/results/finetune_log.json (committed log).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import invoiceiq  # noqa: E402,F401  (OpenMP env)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from evals.common import prf  # noqa: E402
from evals.suites.extraction_sroie import TAGS, match  # noqa: E402
from invoiceiq.extract.token_cls import BASE_MODEL, FIELDS, LABELS, best_device, decode, word_windows  # noqa: E402

OUT = ROOT / "models" / "lilt-sroie"


def load_split(seed: int = 0, dev_frac: float = 0.15):
    df = pd.read_parquet(ROOT / "data" / "raw" / "sroie" / "train.parquet")
    docs = [{"id": r["id"], "words": list(r["words"]), "boxes": [list(map(int, b)) for b in r["bboxes"]],
             "tags": [int(t) for t in r["ner_tags"]]} for _, r in df.iterrows()]
    rng = random.Random(seed)
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    k = int(len(docs) * dev_frac)
    return [docs[i] for i in idx[k:]], [docs[i] for i in idx[:k]]


def gold(doc) -> dict:
    return {f: " ".join(w for w, t in zip(doc["words"], doc["tags"]) if t in ids) or None for f, ids in TAGS.items()}


def encode(tok, doc):
    out = []
    for a, b in word_windows(tok, doc["words"], doc["boxes"]):
        out.append(tok(doc["words"][a:b], boxes=doc["boxes"][a:b], word_labels=doc["tags"][a:b],
                       truncation=True, max_length=512))
    return out


def predict(model, tok, doc, device) -> np.ndarray:
    probs = np.zeros((len(doc["words"]), len(LABELS)), dtype=np.float32)
    for a, b in word_windows(tok, doc["words"], doc["boxes"]):
        enc = tok(doc["words"][a:b], boxes=doc["boxes"][a:b], truncation=True, max_length=512, return_tensors="pt")
        wid = enc.word_ids()
        with torch.no_grad():
            p = torch.softmax(model(**{k: v.to(device) for k, v in enc.items()}).logits[0], -1).float().cpu().numpy()
        seen = set()
        for t, w in enumerate(wid):
            if w is not None and w not in seen:
                seen.add(w)
                probs[a + w] = p[t]
    return probs


def dev_f1(model, tok, docs, device) -> float:
    model.eval()
    tp = fp = fn = 0
    for d in docs:
        pred = decode(d["words"], predict(model, tok, d, device))
        g = gold(d)
        for f in FIELDS:
            p, gv = pred[f][0], g[f]
            if gv is None:
                fp += p is not None
            elif p is None:
                fn += 1
            elif match(f, p, gv):
                tp += 1
            else:
                fp += 1
                fn += 1
    model.train()
    return prf(tp, fp, fn)["f1"]


def _write(log: dict, dev, seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split.json").write_text(json.dumps({"dev_ids": [d["id"] for d in dev], "seed": seed}))
    (OUT / "training_log.json").write_text(json.dumps(log, indent=1))
    (ROOT / "evals" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "evals" / "results" / "finetune_log.json").write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = best_device()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    train, dev = load_split(args.seed)
    feats = [e for d in train for e in encode(tok, d)]
    steps = (len(feats) + args.batch - 1) // args.batch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    import platform

    log = {"base_model": BASE_MODEL, "license": "MIT", "device": device, "machine": platform.platform(), "torch": torch.__version__,
           "train_docs": len(train), "dev_docs": len(dev), "train_windows": len(feats), "epochs": args.epochs,
           "lr": args.lr, "batch": args.batch, "seed": args.seed, "per_epoch": []}
    best, t0 = -1.0, time.time()
    model.train()
    for ep in range(args.epochs):
        random.shuffle(feats)
        te, losses = time.time(), []
        for i in range(0, len(feats), args.batch):
            # pad to 64-token buckets: few distinct shapes keeps MPS kernel caching effective
            longest = max(len(f["input_ids"]) for f in feats[i:i + args.batch])
            batch = tok.pad(feats[i:i + args.batch], padding="max_length", max_length=min(512, -(-longest // 64) * 64),
                            return_tensors="pt")
            # tok.pad does not pad labels: do it by hand
            L = batch["input_ids"].shape[1]
            labels = torch.tensor([f["labels"] + [-100] * (L - len(f["labels"])) for f in feats[i:i + args.batch]])
            out = model(input_ids=batch["input_ids"].to(device), bbox=batch["bbox"].to(device),
                        attention_mask=batch["attention_mask"].to(device), labels=labels.to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(out.loss.item())
            del out, batch, labels
            if device == "mps" and (i // args.batch) % 20 == 0:
                torch.mps.empty_cache()  # MPS allocator otherwise grows across padded shapes and pushes a 16 GB laptop into swap
            if (i // args.batch) % 40 == 0:
                print(f"  epoch {ep + 1} step {i // args.batch} loss {np.mean(losses[-40:]):.4f} "
                      f"{time.time() - te:.0f}s", flush=True)
        train_s = time.time() - te
        f1 = dev_f1(model, tok, dev, device)
        rec = {"epoch": ep + 1, "train_loss": round(float(np.mean(losses)), 4), "dev_micro_f1_exact": f1,
               "train_s": round(train_s, 1), "epoch_s_incl_dev_eval": round(time.time() - te, 1)}
        log["per_epoch"].append(rec)
        print(rec, flush=True)
        if f1 > best:
            best = f1
            log["best_epoch"] = ep + 1
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
        log["best_dev_micro_f1_exact"] = best
        log["total_train_s"] = round(time.time() - t0, 1)
        _write(log, dev, args.seed)  # after every epoch, so an interrupted run still leaves a usable record
    print(json.dumps({k: v for k, v in log.items() if k != "per_epoch"}))


if __name__ == "__main__":
    main()
