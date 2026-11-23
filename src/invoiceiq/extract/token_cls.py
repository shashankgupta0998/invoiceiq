"""Fine-tuned token-classification layout model (LiLT) + entity decoding.

Why LiLT (SCUT-DLVCLab/lilt-roberta-en-base, MIT) and not LayoutLMv3-base:
  * LayoutLMv3-base weights are CC BY-NC-SA 4.0 (non-commercial), and it consumes page images;
    the SROIE parquet used here ships OCR words + boxes but no images.
  * LiLT is a text + layout model (no image branch), MIT-licensed, same 0-1000 box grid.

Decoding (BIO over words in reading order):
  * company / date / total: best single contiguous span by mean probability (date/total must parse).
  * address: "address-aware" merge - all words tagged ADDRESS (B or I) are joined in reading
    order, so an address the model splits across OCR lines (several B- tags) is still one field.
Field confidence = product of the chosen words' max class probabilities (the span's joint probability).
On the dev split it separates right from wrong fields better than the mean (AUROC 0.836 vs 0.748), and
it is calibrated per field afterwards (isotonic, dev split) - see evals/suites/extraction_sroie.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from invoiceiq.extract.normalize import parse_amount, parse_date
from invoiceiq.ingest.pdf import Document

LABELS = ["O", "B-COMPANY", "I-COMPANY", "B-DATE", "I-DATE", "B-ADDRESS", "I-ADDRESS", "B-TOTAL", "I-TOTAL"]
FIELDS = ["company", "date", "address", "total"]
BASE_MODEL = "SCUT-DLVCLab/lilt-roberta-en-base"
MAX_TOKENS = 500


def best_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def word_windows(tok, words: list[str], boxes: list[list[int]], budget: int = MAX_TOKENS) -> list[tuple[int, int]]:
    """Split a document into consecutive word windows that each fit the token budget."""
    lens = [len(tok.tokenize(" " + w)) or 1 for w in words]
    out, start, used = [], 0, 0
    for i, n in enumerate(lens):
        if used + n > budget and i > start:
            out.append((start, i))
            start, used = i, 0
        used += n
    out.append((start, len(words)))
    return out


def _spans(tags: list[int], field: str) -> list[list[int]]:
    b, i = LABELS.index(f"B-{field.upper()}"), LABELS.index(f"I-{field.upper()}")
    spans, cur = [], []
    for k, t in enumerate(tags):
        if t == b or (t == i and not cur):
            if cur:
                spans.append(cur)
            cur = [k]
        elif t == i and cur and k == cur[-1] + 1:
            cur.append(k)
        else:
            if cur:
                spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    return spans


def decode(words: list[str], probs: np.ndarray, merge_address: bool = True) -> dict[str, tuple]:
    """probs: (n_words, n_labels). Returns {field: (text|None, confidence)}."""
    tags = probs.argmax(1).tolist()
    conf = probs.max(1)
    out: dict[str, tuple] = {}
    for f in FIELDS:
        spans = _spans(tags, f)
        if not spans:
            out[f] = (None, 0.0)
            continue
        if f == "address" and merge_address:
            idx = sorted({k for s in spans for k in s})
            out[f] = (" ".join(words[k] for k in idx), float(np.prod(conf[idx])))
            continue
        cands = sorted(spans, key=lambda s: -float(conf[s].mean()))  # selection: mean (validated on dev)
        if f == "total":
            cands = [s for s in cands if parse_amount(" ".join(words[k] for k in s)) is not None] or cands
        if f == "date":
            cands = [s for s in cands if parse_date(" ".join(words[k] for k in s))] or cands
        s = cands[0]
        out[f] = (" ".join(words[k] for k in s), float(np.prod(conf[s])))
    return out


@dataclass
class TokenClsExtractor:
    model_dir: str
    device: str = "cpu"
    name: str = "lilt-sroie"

    def __post_init__(self):
        self.tok, self.model = _load(self.model_dir, self.device)

    def word_probs(self, words: list[str], boxes: list[list[int]]) -> np.ndarray:
        import torch

        probs = np.zeros((len(words), len(LABELS)), dtype=np.float32)
        for a, b in word_windows(self.tok, words, boxes):
            enc = self.tok(words[a:b], boxes=boxes[a:b], truncation=True, max_length=512, return_tensors="pt")
            wid = enc.word_ids()
            with torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
            p = torch.softmax(logits, -1).float().cpu().numpy()
            seen = set()
            for t, w in enumerate(wid):
                if w is not None and w not in seen:  # first sub-token carries the word's label
                    seen.add(w)
                    probs[a + w] = p[t]
        return probs

    def extract(self, doc: Document, merge_address: bool = True) -> dict[str, tuple]:
        words = [w.text for w in doc.words]
        boxes = [list(w.box) for w in doc.words]
        if not words:
            return {f: (None, 0.0) for f in FIELDS}
        return decode(words, self.word_probs(words, boxes), merge_address)


@lru_cache
def _load(model_dir: str, device: str):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
    return tok, model


def load_field_calibration(model_dir: Path):
    """Per-field isotonic calibrators + 99 %-precision thresholds written by the SROIE eval (fit on dev)."""
    import json

    from invoiceiq.extract.calibration import Calibrator

    p = Path(model_dir) / "calibration.json"
    if not p.exists():
        return {}, {}
    d = json.loads(p.read_text())
    return ({f: Calibrator(v["xs"], v["ys"], "isotonic") for f, v in d["calibrators"].items()},
            d.get("thresholds", {}))


def available(model_dir: Path) -> bool:
    return (model_dir / "config.json").exists()
