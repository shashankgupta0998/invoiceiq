"""Component evals on a held-out synthetic world (seed 404; models were trained on seeds 101/0).

Inputs are ORACLE extractions (ground-truth header + lines), so these numbers isolate the
matching / risk / GL / RAG components from extraction errors. The e2e suite measures the
whole stack on rendered PDFs.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from evals.common import prf
from invoiceiq.agents.graph import POLICY_QUERY
from invoiceiq.agents.rag import PolicyIndex
from invoiceiq.config import get_settings
from invoiceiq.embeddings import HashEmbedder, get_embedder
from invoiceiq.erp.mock import MockERP
from invoiceiq.gl.classifier import GLClassifier, item_split, training_texts
from invoiceiq.matching.semantic import match_lines
from invoiceiq.matching.three_way import three_way_match
from invoiceiq.risk.model import RiskModel, rule_score
from synth.catalog import catalog
from synth.generator import FRAUD_TYPES, INJECTIONS, Generator
from synth.oracle import oracle_extraction
from synth.risk_dataset import build_rows
from synth.seed import seed_world

TEST_SEED = 404


def test_world(n: int = 400):
    return Generator(TEST_SEED).world(n_vendors=40, n_history=200, n_cases=n, exception_rate=0.5)


# ---------------------------------------------------------------- matching + duplicate detection
def run_matching(world, db_url: str) -> dict:
    emb = get_embedder()
    seed_world(db_url, world, emb, inbox=None, render=False)
    erp = MockERP(db_url)
    _, _, meta = build_rows(world, emb)
    dup_rule = {m["case_id"]: m["dup_rule"] for m in meta}
    counts = {t: [0, 0, 0] for t in INJECTIONS}
    exact, clean_fa, n_clean = 0, 0, 0
    for c in world.cases:
        res = three_way_match(oracle_extraction(c), erp, emb)
        det = {e.value for e in res.exceptions} & set(INJECTIONS)
        if dup_rule[c.case_id]:
            det.add("duplicate")
        gold = set(c.injected)
        for t in INJECTIONS:
            counts[t][0] += t in det and t in gold
            counts[t][1] += t in det and t not in gold
            counts[t][2] += t not in det and t in gold
        exact += det == gold
        if not gold:
            n_clean += 1
            clean_fa += bool({e.value for e in res.exceptions} or dup_rule[c.case_id])
    per = {t: prf(*v) for t, v in counts.items()}
    tot = np.array(list(counts.values())).sum(0)
    return {"n_cases": len(world.cases), "per_exception": per, "micro": prf(*map(int, tot)),
            "exact_exception_set_accuracy": round(exact / len(world.cases), 4),
            "clean_invoice_false_alarm_rate": round(clean_fa / max(n_clean, 1), 4)}


def run_line_matching(world) -> dict:
    pos = {p["po_number"]: p for p in world.pos}
    pairs = [(c, pos[c.po_number]) for c in world.cases if c.po_number in pos and c.vendor_id]
    out = {}
    for name, emb in [("bge-small + price/qty (production)", get_embedder()), ("hashed char n-grams", HashEmbedder()),
                      ("lexical difflib (baseline)", None)]:
        ok = tot = 0
        for c, po in pairs:
            m = match_lines(c.lines, po["lines"], emb)
            for i, j, _ in m:
                want = c.lines[i]["po_line_no"]
                got = po["lines"][j]["line_no"] if j is not None else None
                ok += got == want
                tot += 1
        out[name] = round(ok / tot, 4)
    # text-only ablation: no price/qty signal
    for name, emb in [("bge-small text only", get_embedder()), ("lexical text only", None)]:
        ok = tot = 0
        for c, po in pairs:
            for i, j, _ in match_lines(c.lines, po["lines"], emb, w_text=1.0, min_score=0.0):
                ok += (po["lines"][j]["line_no"] if j is not None else None) == c.lines[i]["po_line_no"]
                tot += 1
        out[name] = round(ok / tot, 4)
    return {"n_lines": tot, "line_assignment_accuracy": out}


# ---------------------------------------------------------------- fraud / duplicate risk
def run_fraud(world) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    s = get_settings()
    rows, y, meta = build_rows(world, get_embedder())
    y = np.array(y)
    model = RiskModel.load(s.models_dir / "risk_xgb.json")
    p = model.predict(rows)
    rules = np.array([rule_score(r) for r in rows])
    out = {"n": len(rows), "positives": int(y.sum()), "trained_on": "synthetic seed 101 (900 invoices)",
           "xgboost": {"pr_auc": round(float(average_precision_score(y, p)), 4), "roc_auc": round(float(roc_auc_score(y, p)), 4)},
           "rules_baseline": {"pr_auc": round(float(average_precision_score(y, rules)), 4)}}
    for name, scores, thr in [("xgboost", p, s.risk_block_threshold), ("rules_baseline", rules, 0.5)]:
        pred = scores >= thr
        out[name]["at_threshold"] = {"threshold": thr, **prf(int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()),
                                                               int((~pred & (y == 1)).sum()))}
        rec = defaultdict(list)
        for m, pr in zip(meta, pred):
            for t in set(m["injected"]) & FRAUD_TYPES:
                rec[t].append(pr)
        out[name]["recall_by_type"] = {t: round(float(np.mean(v)), 4) for t, v in sorted(rec.items())}
    # duplicate rule (embedding near-dup) on its own
    dup_pred = np.array([bool(m["dup_rule"]) for m in meta])
    dup_true = np.array(["duplicate" in m["injected"] for m in meta])
    out["embedding_duplicate_rule"] = prf(int((dup_pred & dup_true).sum()), int((dup_pred & ~dup_true).sum()),
                                          int((~dup_pred & dup_true).sum()))
    nogap = np.array([bool(m["dup_rule_no_gap"]) for m in meta])
    out["embedding_duplicate_rule_ablation_no_date_gap"] = prf(int((nogap & dup_true).sum()), int((nogap & ~dup_true).sum()),
                                                               int((~nogap & dup_true).sum()))
    out["recurring_legit_invoices_in_test"] = sum(m["scenario"] == "recurring" for m in meta)
    return out


# ---------------------------------------------------------------- GL coding
def run_gl() -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    s = get_settings()
    train_items, test_items = item_split(catalog(), seed=0)
    X, y = training_texts(train_items, seed=0)
    test = [(t, it["gl_account"]) for it in test_items for t in [it["po_description"], *it["invoice_variants"]]]
    tx, ty = [t for t, _ in test], np.array([g for _, g in test])

    def topk(proba, classes, k):
        idx = np.argsort(-proba, axis=1)[:, :k]
        return float(np.mean([ty[i] in [classes[j] for j in idx[i]] for i in range(len(ty))]))

    out = {"split": f"by catalogue item: {len(train_items)} train items / {len(test_items)} unseen test items, "
                    f"{len(tx)} test descriptions, 12 GL accounts", "models": {}}
    emb = get_embedder()
    gl = GLClassifier.load(s.models_dir / "gl_classifier.npz", emb) or GLClassifier(emb).fit(X, y)
    pr = gl.predict_proba(tx)
    out["models"][f"{emb.name} + logistic regression (production)"] = {"top1": round(topk(pr, gl.classes, 1), 4),
                                                                       "top3": round(topk(pr, gl.classes, 3), 4)}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    lr = LogisticRegression(C=10, max_iter=3000).fit(vec.fit_transform(X), y)
    pr = lr.predict_proba(vec.transform(tx))
    out["models"]["TF-IDF char n-grams + logistic regression (baseline)"] = {"top1": round(topk(pr, list(lr.classes_), 1), 4),
                                                                             "top3": round(topk(pr, list(lr.classes_), 3), 4)}
    return out


# ---------------------------------------------------------------- policy RAG retrieval
RAG_QUERIES = {
    "ap_policy#AP-2": ["supplier charged more per unit than agreed on the purchase order",
                       "invoice price higher than PO price by 8 percent"],
    "ap_policy#AP-3": ["vendor billed more units than we received", "invoiced quantity exceeds goods receipt quantity"],
    "ap_policy#AP-4": ["only half of the order was delivered but the full quantity was invoiced",
                       "goods receipt shows partial delivery"],
    "ap_policy#AP-5": ["same invoice submitted twice with a slightly different number", "resubmitted invoice, same amount"],
    "ap_policy#AP-6": ["invoice shows a new IBAN for the supplier", "supplier says their bank account changed"],
    "ap_policy#AP-7": ["invoice from a company that is not in our vendor master", "look-alike supplier name, VAT ID not found"],
    "vat_rules#VAT-2": ["French supplier charged 20 percent French VAT to our German company",
                        "EU supplier invoice should be reverse charge"],
    "vat_rules#VAT-1": ["German supplier applied 7 percent VAT on office equipment", "domestic invoice with wrong VAT rate"],
    "ap_policy#AP-10": ["could not read the invoice total with confidence", "OCR uncertain on IBAN and invoice number"],
    "ap_policy#AP-8": ["invoice above the straight-through approval limit", "who may approve high value invoices"],
}
ROOT_TO_CHUNK = {"price_mismatch": "ap_policy#AP-2", "qty_mismatch": "ap_policy#AP-3", "partial_delivery": "ap_policy#AP-4",
                 "duplicate": "ap_policy#AP-5", "bank_change": "ap_policy#AP-6", "unknown_vendor": "ap_policy#AP-7",
                 "extraction_uncertain": "ap_policy#AP-10", "approval_limit": "ap_policy#AP-8"}


def run_rag() -> dict:
    emb = get_embedder()
    idx = PolicyIndex(emb)
    qs = [(q, cid) for cid, ql in RAG_QUERIES.items() for q in ql]
    qs += [(POLICY_QUERY[rc], cid) for rc, cid in ROOT_TO_CHUNK.items()]
    out = {"n_queries": len(qs), "corpus_chunks": len(idx.chunks)}
    for name, lw in [("hybrid (dense + 0.15 lexical, production)", 0.15), ("dense only", 0.0)]:
        h1 = h3 = rr = 0.0
        for q, cid in qs:
            ids = [c.id for c in idx.search(q, k=len(idx.chunks), lexical_weight=lw)]
            r = ids.index(cid) + 1
            h1 += r == 1
            h3 += r <= 3
            rr += 1 / r
        out[name] = {"hit@1": round(h1 / len(qs), 4), "hit@3": round(h3 / len(qs), 4), "mrr": round(rr / len(qs), 4)}
    return out


def run(db_path: Path, n: int = 400) -> dict:
    w = test_world(n)
    url = f"sqlite:///{db_path}"
    return {"matching": run_matching(w, url), "line_matching": run_line_matching(w), "fraud": run_fraud(w),
            "gl": run_gl(), "rag": run_rag(), "world": {"seed": TEST_SEED, "n_cases": n,
                                                         "injected": {t: sum(t in c.injected for c in w.cases) for t in INJECTIONS},
                                                         "clean": sum(not c.injected for c in w.cases)}}
