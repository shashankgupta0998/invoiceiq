"""BIO decoding of the fine-tuned token classifier (no model weights needed)."""
import numpy as np

from invoiceiq.extract.token_cls import LABELS, decode


def _probs(tags, p=0.95):
    out = np.full((len(tags), len(LABELS)), (1 - p) / (len(LABELS) - 1), dtype=np.float32)
    for i, t in enumerate(tags):
        out[i, LABELS.index(t)] = p
    return out


def test_address_split_across_lines_is_merged():
    words = ["ACME", "SDN", "BHD", "NO", "2", "JALAN", "BAYU", "81750", "MASAI", "TOTAL", "RM", "9.00"]
    tags = ["B-COMPANY", "I-COMPANY", "I-COMPANY", "B-ADDRESS", "I-ADDRESS", "I-ADDRESS", "I-ADDRESS",
            "B-ADDRESS", "I-ADDRESS", "O", "O", "B-TOTAL"]  # model restarted the address on the 2nd OCR line
    out = decode(words, _probs(tags))
    assert out["address"][0] == "NO 2 JALAN BAYU 81750 MASAI"
    assert decode(words, _probs(tags), merge_address=False)["address"][0] in {"NO 2 JALAN BAYU", "81750 MASAI"}
    assert out["company"][0] == "ACME SDN BHD"
    assert out["total"][0] == "9.00"
    assert out["date"] == (None, 0.0)


def test_total_prefers_parseable_span_and_confidence_is_joint_probability():
    words = ["TOTAL", "abc", "12.50"]
    p = _probs(["O", "B-TOTAL", "B-TOTAL"])
    p[1, LABELS.index("B-TOTAL")] = 0.99  # more confident but not an amount
    out = decode(words, p)
    assert out["total"][0] == "12.50"
    assert abs(out["company"][1]) == 0.0
    words2, p2 = ["A", "B"], _probs(["B-COMPANY", "I-COMPANY"], 0.9)
    assert abs(decode(words2, p2)["company"][1] - 0.81) < 1e-5
