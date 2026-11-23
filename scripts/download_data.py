"""Download the public datasets and pre-fetch the HF models (no accounts or tokens needed).

  data/raw/sroie/{train,test}.parquet   darentang/sroie (SROIE 2019 receipts with OCR words/boxes/labels)
  data/raw/rvlcdip/test.parquet         jordyvl/rvl_cdip_100_examples_per_class (RVL-CDIP subset)
Models: BAAI/bge-small-en-v1.5, impira/layoutlm-document-qa, impira/layoutlm-invoices,
        microsoft/dit-base-finetuned-rvlcdip

DocILE needs a registration token, so it is not used. Data goes to the git-ignored data/ dir.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

FILES = {
    "sroie/test.parquet": "https://huggingface.co/api/datasets/darentang/sroie/parquet/sroie/test/0.parquet",
    "sroie/train.parquet": "https://huggingface.co/api/datasets/darentang/sroie/parquet/sroie/train/0.parquet",
    "rvlcdip/test.parquet": "https://huggingface.co/api/datasets/jordyvl/rvl_cdip_100_examples_per_class/parquet/default/test/0.parquet",
}
MODELS = ["BAAI/bge-small-en-v1.5", "impira/layoutlm-document-qa", "impira/layoutlm-invoices",
          "microsoft/dit-base-finetuned-rvlcdip"]


def main(models: bool = "--no-models" not in sys.argv):
    raw = ROOT / "data" / "raw"
    for rel, url in FILES.items():
        dest = raw / rel
        if dest.exists():
            print("have", rel)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", rel)
        urllib.request.urlretrieve(url, dest)
    if models:
        from huggingface_hub import snapshot_download

        for m in MODELS:
            print("fetching model", m)
            snapshot_download(m, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.bin"]
                              if m != "BAAI/bge-small-en-v1.5" else None)


if __name__ == "__main__":
    main()
