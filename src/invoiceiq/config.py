"""Runtime configuration. Everything comes from environment variables (or a local .env).

No secret has a default. With no API key the system runs in deterministic offline mode.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # storage
    database_url: str = f"sqlite:///{ROOT / 'data' / 'invoiceiq.db'}"
    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"
    checkpoint_db: Path = ROOT / "data" / "agent_checkpoints.sqlite"

    # LLM: "mock" = deterministic offline, "live" = LiteLLM -> Anthropic. "auto" = live iff key present.
    llm_mode: str = "auto"
    anthropic_api_key: str | None = None
    llm_agent_model: str = "anthropic/claude-sonnet-5-5"
    llm_cheap_model: str = "anthropic/claude-haiku-5-5"
    llm_vlm_model: str = "anthropic/claude-sonnet-5-5"
    llm_timeout_s: float = 60.0

    # ML backends: "hf" = Hugging Face models, "light" = dependency-free fallbacks (used by unit tests/CI)
    embeddings_backend: str = "hf"
    embeddings_model: str = "BAAI/bge-small-en-v1.5"
    layout_backend: str = "hf"
    layout_model: str = "impira/layoutlm-document-qa"
    doc_image_model: str = "microsoft/dit-base-finetuned-rvlcdip"
    # fine-tuned LiLT token classifier (scripts/finetune_sroie.py). Used for vendor name / date / total when
    # its weights exist and this flag is on; the zero-shot doc-QA model stays the fallback for every field.
    use_finetuned_extractor: bool = True
    finetuned_extractor_dir: Path = ROOT / "models" / "lilt-sroie"
    doc_image_classifier: bool = False  # DiT on page image; off by default for latency (text rules first)

    # external validation services: "mock" (master data only), "cached" (recorded fixtures), "live"
    validation_mode: str = "mock"

    # ERP adapter: "mock" (SQL-backed, seeded) or "erpnext"
    erp_backend: str = "mock"
    erpnext_url: str | None = None
    erpnext_api_key: str | None = None
    erpnext_api_secret: str | None = None

    # the buying entity (its own identifiers must never be extracted as supplier data)
    buyer_vat_id: str = "DE811234567"

    # decision thresholds (tuned by evals/calibration; see evals/results)
    field_accept_threshold: float = 0.80   # calibrated P(correct) needed to accept a field without review
    risk_block_threshold: float = 0.50      # fraud/dup probability that forces an exception
    price_tolerance_pct: float = 2.0
    auto_approve_max_amount: float = 25_000.0

    # tracing
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = None

    @property
    def llm_live(self) -> bool:
        if self.llm_mode == "live":
            return True
        if self.llm_mode == "mock":
            return False
        return bool(self.anthropic_api_key)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.models_dir.mkdir(parents=True, exist_ok=True)
    return s


# Anthropic list prices, USD per million tokens (input, output). Used for cost accounting
# because LiteLLM's built-in price map may lag new model releases.
PRICING_PER_MTOK = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
