"""Runtime settings. Every field can be set with a ``VERICONFLICT_`` environment variable."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Backend(StrEnum):
    MOCK = "mock"
    HF = "hf"


class RerankMode(StrEnum):
    DENSE_ONLY = "dense_only"
    CROSS_ENCODER = "bge-reranker-base"
    LISTWISE_LLM = "listwise_llm"


class Quantization(StrEnum):
    NF4 = "nf4"
    INT8 = "int8"
    GGUF_Q4_K_M = "gguf_q4_k_m"
    NONE = "none"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VERICONFLICT_", extra="forbid", frozen=True)

    db_path: Path = Path("data/vericonflict.db")
    backend: Backend = Backend.MOCK
    api_key: SecretStr | None = None
    durable_writes: bool = Field(
        True, description="fsync every commit. Turn off only for throwaway databases"
    )

    # Ingestion and conflict detection
    conflict_check: bool = True
    chunk_max_chars: int = Field(1000, ge=100, le=1000)
    nn_k: int = Field(8, ge=1)
    tau_s: float = Field(0.55, ge=0, le=1, description="Cosine floor for a pair to reach the NLI")
    tau_c: float = Field(0.40, ge=0, le=1, description="Contradiction score that blocks a chunk")

    # Retrieval
    rrf_k: int = Field(60, ge=1)
    pool_size: int = Field(20, ge=1)
    top_k: int = Field(5, ge=1)
    rerank_mode: RerankMode = RerankMode.DENSE_ONLY
    listwise_window: int = Field(20, ge=2)
    listwise_step: int = Field(10, ge=1)

    # Verification
    tau_entail: float = Field(0.50, ge=0, le=1)
    min_claim_precision: float = Field(0.50, ge=0, le=1)

    # Models (used only by the ``hf`` backend)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_temperature: float = Field(1.0, gt=0)
    llm_model: str = "Qwen/Qwen3-4B"
    llm_quantization: Quantization = Quantization.NF4
    llm_gguf_path: Path | None = None
    llm_max_new_tokens: int = Field(512, ge=16)
    seed: int = 13

    # Audit
    policy_version: str = "dpdp-2025.1"
    audit_retention_days: int = Field(365, ge=365)
