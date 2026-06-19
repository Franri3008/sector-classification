from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Paths(BaseModel):
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    outputs_dir: Path = ROOT / "data" / "outputs"
    sectors_csv: Path = ROOT / "sectors.csv"


class DropboxPaths(BaseModel):
    crunchbase: str = "/datalab (3)/crunchbase"
    regpat: str = "/datalab (3)/regpat"
    openalex: str = "/datalab (3)/openalex"


class TaxonomyProfile(BaseModel):
    """The set of sectors tags are classified *into*.

    Swapping taxonomies (NACE -> NVIDIA) only changes the target side of the
    pipeline; source adapters, tag descriptions and tag embeddings are
    taxonomy-independent and reused as-is.

    - ``hierarchical`` — NACE groups divisions under sections; NVIDIA is a flat
      list of industries. This drives whether enrichment batches per-group and
      whether the embed text / prompts mention a grouping level.
    - ``label`` / ``unit`` / ``unit_plural`` / ``group_noun`` feed the LLM prompts.
    - ``sectors_filename`` (relative to ROOT) and ``outputs_subdir`` keep each
      taxonomy's reference file and outputs apart. Sector-embedding and
      classification caches already disambiguate by the sectors-file hash, so
      they coexist under the shared ``data/processed`` tree without collision.
    """

    name: str
    label: str
    unit: str
    unit_plural: str
    group_noun: str = "group"
    hierarchical: bool = True
    code_desc: str = "Code identifying this sector."
    sectors_filename: str = "sectors.csv"
    outputs_subdir: str | None = None


PROFILES: dict[str, TaxonomyProfile] = {
    "nace": TaxonomyProfile(
        name="nace",
        label="NACE Rev. 2 sector divisions",
        unit="NACE division",
        unit_plural="NACE divisions",
        group_noun="section",
        hierarchical=True,
        code_desc="Two-digit NACE division code (e.g. '01', '62').",
        sectors_filename="sectors.csv",
        outputs_subdir=None,
    ),
    "nvidia": TaxonomyProfile(
        name="nvidia",
        label="NVIDIA industry sectors",
        unit="NVIDIA industry",
        unit_plural="NVIDIA industries",
        hierarchical=False,
        code_desc="NVIDIA industry code (e.g. 'NV01').",
        sectors_filename="nvidia/sectors.csv",
        outputs_subdir="nvidia",
    ),
}


class EmbeddingCfg(BaseModel):
    provider: Literal["customtools"] = "customtools"
    model: str = "text-embedding-3-large"
    batch_size: int = 1024
    rpm: int = 3000
    dim: int = 3072


class LLMCfg(BaseModel):
    backend: Literal["openai", "vllm"] = "openai"
    openai_model: str = "gpt-4o-mini"
    vllm_model: str = "gemma4"
    vllm_base_url: str = "http://localhost:8001/v1"
    rpm: int = 500
    max_concurrency: int = 8
    temperature: float = 0.0
    seed: int = 42
    schema_repair_retries: int = 1


class RankingCfg(BaseModel):
    top_n: int = 5  # embedding shortlist size handed to the verification gate
    min_similarity: float = 0.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_nested_delimiter="__", extra="ignore"
    )
    taxonomy: str = "nace"
    dropbox_token: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    paths: Paths = Field(default_factory=Paths)
    dropbox_paths: DropboxPaths = Field(default_factory=DropboxPaths)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    ranking: RankingCfg = Field(default_factory=RankingCfg)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _apply_taxonomy(self) -> Settings:
        if self.taxonomy not in PROFILES:
            raise ValueError(
                f"Unknown TAXONOMY {self.taxonomy!r}. Known: {sorted(PROFILES)}"
            )
        profile = PROFILES[self.taxonomy]
        # Point the sectors file + outputs dir at the active taxonomy. For nace
        # these resolve to the historical locations, so existing behaviour is
        # unchanged; nvidia gets nvidia/sectors.csv and data/outputs/nvidia/.
        self.paths.sectors_csv = self.paths.root / profile.sectors_filename
        if profile.outputs_subdir:
            self.paths.outputs_dir = self.paths.data_dir / "outputs" / profile.outputs_subdir
        return self

    @property
    def tax(self) -> TaxonomyProfile:
        return PROFILES[self.taxonomy]


def get_settings() -> Settings:
    return Settings()


settings = get_settings()
