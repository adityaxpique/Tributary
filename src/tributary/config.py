"""Configuration (tributary.yaml) with sensible defaults for everything."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class MappingConfig(BaseModel):
    auto_approve_threshold: float = 0.9
    ignore_below: float = 0.45
    weights: dict[str, float] = Field(
        default_factory=lambda: {"name": 0.5, "type": 0.3, "overlap": 0.2, "llm": 0.3}
    )


class ResolveConfig(BaseModel):
    method: str = "fellegi_sunter"
    upper: float | None = None
    lower: float | None = None
    cohesion_threshold: float = 0.5
    max_llm_calls: int = 200
    min_labels_for_lr: int = 50
    survivorship: dict[str, str] = Field(default_factory=dict)  # "entity.field" -> rule


class LLMConfig(BaseModel):
    provider: str = "fake"
    model: str = "claude-sonnet-5-5"
    adjudication_model: str = "claude-haiku-5-5"


class Config(BaseModel):
    default_region: str = "IE"
    mapping: MappingConfig = Field(default_factory=MappingConfig)
    resolve: ResolveConfig = Field(default_factory=ResolveConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)


def load_config(path: Path | str | None = None) -> Config:
    candidates = [Path(path)] if path else [Path("tributary.yaml")]
    for p in candidates:
        if p.exists():
            return Config.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    return Config()
