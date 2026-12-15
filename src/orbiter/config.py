from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Range3(ConfigModel):
    low: float = Field(gt=0)
    base: float = Field(gt=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self) -> "Range3":
        if not self.low <= self.base <= self.high:
            raise ValueError("range values must satisfy low <= base <= high")
        return self


class MobilityProfile(ConfigModel):
    speed_mps: Range3
    service_time_s: Range3
    route_factor: Range3
    provenance: str = Field(min_length=1)

    @model_validator(mode="after")
    def physical_route_factor(self) -> "MobilityProfile":
        if self.route_factor.low < 1.0:
            raise ValueError(
                "route factor cannot be smaller than geodesic distance (low >= 1)"
            )
        return self


class LLMEndpointConfig(ConfigModel):
    api_mode: Literal["responses", "chat_completions"] = "responses"
    base_url: str = "https://api.openai.com/v1"
    key_env: str = "OPENAI_API_KEY"
    model: str = Field(min_length=1)
    structured_output: Literal["json_schema", "json_object"] = "json_object"
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_output_tokens: int = Field(default=2048, ge=1)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=1.0, ge=0)
    store: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def resolved_api_key(self) -> str:
        key = os.getenv(self.key_env)
        if not key:
            raise RuntimeError("missing_provider_key")
        return key


class AgentSettings(ConfigModel):
    opportunity_cost: bool = False
    max_reasoning_rounds: int = Field(default=6, ge=1)
    max_evidence_calls: int = Field(default=12, ge=1)
    hypothesis_min_size: int = Field(default=3, ge=2)
    historical_k: int = Field(default=50, ge=1)
    min_history_samples: int = Field(default=30, ge=1)
    waiting_tail_quantile: float = Field(default=0.95, gt=0.5, lt=1.0)
    waiting_min_percentile_gap: float = Field(default=0.1, ge=0.0, le=1.0)
    neighborhood_radius_quantile: float = Field(default=0.5, gt=0.0, lt=1.0)
    conflict_candidate_count_tolerance: int = Field(default=3, ge=0)


class Settings(ConfigModel):
    agent: AgentSettings = AgentSettings()
    controller: LLMEndpointConfig | None = None
    critic: LLMEndpointConfig | None = None
    mobility: MobilityProfile
