"""Pydantic models for pipeline results."""

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from shortsforge.agents.models import LLMUsage, ReviewResult, Script


class ReviewedScript(BaseModel):
    """Outcome of the write -> review -> rewrite loop."""

    script: Script = Field(description="The best-scoring draft.")
    review: ReviewResult = Field(description="The review of that draft.")
    approved: bool = Field(description="True if the best draft reached the pass score.")
    rewrites: int = Field(ge=0, description="How many rewrites the writer did after the first draft.")
    usages: list[LLMUsage] = Field(description="Every LLM call made, in order (writer and reviewer).")

    @computed_field
    @property
    def total_cost_usd(self) -> float:
        return sum(usage.cost_usd for usage in self.usages)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return sum(usage.input_tokens + usage.output_tokens for usage in self.usages)


class RunRecord(BaseModel):
    """One row of the run log: what a pipeline run did, cost and produced."""

    id: int | None = Field(default=None, description="Set by the database.")
    topic: str
    status: Literal["completed", "rejected", "failed"]
    started_at: datetime
    duration_seconds: float = Field(ge=0)
    run_dir: Path
    title: str | None = None
    score: int | None = Field(default=None, ge=1, le=10)
    approved: bool | None = None
    rewrites: int | None = Field(default=None, ge=0)
    feedback: str | None = None
    llm_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    audio_seconds: float | None = None
    video_path: Path | None = None
    error: str | None = Field(default=None, description="Why a failed run stopped.")
