"""Pydantic models for pipeline results."""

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
