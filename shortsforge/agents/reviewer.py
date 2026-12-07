"""Reviewer agent: scores a Script 1-10 and gives the writer actionable feedback."""

import os
from pathlib import Path
from string import Template

import anthropic

from shortsforge.agents.llm import MAX_ATTEMPTS, StructuredOutputError, call_structured
from shortsforge.agents.models import LLMUsage, ReviewResult, Script

DEFAULT_REVIEWER_MODEL = "claude-haiku-5-5"
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "reviewer.txt"
PASS_SCORE = 7


class ReviewError(RuntimeError):
    """Raised when the model fails to return a valid ReviewResult after all attempts."""


def get_reviewer_model() -> str:
    """Model name from the REVIEWER_MODEL env var, with a cheap default."""
    return os.environ.get("REVIEWER_MODEL") or DEFAULT_REVIEWER_MODEL


def is_approved(review: ReviewResult) -> bool:
    """The pass/fail rule lives in code, not in the model's judgement."""
    return review.score >= PASS_SCORE


def build_prompt(topic: str, script: Script, previous_error: str | None = None) -> str:
    """Render prompts/reviewer.txt with the topic and the script as JSON."""
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    prompt = template.substitute(topic=topic, script=script.model_dump_json(indent=2))
    if previous_error:
        prompt += f"\n\nYour previous answer did not pass validation. Fix these problems:\n{previous_error}"
    return prompt


def review_script(
    topic: str,
    script: Script,
    *,
    client: anthropic.Anthropic | None = None,
) -> tuple[ReviewResult, LLMUsage]:
    """Ask Claude to review `script` and return the verdict with its usage and cost."""
    client = client or anthropic.Anthropic()
    model = get_reviewer_model()
    try:
        return call_structured(
            client,
            model,
            lambda previous_error: build_prompt(topic, script, previous_error),
            ReviewResult,
        )
    except StructuredOutputError as exc:
        raise ReviewError(
            f"Reviewer model {model} returned an invalid review {MAX_ATTEMPTS} times for topic {topic!r}.\n{exc}"
        ) from exc
