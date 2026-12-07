"""Pydantic data models shared by the writer and reviewer agents."""

from pydantic import BaseModel, Field, field_validator

MAX_WORDS_PER_LINE = 15
MAX_WORDS_PER_KEYWORD = 3


def _word_count(text: str) -> int:
    return len(text.split())


class ScriptLine(BaseModel):
    """One spoken line of the Short, paired with a stock-footage search term."""

    text: str = Field(description=f"One spoken sentence, at most {MAX_WORDS_PER_LINE} words.")
    visual_keyword: str = Field(
        description=f"1-{MAX_WORDS_PER_KEYWORD} words to search a stock video site, e.g. 'pixel forest'."
    )

    @field_validator("text")
    @classmethod
    def text_is_short(cls, value: str) -> str:
        words = _word_count(value)
        if words == 0 or words > MAX_WORDS_PER_LINE:
            raise ValueError(f"text must have 1-{MAX_WORDS_PER_LINE} words, got {words}")
        return value

    @field_validator("visual_keyword")
    @classmethod
    def keyword_is_short(cls, value: str) -> str:
        words = _word_count(value)
        if words == 0 or words > MAX_WORDS_PER_KEYWORD:
            raise ValueError(f"visual_keyword must have 1-{MAX_WORDS_PER_KEYWORD} words, got {words}")
        return value


class Script(BaseModel):
    """A complete Short script as produced by the writer agent."""

    title: str = Field(description="Video title, under 60 characters.")
    hook: str = Field(description="The line spoken in the first 3 seconds; must stop the scroll.")
    lines: list[ScriptLine] = Field(min_length=4, max_length=6, description="4 to 6 lines after the hook.")
    hashtags: list[str] = Field(min_length=3, max_length=5, description="3 to 5 hashtags, e.g. '#minecraft'.")


class ReviewResult(BaseModel):
    """The reviewer agent's verdict on a Script.

    `feedback` comes before `score` on purpose: the model writes its critique first and
    then scores it, so the number is grounded in the reasoning instead of the other way round.
    """

    feedback: str = Field(
        description="Specific, actionable fixes for the writer, most important first. "
        "If the script is strong, say briefly what works."
    )
    score: int = Field(ge=1, le=10, description="Overall quality from 1 (unusable) to 10 (ready to publish).")


class LLMUsage(BaseModel):
    """Token usage and cost of one agent call (summed over its retries)."""

    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
