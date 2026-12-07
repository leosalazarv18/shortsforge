"""Writer agent: turns a topic into a validated Short script using Claude.

CLI: python -m shortsforge.agents.writer "3 Minecraft facts"
"""

import argparse
import os
from pathlib import Path
from string import Template

import anthropic
from dotenv import load_dotenv

from shortsforge.agents.llm import (
    MAX_ATTEMPTS,
    MISSING_KEY_MESSAGE,
    StructuredOutputError,
    call_structured,
    has_api_key,
)
from shortsforge.agents.models import DraftScript, LLMUsage, Script

DEFAULT_WRITER_MODEL = "claude-haiku-5-5"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
PROMPT_PATH = PROMPTS_DIR / "writer.txt"
REVISION_PROMPT_PATH = PROMPTS_DIR / "writer_revision.txt"


class ScriptGenerationError(RuntimeError):
    """Raised when the model fails to return a valid Script after all attempts."""


def get_writer_model() -> str:
    """Model name from the WRITER_MODEL env var, with a cheap default."""
    return os.environ.get("WRITER_MODEL") or DEFAULT_WRITER_MODEL


def build_prompt(
    topic: str,
    feedback: str | None = None,
    previous_error: str | None = None,
    previous_script: Script | None = None,
) -> str:
    """Render prompts/writer.txt with the topic and optional rewrite instructions.

    With `previous_script`, the writer revises that draft (prompts/writer_revision.txt)
    instead of writing a new one from scratch.
    """
    extra: list[str] = []
    if previous_script is not None:
        revision = Template(REVISION_PROMPT_PATH.read_text(encoding="utf-8"))
        extra.append(
            revision.substitute(
                previous_script=previous_script.model_dump_json(indent=2),
                feedback=feedback or "(no feedback given)",
            )
        )
    elif feedback:
        extra.append(f"\nA reviewer rejected an earlier draft. Rewrite it and fix this feedback:\n{feedback}")
    if previous_error:
        extra.append(
            "\nYour previous answer did not pass validation. Fix these problems:\n" + previous_error
        )
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    return template.substitute(topic=topic, feedback="\n".join(extra))


def write_script(
    topic: str,
    feedback: str | None = None,
    previous_script: Script | None = None,
    *,
    client: anthropic.Anthropic | None = None,
) -> tuple[Script, LLMUsage]:
    """Ask Claude for a Short script about `topic` and return it with its usage and cost.

    `feedback` comes from the reviewer agent when it asks for a rewrite, and
    `previous_script` is the draft it reviewed, so the writer revises rather than restarts.
    `client` can be injected (tests pass a mock); by default one is built from the environment.
    Invalid output (including a script outside the 30-45 second word range) is retried once
    with the validation error fed back to the model.
    """
    client = client or anthropic.Anthropic()
    model = get_writer_model()
    try:
        draft, usage = call_structured(
            client,
            model,
            lambda previous_error: build_prompt(topic, feedback, previous_error, previous_script),
            DraftScript,
        )
    except StructuredOutputError as exc:
        raise ScriptGenerationError(
            f"Writer model {model} returned an invalid script {MAX_ATTEMPTS} times for topic {topic!r}.\n{exc}"
        ) from exc
    return Script.model_validate(draft.model_dump()), usage  # a plain Script from here on


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a YouTube Short script with Claude.")
    parser.add_argument("topic", help='e.g. "3 Minecraft facts"')
    parser.add_argument("--feedback", help="Optional rewrite instructions")
    args = parser.parse_args()

    load_dotenv()
    if not has_api_key():
        parser.exit(status=1, message=MISSING_KEY_MESSAGE)
    script, usage = write_script(args.topic, args.feedback)
    print(script.model_dump_json(indent=2))
    print(
        f"\nModel: {usage.model} | tokens in/out: {usage.input_tokens}/{usage.output_tokens}"
        f" | cost: ${usage.cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
