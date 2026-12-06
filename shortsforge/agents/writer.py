"""Writer agent: turns a topic into a validated Short script using Claude.

CLI: python -m shortsforge.agents.writer "3 Minecraft facts"
"""

import argparse
import os
from pathlib import Path
from string import Template

import anthropic
from dotenv import load_dotenv
from pydantic import ValidationError

from shortsforge.agents.models import LLMUsage, Script
from shortsforge.agents.pricing import compute_cost_usd

DEFAULT_WRITER_MODEL = "claude-haiku-5-5"
PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "writer.txt"
MAX_ATTEMPTS = 2  # first try + one retry
MAX_TOKENS = 16000


class ScriptGenerationError(RuntimeError):
    """Raised when the model fails to return a valid Script after all attempts."""


def get_writer_model() -> str:
    """Model name from the WRITER_MODEL env var, with a cheap default."""
    return os.environ.get("WRITER_MODEL") or DEFAULT_WRITER_MODEL


def build_prompt(topic: str, feedback: str | None = None, previous_error: str | None = None) -> str:
    """Render prompts/writer.txt with the topic and optional rewrite instructions."""
    extra: list[str] = []
    if feedback:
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
    *,
    client: anthropic.Anthropic | None = None,
) -> tuple[Script, LLMUsage]:
    """Ask Claude for a Short script about `topic` and return it with its usage and cost.

    `feedback` comes from the reviewer agent when it asks for a rewrite.
    `client` can be injected (tests pass a mock); by default one is built from the environment.
    Invalid output is retried once with the validation error fed back to the model.
    """
    client = client or anthropic.Anthropic()
    model = get_writer_model()
    input_tokens = 0
    output_tokens = 0
    last_error = ""

    for _ in range(MAX_ATTEMPTS):
        prompt = build_prompt(topic, feedback, previous_error=last_error or None)
        try:
            response = client.messages.parse(
                model=model,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
                output_format=Script,
            )
        except ValidationError as exc:
            # The SDK validates against Script client-side. Tokens of this failed call
            # are not returned to us, so they are missing from the usage total.
            last_error = str(exc)
            continue

        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        script = response.parsed_output
        if script is not None:
            usage = LLMUsage(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=compute_cost_usd(model, input_tokens, output_tokens),
            )
            return script, usage
        last_error = f"No JSON script in the response (stop_reason={response.stop_reason})."

    raise ScriptGenerationError(
        f"Writer model {model} returned an invalid script {MAX_ATTEMPTS} times for topic "
        f"{topic!r}. Last error:\n{last_error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a YouTube Short script with Claude.")
    parser.add_argument("topic", help='e.g. "3 Minecraft facts"')
    parser.add_argument("--feedback", help="Optional rewrite instructions")
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        parser.exit(
            status=1,
            message="Error: ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.\n",
        )
    script, usage = write_script(args.topic, args.feedback)
    print(script.model_dump_json(indent=2))
    print(
        f"\nModel: {usage.model} | tokens in/out: {usage.input_tokens}/{usage.output_tokens}"
        f" | cost: ${usage.cost_usd:.6f}"
    )


if __name__ == "__main__":
    main()
