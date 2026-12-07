"""Write -> review -> rewrite loop between the writer and reviewer agents.

CLI: python -m shortsforge.pipeline.script_loop "3 Minecraft facts"
"""

import argparse
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

from shortsforge.agents.llm import MISSING_KEY_MESSAGE, has_api_key
from shortsforge.agents.models import LLMUsage, ReviewResult, Script
from shortsforge.agents.reviewer import is_approved, review_script
from shortsforge.agents.writer import write_script
from shortsforge.pipeline.models import ReviewedScript

MAX_REWRITES = 2

WriteFn = Callable[[str, str | None, Script | None], tuple[Script, LLMUsage]]
ReviewFn = Callable[[str, Script], tuple[ReviewResult, LLMUsage]]


def generate_reviewed_script(
    topic: str,
    *,
    write: WriteFn = write_script,
    review: ReviewFn = review_script,
) -> ReviewedScript:
    """Draft a script, review it, and revise it with the reviewer's feedback until it passes.

    Each rewrite revises the best draft so far (with that draft's feedback), so a weaker
    rewrite can't drag the next one backwards. Stops at the first draft scoring >= the pass score, or after MAX_REWRITES rewrites.
    If no draft passes, returns the best-scoring one with approved=False so the caller
    decides what to do. `write` and `review` are injectable for testing.
    """
    usages: list[LLMUsage] = []
    best: tuple[Script, ReviewResult] | None = None
    rewrites = 0

    for rewrites in range(MAX_REWRITES + 1):
        previous_script, feedback = (best[0], best[1].feedback) if best else (None, None)
        script, write_usage = write(topic, feedback, previous_script)
        verdict, review_usage = review(topic, script)
        usages += [write_usage, review_usage]

        # On a tie, prefer the newer draft: it already addressed earlier feedback.
        if best is None or verdict.score >= best[1].score:
            best = (script, verdict)
        if is_approved(verdict):
            break

    assert best is not None  # the loop always runs at least once
    best_script, best_review = best
    return ReviewedScript(
        script=best_script,
        review=best_review,
        approved=is_approved(best_review),
        rewrites=rewrites,
        usages=usages,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Write and review a YouTube Short script with Claude.")
    parser.add_argument("topic", help='e.g. "3 Minecraft facts"')
    parser.add_argument("--save", type=Path, help="Write the best script as JSON to this file")
    args = parser.parse_args()

    load_dotenv()
    if not has_api_key():
        parser.exit(status=1, message=MISSING_KEY_MESSAGE)

    result = generate_reviewed_script(args.topic)
    print(result.script.model_dump_json(indent=2))
    status = "APPROVED" if result.approved else "NOT APPROVED (best draft shown)"
    print(f"\nReview: {result.review.score}/10 - {status} after {result.rewrites} rewrite(s)")
    print(f"Feedback: {result.review.feedback}")
    print(f"\nLLM calls: {len(result.usages)} | tokens: {result.total_tokens} | cost: ${result.total_cost_usd:.6f}")
    if args.save:
        save_script(result.script, args.save)
        print(f"Saved script to {args.save}")


def save_script(script: Script, path: Path) -> None:
    """Write a script as JSON so later steps (e.g. narrate --script) can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
