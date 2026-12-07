"""Tests for the write -> review -> rewrite loop. Agents are replaced by fakes: no API calls."""

from pathlib import Path

import pytest

from shortsforge.agents.models import LLMUsage, ReviewResult, Script
from shortsforge.pipeline import script_loop
from shortsforge.pipeline.script_loop import MAX_REWRITES, generate_reviewed_script


def usage(cost: float) -> LLMUsage:
    return LLMUsage(model="claude-haiku-5-5", input_tokens=100, output_tokens=50, cost_usd=cost)


class FakeAgents:
    """Writer and reviewer fakes. The reviewer returns the given scores in order."""

    def __init__(self, script: Script, scores: list[int]) -> None:
        self.script = script
        self.scores = scores
        self.feedback_seen: list[str | None] = []
        self.revised_titles: list[str | None] = []

    def write(self, topic: str, feedback: str | None, previous_script: Script | None) -> tuple[Script, LLMUsage]:
        self.feedback_seen.append(feedback)
        self.revised_titles.append(previous_script.title if previous_script else None)
        draft = len(self.feedback_seen)
        return self.script.model_copy(update={"title": f"Draft {draft}"}), usage(0.001)

    def review(self, topic: str, script: Script) -> tuple[ReviewResult, LLMUsage]:
        score = self.scores[len(self.feedback_seen) - 1]
        return ReviewResult(feedback=f"fix {script.title}", score=score), usage(0.002)


def run(agents: FakeAgents) -> script_loop.ReviewedScript:
    return generate_reviewed_script("topic", write=agents.write, review=agents.review)


def test_approved_on_first_draft(valid_script: Script) -> None:
    agents = FakeAgents(valid_script, scores=[8])

    result = run(agents)

    assert result.approved is True
    assert result.rewrites == 0
    assert result.script.title == "Draft 1"
    assert agents.feedback_seen == [None]
    assert len(result.usages) == 2
    assert result.total_cost_usd == pytest.approx(0.003)


def test_rewrite_uses_reviewer_feedback_then_passes(valid_script: Script) -> None:
    agents = FakeAgents(valid_script, scores=[5, 7])

    result = run(agents)

    assert result.approved is True
    assert result.rewrites == 1
    assert result.script.title == "Draft 2"
    assert agents.feedback_seen == [None, "fix Draft 1"]  # feedback flows writer <- reviewer
    assert agents.revised_titles == [None, "Draft 1"]  # the writer revises its draft


def test_rewrite_revises_best_draft_not_a_worse_one(valid_script: Script) -> None:
    agents = FakeAgents(valid_script, scores=[6, 3, 5])

    run(agents)

    # Draft 2 scored worse, so the third write revises Draft 1 with Draft 1's feedback.
    assert agents.revised_titles == [None, "Draft 1", "Draft 1"]
    assert agents.feedback_seen == [None, "fix Draft 1", "fix Draft 1"]


def test_gives_up_after_max_rewrites_and_returns_best_draft(valid_script: Script) -> None:
    agents = FakeAgents(valid_script, scores=[4, 6, 5])

    result = run(agents)

    assert result.approved is False
    assert result.rewrites == MAX_REWRITES
    assert len(agents.feedback_seen) == MAX_REWRITES + 1  # 1 draft + 2 rewrites, no more
    assert result.script.title == "Draft 2"  # highest score (6), not the last draft
    assert result.review.score == 6
    assert len(result.usages) == 6
    assert result.total_cost_usd == pytest.approx(3 * (0.001 + 0.002))
    assert result.total_tokens == 6 * 150


def test_tie_prefers_newer_draft(valid_script: Script) -> None:
    result = run(FakeAgents(valid_script, scores=[6, 6, 3]))
    assert result.script.title == "Draft 2"


def test_save_script_round_trips(valid_script: Script, tmp_path: Path) -> None:
    path = tmp_path / "gta" / "script.json"

    script_loop.save_script(valid_script, path)

    assert Script.model_validate_json(path.read_text(encoding="utf-8")) == valid_script


def test_cli_without_api_key_exits_with_clear_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(script_loop, "load_dotenv", lambda: None)
    monkeypatch.setattr("sys.argv", ["script_loop", "topic"])

    with pytest.raises(SystemExit) as exc_info:
        script_loop.main()

    assert exc_info.value.code == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
