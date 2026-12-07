"""Saving and loading a Script as JSON, shared by every CLI that passes scripts between steps."""

from pathlib import Path

from pydantic import ValidationError

from shortsforge.agents.models import Script


class ScriptFileError(RuntimeError):
    """A script file is missing or not a valid Script. The message says how to fix it."""


def save_script(script: Script, path: Path) -> None:
    """Write a script as JSON so later steps (narrate, clips) can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script.model_dump_json(indent=2), encoding="utf-8")


def load_script(path: Path) -> Script:
    """Read a script saved by `script_loop --save`, with a clear error if that fails."""
    if not path.is_file():
        raise ScriptFileError(
            f"Script file not found: {path}\n"
            f'Create it first with: python -m shortsforge.pipeline.script_loop "your topic" --save {path}'
        )
    try:
        return Script.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ScriptFileError(f"{path} is not a valid script file ({exc.error_count()} problem(s)):\n{exc}") from exc
