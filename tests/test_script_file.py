"""Tests for saving and loading script files."""

from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.script_file import ScriptFileError, load_script, save_script


def test_save_then_load_round_trips(valid_script: Script, tmp_path: Path) -> None:
    path = tmp_path / "gta" / "script.json"  # folder does not exist yet
    save_script(valid_script, path)
    assert load_script(path) == valid_script


def test_missing_file_says_how_to_create_it(tmp_path: Path) -> None:
    path = tmp_path / "script.json"
    with pytest.raises(ScriptFileError) as exc_info:
        load_script(path)
    message = str(exc_info.value)
    assert f"Script file not found: {path}" in message
    assert f"--save {path}" in message


def test_invalid_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "script.json"
    path.write_text('{"title": "only a title"}', encoding="utf-8")
    with pytest.raises(ScriptFileError, match="not a valid script file"):
        load_script(path)
