"""Shared test fixtures."""

import pytest

from shortsforge.agents.models import Script


@pytest.fixture
def valid_script() -> Script:
    return Script.model_validate(
        {
            "title": "3 Minecraft Facts You Missed",
            "hook": "Creepers were a coding accident.",
            "lines": [
                {"text": "Notch mixed up the height and length of a pig.", "visual_keyword": "pixel pig"},
                {"text": "The result was a tall green mob that explodes.", "visual_keyword": "explosion"},
                {"text": "Endermen speak reversed English when they teleport.", "visual_keyword": "dark forest"},
                {"text": "Which fact surprised you most? Comment below.", "visual_keyword": "gaming setup"},
            ],
            "hashtags": ["#minecraft", "#gaming", "#shorts"],
        }
    )
