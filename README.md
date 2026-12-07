# ShortsForge

> **Status: in progress** — the writer agent is done; the reviewer agent is next.

ShortsForge turns a topic into a vertical (1080x1920) YouTube Short with a
multi-agent pipeline:

1. **Writer agent** (Claude API) drafts the script as structured JSON.
2. **Reviewer agent** scores it 1–10 and requests a rewrite below 7 (max 2 retries).
3. **edge-tts** generates the voice-over; **faster-whisper** produces timed captions.
4. **Pexels** supplies background clips; **ffmpeg** assembles the final MP4.
5. Every run is logged to **SQLite** (tokens, USD cost, duration, status, errors)
   and shown on a small **FastAPI** dashboard.

## Progress

- [x] Project skeleton, rules ([CLAUDE.md](CLAUDE.md)) and pytest setup
- [x] Writer agent: Pydantic-validated script via Claude structured outputs,
      one retry on invalid output, per-call token and USD cost tracking
- [ ] Reviewer agent and write → review → rewrite loop
- [ ] Voice-over (edge-tts) and captions (faster-whisper)
- [ ] Background clips (Pexels) and video assembly (ffmpeg)
- [ ] SQLite run log and FastAPI dashboard

## Setup

Requires Python 3.12 and ffmpeg.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your API keys
pytest
```

Tests mock every external API, so `pytest` runs offline with no keys.

## Usage

Generate a script with the writer agent (needs `ANTHROPIC_API_KEY` in `.env`):

```bash
python -m shortsforge.agents.writer "3 Minecraft facts"
```

It prints the script as JSON, followed by the model, token counts and cost.
The model is set by `WRITER_MODEL` in `.env` (default `claude-haiku-5-5`).

## Project layout

| Path | Purpose |
|---|---|
| `shortsforge/agents/` | Writer and reviewer agents, Pydantic models, pricing |
| `shortsforge/media/` | TTS, captions, stock clips, ffmpeg assembly |
| `shortsforge/pipeline/` | Orchestration and SQLite run logging |
| `prompts/` | Prompt templates as plain text |
| `tests/` | pytest suite with mocked APIs |
