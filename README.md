# ShortsForge

> **Status: in progress** — one command turns a topic into an MP4, logs the run to SQLite, and a FastAPI dashboard shows every run.

ShortsForge turns a topic into a vertical (1080x1920) YouTube Short with a
multi-agent pipeline:

1. **Writer agent** (Claude API) drafts the script as structured JSON.
2. **Reviewer agent** scores it 1–10 and requests a rewrite below 7 (max 2 retries).
3. **edge-tts** generates the voice-over; **faster-whisper** produces timed captions.
4. **Pixabay** supplies background clips (with a generated-gradient fallback);
   **ffmpeg** assembles the final MP4.
5. Every run is logged to **SQLite** (tokens, USD cost, duration, status, errors)
   and shown on a small **FastAPI** dashboard.

## Progress

- [x] Project skeleton, rules ([CLAUDE.md](CLAUDE.md)) and pytest setup
- [x] Writer agent: Pydantic-validated script via Claude structured outputs,
      one retry on invalid output, per-call token and USD cost tracking
- [x] Reviewer agent (1-10 rubric score) and write → review → rewrite loop
      (rewrite below 7, max 2 rewrites, best draft kept, total cost per run)
- [x] Voice-over (edge-tts) and captions (faster-whisper word timestamps → 1-3 word SRT subtitles)
- [x] Background clips: Pixabay behind a swappable `ClipSource` interface, 24h search
      cache, portrait-first selection, credits file, keyless ffmpeg gradient fallback
- [x] Video assembly: clips fitted to 1080x1920 on the narration timeline, captions drawn
      with Pillow and overlaid by ffmpeg (works even with ffmpeg builds that lack text filters)
- [x] One command from topic to MP4, stopping on unapproved scripts, one folder per run
- [x] SQLite run log: every run (completed, rejected or failed) with score, tokens, cost, timing and errors
- [x] FastAPI dashboard: runs table with totals, a page per run (feedback, script, video), JSON API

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

Make a Short from a topic in one command (needs `ANTHROPIC_API_KEY`; `PIXABAY_API_KEY` is optional):

```bash
python -m shortsforge.pipeline.run "3 GTA VI details you missed"
```

Each run gets its own folder, e.g. `output/runs/20261207-153000-3-gta-vi-details-you-missed/`,
holding `script.json`, `review.json`, `voice.mp3`, `captions.srt`, `captions.json`,
`clips.json`, `credits.txt` and `short.mp4`. If the reviewer doesn't approve the script
(score below 7), the run stops before any audio or video work, keeps the script and the
feedback, and exits with code 2; add `--allow-unapproved` to make the video anyway.

Every run is logged to `output/runs.db` (SQLite), including rejected and failed ones,
with its status, review score, rewrites, LLM calls, tokens, USD cost, duration, audio
length, video path and any error. List the latest runs with:

```bash
python -m shortsforge.pipeline.run_log
```

Or open the dashboard at http://127.0.0.1:8000:

```bash
python -m shortsforge.dashboard.app
```

It shows totals (approval rate, average score and narration length, total cost), a
table of runs, and a page per run with the reviewer's feedback, the script, any error
and the video. The same data is available as JSON at `/api/runs`, `/api/runs/{id}` and
`/api/stats`. It listens on 127.0.0.1 only, since it has no login.

The steps can also be run one at a time:

Generate a script with the writer agent (needs `ANTHROPIC_API_KEY` in `.env`):

```bash
python -m shortsforge.agents.writer "3 Minecraft facts"
```

It prints the script as JSON, followed by the model, token counts and cost.

Run the full write → review → rewrite loop:

```bash
python -m shortsforge.pipeline.script_loop "3 Minecraft facts"
```

It prints the best script, its review score and feedback, how many rewrites it
took, and the total tokens and cost of every LLM call. Models are set by
`WRITER_MODEL` and `REVIEWER_MODEL` in `.env` (default `claude-haiku-5-5`).
Add `--save output/my-short/script.json` to keep the script for the next step.

Make the voice-over and captions (no API key needed):

```bash
python -m shortsforge.media.narrate --script output/my-short/script.json --out output/my-short
python -m shortsforge.media.narrate "Or any text you want to hear"
```

This writes `voice.mp3` and `captions.srt` and prints the narration length.
The voice is set by `TTS_VOICE` and `TTS_RATE`, the Whisper model by `WHISPER_MODEL`.
The first run downloads the Whisper model (`base.en`, about 150 MB).

Find a background clip for each script line:

```bash
python -m shortsforge.media.clips --script output/my-short/script.json --out output/my-short
```

It uses Pixabay when `PIXABAY_API_KEY` is set and falls back to a generated
gradient background otherwise, so it never blocks. It writes `clips.json` and
`credits.txt` (Pixabay asks you to credit where videos come from).

Assemble the final Short:

```bash
python -m shortsforge.media.assemble --dir output/my-short
```

It reads `script.json`, `voice.mp3`, `captions.json` and `clips.json` from that folder
and writes `short.mp4` (1080x1920, H.264 + AAC). Captions are bold white text with a
black outline, shown 1-3 words at a time in sync with the voice.

## Project layout

| Path | Purpose |
|---|---|
| `shortsforge/agents/` | Writer and reviewer agents, shared Claude call helper, models, pricing |
| `shortsforge/media/` | Voice-over, captions, clip sources (Pixabay, generated), timeline, ffmpeg assembly |
| `shortsforge/pipeline/` | Write → review → rewrite loop, one-command pipeline, SQLite run log |
| `shortsforge/dashboard/` | FastAPI dashboard over the run log (HTML pages and JSON API) |
| `prompts/` | Prompt templates as plain text |
| `tests/` | pytest suite with mocked APIs |
