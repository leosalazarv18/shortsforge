# ShortsForge

> **Status: in progress** — Day 1: project skeleton.

ShortsForge turns a topic into a vertical (1080x1920) YouTube Short with a
multi-agent pipeline:

1. **Writer agent** (Claude API) drafts the script as structured JSON.
2. **Reviewer agent** scores it 1–10 and requests a rewrite below 7 (max 2 retries).
3. **edge-tts** generates the voice-over; **faster-whisper** produces timed captions.
4. **Pexels** supplies background clips; **ffmpeg** assembles the final MP4.
5. Every run is logged to **SQLite** (tokens, USD cost, duration, status, errors)
   and shown on a small **FastAPI** dashboard.

## Setup

Requires Python 3.12 and ffmpeg.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your API keys
pytest
```
