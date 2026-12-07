# ShortsForge — project rules

Python pipeline: topic → writer agent (Claude) → reviewer agent (score 1–10, rewrite
if < 7, max 2 retries) → edge-tts voice → faster-whisper captions → stock clips
(Pixabay, with a generated-background fallback) → ffmpeg 1080x1920 MP4. Every run is
logged to SQLite and shown on a FastAPI dashboard.

## Layout
- `shortsforge/agents/` — writer and reviewer agents (Claude API calls only live here)
- `shortsforge/media/` — TTS, captions, stock clips, ffmpeg assembly. Clip providers
  implement the `ClipSource` interface (`media/clip_source.py`), so they can be swapped
- `shortsforge/pipeline/` — orchestration, retries, SQLite run logging
- `shortsforge/dashboard/` — FastAPI dashboard over the run log (read-only, localhost)
- `prompts/` — prompt templates as plain text files, versioned with the code
- `tests/` — pytest suite, one test module per source module

## Rules
- **Python 3.12.** Don't use features newer than 3.12.
- **Type hints everywhere**: every function signature and return type.
- **Pydantic for all data models** (scripts, review results, run records, config).
  No raw dicts crossing module boundaries.
- **Every module gets a pytest test**: `shortsforge/x/y.py` → `tests/x/test_y.py`
  (or `tests/test_y.py` while the suite is small).
- **External APIs are mocked in tests**: Anthropic, Pixabay, edge-tts, and any
  network call. Tests must pass offline with no API keys set. ffmpeg-dependent
  tests are marked and skipped if ffmpeg is missing.
- **Secrets only in `.env`** (loaded via python-dotenv). Never hard-code keys,
  never commit `.env`. New variables get added to `.env.example` with no value.
- **Small, focused commits**: one logical change per commit, imperative message
  (`Add reviewer agent retry loop`), tests passing before each commit.

## Commands
```bash
source .venv/bin/activate
pip install -r requirements.txt
pytest
```
