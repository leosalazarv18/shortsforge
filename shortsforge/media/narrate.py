"""Narration step: voice-over plus captions for a script or plain text.

CLI (no API key needed):
    python -m shortsforge.media.narrate --script output/script.json
    python -m shortsforge.media.narrate "Any text you want to hear"
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from shortsforge.media.captions import make_captions
from shortsforge.media.models import Captions, VoiceOver
from shortsforge.media.tts import narration_text, synthesize_voice
from shortsforge.script_file import ScriptFileError, load_script

TARGET_SECONDS = (30.0, 45.0)
DEFAULT_OUT_DIR = Path("output/narration")


class Narration(BaseModel):
    """The audio and captions produced for one script."""

    voice_over: VoiceOver
    captions: Captions

    @property
    def in_target_length(self) -> bool:
        low, high = TARGET_SECONDS
        return low <= self.captions.audio_duration <= high


CAPTIONS_JSON = "captions.json"


def narrate(text: str, out_dir: Path) -> Narration:
    """Synthesize `text` to out_dir/voice.mp3 and caption it.

    Writes captions.srt (for any video player) and captions.json (word timings for assembly).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    voice_over = synthesize_voice(text, out_dir / "voice.mp3")
    captions = make_captions(voice_over.audio_path, text, out_dir / "captions.srt")
    (out_dir / CAPTIONS_JSON).write_text(captions.model_dump_json(indent=2), encoding="utf-8")
    return Narration(voice_over=voice_over, captions=captions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a voice-over and captions.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="Text to speak")
    source.add_argument("--script", type=Path, help="A Script JSON file (from script_loop --save)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help=f"Output folder (default {DEFAULT_OUT_DIR})")
    args = parser.parse_args()

    load_dotenv()
    if args.script:
        try:
            script = load_script(args.script)
        except ScriptFileError as exc:
            parser.exit(status=1, message=f"Error: {exc}\n")
        text = narration_text(script)
    else:
        text = args.text

    result = narrate(text, args.out)
    duration = result.captions.audio_duration
    print(f"Voice:    {result.voice_over.audio_path} ({result.voice_over.voice})")
    print(f"Captions: {result.captions.srt_path} ({len(result.captions.chunks)} subtitles, {len(result.captions.words)} words)")
    print(f"Duration: {duration:.1f}s")
    if result.captions.dropped_words:
        print(f"Note: ignored {result.captions.dropped_words} word(s) Whisper heard that are not in the script.")
    if args.script and not result.in_target_length:
        low, high = TARGET_SECONDS
        print(f"Warning: a Short should be {low:.0f}-{high:.0f}s; this narration is {duration:.1f}s.")


if __name__ == "__main__":
    main()
