"""
Generates one reference .wav for each voice in a multi-speaker VITS checkpoint,
using the running VITS server itself, and saves them in the XTTS voices folder
(<name>.wav) so XTTS can clone them and speak Spanish/English with the same timbre.

Before running it:
- The VITS server (tts_servers/vits/api.py) must be running.
- Run it from the repo root:  python tools/generate_voice_clips.py

Files that already exist are skipped; to regenerate one, delete it first.

Notice: only clone voices you have the right to use (your own voice, voices
whose license allows it, or models trained on freely usable data).
"""

import os
import re
import json
import time
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SPEAKERS_JSON = os.getenv("VITS_SPEAKERS_JSON", os.path.join("tts_servers", "vits", "vits-src", "config.json"))
OUTPUT_DIR = os.getenv("XTTS_VOICES_DIR", os.path.join("tts_servers", "xtts", "voices"))
VITS_URL = os.getenv("URL_VITS", "http://127.0.0.1:8000").rstrip("/") + "/tts"
REFERENCE_SENTENCE = "こんにちは、今日もよろしくお願いします。少し長めの文章で声の特徴を覚えてもらいます。"

# Some checkpoints name their speakers "<kana> <Name> (<Source>)": only <Name>
# is kept. If the name doesn't follow that format, it's used as is.
NAME_PATTERN = re.compile(r"^\S+\s+(.+?)\s*\([^)]*\)$")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(SPEAKERS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    voices = {}
    for raw_name, speaker_id in data["speakers"].items():
        m = NAME_PATTERN.match(raw_name)
        clean_name = m.group(1) if m else raw_name
        voices[clean_name] = speaker_id

    print(f"Voices to generate: {len(voices)}")

    ok, failed = 0, []
    total_start = time.time()
    for i, (name, speaker_id) in enumerate(voices.items(), 1):
        output_path = os.path.join(OUTPUT_DIR, f"{name}.wav")
        if os.path.exists(output_path):
            print(f"[{i}/{len(voices)}] {name} (id {speaker_id}) - already exists, skipped")
            ok += 1
            continue
        try:
            t0 = time.time()
            resp = requests.post(VITS_URL, json={"text": REFERENCE_SENTENCE, "speaker_id": speaker_id}, timeout=60)
            if resp.status_code == 200 and len(resp.content) > 1000:
                with open(output_path, "wb") as f:
                    f.write(resp.content)
                print(f"[{i}/{len(voices)}] {name} (id {speaker_id}) - OK ({len(resp.content)} bytes, {time.time()-t0:.1f}s)")
                ok += 1
            else:
                print(f"[{i}/{len(voices)}] {name} (id {speaker_id}) - FAILED status={resp.status_code} len={len(resp.content)}")
                failed.append(name)
        except Exception as e:
            print(f"[{i}/{len(voices)}] {name} (id {speaker_id}) - ERROR: {e}")
            failed.append(name)

    print(f"\nDone. {ok}/{len(voices)} voices generated in {time.time()-total_start:.1f}s")
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
