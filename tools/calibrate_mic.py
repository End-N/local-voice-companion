"""
Microphone calibration for the interruption (barge-in) detector.

Measures your room's noise and the level of YOUR voice as you really speak,
and computes the threshold the app should use. It exists because some mics
(a typical webcam mic, for instance) have a very high noise floor, around 0.05
peak, well above the 0.02 VOICE_THRESHOLD the app shipped with: with that,
every chunk counted as voice, the sentence never closed and recording hung.

Usage (from the repo root):  python tools/calibrate_mic.py
"""
import json
import os
import sys
import time

import numpy as np
import sounddevice as sd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SAMPLE_RATE = 16000
CHUNK_SECONDS = 0.1
# config_app.json lives at the repo root (one level above tools/)
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config_app.json")

# Same values as companion/gui.py (keep them in sync if they change there)
VIRTUAL_MICS = ("amm virtual", "anvsoft", "asignador de sonido",
                "controlador primario", "sound mapper", "primary sound")
PREFERRED_MIC = os.getenv("MIC_NAME", "")
SILENCE_FACTOR = 1.6


def pick_microphone():
    """Same logic as CompanionGUI._pick_microphone."""
    devices = sd.query_devices()

    def is_virtual(name):
        n = name.lower()
        return any(v in n for v in VIRTUAL_MICS)

    inputs = [(i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0]

    if PREFERRED_MIC:
        for i, d in inputs:
            if PREFERRED_MIC.lower() in d["name"].lower():
                return i, d["name"]
    default = sd.query_devices(kind="input")
    if not is_virtual(default["name"]):
        return None, default["name"] + " (default)"
    for i, d in inputs:
        if not is_virtual(d["name"]):
            return i, d["name"]
    return None, default["name"] + " (!! VIRTUAL: hears nothing)"


def level(chunk):
    """Peak of the chunk without its DC offset. Same as CompanionGUI._level."""
    x = np.asarray(chunk, dtype=np.float32).ravel()
    return float(np.max(np.abs(x - np.mean(x))))


def measure(stream, seconds, label):
    size = int(SAMPLE_RATE * CHUNK_SECONDS)
    total = int(seconds / CHUNK_SECONDS)
    levels = []
    for i in range(total):
        chunk, _ = stream.read(size)
        n = level(chunk)
        levels.append(n)
        bar = "#" * min(50, int(n * 400))
        print(f"\r  {label} {seconds - i * CHUNK_SECONDS:4.1f}s  {n:.4f} |{bar:<50}|",
              end="", flush=True)
    print()
    return np.array(levels)


def main():
    idx, name = pick_microphone()
    print(f"Microphone: {name}\n")
    if "!!" in name:
        print("That device is a virtual sound card and delivers silence.")
        print("Enable your real microphone in the Windows sound settings.")
        return 1

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=idx) as stream:
        stream.read(int(SAMPLE_RATE * 0.3))  # discard the startup

        print("1) BE QUIET. Measuring your room's noise (3 s)...")
        time.sleep(0.5)
        noise = measure(stream, 3.0, "silence")

        print("\n2) SPEAK the way you really talk to the assistant (5 s).")
        print("   Start when you see the countdown...")
        time.sleep(1.5)
        voice = measure(stream, 5.0, "speaking")

    n50, n90 = float(np.percentile(noise, 50)), float(np.percentile(noise, 90))
    # 40th percentile of the voice: the soft half of your speech, which is what
    # has to be detected. The median alone is too optimistic about pauses.
    v40, v80 = float(np.percentile(voice, 40)), float(np.percentile(voice, 80))

    print("\n" + "=" * 58)
    print(f"  room noise : median {n50:.4f}   high {n90:.4f}")
    print(f"  your voice : low    {v40:.4f}   high {v80:.4f}")
    separation = v40 / n90 if n90 > 0 else 0
    print(f"  voice/noise separation: {separation:.2f}x")
    print("=" * 58)

    if separation < 1.3:
        print("\nPROBLEM: your voice barely stands out from the mic's noise.")
        print("No calibration fixes that. Options, by impact:")
        print("  - Plug the mic directly into a motherboard USB port, not the monitor's hub.")
        print("  - Lower the mic volume in Windows (at 100 it amplifies its own noise).")
        print("  - Get closer to the mic, or use a headset with a microphone.")
        return 1

    # Threshold: geometric mean between the high noise and the soft part of your
    # voice. It leaves the same relative margin above and below.
    threshold = float(np.sqrt(n90 * v40))
    # And the end of sentence (threshold * SILENCE_FACTOR in companion/gui.py)
    # must stay below your soft voice: otherwise it cuts you off mid-word.
    if threshold * SILENCE_FACTOR > v40:
        threshold = v40 / SILENCE_FACTOR

    print(f"\nRecommended barge_in_threshold: {threshold:.4f}")
    if separation < 2.0:
        print("(the separation is tight: if it cuts you off mid-sentence, lower it a bit)")

    try:
        cfg = json.load(open(CONFIG, encoding="utf-8")) if os.path.exists(CONFIG) else {}
    except (OSError, ValueError) as e:
        print(f"Could not read config_app.json ({e}); nothing saved.")
        return 1

    print(f"Current value in config_app.json: {cfg.get('barge_in_threshold')}")
    if input("\nSave it? (y/n): ").strip().lower() not in ("y", "yes", "s", "si", "sí"):
        print("Nothing changed.")
        return 0

    cfg["barge_in_threshold"] = round(threshold, 4)
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("Saved. Close the app before opening it again: when it closes it")
    print("re-saves its own copy of the configuration and would overwrite this value.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
