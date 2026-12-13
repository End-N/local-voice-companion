# reader.py — Reads aloud the text selected in any program, using the XTTS server.
#
# Usage: select text in ANY program (Word, text boxes, PDF, browser...) and press
# the hotkey for the language. The reader copies the selection, cleans it up,
# splits it into sentences and requests them from /tts_stream while playing, so
# reading starts in under a second and flows without gaps.
#
# Global hotkeys (work with any window in the foreground):
#   Ctrl+Alt+L  -> read the selection in SPANISH
#   Ctrl+Alt+K  -> read the selection in ENGLISH
#   Ctrl+Alt+P  -> stop (Esc also stops, but only while reading)
#   Ctrl+Alt+R  -> repeat the sentence being played and continue from there
#   Ctrl+Alt+.  -> faster (+0.10)
#   Ctrl+Alt+,  -> slower (-0.10)
#
# Needs the XTTS server running (scripts/start_xtts_server.bat).
# The chosen speed is saved in reader_config.json and remembered between sessions.

import ctypes
import json
import os
import queue
import re
import threading
import time
import winsound

import keyboard
import pyperclip
import requests
import sounddevice as sd

# Reads the .env at the repo root if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- Configuration -----------------------------------------------------------

SERVER_URL = os.getenv("URL_XTTS", "http://127.0.0.1:8001").rstrip("/") + "/tts_stream"
VOICE = os.getenv("XTTS_DEFAULT_VOICE", "default")
SAMPLE_RATE = 24000

# Per-sentence character limits of the XTTS tokenizer: above this the model
# warns about truncated audio and starts hallucinating. Longer sentences are
# split at punctuation before being sent.
LANGUAGE_LIMITS = {"es": 239, "en": 250}

HOTKEYS = {
    "read_es": "ctrl+alt+l",
    "read_en": "ctrl+alt+k",
    "stop": "ctrl+alt+p",
    "repeat": "ctrl+alt+r",
    "faster": "ctrl+alt+.",
    # The comma is written "comma": for the keyboard library a literal comma
    # separates hotkey sequences and leaves the key name empty.
    "slower": "ctrl+alt+comma",
}

SPEED_MIN, SPEED_MAX, SPEED_STEP = 0.5, 2.0, 0.1
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reader_config.json")

user32 = ctypes.windll.user32


def _load_speed():
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return float(json.load(f).get("speed", 1.0))
    except (OSError, ValueError):
        return 1.0


def _save_speed(speed):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"speed": round(speed, 2)}, f)
    except OSError:
        pass  # without persistent config nothing serious happens


# --- Cleaning up the captured text --------------------------------------------
# Text that comes out of text boxes and PDFs is messy: hard line breaks in the
# middle of sentences, words hyphenated at the end of a line, bullets... If that
# reaches XTTS raw, it adds odd pauses and "errors" that don't exist in the
# original, which is exactly what we DON'T want when proofreading a translation.

# Unicode paragraph separator (U+2029): it can't appear in copied text, so it's
# used as a temporary marker while line breaks are flattened.
PARAGRAPH_MARK = " "


def clean(text):
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    # Word uses a vertical tab (\x0b) for line breaks inside text boxes
    # (Shift+Enter); form feed (\x0c) shows up in PDFs as a page break.
    t = t.replace("\x0b", "\n").replace("\x0c", "\n")
    t = t.replace("­", "")  # invisible soft hyphen, typical in PDFs
    # Word hyphen-\nated at the end of a line -> whole word
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    # A double break is a real paragraph: protect it before flattening single ones
    t = re.sub(r"\n\s*\n+", PARAGRAPH_MARK, t)
    # Bullets and list numbering at the start of a line (they'd be read as "point one...")
    t = re.sub(r"^[ \t]*[•·▪‣○◦*–—-]+\s+", " ", t, flags=re.M)
    t = re.sub(r"^[ \t]*\d{1,3}[.)]\s+", " ", t, flags=re.M)
    # The remaining single breaks are line wraps, not sentence breaks
    t = t.replace("\n", " ")
    t = t.replace(PARAGRAPH_MARK, "\n")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def _split_long(sentence, limit):
    """Splits a sentence that exceeds the XTTS limit, looking for the most
    natural cut (semicolon > comma > colon > space) as close to the limit as possible."""
    parts = []
    rest = sentence.strip()
    while len(rest) > limit:
        cut = -1
        for sep in ("; ", ", ", ": ", " "):
            i = rest.rfind(sep, limit // 3, limit)
            if i != -1:
                cut = i + len(sep) - 1
                break
        if cut <= 0:
            cut = limit  # no separators: hard cut (almost impossible in real text)
        parts.append(rest[:cut + 1].strip())
        rest = rest[cut + 1:].strip()
    if rest:
        parts.append(rest)
    return parts


def split_sentences(text, language):
    """Clean text -> list of sentences suitable for XTTS (one request per sentence).
    Sentence by sentence, interruption is instant and 'repeat' makes sense."""
    limit = LANGUAGE_LIMITS.get(language, 250)
    sentences = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in re.split(r"(?<=[.!?…])\s+", paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= limit:
                sentences.append(sentence)
            else:
                sentences.extend(_split_long(sentence, limit))
    return sentences


# --- Capturing the selection --------------------------------------------------

def capture_selection():
    """Simulates Ctrl+C on the active window and returns the selected text,
    restoring the user's clipboard afterwards (if it held text)."""
    # Wait for the hotkey's keys to be released: if Alt is still held, the
    # simulated Ctrl+C would reach the app as Ctrl+Alt+C and copy nothing.
    start = time.time()
    while time.time() - start < 1.0 and (
        keyboard.is_pressed("ctrl") or keyboard.is_pressed("alt") or keyboard.is_pressed("shift")
    ):
        time.sleep(0.02)

    try:
        previous = pyperclip.paste()
    except pyperclip.PyperclipException:
        previous = ""

    # The clipboard sequence number changes with every real copy: it's the
    # reliable way to know whether Ctrl+C worked or nothing was selected.
    seq_before = user32.GetClipboardSequenceNumber()
    keyboard.send("ctrl+c")
    start = time.time()
    while time.time() - start < 0.6 and user32.GetClipboardSequenceNumber() == seq_before:
        time.sleep(0.02)
    if user32.GetClipboardSequenceNumber() == seq_before:
        return None  # nothing was copied (empty selection or the app ignores Ctrl+C)

    time.sleep(0.05)  # margin for the app to finish writing the content
    try:
        text = pyperclip.paste()
    except pyperclip.PyperclipException:
        return None

    # Delayed restore, so the copy isn't overwritten if the app was slow.
    # Known limitation: if you had an image (not text) on the clipboard, it
    # can't be restored and is lost.
    if previous:
        def _restore():
            time.sleep(0.3)
            try:
                pyperclip.copy(previous)
            except pyperclip.PyperclipException:
                pass
        threading.Thread(target=_restore, daemon=True).start()

    return text


# --- Reading engine -----------------------------------------------------------

class Reader:
    """Reading sessions with a synthesis -> playback pipeline. A generation
    counter invalidates the previous session instantly: stopping, repeating or
    starting a new selection cancels whatever was playing."""

    def __init__(self):
        self._gen = 0
        self._lock = threading.Lock()
        self.speed = _load_speed()
        self.reading = False
        # State of the last session, for "repeat from the current sentence"
        self._sentences = []
        self._language = "es"
        self._current_idx = 0

    # -- Hotkey commands (each one runs on its own thread) --

    def read_selection(self, language):
        text = capture_selection()
        if not text or not text.strip():
            winsound.MessageBeep(winsound.MB_ICONHAND)
            print("[⚠] No text captured. Was something selected?")
            return
        sentences = split_sentences(clean(text), language)
        if not sentences:
            winsound.MessageBeep(winsound.MB_ICONHAND)
            print("[⚠] The selection contains no readable text.")
            return
        print(f"\n[📋] Captured {len(sentences)} sentence(s) · language: {language} · speed: {self.speed:.2f}x")
        self._start(sentences, 0, language)

    def repeat(self):
        if not self._sentences:
            winsound.MessageBeep(winsound.MB_ICONHAND)
            print("[⚠] Nothing to repeat yet.")
            return
        idx = min(self._current_idx, len(self._sentences) - 1)
        print(f"\n[🔁] Repeating from sentence {idx + 1}...")
        self._start(self._sentences, idx, self._language)

    def stop(self):
        with self._lock:
            self._gen += 1
            was_reading = self.reading
            self.reading = False
        if was_reading:
            print("[⏹] Reading stopped.")

    def stop_if_reading(self):
        # Esc handler: it only acts while reading, so the everyday Esc
        # doesn't do anything strange.
        if self.reading:
            self.stop()

    def change_speed(self, delta):
        self.speed = round(max(SPEED_MIN, min(SPEED_MAX, self.speed + delta)), 2)
        _save_speed(self.speed)
        print(f"[⏩] Speed: {self.speed:.2f}x (applies from the next sentence)")

    # -- Internals --

    def _start(self, sentences, start, language):
        with self._lock:
            self._gen += 1
            gen = self._gen
            self._sentences = sentences
            self._language = language
            self._current_idx = start
            self.reading = True
        threading.Thread(target=self._session, args=(gen, sentences, start, language), daemon=True).start()

    def _is_current(self, gen):
        return gen == self._gen

    def _session(self, gen, sentences, start, language):
        # Queue of PCM chunks between the synthesis thread (this one) and the
        # playback thread. Bounded: since the server synthesizes faster than real
        # time, without a cap the whole text would end up synthesized in RAM and
        # the server's lock held far longer than needed.
        chunks = queue.Queue(maxsize=16)

        def play():
            with sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16") as output:
                while self._is_current(gen):
                    try:
                        item = chunks.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    kind, data = item
                    if kind == "sentence":
                        i, sentence = data
                        self._current_idx = i
                        print(f"[▶] ({i + 1}/{len(sentences)}) {sentence}")
                    elif self._is_current(gen):
                        output.write(data)

        player = threading.Thread(target=play, daemon=True)
        player.start()

        def put(item):
            # Guarded put: if the session was cancelled with the queue full, the
            # player no longer consumes and a plain put would hang.
            while self._is_current(gen):
                try:
                    chunks.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        try:
            for i in range(start, len(sentences)):
                if not self._is_current(gen):
                    break
                if not put(("sentence", (i, sentences[i]))):
                    break
                request = {
                    "text": sentences[i],
                    "language": language,
                    "voice": VOICE,
                    "speed": self.speed,
                }
                try:
                    with requests.post(SERVER_URL, json=request, stream=True, timeout=(5, 120)) as r:
                        r.raise_for_status()
                        # 9600 bytes = 0.2 s of audio: the granularity of cancellation
                        for chunk in r.iter_content(chunk_size=9600):
                            if not self._is_current(gen):
                                break
                            if chunk and not put(("audio", chunk)):
                                break
                except requests.RequestException as e:
                    winsound.MessageBeep(winsound.MB_ICONHAND)
                    print(f"[❌] Error talking to the XTTS server: {e}")
                    print("    Is the server running (scripts/start_xtts_server.bat)?")
                    break
        finally:
            try:
                chunks.put_nowait(None)
            except queue.Full:
                pass  # the player will exit anyway because of the generation change
            player.join()
            with self._lock:
                if self._is_current(gen):
                    self.reading = False
                    print("[✅] Done reading.\n")


# --- Startup ------------------------------------------------------------------

def _in_thread(function, *args):
    """`keyboard` callbacks run on its listener thread: anything slow there
    (capturing, network) would freeze the other hotkeys. Each command gets its own thread."""
    return lambda: threading.Thread(target=function, args=args, daemon=True).start()


if __name__ == "__main__":
    reader = Reader()

    keyboard.add_hotkey(HOTKEYS["read_es"], _in_thread(reader.read_selection, "es"))
    keyboard.add_hotkey(HOTKEYS["read_en"], _in_thread(reader.read_selection, "en"))
    keyboard.add_hotkey(HOTKEYS["stop"], reader.stop)
    keyboard.add_hotkey("esc", reader.stop_if_reading)
    keyboard.add_hotkey(HOTKEYS["repeat"], _in_thread(reader.repeat))
    keyboard.add_hotkey(HOTKEYS["faster"], lambda: reader.change_speed(+SPEED_STEP))
    keyboard.add_hotkey(HOTKEYS["slower"], lambda: reader.change_speed(-SPEED_STEP))

    print("=" * 60)
    print("   XTTS READER — select text in any program")
    print("=" * 60)
    print(f"  {HOTKEYS['read_es']:<14} read selection in SPANISH")
    print(f"  {HOTKEYS['read_en']:<14} read selection in ENGLISH")
    print(f"  {HOTKEYS['stop']:<14} stop (Esc too, while reading)")
    print(f"  {HOTKEYS['repeat']:<14} repeat current sentence and continue")
    print(f"  {HOTKEYS['faster']:<14} faster   {HOTKEYS['slower']} slower")
    print(f"\n  Current speed: {reader.speed:.2f}x · Voice: {VOICE}")
    print(f"  Server: {SERVER_URL}")
    print("\n  Keep this window open. Press Ctrl+C here to quit.\n")

    keyboard.wait()
