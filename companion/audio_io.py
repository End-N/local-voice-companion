"""Low-level audio helpers: a WAV reader that understands float WAVs, a buffer
for audio that is still streaming in, and a clock of what has actually played."""

import queue
import struct

import numpy as np


# Our own WAV reader. The standard library's `wave` module only understands
# integer PCM, and VITS returns **32-bit float** (format 3, mono, 22050 Hz): with
# it, wave.open blew up with "unknown format: 3" on EVERY Japanese sentence and
# fell back to winsound. That had two consequences that seemed unrelated:
# Japanese couldn't be interrupted (winsound can't be stopped) and **the
# highlight never turned on**, because winsound doesn't count samples and the
# AudioClock stayed at None forever, which is the "not playing yet" signal.
def read_wav(path):
    """Returns (float32 samples in [-1, 1], sample rate). Understands 8, 16, 24
    and 32-bit PCM and 32/64-bit float. Mono stays a vector; stereo is (n, channels)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")

    fmt = channels = sample_rate = bits = None
    raw = None
    i = 12
    while i + 8 <= len(data):
        chunk_id = data[i:i + 4]
        size = int.from_bytes(data[i + 4:i + 8], "little")
        body = data[i + 8:i + 8 + size]
        if chunk_id == b"fmt ":
            fmt, channels, sample_rate = struct.unpack("<HHI", body[:8])
            bits = struct.unpack("<H", body[14:16])[0]
            if fmt == 0xFFFE and len(body) >= 26:
                # WAVE_FORMAT_EXTENSIBLE: the real format is in the trailing GUID
                fmt = struct.unpack("<H", body[24:26])[0]
        elif chunk_id == b"data":
            raw = body
            break
        i += 8 + size + (size % 2)   # chunks are padded to an even size

    if raw is None or not sample_rate:
        raise ValueError("WAV without data or without fmt header")

    if fmt == 3 and bits == 32:
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif fmt == 3 and bits == 64:
        samples = np.frombuffer(raw, dtype="<f8").astype(np.float32)
    elif fmt == 1 and bits == 16:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif fmt == 1 and bits == 32:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif fmt == 1 and bits == 8:
        samples = (np.frombuffer(raw, dtype="u1").astype(np.float32) - 128.0) / 128.0
    elif fmt == 1 and bits == 24:
        # Three bytes per sample: padded to four so they can be read in one go
        triplets = np.frombuffer(raw[:len(raw) - len(raw) % 3], dtype="u1")
        triplets = triplets.reshape(-1, 3)
        padded = np.zeros((len(triplets), 4), dtype="u1")
        padded[:, 1:] = triplets
        samples = padded.view("<i4").ravel().astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV: format {fmt}, {bits} bits")

    if channels and channels > 1:
        samples = samples[:len(samples) - len(samples) % channels]
        samples = samples.reshape(-1, channels)
    return samples, sample_rate


# Pipe between the thread that downloads XTTS audio and the one that plays it.
# With /tts the generation thread waited for the whole sentence before queueing
# anything; now it queues THIS as soon as the request opens and keeps adding
# chunks at the back while the player is already taking them from the front.
class AudioBuffer:
    """PCM chunks (int16, mono, 24 kHz) that arrive while playback is running."""

    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self._chunks = queue.Queue()
        self._closed = False
        self._bytes = 0

    def add(self, data):
        self._bytes += len(data)
        self._chunks.put(data)

    # Total audio duration in seconds, known only once the download has finished
    # (None until then). Since the server generates faster than real time
    # (RTF < 1), it's usually known halfway through playback, and the highlight
    # switches from estimating to following the audio exactly.
    def known_duration(self):
        if not self._closed:
            return None
        return (self._bytes // 2) / self.sample_rate

    def close(self):
        """Marks the end of the stream. Idempotent: closing twice is fine
        (normal end, network error and barge-in can all happen at once)."""
        if not self._closed:
            self._closed = True
            self._chunks.put(None)

    def read(self):
        """Blocking generator: yields chunks as they arrive and ends when the
        producer closes. If the producer died without closing, this would hang,
        so close() always goes in a finally."""
        while True:
            data = self._chunks.get()
            if data is None:
                return
            yield data


# Clock of the audio that has actually played, for word-by-word highlighting.
# The players feed it the samples they write to the sound card; the
# WordSynchronizer reads it from the UI thread (reading a float from another
# thread is safe in Python).
class AudioClock:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate
        self.samples = 0
        self.started = False

    def advance(self, n_samples):
        self.samples += n_samples
        self.started = True

    def seconds(self):
        """Seconds played, or None if the audio hasn't started yet (pre-buffering)."""
        return self.samples / self.sample_rate if self.started else None
