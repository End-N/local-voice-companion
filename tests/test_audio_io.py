import struct

import numpy as np
import pytest

from companion.audio_io import read_wav, AudioBuffer, AudioClock


def write_wav(path, samples, sample_rate, fmt, bits, channels=1):
    data = samples.tobytes()
    block_align = channels * bits // 8
    header = (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
              + b"fmt " + struct.pack("<IHHIIHH", 16, fmt, channels, sample_rate,
                                      sample_rate * block_align, block_align, bits)
              + b"data" + struct.pack("<I", len(data)))
    path.write_bytes(header + data)


@pytest.mark.parametrize("fmt,bits,dtype,scale", [
    (1, 16, "<i2", 32767),
    (3, 32, "<f4", 1.0),    # what VITS returns
])
def test_read_wav_formats(tmp_path, fmt, bits, dtype, scale):
    wave = np.sin(np.linspace(0, 20, 2205)).astype(np.float32) * 0.5
    path = tmp_path / "a.wav"
    write_wav(path, (wave * scale).astype(dtype), 22050, fmt, bits)
    samples, rate = read_wav(path)
    assert rate == 22050 and samples.dtype == np.float32
    assert np.allclose(samples, wave, atol=1e-3)


def test_read_wav_stereo_shape(tmp_path):
    path = tmp_path / "s.wav"
    write_wav(path, np.zeros(200, dtype="<i2"), 16000, 1, 16, channels=2)
    samples, _ = read_wav(path)
    assert samples.shape == (100, 2)


def test_read_wav_rejects_other_files(tmp_path):
    path = tmp_path / "x.wav"
    path.write_bytes(b"not a wav at all")
    with pytest.raises(ValueError):
        read_wav(path)


def test_audio_buffer_streams_and_knows_its_duration():
    buf = AudioBuffer(sample_rate=24000)
    buf.add(b"\x00\x00" * 12000)
    assert buf.known_duration() is None      # still downloading
    buf.add(b"\x00\x00" * 12000)
    buf.close()
    buf.close()                               # closing twice is fine
    assert buf.known_duration() == 1.0
    assert sum(len(c) for c in buf.read()) == 48000


def test_audio_clock():
    clock = AudioClock(sample_rate=1000)
    assert clock.seconds() is None            # not playing yet
    clock.advance(500)
    assert clock.seconds() == 0.5
