"""XTTS v2 server: Spanish/English voice cloning over HTTP.

Endpoints:
    POST /tts         {"text", "language", "voice"}            -> audio/wav (int16, 24 kHz)
    POST /tts_stream  {"text", "language", "voice", "speed"}   -> raw PCM chunks (int16, mono, 24 kHz)

Each voice is a short reference clip in the voices folder (<voice name>.wav).
"""

import io
import os
import threading

# Reads the .env at the repo root if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import torch
import numpy as np
from scipy.io.wavfile import write
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

# Since PyTorch 2.6, torch.load uses weights_only=True by default, and the XTTS v2
# checkpoint stores configuration objects (not just tensors), so loading blows up.
# Those Coqui classes are explicitly allowed (the model comes from the official
# repo) instead of disabling weights_only for everything.
import torch.serialization
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
from TTS.config.shared_configs import BaseDatasetConfig

torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, BaseDatasetConfig, XttsArgs])

from TTS.api import TTS

# torchaudio 2.9+ no longer ships its own backend and delegates to torchcodec,
# which on Windows needs the FFmpeg DLLs. XTTS only uses torchaudio.load to read
# the reference .wav, so that function is replaced with an equivalent one based
# on soundfile.
import soundfile as sf
import torchaudio
import TTS.tts.models.xtts as _xtts_mod


def _load_reference_audio(audiopath, sampling_rate):
    data, sr = sf.read(audiopath, dtype="float32", always_2d=True)  # (samples, channels)
    audio = torch.from_numpy(data.T)                                # (channels, samples)
    if audio.size(0) != 1:  # stereo -> mono
        audio = torch.mean(audio, dim=0, keepdim=True)
    if sr != sampling_rate:
        audio = torchaudio.functional.resample(audio, sr, sampling_rate)
    return audio.clip_(-1, 1)


_xtts_mod.load_audio = _load_reference_audio

app = FastAPI()

# --- 1. COLD START (runs only once, when the server starts) ---
# Folder with one short reference .wav per available voice
# (<voice name>.wav). By default, tts_servers/xtts/voices/.
VOICES_DIR = os.getenv("XTTS_VOICES_DIR",
                       os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices"))
DEFAULT_VOICE = os.getenv("XTTS_DEFAULT_VOICE", "default")

# Switch to force the CPU and leave the VRAM free for the LLM
# (XTTS_FORCE_CPU=1 in .env).
FORCE_CPU = os.getenv("XTTS_FORCE_CPU", "0") == "1"

device = "cpu" if FORCE_CPU or not torch.cuda.is_available() else "cuda"

if device == "cpu":
    # On the CPU inference is pure multithreaded compute: use every core.
    torch.set_num_threads(os.cpu_count() or 4)
    print("\n[🚀] Starting XTTS v2... Loading the model on the CPU...")
else:
    print("\n[🚀] Starting XTTS v2... Loading the model on the GPU...")

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
print(f"[✅] XTTS v2 loaded on {device.upper()}! Waiting for text...\n")

# Access to the real Xtts model. TTS.api.TTS is only a facade; generating in
# chunks needs inference_stream(), which lives in the inner model.
model = tts.synthesizer.tts_model
xtts_config = model.config
SAMPLE_RATE = 24000

# How many GPT tokens are accumulated before running the vocoder and releasing
# a chunk of audio. It's the latency knob: lower = starts sounding sooner, but
# the vocoder runs more times (more total compute). 20 is Coqui's default
# (~0.5 s of audio per chunk); 10 almost halves it at the cost of ~15% more
# compute. If you have CPU/GPU to spare, this is the number worth tuning.
STREAM_CHUNK_SIZE = 20

# The "conditioning latents" are the voice portrait XTTS extracts from the
# reference .wav. tts.tts() recomputes them ON EVERY request, which costs a few
# hundred ms per sentence for a result that never changes while the .wav stays
# the same. They're computed once per voice and cached.
_latents_cache = {}
_latents_lock = threading.Lock()

# There's a single model and it can't run two inferences at once. FastAPI serves
# synchronous endpoints from a thread pool, so without this lock two overlapping
# requests would trample the GPT's internal state.
_synthesis_lock = threading.Lock()


def _voice_path(name):
    """Path to the requested reference .wav, falling back to the default voice."""
    path = os.path.join(VOICES_DIR, f"{name}.wav")
    if not os.path.isfile(path):
        path = os.path.join(VOICES_DIR, f"{DEFAULT_VOICE}.wav")
    return path


def _latents_for(voice_path):
    """Cached latents for a voice. It uses exactly the same parameters as the
    normal path (Xtts.synthesize -> full_inference) so the timbre comes out
    identical to /tts and streaming doesn't seem to change the voice."""
    with _latents_lock:
        if voice_path not in _latents_cache:
            print(f"[🎨] Computing voice latents for {os.path.basename(voice_path)}...")
            _latents_cache[voice_path] = model.get_conditioning_latents(
                audio_path=[voice_path],
                gpt_cond_len=xtts_config.gpt_cond_len,
                gpt_cond_chunk_len=xtts_config.gpt_cond_chunk_len,
                max_ref_length=xtts_config.max_ref_len,
                sound_norm_refs=xtts_config.sound_norm_refs,
            )
        return _latents_cache[voice_path]


# Request body (same as VITS, plus language, voice and speed)
class SpeechRequest(BaseModel):
    text: str
    language: str = "es"
    voice: str = DEFAULT_VOICE  # name of the reference .wav to clone
    # Speaking speed (1.0 = normal). Only used by /tts_stream; the reader asks
    # for it to listen faster while proofreading. Above ~1.5 the prosody starts
    # to sound artificial.
    speed: float = 1.0


# --- 2. SYNTHESIS (runs for every sentence) ---
@app.post("/tts")
def generate_audio(req: SpeechRequest):
    # Pick the requested reference clip; if it doesn't exist (odd name, deleted
    # file, etc.) fall back to the default voice instead of failing.
    voice_path = _voice_path(req.voice)

    # Direct inference with the XTTS model
    wav = tts.tts(text=req.text, speaker_wav=voice_path, language=req.language)

    # Convert the list of floats to a 16-bit PCM NumPy array
    wav_np = np.array(wav)
    wav_np = np.clip(wav_np, -1.0, 1.0)  # make sure the values are within [-1, 1]
    wav_int16 = np.int16(wav_np * 32767)

    # Build the WAV file in memory (RAM), without touching the disk
    wav_io = io.BytesIO()
    write(wav_io, SAMPLE_RATE, wav_int16)
    wav_io.seek(0)

    return StreamingResponse(wav_io, media_type="audio/wav")


# The chunked version. /tts doesn't send a single byte until the whole sentence
# is synthesized; with an RTF of 0.65, a 6 s sentence means ~4 s of silence
# before anything plays. Here the vocoder releases audio every
# STREAM_CHUNK_SIZE tokens, so the first chunk comes out in a few hundred ms and
# the rest arrives while it's already playing. The RTF doesn't improve: what
# collapses is the perceived wait.
#
# The body is NOT a WAV: it's raw PCM samples, 16-bit signed, mono, 24000 Hz.
# There's no header because the total length isn't known until the end, and the
# client already knows the format.
@app.post("/tts_stream")
def generate_audio_stream(req: SpeechRequest):
    voice_path = _voice_path(req.voice)
    gpt_cond_latent, speaker_embedding = _latents_for(voice_path)

    def generator():
        # The lock is taken inside the generator (not outside) so it's released
        # only when the stream ends or the client disconnects (when the assistant
        # is interrupted, for example), at which point Starlette closes the generator.
        with _synthesis_lock:
            for chunk in model.inference_stream(
                text=req.text,
                language=req.language,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                stream_chunk_size=STREAM_CHUNK_SIZE,
                # XTTS implements speed as an internal length_scale. It's clamped
                # to [0.5, 2.0] so an absurd value doesn't break the GPT.
                speed=max(0.5, min(2.0, req.speed)),
                temperature=xtts_config.temperature,
                length_penalty=xtts_config.length_penalty,
                repetition_penalty=xtts_config.repetition_penalty,
                top_k=xtts_config.top_k,
                top_p=xtts_config.top_p,
            ):
                samples = chunk.detach().cpu().numpy()
                samples = np.clip(samples, -1.0, 1.0)
                yield np.int16(samples * 32767).tobytes()

    return StreamingResponse(generator(), media_type="application/octet-stream")


if __name__ == "__main__":
    # Port 8001, so VITS can stay on 8000 without conflicts. XTTS_PORT lets you
    # start a second instance (e.g. on 8002) without touching the usual one,
    # to compare A/B.
    port = int(os.getenv("XTTS_PORT", "8001"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
