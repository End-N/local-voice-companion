"""VITS server: Japanese voice from a multi-speaker VITS checkpoint.

    POST /tts   {"text": "こんにちは", "speaker_id": 0}   ->  audio/wav (float32)

This file must be run from inside a VITS / MoeGoe-style codebase (it imports
`commons`, `utils`, `models` and `text` from it). See README.md.
"""

import io
import os

# Reads the .env at the repo root if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

import commons
import utils
from models import SynthesizerTrn
from text import text_to_sequence
from scipy.io.wavfile import write

app = FastAPI()

# --- 1. COLD START (runs only once, when the server starts) ---
# Config and checkpoint of the multi-speaker VITS model (paths relative to the
# VITS code folder this file runs from; see README.md)
CONFIG_PATH = os.getenv("VITS_CONFIG", "config.json")
CHECKPOINT_PATH = os.getenv("VITS_CHECKPOINT", "G_latest.pth")
DEVICE = os.getenv("VITS_DEVICE", "cpu")  # "cuda" or "cpu"

print(f"\n[🚀] Starting VITS... Loading the model on {DEVICE.upper()}...")

device = torch.device(DEVICE)
hps = utils.get_hparams_from_file(CONFIG_PATH)

net_g = SynthesizerTrn(
    len(hps.symbols),
    hps.data.filter_length // 2 + 1,
    hps.train.segment_size // hps.data.hop_length,
    n_speakers=hps.data.n_speakers,
    **hps.model).to(device)

_ = net_g.eval()
_ = utils.load_checkpoint(CHECKPOINT_PATH, net_g, None)
print("[✅] VITS model loaded! Waiting for text...\n")


def get_text(text, hps):
    text_norm = text_to_sequence(text, hps.symbols, hps.data.text_cleaners)
    if hps.data.add_blank:
        text_norm = commons.intersperse(text_norm, 0)
    return torch.LongTensor(text_norm)


# Request body
class SpeechRequest(BaseModel):
    text: str
    speaker_id: int = 0  # speaker ID inside the multi-speaker checkpoint


# --- 2. SYNTHESIS (runs for every sentence) ---
@app.post("/tts")
def generate_audio(req: SpeechRequest):
    stn_tst = get_text(req.text, hps)
    with torch.no_grad():
        x_tst = stn_tst.to(device).unsqueeze(0)
        x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).to(device)
        sid = torch.LongTensor([req.speaker_id]).to(device)

        audio = net_g.infer(x_tst, x_tst_lengths, sid=sid, noise_scale=.667, noise_scale_w=0.8,
                            length_scale=1)[0][0, 0].data.cpu().float().numpy()

    # Build the WAV file in memory (RAM), without touching the disk
    wav_io = io.BytesIO()
    write(wav_io, hps.data.sampling_rate, audio)
    wav_io.seek(0)

    return StreamingResponse(wav_io, media_type="audio/wav")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("VITS_PORT", "8000")), log_level="error")
