# VITS server (Japanese voice)

`api.py` is a small FastAPI wrapper that keeps a multi-speaker VITS model loaded
in memory and exposes one endpoint:

```
POST /tts   {"text": "こんにちは", "speaker_id": 0}   ->  audio/wav (float32)
```

The VITS model code itself is **not included** in this repo. `api.py` imports
`models`, `commons`, `utils` and `text` from a VITS / MoeGoe-style codebase
(the original [VITS](https://github.com/jaywalnut310/vits) implementation and
its multi-speaker forks share this layout).

## Setup

1. Put a VITS codebase in `tts_servers/vits/vits-src/` (ignored by git).
2. Add your multi-speaker checkpoint (`.pth`) and its `config.json` there.
   The `speakers` key of `config.json` is also what the app reads to list voices.
3. Copy `api.py` into `vits-src/` and set `VITS_CONFIG` / `VITS_CHECKPOINT` in `.env`.
4. Run `scripts/start_vits_server.bat`.

Only use checkpoints whose license allows your use, and don't publish voice
models trained on voices you don't have rights to.
