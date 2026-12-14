# Local Voice Companion

A desktop voice assistant that runs **entirely on your own machine**: a local LLM,
speech-to-text, long-term memory with retrieval (RAG) and streaming text-to-speech,
with each word highlighted in the chat at the moment it is spoken.

I built it because existing front-ends (like SillyTavern) were hard to wire up to my
local model and TTS setup, and I wanted a voice conversation that feels natural:
low latency, interruptible and with a memory that lasts between sessions.

> The code and UI are in English. The assistant talks in Spanish, English and
> Japanese, so the prompts sent to the model are written in Spanish on purpose.

<!-- TODO: add a short GIF of a conversation here: docs/demo.gif -->

## Features

- **Fully local pipeline**: Whisper (STT) → OpenAI-compatible LLM (koboldcpp, LM Studio,
  llama.cpp…) → XTTS v2 / VITS (TTS). No cloud APIs.
- **Streaming speech, sentence by sentence**: audio for a sentence starts while the LLM
  is still writing the next one; XTTS audio is streamed in PCM chunks, so the first
  sound arrives in a few hundred milliseconds instead of after the whole sentence.
- **Word-level highlighting synced to audio**: a custom Tk text widget lights up each
  word as it's spoken, driven by a clock fed from the samples actually written to the
  sound card. It works for Japanese too (no spaces) through a custom segmenter.
- **Barge-in (interruptions)**: start talking or typing while the assistant is speaking
  and it stops instantly. Each response carries a generation ID; stale audio, text and
  TTS requests are discarded without killing threads. An adaptive noise floor decides
  what counts as speech (`tools/calibrate_mic.py` calibrates it).
- **Long-term memory (RAG)**: the model can emit a hidden `<memoria>` JSON block with
  durable facts (preferences, personal data, vocabulary). A streaming filter strips it
  from the visible/spoken text; facts are embedded with a multilingual
  sentence-transformer and retrieved by cosine similarity on later turns.
- **Context budgeting and rolling summary**: the app counts tokens (through the server
  when it can, estimating otherwise), keeps the system prompt and recent turns, and
  folds older turns into a summary generated in the background, instead of letting the
  server silently truncate the start of the prompt.
- **Reasoning toggle**: turns `<think>` reasoning on or off, trying the parameters each
  backend understands and filtering any reasoning that still leaks through.
- **Configurable persona**: name, personality, colors and default voices live in
  `config/persona.json`, not in the code.
- **Bilingual voice modes**: Spanish/English with XTTS v2 voice cloning, Japanese with
  a multi-speaker VITS model, and a voice picker that switches without restarting
  any server.
- **Saved conversations**: browse, continue or delete past chats; memory is kept
  separately.
- **Bonus tool**: `reader.py` reads any selected text in any Windows app aloud with
  global hotkeys, using the same XTTS server.

## Architecture

```mermaid
flowchart LR
    Mic[🎙️ Microphone] -->|VAD + barge-in| STT[Whisper<br/>CPU]
    Keyboard[⌨️ Text input] --> Core
    STT --> Core[App core<br/>companion/]
    Core <-->|retrieve / store facts| RAG[(Memory<br/>embeddings + facts)]
    Core <-->|streaming chat| LLM[Local LLM<br/>OpenAI-compatible API]
    Core -->|dialogue only| Split[Sentence splitter<br/>+ hidden-block filters]
    Split -->|ES / EN| XTTS[XTTS v2 server<br/>/tts_stream]
    Split -->|JP| VITS[VITS server<br/>/tts]
    XTTS --> Player[Audio player<br/>sounddevice]
    VITS --> Player
    Player -->|audio clock| HL[Word highlighter<br/>highlight_text.py]
```

## Project structure

```
├── app.py                     # entry point
├── companion/
│   ├── gui.py                 # window, chat display and the glue between the parts
│   ├── generation.py          # streams the answer and splits it into spoken sentences
│   ├── context.py             # context budget, rolling summary, memory facts
│   ├── playback.py            # TTS requests and interruptible audio playback
│   ├── microphone.py          # listening, barge-in and transcription
│   ├── sessions.py            # saved conversations
│   ├── prompts.py             # everything the model reads
│   ├── speech_text.py         # what gets spoken and where sentences end
│   ├── audio_io.py            # WAV reader, streaming buffer, playback clock
│   ├── memory.py              # RAG memory + streaming filters (<memoria>, <think>)
│   ├── highlight_text.py      # custom text widget with word-level highlighting
│   ├── jp_tokenizer.py        # Japanese segmenter for highlighting
│   └── persona.py             # persona loading
├── config/
│   └── persona.example.json   # example persona (copy to persona.json)
├── tests/                     # unit tests for the modules without UI or audio
├── tts_servers/
│   ├── xtts/                  # XTTS v2 FastAPI server + selection reader
│   └── vits/                  # VITS FastAPI wrapper (model code not included)
├── tools/
│   ├── calibrate_mic.py       # measures room noise and your voice level
│   └── generate_voice_clips.py  # builds XTTS reference clips from VITS speakers
└── scripts/                   # Windows launchers
```

`CompanionGUI` is assembled from mixins (`generation`, `context`, `playback`,
`microphone`, `sessions`) that share the app's state, while the text, prompt and
audio helpers are plain functions with no UI dependencies, which is what the
tests cover.

## Requirements

- Windows 10/11 (audio playback fallback uses `winsound`; the reader uses Win32 APIs)
- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) on PATH (needed by Whisper)
- An NVIDIA GPU is recommended for the LLM and XTTS (see [Hardware](#hardware))
- A local LLM served through an OpenAI-compatible API, e.g.
  [koboldcpp](https://github.com/LostRuins/koboldcpp) or [LM Studio](https://lmstudio.ai/)

### Hardware

Only the LLM and XTTS v2 use the GPU. Everything else runs on the CPU on purpose, so
the VRAM stays free for the two heavy models:

| Component | Runs on | How to change it |
|---|---|---|
| LLM | Wherever your backend loads it | Your backend's settings (GPU layers, etc.) |
| XTTS v2 (Spanish / English voice) | GPU (CUDA) if available, otherwise CPU | `XTTS_FORCE_CPU=1` in `.env` forces the CPU |
| Whisper (speech-to-text) | CPU | Fixed in `companion/gui.py` |
| Memory embeddings (MiniLM) | CPU | Fixed in `companion/gui.py` |
| VITS (Japanese voice) | CPU | `VITS_DEVICE=cuda` in `.env` |

Whisper, the embeddings model and VITS are light and run comfortably on the CPU with
little RAM. XTTS v2 also works on the CPU, but the first audio of each sentence takes
noticeably longer.

The app was developed on an **RTX 2080 Ti (11 GB) with an i5-9600K and 16 GB of RAM**,
and ran smoothly on that setup **with an LLM that fit entirely in the GPU's VRAM**
(alongside XTTS v2). If the model doesn't fit and part of it is offloaded to system
RAM, 16 GB can run short quickly and responses get much slower; in that case use a
smaller model or quantization, or more RAM.

## Setup

```bash
git clone https://github.com/<your-user>/<repo-name>.git
cd <repo-name>

# App
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# TTS servers (separate environment: they pin heavy PyTorch dependencies)
python -m venv .venv-tts
.venv-tts\Scripts\activate
pip install -r tts_servers\xtts\requirements.txt

# Configuration
copy .env.example .env
copy config\persona.example.json config\persona.json
```

Then:

1. Put at least one reference clip in `tts_servers/xtts/voices/` (e.g. `default.wav`).
2. (Optional, Japanese mode) set up VITS following `tts_servers/vits/README.md`.
3. Edit `config/persona.json` to give the assistant your own name and personality.

## Running

Start the servers, then the app (or use the `.bat` files in `scripts/`):

```bash
scripts\start_llm_server.bat     # or start LM Studio's server on port 1234
scripts\start_xtts_server.bat
scripts\start_vits_server.bat    # optional, Japanese mode
scripts\start_app.bat
```

- **Text**: type and press Enter.
- **Voice**: 🎙️ for push-to-talk, 🎧 for continuous listening.
- **Interrupt**: speak, type, or press 🛑 while the assistant is talking.
- 🇪🇸 / 🇯🇵 switch the language and TTS engine; 🎭 picks a voice; 🧠 toggles reasoning.

## Tests

The unit tests cover the parts that don't need a GPU, a microphone or a window:
sentence splitting, what gets spoken, the Japanese segmenter, the streaming
filters, the memory store, prompt building and WAV parsing. They run on every
push with GitHub Actions.

```bash
pip install -r requirements-dev.txt
pytest
```

## Privacy

Conversations (`chats/`), memory (`memory/`) and your persona stay on your machine and
are ignored by git.

## Voice cloning notice

XTTS v2 clones a voice from a short sample. Only use voices you have the right to use,
such as your own or ones whose license allows it, and check the licenses of the TTS
models you download (XTTS v2 is distributed under the Coqui Public Model License).

## Roadmap

- [ ] Linux / macOS support (replace `winsound` and the Win32 reader)
- [ ] Packaged installer

## License

The code in this repository is released under the [MIT License](LICENSE).

This license covers only this project's own code. The models and tools it works with
are not part of this repository and keep their own licenses: the LLM backend you
connect to (for example koboldcpp, or any server reachable at the configured host and
port), the language model weights, the speech-recognition models, and the TTS models
(XTTS v2, VITS). Check each one's license before using or redistributing it.
