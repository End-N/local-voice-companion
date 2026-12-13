"""The desktop app: window, chat display and the glue between the parts.

CompanionGUI combines several mixins, each in its own module:

    generation.py   streaming the model's answer and splitting it into sentences
    context.py      context window budget, rolling summary and memory facts
    playback.py     text-to-speech and interruptible audio playback
    microphone.py   listening, barge-in and transcription
    sessions.py     saved conversations

They all share the state initialized in CompanionGUI.__init__.
"""

import os
import json
import re
import queue
import threading
import warnings

import customtkinter as ctk
import whisper
from tkinter import messagebox
from openai import OpenAI
from dotenv import load_dotenv

from .memory import MemoryStore
from .highlight_text import HighlightText, WordSynchronizer
from .persona import load_persona
from .prompts import build_system_prompt
from .generation import GenerationMixin
from .context import ContextMixin
from .playback import PlaybackMixin
from .microphone import MicrophoneMixin
from .sessions import SessionsMixin

# Silence noisy library warnings
warnings.filterwarnings("ignore", category=UserWarning)


class CompanionGUI(GenerationMixin, ContextMixin, PlaybackMixin, MicrophoneMixin,
                   SessionsMixin, ctk.CTk):
    def __init__(self):
        super().__init__()

        load_dotenv()
        self.persona = load_persona()
        self.title(f"{self.persona.name} - Local Voice Companion")
        self.geometry("600x750")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # OpenAI-compatible LLM server (koboldcpp, LM Studio, llama.cpp...)
        self.URL_LLM = os.getenv("URL_LLM", "http://127.0.0.1:1234/v1")
        self.LLM_API_KEY = os.getenv("LLM_API_KEY", "local")
        # Local TTS servers (see tts_servers/)
        self.URL_XTTS = os.getenv("URL_XTTS", "http://127.0.0.1:8001").rstrip("/")
        self.URL_VITS = os.getenv("URL_VITS", "http://127.0.0.1:8000").rstrip("/")
        # Where the available voices are listed
        self.VITS_SPEAKERS_PATH = os.getenv(
            "VITS_SPEAKERS_JSON", os.path.join("tts_servers", "vits", "vits-src", "config.json"))
        self.XTTS_VOICES_DIR = os.getenv(
            "XTTS_VOICES_DIR", os.path.join("tts_servers", "xtts", "voices"))
        self.WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
        # Substring of the microphone name to prefer (empty = Windows default)
        self.PREFERRED_MIC = os.getenv("MIC_NAME", "")

        self.client = OpenAI(base_url=self.URL_LLM, api_key=self.LLM_API_KEY)
        self.current_engine = "es"   # "es" = Spanish/English with XTTS, "jp" = Japanese with VITS

        # Model reasoning (<think>), off by default. For chatting it's
        # counterproductive: it eats the token budget before saying a word and
        # adds 30 seconds of silence to a "hi". It can be turned on with the 🧠
        # button when a question really needs thinking. The preference is
        # remembered between sessions in config_app.json.
        self._cfg = self._load_config()
        self.reasoning_enabled = bool(self._cfg.get("reasoning", False))
        # Index of the parameter combination this server accepts
        # (see NO_REASONING_OPTIONS). Discovered on the first request.
        self._no_reasoning_option_idx = 0

        # Rolling summary. When old turns no longer fit, instead of dropping them
        # they're condensed here and this text travels inside the system prompt.
        # '_summarized_index' marks how far into self.history is already
        # summarized: those messages are no longer sent, but stay on disk.
        # NOTE: must be defined BEFORE update_system_prompt(), which reads it.
        self.session_summary = ""
        self._summarized_index = 0
        self._summarizing = False

        # Conversation history
        self.history = [
            {"role": "system", "content": ""}  # filled in dynamically
        ]

        self.update_system_prompt()  # initialize for the default language

        self.audio_queue = queue.Queue()
        self.stop_worker = False

        # To save a half-generated answer if the app is closed
        self._generating = False
        self._partial_text = ""

        # Interruption (barge-in) system. The generation ID is the key piece:
        # each response works with its own and, on interruption, it's
        # incremented. Everything that came from the old generation (text being
        # drawn, queued audio, TTS requests in flight) becomes orphaned and is
        # discarded on its own, without having to kill threads by force.
        self._generation_id = 0
        self._generation_lock = threading.RLock()
        self._current_stream = None
        self._response_saved = True

        # Microphone state: "sleeping" (push to talk), "watching" (continuous
        # listening, waiting for you to start talking) or "capturing".
        self._mic_state = "sleeping"
        self._force_capture = False
        self._mic_should_run = True
        # Last microphone announced on the console, so the message isn't
        # repeated every time the stream opens (see _pick_microphone)
        self._announced_mic = None
        self._audio_playing = False

        self.continuous_listening = bool(self._cfg.get("continuous_listening", False))
        # This is the FLOOR of the adaptive threshold (see _effective_threshold),
        # not a fixed threshold. It sits below the 0.02 used for push-to-talk,
        # which is the sensitivity that works well.
        self.barge_in_threshold = float(self._cfg.get("barge_in_threshold", 0.012))
        # NOTE: the effective value lives in config_app.json; 1200 is only the
        # fallback if the key is missing. To change the limit, edit the JSON
        # (with the app closed, since it re-saves its own copy when closing).
        self.max_response_tokens = int(self._cfg.get("max_response_tokens", 1200))

        # Context budget. The app decides what to send and what not, instead of
        # letting the server blindly truncate from the start, which is exactly
        # where the system prompt lives, and why the persona used to fall apart
        # in long conversations.
        base_api = self.URL_LLM.rstrip("/") if self.URL_LLM else ""
        if base_api.endswith("/v1"):
            base_api = base_api[:-3]
        self._kobold_api_url = base_api + "/api" if base_api else ""
        self.max_context = int(self._cfg.get("max_context", 8192))

        # Restores the speaking rate the highlighter learned in earlier sessions
        # (absurd saved values are ignored). There are two rates, one per
        # language: Spanish is measured in characters per second and Japanese
        # in morae per second (see jp_tokenizer.text_weight), so they can't be mixed.
        saved_rate = self._cfg.get("highlight_rate")
        if isinstance(saved_rate, (int, float)) and 5.0 <= saved_rate <= 40.0:
            WordSynchronizer.global_rate = float(saved_rate)
        saved_rate_jp = self._cfg.get("highlight_rate_jp")
        if isinstance(saved_rate_jp, (int, float)) and 3.0 <= saved_rate_jp <= 20.0:
            WordSynchronizer.global_rate_jp = float(saved_rate_jp)
        self._token_cache = {}
        self._tokencount_failures = 0
        self._context_usage = 0.0
        self._dropped_turns = 0

        os.makedirs("temp_audio", exist_ok=True)

        # Whisper loads in the background; until then there's no transcription
        self.stt_model = None

        # --- RAG memory and chat history persistence ---
        self.memory = MemoryStore(folder="memory")
        self.embeddings_ready = False
        self._start_new_session_file()

        # Available voices for VITS (Japanese) and XTTS (Spanish/English).
        # Neither engine needs a restart to change voice: VITS's speaker_id and
        # XTTS's reference voice are per-request parameters on the server side,
        # so we only need to remember the user's choice and send it with every
        # call to synthesize().
        self._load_available_voices()

        self._setup_ui()

        self.status_bar.configure(text="⏳ Loading Whisper on the CPU...", text_color="#ffcc00")
        threading.Thread(target=self._detect_max_context, daemon=True).start()
        threading.Thread(target=self._load_whisper, daemon=True).start()
        threading.Thread(target=self._load_embedding_model, daemon=True).start()

    # App preferences that must survive closing it
    CONFIG_PATH = "config_app.json"

    def _load_config(self):
        try:
            with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_config(self):
        # Starts from what was already in the file, so keys this method doesn't
        # manage (max_context, e.g.) aren't lost every time a toggle changes.
        self._cfg.update({
            "reasoning": self.reasoning_enabled,
            "continuous_listening": self.continuous_listening,
            "barge_in_threshold": self.barge_in_threshold,
            "max_response_tokens": self.max_response_tokens,
            # The speaking rate learned by the highlighter, so each session
            # doesn't start estimating from scratch (see WordSynchronizer)
            "highlight_rate": round(WordSynchronizer.global_rate, 2),
            "highlight_rate_jp": round(WordSynchronizer.global_rate_jp, 2),
        })
        try:
            with open(self.CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self._cfg, f, ensure_ascii=False, indent=2)
        except OSError as e:
            print(f"[!] Could not save the configuration: {e}")

    def update_system_prompt(self):
        """Updates the system prompt for the current language."""
        new_prompt = build_system_prompt(self.persona, self.current_engine,
                                         self.reasoning_enabled, self.session_summary)

        # Replace the system message (always the first one)
        if self.history and self.history[0]["role"] == "system":
            self.history[0]["content"] = new_prompt
        else:
            self.history.insert(0, {"role": "system", "content": new_prompt})

    # Runs when the window's X is pressed
    def _on_window_close(self):
        # Make the microphone thread release the device on close
        self._mic_should_run = False

        if self._generating:
            close_anyway = messagebox.askyesno(
                "Response in progress",
                f"{self.persona.name} is still generating a response.\n\n"
                "If you close now, what has been written so far will be saved "
                "(the rest is lost). You can also wait for it to finish.\n\n"
                "Close anyway?"
            )
            if not close_anyway:
                return  # don't close, generation continues

            if self._partial_text.strip():
                self.history.append({"role": "assistant", "content": self._partial_text})
                self._save_session()

        # Persist what was learned during the session (e.g. the speaking rate the
        # highlighter calibrated) before leaving.
        self._save_config()
        self.destroy()

    def _load_whisper(self):
        self.stt_model = whisper.load_model(self.WHISPER_MODEL_NAME, device="cpu")
        self.after(0, lambda: self.status_bar.configure(
            text=f"Mode: Spanish | Voice: {self._current_voice_name()}", text_color="white"))
        self.after(0, lambda: self.btn_mic.configure(state="normal"))

    def _load_embedding_model(self):
        """Loads the multilingual embedding model (~500 MB of RAM) in the
        background. While it loads the app works normally: there just won't be
        any recalled memories, and no new facts are saved, until it finishes.
        device="cpu" is deliberate: without it SentenceTransformer moves to CUDA
        if available, and the GPU's VRAM is reserved for the LLM and XTTS. This
        model is small enough that the CPU handles it easily."""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
            self.memory.model = model
            self.embeddings_ready = True
        except Exception as e:
            print(f"[!] Could not load the embedding model: {e}")
            print("[!] The app keeps working, but without RAG memory until this is fixed.")

    # Loads the voices available for each engine.
    # VITS: read from the config.json of the multi-speaker checkpoint the server
    # uses (its "speakers" key maps name -> speaker_id). Some checkpoints name
    # speakers as "<kana name> <Name> (<Source>)"; they're cleaned up to show
    # only the readable name.
    # XTTS: lists the reference .wav files in the voices folder, one per voice
    # (see tools/generate_voice_clips.py to create them from VITS).
    # Each engine's starting voice comes from the persona (voice_jp / voice_es).
    SPEAKER_NAME_PATTERN = re.compile(r"^\S+\s+(.+?)\s*\([^)]*\)$")

    def _load_available_voices(self):
        self.voices_jp = {}
        try:
            with open(self.VITS_SPEAKERS_PATH, "r", encoding="utf-8") as f:
                vits_data = json.load(f)
            for raw_name, speaker_id in vits_data.get("speakers", {}).items():
                m = self.SPEAKER_NAME_PATTERN.match(raw_name)
                clean_name = m.group(1) if m else raw_name
                self.voices_jp[clean_name] = speaker_id
        except (OSError, json.JSONDecodeError) as e:
            print(f"[i] No VITS voice list ({e}); Japanese mode will use the persona's speaker_id.")

        self.voice_jp_id = self.voices_jp.get(self.persona["voice_jp"], self.persona["voice_jp_id"])

        try:
            self.voices_es = sorted(
                os.path.splitext(f)[0] for f in os.listdir(self.XTTS_VOICES_DIR) if f.endswith(".wav")
            )
        except OSError:
            self.voices_es = []

        preferred = self.persona["voice_es"]
        self.voice_es_name = preferred if preferred in self.voices_es else (
            self.voices_es[0] if self.voices_es else preferred
        )

    def _current_voice_name(self):
        if self.current_engine == "jp":
            for name, sid in self.voices_jp.items():
                if sid == self.voice_jp_id:
                    return name
            return str(self.voice_jp_id)
        return self.voice_es_name or "default"

    # Window to pick the voice of the active engine. It only changes a variable
    # in memory: neither VITS nor XTTS needs a restart for the next spoken
    # sentence to use the new voice.
    def open_voice_picker(self):
        if self.current_engine == "jp":
            options = sorted(self.voices_jp.keys())
        else:
            options = self.voices_es

        window = ctk.CTkToplevel(self)
        window.title("Choose a voice")
        window.geometry("360x480")
        window.transient(self)

        if not options:
            ctk.CTkLabel(
                window,
                text="No voices available for this engine yet.",
                font=("Segoe UI", 13),
            ).pack(pady=30)
            return

        container = ctk.CTkScrollableFrame(window, label_text=f"{len(options)} voice(s) — {self.current_engine.upper()}")
        container.pack(fill="both", expand=True, padx=10, pady=10)

        def choose(name):
            if self.current_engine == "jp":
                self.voice_jp_id = self.voices_jp[name]
            else:
                self.voice_es_name = name
            self.status_bar.configure(text=f"🎭 Voice changed to: {name}", text_color="#8fce00")
            window.destroy()

        current = self._current_voice_name()
        for name in options:
            is_current = name == current
            ctk.CTkButton(
                container,
                text=f"{'✅ ' if is_current else ''}{name}",
                anchor="w",
                fg_color="#1f538d" if is_current else "#2c2c2c",
                hover_color="#2c6cad" if is_current else "#3d3d3d",
                command=lambda n=name: choose(n),
            ).pack(fill="x", pady=2)

    def _setup_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # The chat isn't a CTkTextbox but our own HighlightText
        # (highlight_text.py), which can paint a marker-style background word by
        # word; Tk's Text widget bled it all the way to the margin.
        chat_frame = ctk.CTkFrame(self, corner_radius=8, fg_color="#1d1e1e")
        chat_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="nsew")
        chat_frame.grid_rowconfigure(0, weight=1)
        chat_frame.grid_columnconfigure(0, weight=1)

        self.chat_display = HighlightText(chat_frame, font=("Segoe UI", 14),
                                          bg_color="#1d1e1e")
        self.chat_display.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=8)

        chat_scrollbar = ctk.CTkScrollbar(chat_frame, command=self.chat_display.yview)
        chat_scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=8)
        self.chat_display.configure(yscrollcommand=chat_scrollbar.set)

        # Colors per role
        self.COLOR_USER = "#1f538d"
        self.COLOR_ASSISTANT = self.persona["color"]
        self.COLOR_TEXT = "#ffffff"
        self.COLOR_REASONING = "#7a7a7a"

        # Bookkeeping of sentence tags on the widget: each tag points to its
        # global character range [start, end) and, in Spanish mode, to the
        # spoken spans (global ranges) set by refine_highlight.
        self._sentence_tags = {}
        self._word_sync = None

        self.control_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.control_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.control_frame.grid_columnconfigure(0, weight=1)

        self.entry_msg = ctk.CTkEntry(self.control_frame, placeholder_text=self.persona["input_placeholder"],
                                      font=("Segoe UI", 14))
        self.entry_msg.grid(row=0, column=0, padx=(0, 5), sticky="ew")
        self.entry_msg.bind("<Return>", lambda e: self.send_text_message())

        # Microphone listening mode (push to talk / continuous)
        self.btn_listen = ctk.CTkButton(self.control_frame, text="🎧", command=self.toggle_listening, width=40)
        self.btn_listen.grid(row=0, column=1, padx=(0, 5))

        self.btn_mic = ctk.CTkButton(self.control_frame, text="🎙️", command=self.activate_microphone, width=40, state="disabled")
        self.btn_mic.grid(row=0, column=2, padx=(0, 5))

        # Stops the current response (text and voice) without sending anything new
        self.btn_stop = ctk.CTkButton(self.control_frame, text="🛑", command=self.stop_response,
                                      width=40, state="disabled", fg_color="#943126", hover_color="#b03a2e")
        self.btn_stop.grid(row=0, column=3, padx=(0, 5))

        self.btn_send = ctk.CTkButton(self.control_frame, text="Send", command=self.send_text_message, width=70)
        self.btn_send.grid(row=0, column=4)

        self.status_bar = ctk.CTkLabel(self, text="Starting...", font=("Segoe UI", 11))
        self.status_bar.grid(row=2, column=0, padx=20, pady=5, sticky="w")

        self.btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_frame.grid(row=3, column=0, padx=20, pady=(0, 15), sticky="w")

        self.btn_jp = ctk.CTkButton(self.btn_frame, text="🇯🇵 JP", width=50, fg_color="#2c3e50", command=self.switch_to_jp)
        self.btn_jp.pack(side="left", padx=2)
        self.btn_es = ctk.CTkButton(self.btn_frame, text="🇪🇸 ES", width=50, fg_color="#1f538d", command=self.switch_to_es)
        self.btn_es.pack(side="left", padx=2)
        self.btn_new_chat = ctk.CTkButton(self.btn_frame, text="🆕 New chat", width=110, fg_color="#5b2c6f", command=self.new_chat)
        self.btn_new_chat.pack(side="left", padx=(10, 2))
        self.btn_history = ctk.CTkButton(self.btn_frame, text="📂 Past chats", width=140, fg_color="#7d6608", command=self.open_chat_history)
        self.btn_history.pack(side="left", padx=2)
        self.btn_voice = ctk.CTkButton(self.btn_frame, text="🎭 Voice", width=80, fg_color="#943126", command=self.open_voice_picker)
        self.btn_voice.pack(side="left", padx=2)
        # Model reasoning toggle (see toggle_reasoning)
        self.btn_reasoning = ctk.CTkButton(self.btn_frame, text="🧠", width=70, command=self.toggle_reasoning)
        self.btn_reasoning.pack(side="left", padx=2)
        self._refresh_reasoning_button()
        self._refresh_listen_button()

        # Intercept the window's close button (the X)
        self.protocol("WM_DELETE_WINDOW", self._on_window_close)

    def _start_threads(self):
        threading.Thread(target=self.audio_player_worker, daemon=True).start()
        threading.Thread(target=self._mic_thread, daemon=True).start()

    # New text only drags the view when no voice is playing (while the assistant
    # speaks, show_word anchors the view to the highlighted word) and the user
    # hasn't taken over with a manual scroll (see HighlightText: following
    # re-engages when going back to the end or to the live word).
    def _auto_scroll_chat(self):
        speaking = (self._word_sync is not None or self._audio_playing
                    or not self.audio_queue.empty())
        if not speaking:
            self.chat_display.auto_scroll_to_end()

    def log_turn_start(self, role):
        if role == "user":
            self.chat_display.append("You: ", color=self.COLOR_USER)
            # Sending a message = wanting to be at the live edge of the chat
            self.chat_display.resume_following()
            self.chat_display.scroll_to_end()
        elif role == "assistant":
            self.chat_display.append(f"{self.persona.name}: ", color=self.COLOR_ASSISTANT)
            self._auto_scroll_chat()

    # Accepts an optional sentence tag to track which sentence each character
    # belongs to. The tag doesn't exist in the widget: here we note which global
    # character range each sentence covers, which activate_highlight later uses
    # to know which words to light up.
    def log_chat_chunk(self, text, sentence_tag=None):
        color = self.COLOR_TEXT
        if sentence_tag == "reasoning":
            color = self.COLOR_REASONING
            sentence_tag = None  # the inner monologue isn't a spoken sentence
        if sentence_tag:
            entry = self._sentence_tags.get(sentence_tag)
            if entry is None:
                pos = self.chat_display.char_count()
                entry = self._sentence_tags[sentence_tag] = {"start": pos, "end": pos, "spans": None}
            self.chat_display.append(text, color=color)
            entry["end"] = self.chat_display.char_count()
        else:
            self.chat_display.append(text, color=color)
        self._auto_scroll_chat()

    def log_turn_end(self):
        self.chat_display.append("\n\n")
        self._auto_scroll_chat()

    # Draws a whole history (list of messages) in the chat, the same way it looks
    # during a live conversation, but all at once.
    def _render_history(self, history):
        self._stop_synchronizer()
        self._sentence_tags = {}
        self.chat_display.clear()
        for message in history:
            role = message.get("role")
            content = message.get("content", "")
            if role == "user":
                self.chat_display.append("You: ", color=self.COLOR_USER)
                self.chat_display.append(content + "\n\n")
            elif role == "assistant":
                self.chat_display.append(f"{self.persona.name}: ", color=self.COLOR_ASSISTANT)
                self.chat_display.append(content + "\n\n")
            # "system" messages aren't shown
        self.chat_display.scroll_to_end()

    def send_text_message(self):
        msg = self.entry_msg.get()
        if not msg:
            return
        self.entry_msg.delete(0, "end")

        # Barge-in by text. If the assistant is generating or speaking, your
        # message cuts it off just like speaking into the microphone would.
        self.interrupt_generation()
        self._start_turn(msg)

    # During generation the text box and the microphone are NOT locked: typing
    # or speaking while the assistant answers is exactly what triggers the
    # interruption. Only what makes no sense halfway through is disabled.
    def disable_controls(self):
        self.btn_new_chat.configure(state="disabled")
        self.btn_stop.configure(state="normal")

    def enable_controls(self):
        self.entry_msg.configure(state="normal")
        self.btn_send.configure(state="normal")
        if self.stt_model is not None:
            self.btn_mic.configure(state="normal")
        self.btn_new_chat.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    # Runs something on the UI thread: right away if we're already on it, queued
    # if we come from another thread. ALWAYS queueing with after() broke the order
    # when interrupting by typing: the cleanup of the aborted response ran after
    # drawing the new message and left the controls in the wrong state.
    def _ui(self, function, *args):
        if threading.current_thread() is threading.main_thread():
            function(*args)
        else:
            self.after(0, function, *args)

    # Cuts off whatever the assistant is generating or saying. Safe to call from
    # any thread: it's triggered by the 🛑 button, by typing a new message while
    # it answers, or by the microphone watcher when it hears you speak.
    #
    # The key piece is the generation ID. Instead of killing threads by force
    # (impossible to do properly with a half-finished HTTP request), the ID is
    # incremented: everything that came from the old response (text on its way
    # to the screen, queued audio, WAVs the TTS is still synthesizing) finds it's
    # no longer current and discards itself.
    #
    # Returns True if there really was something to interrupt.
    def interrupt_generation(self, reason=""):
        with self._generation_lock:
            had_something = self._generating or self._audio_playing or not self.audio_queue.empty()
            if not had_something:
                return False

            self._generation_id += 1

            # Instant silence: what's playing stops when it checks the ID, and
            # what was waiting its turn is thrown away here.
            self._clear_audio_queue()

            # Closing the stream frees the server from generating tokens nobody
            # is going to read.
            stream = self._current_stream
            self._current_stream = None
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

            # What it managed to say is saved BEFORE the new message is added, so
            # the history doesn't end up with two turns in a row from the same
            # role. If it didn't write anything, nothing is saved, and
            # _add_user_message takes care of merging.
            partial = self._partial_text.strip()
            if partial and not self._response_saved:
                self.history.append({"role": "assistant", "content": partial})
                self._save_session()
            self._response_saved = True
            self._generating = False
            self._partial_text = ""

        self._ui(self.log_turn_end)
        self._ui(self.enable_controls)
        if reason:
            self._ui(lambda: self.status_bar.configure(text=reason, text_color="#ffcc00"))
        return True

    # 🛑 button: interrupts without sending anything new
    def stop_response(self):
        if not self.interrupt_generation("⏹️ Response interrupted"):
            self.clear_highlight()

    # Adds your message to the history. If the previous turn is also yours (this
    # happens when you interrupt the assistant before it wrote a single letter),
    # they're merged instead of leaving two user messages in a row: some
    # templates (Gemma) reject the request if roles don't alternate.
    def _add_user_message(self, text):
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["content"] += "\n\n" + text
        else:
            self.history.append({"role": "user", "content": text})
        self._save_session()

    # Single entry point for a turn, whether it comes from the text box or the
    # microphone. Always runs on the UI thread.
    def _start_turn(self, text):
        self.log_turn_start("user")
        self.log_chat_chunk(text)
        self.log_turn_end()
        self._add_user_message(text)
        self.disable_controls()
        threading.Thread(target=self.generate_response, daemon=True).start()

    # Starts a new conversation without restarting the app
    def new_chat(self):
        # 1. Stop whatever is playing or generating, and empty the audio queue
        self.interrupt_generation()
        self._clear_audio_queue()

        # 2. Reset the history and the rolling summary, leaving only the updated
        #    system prompt (the summary belongs to THIS conversation, not global)
        self.session_summary = ""
        self._summarized_index = 0
        self._context_usage = 0.0
        self._dropped_turns = 0
        self.history = [{"role": "system", "content": ""}]
        self.update_system_prompt()

        # 2b. The previous conversation is already saved in its file; start a new one
        self._start_new_session_file()

        # 3. Clear the visible chat text
        self._stop_synchronizer()
        self._sentence_tags = {}
        self.chat_display.clear()

        # 4. Reset visual state and controls
        self.clear_highlight()
        self.enable_controls()

    # Highlighting is word by word on HighlightText. activate_highlight also
    # receives the audio clock (AudioClock.seconds of the item that's playing)
    # and starts a WordSynchronizer that lights up the words at the estimated
    # pace; deactivate_highlight stops it when the audio ends and, if it ended
    # cleanly, passes it the real duration to refine the rate.
    def activate_highlight(self, sentence_tag, clock=None, total_duration=None):
        if not sentence_tag or clock is None:
            return
        entry = self._sentence_tags.get(sentence_tag)
        if entry is None:
            return
        # In Spanish mode the spans (set by refine_highlight) exclude roleplay
        # *actions*; without spans (Japanese, or a sentence without actions) the
        # whole tag is spoken.
        spans = entry["spans"] or [(entry["start"], entry["end"])]
        indices = sorted({i for a, b in spans
                          for i in self.chat_display.words_in_range(a, b)})
        self._stop_synchronizer()
        if indices:
            self._word_sync = WordSynchronizer(self.chat_display, indices, clock,
                                               total_duration=total_duration)
            self._word_sync.start()

    def deactivate_highlight(self, sentence_tag, duration=None):
        self._stop_synchronizer(duration)
        self._sentence_tags.pop(sentence_tag, None)

    def _stop_synchronizer(self, duration=None):
        if self._word_sync:
            self._word_sync.stop(real_duration=duration)
            self._word_sync = None

    # Turns off every highlight and resets the status bar to the idle message
    # Only for moments when nothing should be playing anymore (the audio of a
    # sentence just ended, the response was stopped, a new chat). Anything that
    # just wants the idle message back in the status bar uses reset_status or
    # _reset_status_if_quiet instead: stopping the synchronizer while a sentence
    # is still being spoken left that sentence without highlighting.
    def clear_highlight(self):
        self._stop_synchronizer()
        self.chat_display.unhighlight_all()
        self.reset_status()

    # Puts the idle message back in the status bar, without touching the highlight
    def reset_status(self):
        engine = "Japanese (VITS)" if self.current_engine == "jp" else "Spanish (XTTS)"
        text = f"Mode: {engine} | Voice: {self._current_voice_name()}{self._context_usage_text()}"
        # Amber when the context is getting full, so it doesn't catch you off guard
        color = "#ffcc00" if self._context_usage >= 0.85 else "white"
        self.status_bar.configure(text=text, text_color=color)

    # For background work that finishes at an arbitrary moment (the model ending
    # its answer, the rolling summary, a failed recording). If a sentence is
    # still being spoken or is waiting its turn, nothing is touched: the audio
    # worker puts the idle message back when the last audio ends. Before, these
    # places called clear_highlight, and since the model usually finishes writing
    # while the voice is still behind, the sentence playing at that moment lost
    # its highlight halfway through.
    def _reset_status_if_quiet(self):
        if self._audio_playing or self._word_sync is not None or not self.audio_queue.empty():
            return
        self.reset_status()

    # Indicator of how much context the conversation is using
    def _context_usage_text(self):
        if not self._context_usage:
            return ""
        warning = f" (⚠️ {self._dropped_turns} old msgs not sent)" if self._dropped_turns else ""
        return f" | Ctx: {self._context_usage:.0%}{warning}"

    # Narrows a sentence tag so it only covers the parts of the text that were
    # really sent to the TTS, leaving out what's in between (e.g. roleplay
    # *actions*) that the tag was covering entirely. 'spans' are (start, end)
    # offsets relative to that sentence's raw text; they're converted to global
    # character ranges of the widget and stored, so activate_highlight knows
    # which words to light up.
    def refine_highlight(self, sentence_tag, spans):
        if not sentence_tag or not spans:
            return
        entry = self._sentence_tags.get(sentence_tag)
        if entry is None:
            return
        entry["spans"] = [(entry["start"] + start, entry["start"] + end) for start, end in spans]

    # Moves the last n already-drawn characters of one sentence's tag to the next
    # one. Needed when the cut goes back to an earlier run (an ellipsis that
    # started a line, e.g.): that filler was already written with the tag of the
    # sentence that just closed, but belongs to the one starting. If it stayed
    # where it is, the new tag would start later than refine_highlight thinks
    # and that sentence's highlight would be shifted. On this widget it's pure
    # range bookkeeping: the old tag shrinks by n characters at the end and the
    # new one starts covering them (called before the first insert with the new tag).
    def _move_tag_tail(self, old_tag, new_tag, n):
        if not n or not old_tag or not new_tag:
            return
        old_entry = self._sentence_tags.get(old_tag)
        if old_entry is None:
            return
        old_entry["end"] = max(old_entry["start"], old_entry["end"] - n)
        cut = old_entry["end"]
        new_entry = self._sentence_tags.setdefault(
            new_tag, {"start": cut, "end": cut + n, "spans": None})
        new_entry["start"] = min(new_entry["start"], cut)
        new_entry["end"] = max(new_entry["end"], cut + n)

    # Turns model reasoning on/off. It works in three layers, because no single
    # method works on every backend/model:
    #   1. request parameters (see NO_REASONING_OPTIONS),
    #   2. an instruction in the system prompt + a /no_think marker in the message,
    #   3. a <think> filter on the response, in case it reasons anyway.
    # It only affects the NEXT message; what's already being generated stays as is.
    def toggle_reasoning(self):
        self.reasoning_enabled = not self.reasoning_enabled
        # On change, start again from the best parameter combination
        self._no_reasoning_option_idx = 0
        self.update_system_prompt()
        self._refresh_reasoning_button()
        self._save_config()

        if self.reasoning_enabled:
            self.status_bar.configure(
                text="🧠 Reasoning ON — thinks before speaking (slower, uses more tokens)",
                text_color="#8fce00")
        else:
            self.status_bar.configure(
                text="💬 Reasoning OFF — answers directly, in character",
                text_color="#8fce00")

    def _refresh_reasoning_button(self):
        if self.reasoning_enabled:
            self.btn_reasoning.configure(text="🧠 ON", fg_color="#196f3d", hover_color="#229954")
        else:
            self.btn_reasoning.configure(text="🧠 OFF", fg_color="#4a4a4a", hover_color="#5d5d5d")

    def switch_to_jp(self):
        self.current_engine = "jp"
        self.btn_jp.configure(fg_color="#1f538d")
        self.btn_es.configure(fg_color="#2c3e50")
        self.update_system_prompt()  # the system prompt depends on the language
        if len(self.history) > 1:
            self.after(0, lambda: self.log_chat_chunk(f"\n*{self.persona.name} switched to Japanese mode*\n\n"))
        self.status_bar.configure(text=f"Mode: Japanese (VITS) | Voice: {self._current_voice_name()}")

    def switch_to_es(self):
        self.current_engine = "es"
        self.btn_es.configure(fg_color="#1f538d")
        self.btn_jp.configure(fg_color="#2c3e50")
        self.update_system_prompt()  # the system prompt depends on the language
        if len(self.history) > 1:
            self.after(0, lambda: self.log_chat_chunk(f"\n*{self.persona.name} switched to Spanish mode*\n\n"))
        self.status_bar.configure(text=f"Mode: Spanish (XTTS) | Voice: {self._current_voice_name()}")


def main():
    app = CompanionGUI()
    app._start_threads()
    app.mainloop()


if __name__ == "__main__":
    main()
