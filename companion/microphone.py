"""Microphone input: push-to-talk and continuous listening, voice detection
with an adaptive noise threshold, barge-in, recording and transcription.

Part of CompanionGUI (see gui.py); it uses the app's shared state."""

import time
from collections import deque

import numpy as np
import sounddevice as sd


class MicrophoneMixin:
    MIC_SAMPLE_RATE = 16000

    CHUNK_SECONDS = 0.1         # resolution used to watch the voice level

    VOICE_THRESHOLD = 0.02      # above this, you're considered to be speaking

    END_SILENCE_SEC = 1.5       # silence that ends your sentence

    MAX_WAIT_SEC = 6.0          # if you press 🎙️ and say nothing, it gives up

    # Barge-in doesn't require N chunks IN A ROW above the threshold. Real
    # speech, especially when speaking softly, has unvoiced consonants and tiny
    # gaps that reset the count, so in practice it only triggered when shouting.
    # Now 3 of the last 5 chunks above the threshold are enough.
    BARGE_IN_WINDOW = 5         # chunks looked at (500 ms)

    BARGE_IN_MIN_HITS = 3       # how many of them must be above the threshold

    # The pre-buffer MUST be longer than the detection window: otherwise, by the
    # time the trigger is decided the start of the sentence is already lost. With
    # 1.2 s there's room for the window (0.5 s) plus the soft start of the first
    # syllable. Whisper doesn't mind the leading silence.
    PRE_BUFFER_SEC = 1.2

    # Automatic calibration. The effective threshold adapts to your room's real
    # noise instead of being a fixed number: barge_in_threshold is the FLOOR
    # (never trigger below it) and it only goes up if there's ambient noise.
    NOISE_FACTOR = 3.0

    MAX_BARGE_IN_THRESHOLD = 0.15   # ceiling, so a noisy room doesn't disable it

    NOISE_SAMPLES = 50              # 5 s of history to estimate background noise

    # Hard recording limit. Without it, if the room's noise floor sits above the
    # silence threshold, _capture_phrase NEVER closes the sentence: the button
    # stays 🔴 forever and never transcribes. That's exactly what happened with a
    # webcam mic (background noise of 0.047 peak vs. a VOICE_THRESHOLD of 0.02).
    MAX_RECORDING_SEC = 25.0

    # The silence that ends the sentence is also measured against the room's
    # real noise, not a fixed number. The factor is lower than NOISE_FACTOR on
    # purpose: interrupting requires conviction, but continuing to speak doesn't,
    # and overshooting here cuts your sentence mid-word.
    SILENCE_FACTOR = 1.6

    CALIBRATION_CHUNKS = 5      # first 0.5 s used to measure the room when pressing 🎙️

    # Virtual inputs that must NOT be used even if Windows makes them the
    # default. "AMM Virtual Audio Device" (installed by Any Video Converter)
    # delivers pure silence, and it's what the app recorded the whole time the
    # real mic was disabled in Windows. Some entries are the Spanish names
    # Windows uses for its sound mapper devices.
    VIRTUAL_MICS = ("amm virtual", "anvsoft", "asignador de sonido",
                    "controlador primario", "sound mapper", "primary sound")

    # It doesn't start its own thread or open its own InputStream. With
    # continuous listening on there would be two streams fighting over the
    # microphone, so it just asks the watcher thread to start capturing.
    def activate_microphone(self):
        if self._mic_state == "capturing":
            return
        self.interrupt_generation()
        self._force_capture = True
        self.status_bar.configure(text="🔴 Listening...", text_color="#ff4444")

    # 🎧 toggle between push-to-talk and continuous listening
    def toggle_listening(self):
        self.continuous_listening = not self.continuous_listening
        self._refresh_listen_button()
        self._save_config()
        if self.continuous_listening:
            self.status_bar.configure(
                text="🎧 Continuous listening — just talk (use headphones or it will interrupt itself)",
                text_color="#8fce00")
        else:
            self.status_bar.configure(text="🎙️ Push to talk — the mic only listens when you press the button",
                                      text_color="#8fce00")

    def _refresh_listen_button(self):
        if self.continuous_listening:
            self.btn_listen.configure(text="🎧", fg_color="#196f3d", hover_color="#229954")
        else:
            self.btn_listen.configure(text="🎧", fg_color="#4a4a4a", hover_color="#5d5d5d")

    # The microphone's only owner. In push-to-talk mode it sleeps (leaving the
    # mic free for other apps) until you press 🎙️; with continuous listening it
    # keeps the stream open, watching for you to start talking.
    def _mic_thread(self):
        chunk_size = int(self.MIC_SAMPLE_RATE * self.CHUNK_SECONDS)
        # round() and not int(): 1.2/0.1 is 11.9999... in floating point, and
        # truncating made the pre-buffer 100 ms shorter than configured
        pre_chunks = max(1, round(self.PRE_BUFFER_SEC / self.CHUNK_SECONDS))

        while self._mic_should_run:
            if not self.continuous_listening and not self._force_capture:
                self._mic_state = "sleeping"
                time.sleep(0.15)
                continue

            try:
                # The device is picked by hand (see _pick_microphone) instead of
                # letting PortAudio take the Windows default.
                device = self._pick_microphone()
                with sd.InputStream(samplerate=self.MIC_SAMPLE_RATE, channels=1,
                                    dtype="float32", device=device) as stream:
                    pre_buffer = deque(maxlen=pre_chunks)
                    noise_levels = deque(maxlen=self.NOISE_SAMPLES)
                    window = deque(maxlen=self.BARGE_IN_WINDOW)

                    while self._mic_should_run and (self.continuous_listening or self._force_capture):
                        # You pressed 🎙️: capture without waiting to detect voice
                        if self._force_capture:
                            self._force_capture = False
                            # Pass the noise already measured. Coming from sleep
                            # there's no history yet and it's 0: then
                            # _capture_phrase measures it from its first chunks.
                            self._capture_and_send(stream, None, self.VOICE_THRESHOLD,
                                                   self._estimated_noise(noise_levels))
                            pre_buffer.clear()
                            window.clear()
                            continue

                        self._mic_state = "watching"
                        chunk, _ = stream.read(chunk_size)
                        level = self._level(chunk)

                        # Ring buffer with the latest stretch of audio, so the first
                        # syllable isn't lost when the trigger fires late
                        pre_buffer.append(chunk)

                        # The noise floor is only measured while the assistant is
                        # NOT speaking: otherwise, with speakers, its own voice
                        # would inflate it and it would be impossible to interrupt.
                        if not self._audio_playing:
                            noise_levels.append(level)

                        threshold = self._effective_threshold(noise_levels)
                        window.append(level > threshold)

                        # Voice spread across the window is required, not a single
                        # peak: a cough or a keyboard thump won't silence it, but
                        # speaking softly with natural pauses does trigger it.
                        if sum(window) >= self.BARGE_IN_MIN_HITS:
                            print(f"[i] Barge-in: level {level:.4f} > threshold {threshold:.4f} "
                                  f"(background noise {self._estimated_noise(noise_levels):.4f})")
                            self.interrupt_generation("⏹️ Listening...")
                            self._capture_and_send(stream, list(pre_buffer), min(self.VOICE_THRESHOLD, threshold),
                                                   self._estimated_noise(noise_levels))
                            pre_buffer.clear()
                            window.clear()

            except Exception as e:
                print(f"[!] Error in the microphone thread: {e}")
                self._mic_state = "sleeping"
                time.sleep(1)

    # Picks the microphone by hand instead of trusting the Windows default. Real
    # reason: while the webcam mic was disabled in the sound settings, the
    # default became "AMM Virtual Audio Device" (a virtual card from Any Video
    # Converter) that delivers pure SILENCE, so the app recorded nothing and
    # reported no error. It's called again every time the stream opens, to
    # survive the mic being unplugged.
    def _pick_microphone(self):
        try:
            devices = sd.query_devices()
        except Exception as e:
            print(f"[!] Could not list the audio devices: {e}")
            return None

        def is_virtual(name):
            n = name.lower()
            return any(v in n for v in self.VIRTUAL_MICS)

        inputs = [(i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0]

        # 1) The one you actually want, searched by name (MIC_NAME in .env)
        if self.PREFERRED_MIC:
            for i, d in inputs:
                if self.PREFERRED_MIC.lower() in d["name"].lower():
                    if i != self._announced_mic:
                        print(f"[i] Microphone: {d['name']}")
                        self._announced_mic = i
                    return i

        # 2) The Windows default, only if it isn't one of the silent virtual ones
        try:
            default = sd.query_devices(kind="input")
            if not is_virtual(default["name"]):
                if self._announced_mic != "default":
                    print(f"[i] Microphone (Windows default): {default['name']}")
                    self._announced_mic = "default"
                return None
            print(f"[!] The default microphone is virtual and hears nothing: {default['name']}")
        except Exception:
            pass

        # 3) Any real input that isn't virtual
        for i, d in inputs:
            if not is_virtual(d["name"]):
                if i != self._announced_mic:
                    print(f"[i] Microphone (fallback): {d['name']}")
                    self._announced_mic = i
                return i

        print("[!] No real microphone available; using the default.")
        return None

    # Level of a chunk with the DC offset removed. Webcam mics often have a DC
    # offset (~0.008) and quite a lot of low rumble, and measuring the raw peak
    # counted them as your voice.
    def _level(self, chunk):
        x = np.asarray(chunk, dtype=np.float32).ravel()
        if x.size == 0:
            return 0.0
        return float(np.max(np.abs(x - np.mean(x))))

    # The room's noise floor. A low percentile instead of the minimum or the
    # mean: it tolerates part of the window being your voice without poisoning
    # the estimate.
    def _estimated_noise(self, levels):
        if len(levels) < 10:
            return 0.0
        return float(np.percentile(list(levels), 20))

    # The threshold adapts to the real noise. barge_in_threshold is the floor
    # (never trigger below it) and it only goes up if the room is noisy.
    def _effective_threshold(self, levels):
        noise = self._estimated_noise(levels)
        return min(self.MAX_BARGE_IN_THRESHOLD,
                   max(self.barge_in_threshold, noise * self.NOISE_FACTOR))

    # Records your whole sentence on the already-open stream, transcribes it and
    # starts the turn. 'pre_buffer' is the audio before the trigger (continuous
    # listening); if it's empty, you pressed the button and haven't spoken yet.
    def _capture_and_send(self, stream, pre_buffer, threshold, noise=0.0):
        self._mic_state = "capturing"
        self.after(0, self._show_recording, True)
        audio = self._capture_phrase(stream, pre_buffer, threshold, noise)
        self.after(0, self._show_recording, False)
        self._mic_state = "watching"

        if audio is None:
            self.after(0, self._reset_status_if_quiet)
            return
        if self.stt_model is None:
            print("[!] Whisper hasn't finished loading yet; discarding the audio.")
            return

        self.after(0, lambda: self.status_bar.configure(text="📝 Transcribing...", text_color="#ffcc00"))
        try:
            text = self.stt_model.transcribe(audio, fp16=False)["text"].strip()
        except Exception as e:
            print(f"[!] Error while transcribing: {e}")
            self.after(0, self._reset_status_if_quiet)
            return

        if text:
            self.after(0, self._start_turn, text)
        else:
            self.after(0, self._reset_status_if_quiet)

    def _show_recording(self, recording):
        if recording:
            self.btn_mic.configure(text="🔴")
            self.status_bar.configure(text="🔴 Listening...", text_color="#ff4444")
        else:
            self.btn_mic.configure(text="🎙️")

    # Records on the stream _mic_thread already has open (there can't be two)
    # and returns only the audio; _capture_and_send does the transcription.
    # The threshold comes as a parameter: always using VOICE_THRESHOLD (0.02)
    # broke things for soft speakers: if barge-in triggered at 0.015, recording
    # treated your own voice as silence and closed the sentence after 1.5 s.
    # The threshold that decides "this is silence now" can't be below the room's
    # noise. If it was, EVERY chunk counted as voice, silence_frames never went
    # up and this loop never ended: the app kept recording forever without
    # transcribing.
    def _capture_phrase(self, stream, pre_buffer=None, threshold=None, noise=0.0):
        threshold = self.VOICE_THRESHOLD if threshold is None else threshold
        chunk_size = int(self.MIC_SAMPLE_RATE * self.CHUNK_SECONDS)
        max_silence = max(1, round(self.END_SILENCE_SEC / self.CHUNK_SECONDS))
        max_wait = max(1, round(self.MAX_WAIT_SEC / self.CHUNK_SECONDS))
        max_total = max(1, round(self.MAX_RECORDING_SEC / self.CHUNK_SECONDS))

        if noise > 0:
            threshold = max(threshold, noise * self.SILENCE_FACTOR)

        # If voice was just detected, the pre-buffer already has your first syllables
        recording = list(pre_buffer) if pre_buffer else []
        speaking = bool(pre_buffer)
        silence_frames = 0
        wait_frames = 0
        total_frames = 0
        # If nobody gave us the room's noise (you pressed 🎙️ and the thread was
        # sleeping), it's measured from the first chunks. That audio is recorded
        # anyway, so the start of your sentence isn't lost.
        calibrating = [] if (noise <= 0 and not pre_buffer) else None

        try:
            while self._mic_should_run:
                chunk, _ = stream.read(chunk_size)
                recording.append(chunk)
                total_frames += 1
                level = self._level(chunk)

                if calibrating is not None:
                    calibrating.append(level)
                    if len(calibrating) >= self.CALIBRATION_CHUNKS:
                        measured = float(np.median(calibrating))
                        threshold = max(threshold, measured * self.SILENCE_FACTOR)
                        # NOTE: ASCII only in this print. The Windows console uses
                        # cp1252 and a character outside that table raises
                        # UnicodeEncodeError, which the except below would swallow,
                        # returning None: the whole recording would be lost.
                        print(f"[i] Room noise {measured:.4f} -> sentence threshold {threshold:.4f}")
                        calibrating = None
                    continue

                if level > threshold:
                    speaking = True
                    silence_frames = 0
                elif speaking:
                    silence_frames += 1
                else:
                    # You haven't said anything yet: don't wait forever
                    wait_frames += 1
                    if wait_frames >= max_wait:
                        return None

                if speaking and silence_frames >= max_silence:
                    break

                # Safety net, in case the threshold still falls short (noise that
                # appears mid-sentence, for example).
                if total_frames >= max_total:
                    print(f"[i] Recording cut at the {self.MAX_RECORDING_SEC:.0f} s limit.")
                    break

            if not recording:
                return None
            return np.concatenate(recording).flatten()

        except Exception as e:
            print(f"[!] Recording error: {e}")
            return None
