"""Text-to-speech and audio playback: turns sentences into audio through the
XTTS/VITS servers and plays them in order, interruptibly, while driving the
word highlighting.

Part of CompanionGUI (see gui.py); it uses the app's shared state."""

import os
import re
import uuid
import queue
import winsound

import numpy as np
import requests
import sounddevice as sd

from .audio_io import read_wav, AudioBuffer, AudioClock
from .speech_text import strip_silent_symbols


class PlaybackMixin:
    # Set to False to go back to the old behavior (one request to /tts and wait
    # for the whole sentence). Useful for A/B comparisons, and a lifeline if
    # streaming ever misbehaves.
    USE_XTTS_STREAMING = True

    # Audio cushion built up before playback starts. It's the knob that balances
    # latency against clicks: raise it if you hear dropouts, lower it if you want
    # the assistant to start even sooner. With 0.8 s it absorbs a full server
    # hiccup unnoticed.
    STREAM_PREBUFFER_SEC = 0.8

    # Single entry point for all audio that will be heard. Returns True if
    # something was queued (the Spanish callers use it to know whether to refine
    # the highlight).
    # on_queued fires as soon as the sentence enters the queue, BEFORE it can
    # start playing. That's where the Spanish engine refines the highlight: with
    # streaming, audio starts while the text is still downloading, so if the tag
    # were narrowed at the end you'd see a flicker highlighting the whole
    # sentence (marks and stage directions included) before it shrinks to what's
    # spoken.
    def queue_speech(self, clean_text, engine, sentence_tag, my_id, on_queued=None):
        # Last safety net in case a silent symbol gets this far. In Spanish they're
        # already removed by spoken_spans_es (they must be removed from the
        # indices there, not just the text), but Japanese comes in another way and
        # this is the only point EVERYTHING that's heard goes through.
        clean_text = strip_silent_symbols(clean_text)
        if not re.search(r'\w', clean_text):
            return False

        if engine == "es" and self.USE_XTTS_STREAMING:
            if self._queue_speech_streaming(clean_text, sentence_tag, my_id, on_queued):
                return True
            # If streaming didn't start (server without /tts_stream, port down,
            # etc.), fall back to the classic path.

        wav_path = self.synthesize(clean_text, engine)
        if wav_path:
            self.audio_queue.put((wav_path, sentence_tag, my_id))
            if on_queued:
                on_queued()
            return True
        return False

    # Opens the XTTS stream, queues it immediately and then keeps filling it.
    # The order is what matters: queueing BEFORE downloading is exactly what
    # lets the assistant start speaking after ~300 ms instead of when the whole
    # sentence is done. This thread (the generation thread) stays here pumping
    # bytes, which is exactly what it used to do while waiting for /tts, so the
    # next sentence still gets synthesized while the current one plays: the head
    # start between sentences isn't lost.
    def _queue_speech_streaming(self, clean_text, sentence_tag, my_id, on_queued=None):
        try:
            response = requests.post(
                f"{self.URL_XTTS}/tts_stream",
                json={"text": clean_text, "language": "es", "voice": self.voice_es_name},
                stream=True,
                timeout=(10, 180),  # (connect, wait between chunks)
            )
            if response.status_code != 200:
                response.close()
                return False
        except Exception:
            return False

        buffer = AudioBuffer()
        self.audio_queue.put((buffer, sentence_tag, my_id))
        if on_queued:
            on_queued()
        try:
            for data in response.iter_content(chunk_size=None):
                if my_id != self._generation_id:
                    break  # interrupted: stop downloading; the server notices when we close
                if data:
                    buffer.add(data)
        except Exception as e:
            print(f"[!] The XTTS stream was cut ({e}); playing what arrived.")
        finally:
            buffer.close()
            response.close()
        return True

    def synthesize(self, clean_text, engine):
        if engine == "es":
            audio_bytes = self.xtts_audio(clean_text)
        else:
            audio_bytes = self.vits_audio(clean_text)

        if audio_bytes:
            file_name = os.path.join("temp_audio", f"chunk_{uuid.uuid4().hex}.wav")
            with open(file_name, "wb") as f:
                f.write(audio_bytes)
            return file_name
        return None

    def xtts_audio(self, clean_text):
        try:
            response = requests.post(f"{self.URL_XTTS}/tts", json={
                "text": clean_text, "language": "es", "voice": self.voice_es_name,
            })
            return response.content if response.status_code == 200 else None
        except requests.RequestException:
            return None

    def vits_audio(self, clean_text):
        try:
            response = requests.post(f"{self.URL_VITS}/tts", json={
                "text": clean_text, "speaker_id": self.voice_jp_id,
            })
            return response.content if response.status_code == 200 else None
        except requests.RequestException:
            return None

    # Empties the pending audio queue and deletes its temporary files. The queue
    # can hold .wav paths (VITS) or AudioBuffers still downloading (streamed
    # XTTS). A buffer has no file to delete, but it MUST be closed: otherwise its
    # producer keeps pushing chunks into a queue nobody reads anymore.
    def _clear_audio_queue(self):
        while not self.audio_queue.empty():
            try:
                item = self.audio_queue.get_nowait()
                if item is not None:
                    self._discard_audio_source(item[0])
                self.audio_queue.task_done()
            except queue.Empty:
                break

    # Releases an audio source, whatever its type
    def _discard_audio_source(self, source):
        if isinstance(source, AudioBuffer):
            source.close()
            return
        try:
            os.remove(source)
        except OSError:
            pass

    # Plays the WAV in small blocks instead of one blocking call.
    # winsound.PlaySound can't be stopped reliably from another thread
    # (SND_PURGE only promises to stop sounds of the calling task), and without
    # being able to cut the audio there's no interruption. With sounddevice
    # (already used for the microphone) the generation ID is checked on every
    # block (~46 ms), so silencing it is instant. If the WAV can't be decoded,
    # it falls back to winsound and plays without being interruptible.
    def _play_wav(self, wav_path, item_id, clock=None, duration_info=None):
        # With read_wav instead of wave.open, VITS's float32 no longer falls back
        # to plan B (which left Japanese without highlighting or interruption).
        try:
            data, sample_rate = read_wav(wav_path)
            channels = data.shape[1] if data.ndim > 1 else 1
        except Exception as e:
            print(f"[!] Could not decode {wav_path} ({e}); playing with winsound (not interruptible).")
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_NODEFAULT)
            return

        # The WAV's real sample rate is known here, not when the clock is created;
        # so is the total duration, which lets the highlight follow the audio exactly.
        if clock:
            clock.sample_rate = sample_rate
        if duration_info is not None:
            duration_info["seconds"] = len(data) / sample_rate

        block = 1024
        try:
            with sd.OutputStream(samplerate=sample_rate, channels=channels, dtype="float32", blocksize=block) as output:
                for i in range(0, len(data), block):
                    if item_id != self._generation_id:
                        # Interrupted: a short fade-out so it doesn't sound like a
                        # yanked cable, then silence.
                        chunk = data[i:i + block]
                        if len(chunk):
                            ramp = np.linspace(1.0, 0.0, len(chunk), dtype=np.float32)
                            output.write((chunk.T * ramp).T if channels > 1 else chunk * ramp)
                        output.abort()
                        return
                    output.write(data[i:i + block])
                    if clock:
                        clock.advance(len(data[i:i + block]))
        except Exception as e:
            print(f"[!] Error playing with sounddevice ({e}); using winsound.")
            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_NODEFAULT)

    # Plays an AudioBuffer as it arrives from the XTTS server.
    # Returns False if not a single chunk played (empty stream or cut short), so
    # the worker doesn't turn on the highlight of a silent sentence.
    #
    # Within each chunk it writes in small blocks, like _play_wav: the server's
    # chunks are ~0.5 s, and checking for interruption only between chunks would
    # leave half a second of zombie audio after cutting the assistant off.
    def _play_buffer(self, buffer, item_id, on_first_chunk=None, clock=None):
        block = 1024
        state = {"output": None, "played": False, "cut": False}
        # Chunks arrive over HTTP, which can split wherever it likes: if a split
        # falls in the middle of a 16-bit sample, the leftover byte is kept here
        # and prepended to the next chunk. Without this, np.frombuffer blows up
        # as soon as a chunk has an odd length.
        leftover = b""
        # Pre-buffer: chunks already received that aren't playing yet (see below)
        pending = []
        pending_samples = 0
        minimum = int(buffer.sample_rate * self.STREAM_PREBUFFER_SEC)

        def open_output():
            # The highlight and the "assistant is speaking" status turn on here,
            # right when it's about to really sound, not when the first byte arrives.
            if on_first_chunk:
                on_first_chunk()
            output = sd.OutputStream(
                samplerate=buffer.sample_rate, channels=1, dtype="float32", blocksize=block
            )
            output.start()
            state["output"] = output
            state["played"] = True

        def write(samples):
            """Writes in small blocks so it can abort instantly. Returns False
            if it had to stop because of an interruption."""
            output = state["output"]
            for i in range(0, len(samples), block):
                if item_id != self._generation_id:
                    # Interrupted: short fade-out and silence (same as with WAV)
                    chunk = samples[i:i + block]
                    if len(chunk):
                        ramp = np.linspace(1.0, 0.0, len(chunk), dtype=np.float32)
                        output.write(chunk * ramp)
                    output.abort()
                    state["output"] = None
                    state["cut"] = True
                    return False
                output.write(samples[i:i + block])
                if clock:
                    clock.advance(len(samples[i:i + block]))
            return True

        try:
            for raw in buffer.read():
                if item_id != self._generation_id:
                    break
                raw = leftover + raw
                cut = len(raw) - (len(raw) % 2)
                leftover = raw[cut:]
                raw = raw[:cut]

                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if not len(samples):
                    continue

                # Before playing, build up a cushion. sd.OutputStream doesn't wait:
                # if it runs out of data because the server is barely keeping up,
                # it inserts a gap that sounds like a click. With RTF < 1 the
                # producer has plenty of headroom and this isn't noticeable; the
                # cushion is for hiccups (GPU contention, long sentences).
                if state["output"] is None:
                    pending.append(samples)
                    pending_samples += len(samples)
                    if pending_samples < minimum:
                        continue
                    open_output()
                    samples = np.concatenate(pending)
                    pending = []

                if not write(samples):
                    return state["played"]

            # The stream ended before reaching the minimum cushion (short
            # sentence): play what there is, or it would stay silent.
            if state["output"] is None and pending and item_id == self._generation_id:
                open_output()
                write(np.concatenate(pending))
        except Exception as e:
            print(f"[!] Error playing the XTTS stream ({e}).")
        finally:
            # So the producer doesn't keep pushing chunks into an abandoned queue
            buffer.close()
            output = state["output"]
            if output is not None:
                try:
                    output.stop()
                    output.close()
                except Exception:
                    pass
        return state["played"]

    # The worker turns highlights on and off and discards audio that belongs to
    # an already-interrupted response. The source can be a .wav path (VITS, and
    # XTTS without streaming) or an AudioBuffer still downloading.
    def audio_player_worker(self):
        while not self.stop_worker:
            item = self.audio_queue.get()
            if item is None:
                break

            source, sentence_tag, item_id = item

            # Orphaned audio from an interrupted response: neither heard nor shown
            if item_id != self._generation_id:
                self._discard_audio_source(source)
                self.audio_queue.task_done()
                continue

            self._audio_playing = True

            # Clock for THIS audio; the word synchronizer reads it to know which
            # word the voice is on. The WAV's sample rate is set inside _play_wav
            # once known. total_duration says how long the whole audio lasts as
            # soon as that's known, and from then on the highlight stops
            # estimating and follows the audio exactly.
            clock = AudioClock(source.sample_rate if isinstance(source, AudioBuffer) else 24000)
            duration_info = {"seconds": None}
            if isinstance(source, AudioBuffer):
                total_duration = source.known_duration
            else:
                total_duration = lambda: duration_info["seconds"]

            def turn_on(tag=sentence_tag):
                self.after(0, lambda: self.status_bar.configure(
                    text=f"✨ {self.persona.name} is speaking... ✨", text_color=self.COLOR_ASSISTANT))
                self.after(0, self.activate_highlight, tag, clock.seconds, total_duration)

            if isinstance(source, AudioBuffer):
                # 1+2. The highlight turns on inside, when the first real chunk arrives
                played = self._play_buffer(source, item_id, on_first_chunk=turn_on, clock=clock)
            else:
                turn_on()
                # 2. Play (the thread blocks here until it ends or is cut off)
                self._play_wav(source, item_id, clock=clock, duration_info=duration_info)
                played = True
                try:
                    os.remove(source)
                except OSError:
                    pass

            self._audio_playing = False

            # 3. Turn off the highlight. The real duration is only passed (to
            # refine the estimate's rate) if the audio played fully, not interrupted.
            if played:
                duration = clock.seconds() if item_id == self._generation_id else None
                self.after(0, self.deactivate_highlight, sentence_tag, duration)

            self.audio_queue.task_done()
            # If we were interrupted, the status bar already says why: don't overwrite it
            if item_id == self._generation_id:
                self.after(0, self.clear_highlight)
