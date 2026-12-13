"""Response generation: streams the model's answer, filters hidden blocks,
splits it into sentences, tags each one for highlighting and queues the
spoken parts for the TTS.

Part of CompanionGUI (see gui.py); it uses the app's shared state."""

import uuid
import threading

from openai import APIStatusError

from .memory import HiddenBlockFilter, ReasoningFilter
from .prompts import NO_REASONING_OPTIONS
from .speech_text import JP_END_MARKS, JP_SENTENCE_BREAKS, worth_speaking_jp, es_cut_point, spoken_spans_es


class GenerationMixin:
    # Streams the model's answer, splits it into sentences, assigns each one a
    # tag for highlighting and sends the spoken parts to the TTS. Includes RAG
    # (memory injection) and filtering of the hidden memory block.
    def generate_response(self):
        # ID of THIS generation. If someone interrupts, the counter goes up and
        # everything still hanging from this ID (text on its way to the screen,
        # audio, TTS requests) discards itself when it checks.
        with self._generation_lock:
            my_id = self._generation_id
            self._generating = True
            self._partial_text = ""
            self._response_saved = False

        # Schedules something on the UI thread, but it only runs if this
        # generation is still the current one. Without this, callbacks queued
        # before an interruption run AFTER it and draw sentences of the aborted
        # response inside the next message.
        def ui(function, *args):
            def wrapper():
                if my_id == self._generation_id:
                    function(*args)
            self.after(0, wrapper)

        ui(self.log_turn_start, "assistant")
        ui(lambda: self.status_bar.configure(
            text=f"✨ {self.persona.name} is thinking... ✨", text_color=self.COLOR_ASSISTANT))

        try:
            response = self._create_llm_stream(self._build_api_messages())

            full_text = ""
            es_text_buffer = ""
            jp_audio_buffer = ""
            in_jp_dialogue = False
            # When a mid-sentence cut (。！？) triggers audio, the tag isn't rotated
            # right away: the next character may be the closing 」, which must stay
            # with the tag of that last spoken sentence instead of starting a new
            # (orphaned, never highlighted) one.
            jp_rotation_pending = False
            # An end mark (。！？) does NOT cut the sentence right away: another one
            # may follow (！！, ？！, ……). Cutting at the first one would leave the
            # rest of the run as a loose "sentence" of pure marks, and the TTS would
            # say it separately, like a gasp. The cut happens at the first
            # character that isn't a mark.
            jp_cut_pending = False

            # Unique ID for the first sentence
            current_tag = f"sentence_{uuid.uuid4().hex}"

            # Filter that holds back the <memoria>...</memoria> block and only
            # lets through the text the assistant should actually say/show.
            memory_filter = HiddenBlockFilter()

            # Filter that sets aside the <think>...</think> blocks some models
            # write inside the normal text even when asked not to reason. They
            # never reach the TTS: with reasoning off they're discarded, and with
            # reasoning on they're shown separately, in gray (see show_reasoning).
            reasoning_filter = ReasoningFilter()

            # Processes a piece of ALREADY CLEAN text (no memory block)
            def process_visible_delta(delta):
                nonlocal full_text, es_text_buffer, jp_audio_buffer, in_jp_dialogue, current_tag, jp_rotation_pending, jp_cut_pending

                # Interrupted: nothing is drawn or sent to the TTS
                if my_id != self._generation_id:
                    return

                full_text += delta
                self._partial_text = full_text

                if self.current_engine == "jp":
                    # Instead of inserting the whole delta at once with a single tag,
                    # it's split exactly where the tag changes (「, 」, or a
                    # mid-sentence punctuation cut). That way, even if the bracket
                    # and the first letters of the dialogue arrive together in the
                    # same streaming delta, each character is inserted with the tag
                    # it really belongs to, instead of inheriting the (never
                    # highlighted) tag of the narration before it.
                    sub_chunk = ""
                    for char in delta:
                        # The run of marks is over: now the pending sentence is
                        # closed, with ALL its marks inside (「うそ！！」 is spoken in
                        # one go, not "うそ！" and then a lonely "！").
                        if jp_cut_pending and char not in JP_END_MARKS:
                            jp_cut_pending = False
                            if sub_chunk:
                                ui(self.log_chat_chunk, sub_chunk, current_tag)
                                sub_chunk = ""
                            if worth_speaking_jp(jp_audio_buffer):
                                self.queue_speech(jp_audio_buffer.strip(), self.current_engine,
                                                  current_tag, my_id)
                                # don't rotate right away, see the comment above
                                jp_rotation_pending = True
                            jp_audio_buffer = ""

                        # If a mid-sentence cut left a rotation pending, do it now,
                        # unless this character is 」, which must stay with the tag
                        # of the last spoken sentence, not a new one.
                        if jp_rotation_pending and char != '」':
                            if sub_chunk:
                                ui(self.log_chat_chunk, sub_chunk, current_tag)
                                sub_chunk = ""
                            current_tag = f"sentence_{uuid.uuid4().hex}"
                            jp_rotation_pending = False

                        sub_chunk += char
                        if char == '「':
                            in_jp_dialogue = True
                            jp_audio_buffer = ""
                            ui(self.log_chat_chunk, sub_chunk[:-1], current_tag)
                            current_tag = f"sentence_{uuid.uuid4().hex}"
                            sub_chunk = char
                        elif char == '」':
                            in_jp_dialogue = False
                            jp_rotation_pending = False
                            jp_cut_pending = False
                            ui(self.log_chat_chunk, sub_chunk, current_tag)
                            sub_chunk = ""
                            if worth_speaking_jp(jp_audio_buffer):
                                self.queue_speech(jp_audio_buffer.strip(), self.current_engine,
                                                  current_tag, my_id)
                            jp_audio_buffer = ""
                            # Always rotate (with or without audio) so this tag
                            # isn't dragged into the narration after the bracket.
                            current_tag = f"sentence_{uuid.uuid4().hex}"
                        elif in_jp_dialogue:
                            jp_audio_buffer += char
                            # Only mark the cut; it happens when the run of marks
                            # ends (above), not at the first mark.
                            if char in JP_SENTENCE_BREAKS:
                                jp_cut_pending = True
                    if sub_chunk:
                        ui(self.log_chat_chunk, sub_chunk, current_tag)

                else:
                    es_text_buffer += delta
                    # The exact cut point is computed and the rest stays in the
                    # buffer, with its own tag, for the next sentence. (Before,
                    # a '.' anywhere in the delta sent the WHOLE buffer to be
                    # spoken, so whatever came after the period in the same delta
                    # leaked into the previous sentence's audio and highlight.)
                    # Returns None while there's no closed sentence, or if the
                    # pause falls inside an asterisk = roleplay action.
                    cut = es_cut_point(es_text_buffer)
                    if cut is None:
                        ui(self.log_chat_chunk, delta, current_tag)
                    else:
                        already_drawn = len(es_text_buffer) - len(delta)
                        # Part of THIS delta that still belongs to the closing sentence
                        in_delta = max(0, cut - already_drawn)
                        # ...and the other way round: if the cut went backwards, what
                        # was already drawn after it belongs to the sentence starting,
                        # not the one closing.
                        foreign_tail = max(0, already_drawn - cut)
                        if delta[:in_delta]:
                            ui(self.log_chat_chunk, delta[:in_delta], current_tag)

                        sentence = es_text_buffer[:cut]
                        es_text_buffer = es_text_buffer[cut:]

                        sentence_tag = current_tag
                        # Always rotate (with or without dialogue) so this tag
                        # isn't dragged into the narration that follows.
                        current_tag = f"sentence_{uuid.uuid4().hex}"
                        if foreign_tail:
                            ui(self._move_tag_tail, sentence_tag, current_tag, foreign_tail)
                        # The rest of the delta is drawn with the new tag, before
                        # calling the TTS (which blocks), so the on-screen text
                        # isn't held back.
                        if delta[in_delta:]:
                            ui(self.log_chat_chunk, delta[in_delta:], current_tag)

                        spoken_text, spoken_spans = spoken_spans_es(sentence)
                        if spoken_text:
                            # Narrow the tag to only the spoken parts
                            self.queue_speech(
                                spoken_text, self.current_engine, sentence_tag, my_id,
                                on_queued=lambda: ui(self.refine_highlight, sentence_tag, spoken_spans),
                            )

            # Shows the model's inner monologue on screen, in gray and without
            # voice, only when reasoning is on. It isn't saved in the history and
            # doesn't count as the assistant's text: it's purely visual, so you're
            # not staring at a still screen while it thinks.
            def show_reasoning(text):
                nonlocal reasoning_announced, separator_pending
                if not text or not self.reasoning_enabled:
                    return
                if not reasoning_announced:
                    reasoning_announced = True
                    separator_pending = True
                    ui(lambda: self.status_bar.configure(
                        text=f"🧠 {self.persona.name} is reasoning...", text_color="#9b9b9b"))
                    ui(self.log_chat_chunk, "💭 ", "reasoning")
                ui(self.log_chat_chunk, text, "reasoning")

            # Visually separates the monologue from the real dialogue, right before
            # the first letter the assistant actually says (not at the end, where
            # it would be left dangling).
            def emit_visible(text):
                nonlocal separator_pending
                if not text:
                    return
                if separator_pending:
                    separator_pending = False
                    ui(self.log_chat_chunk, "\n\n", "reasoning")
                process_visible_delta(text)

            reasoning_announced = False
            separator_pending = False

            cut_by_loop = False
            last_loop_check = 0

            for chunk in response:
                # Were we interrupted? Leaving the loop is enough: interrupt_generation
                # already closed the stream and saved the partial text.
                if my_id != self._generation_id:
                    break

                if not chunk.choices:
                    continue
                delta_obj = chunk.choices[0].delta
                delta = getattr(delta_obj, 'content', None)

                # Several servers (LM Studio among them) send the reasoning in a
                # separate field instead of inside the text.
                reasoning = getattr(delta_obj, 'reasoning_content', None) or getattr(delta_obj, 'reasoning', None)
                if reasoning:
                    show_reasoning(reasoning)

                if delta:
                    delta = reasoning_filter.feed(delta)
                    show_reasoning(reasoning_filter.drain_reasoning())
                    if delta:
                        emit_visible(memory_filter.feed(delta))

                # Loop brake. With a full context, a small model gets stuck
                # repeating the same sentence until it runs out of max_tokens; here
                # it's cut as soon as it's detected, without waiting for it to tire.
                if len(full_text) - last_loop_check >= 30:
                    last_loop_check = len(full_text)
                    if self._detect_loop(full_text):
                        cut_by_loop = True
                        try:
                            response.close()
                        except Exception:
                            pass
                        break

            # Any text held back by the filters' safety margin
            reasoning_leftover = reasoning_filter.finish()
            show_reasoning(reasoning_filter.drain_reasoning())
            if reasoning_leftover:
                emit_visible(memory_filter.feed(reasoning_leftover))

            emit_visible(memory_filter.finish())

            if reasoning_filter.had_reasoning and not self.reasoning_enabled:
                print("[i] The model reasoned even though it was disabled: the block was filtered "
                      "(not shown or spoken), but it still used tokens. This model's template "
                      "may not support turning it off.")

            # Flush the buffers in case something was left at the end of the message
            if self.current_engine == "es" and es_text_buffer.strip():
                spoken_text, spoken_spans = spoken_spans_es(es_text_buffer)
                if spoken_text:
                    self.queue_speech(
                        spoken_text, self.current_engine, current_tag, my_id,
                        on_queued=lambda: ui(self.refine_highlight, current_tag, spoken_spans),
                    )
            elif self.current_engine == "jp" and in_jp_dialogue and worth_speaking_jp(jp_audio_buffer):
                self.queue_speech(jp_audio_buffer.strip(), self.current_engine, current_tag, my_id)

            if cut_by_loop:
                print("[i] Response cut: the model got stuck in a repetition loop. "
                      "It's usually a sign that the context is filling up.")
                ui(self.log_chat_chunk, "\n*(it got stuck repeating itself; I cut it off)*\n", "reasoning")

            # Only the still-current generation saves. If we were interrupted,
            # interrupt_generation already saved the partial text, and adding
            # another message here would leave the history out of order.
            with self._generation_lock:
                if my_id == self._generation_id:
                    # full_text is already clean (no <memoria> block)
                    self.history.append({"role": "assistant", "content": full_text})
                    self._response_saved = True

                    # Store in long-term memory the facts the assistant captured
                    for fact in memory_filter.captured_facts:
                        self.memory.add_fact(fact["type"], fact["text"], fact.get("context", ""))

                    # Persist the whole session to disk
                    self._save_session()

        except Exception as e:
            print(f"[!] LLM streaming error: {e}")
            ui(self.log_chat_chunk, f"\n[!] Could not reach the LLM server: {e}")
        finally:
            with self._generation_lock:
                if my_id == self._generation_id:
                    self._generating = False
                    self._partial_text = ""
                    self._current_stream = None
            ui(self.log_turn_end)
            ui(self.enable_controls)
            ui(self._reset_status_if_quiet)

            # With the turn closed (the idlest moment, while you read or listen to
            # the answer) the oldest part is archived if the context is getting
            # full. If it's not needed, the thread exits in microseconds.
            if my_id == self._generation_id:
                threading.Thread(target=self._summarize_in_background, daemon=True).start()

    # Opens the stream with the server, asking it not to reason when needed.
    # Not every backend understands the same parameters, so they're tried in
    # order and the first one the server accepts is remembered; a connection
    # error (server down) is raised as is, without spending retries.
    def _create_llm_stream(self, messages):
        params = dict(
            model="local-model",
            messages=messages,
            temperature=0.7,
            # 4000 tokens per answer was an invitation for a repetition loop to
            # last half a minute. For chatting this is plenty.
            max_tokens=self.max_response_tokens,
            # Standard penalties against repetition. They're part of the OpenAI
            # spec, so any compatible backend accepts them (and one that doesn't
            # implement them simply ignores them).
            presence_penalty=0.3,
            frequency_penalty=0.3,
            stream=True,
        )

        if self.reasoning_enabled:
            stream = self.client.chat.completions.create(**params)
        else:
            while True:
                extra = NO_REASONING_OPTIONS[self._no_reasoning_option_idx]
                try:
                    if extra:
                        stream = self.client.chat.completions.create(**params, extra_body=extra)
                    else:
                        stream = self.client.chat.completions.create(**params)
                    break
                except APIStatusError as e:
                    if self._no_reasoning_option_idx >= len(NO_REASONING_OPTIONS) - 1:
                        raise
                    print(f"[i] The server rejected {extra} to disable reasoning ({e}). Trying another way...")
                    self._no_reasoning_option_idx += 1

        # Kept so interrupt_generation can close it
        self._current_stream = stream
        return stream

    # Detects that the model got stuck repeating itself. Looks for a pattern at
    # the end of the text that repeats 'repetitions' times in a row; with a long
    # context and a small model this is the typical failure mode, and without
    # this it keeps going in circles until it runs out of max_tokens.
    def _detect_loop(self, text, min_pattern=12, max_pattern=80, repetitions=3):
        tail = text[-max_pattern * repetitions:]
        for n in range(min_pattern, max_pattern + 1):
            if len(tail) < n * repetitions:
                break
            pattern = tail[-n:]
            if all(tail[-n * (k + 1):-n * k] == pattern for k in range(1, repetitions)):
                return True
        return False
