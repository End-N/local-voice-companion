"""Context management: token counting, keeping the request within the model's
context window, the rolling summary of old turns and the extraction of
durable facts for the RAG memory.

Part of CompanionGUI (see gui.py); it uses the app's shared state."""

import re
import json
from datetime import datetime

import requests

from .memory import HiddenBlockFilter
from .prompts import SUMMARY_INSTRUCTIONS, FACTS_INSTRUCTIONS, build_turn_note


class ContextMixin:
    # Markers the chat template adds around each message (<start_of_turn>, the
    # role, line breaks...). Deliberately overcounted: overshooting is free,
    # undershooting is what makes the model collapse.
    TOKENS_PER_MESSAGE = 5

    SAFETY_MARGIN = 0.08

    CHARS_PER_TOKEN = 3.4  # only for the fallback estimate

    # Asks the server how much context it really has, instead of guessing.
    # koboldcpp exposes it directly; if it doesn't answer (LM Studio or another
    # backend), the value from config_app.json is kept.
    def _detect_max_context(self):
        if not self._kobold_api_url:
            return
        try:
            r = requests.get(f"{self._kobold_api_url}/extra/true_max_context_length", timeout=5)
            if r.status_code == 200:
                value = int(r.json().get("value", 0))
                if value > 0:
                    self.max_context = value
                    print(f"[i] Server context size: {value} tokens.")
                    return
        except (requests.RequestException, ValueError, TypeError) as e:
            print(f"[i] Could not query the server's context size ({e}).")
        print(f"[i] Using the context size from config_app.json: {self.max_context} tokens.")

    # Counts tokens with the loaded model's tokenizer (exact), or estimates them
    # if the backend doesn't offer that endpoint. Cached by content: messages
    # don't change once written, so each one is counted once per conversation.
    def _count_tokens(self, text):
        if not text:
            return 0
        cached = self._token_cache.get(text)
        if cached is not None:
            return cached

        n = None
        if self._kobold_api_url and self._tokencount_failures < 3:
            try:
                r = requests.post(f"{self._kobold_api_url}/extra/tokencount",
                                  json={"prompt": text, "special": False}, timeout=5)
                if r.status_code == 200:
                    value = r.json().get("value", -1)
                    if value >= 0:
                        n = int(value)
                        self._tokencount_failures = 0
            except (requests.RequestException, ValueError, TypeError):
                pass
            if n is None:
                self._tokencount_failures += 1
                if self._tokencount_failures == 3:
                    print("[i] The server doesn't count tokens; switching to a character-based estimate.")

        if n is None:
            # Estimate with a 15% margin: overestimating is preferred
            n = int(len(text) / self.CHARS_PER_TOKEN * 1.15) + 1

        self._token_cache[text] = n
        return n

    def _message_tokens(self, message):
        return self._count_tokens(message.get("content", "")) + self.TOKENS_PER_MESSAGE

    # When a long conversation is loaded from disk, the token cache is empty and
    # counting it all takes a few seconds. It's done in the background right
    # after loading, so your first message already finds it warm.
    def _warm_token_cache(self):
        for message in list(self.history):
            self._count_tokens(message.get("content", ""))

    # Looks up relevant memories and builds the message list for this specific
    # request, WITHOUT changing the persisted self.history.
    def _build_api_messages(self):
        current_user_message = ""
        if self.history and self.history[-1]["role"] == "user":
            current_user_message = self.history[-1]["content"]

        memories = self.memory.find_relevant(current_user_message)

        # Messages already folded into the summary aren't sent. They're still in
        # self.history and on disk; what the assistant remembers of them goes
        # condensed inside the system prompt.
        if (self._summarized_index > 1 and self.history
                and self.history[0]["role"] == "system"):
            api_messages = [self.history[0]] + list(self.history[self._summarized_index:])
        else:
            api_messages = list(self.history)

        if not api_messages or api_messages[-1]["role"] != "user":
            return api_messages  # no user message to attach the note to

        # Everything dynamic (language reminder + RAG memories) is attached to the
        # LAST user message, on a COPY, instead of being inserted as a separate
        # "system" message. Two reasons:
        #   1. It's the last thing the model reads before answering, so it weighs
        #      much more than the initial system prompt. A small model that was
        #      speaking Japanese ignores a distant instruction, but not this one.
        #   2. Some templates have no "system" role (Gemma is the most common):
        #      they merge it into the first turn or reject the request outright if
        #      roles don't alternate user/assistant. Attached to the user message
        #      it works with any model.
        last = api_messages[-1]
        content = f"{last['content']}\n\n{build_turn_note(self.persona, self.current_engine, memories)}"

        # Soft switch for Qwen3 and compatible models: the model's own template
        # detects this marker in the last user message and skips the reasoning
        # block (and removes it from the text the model sees). It goes at the end.
        if not self.reasoning_enabled:
            content += "\n\n/no_think"

        api_messages[-1] = {**last, "content": content}
        return self._trim_to_budget(api_messages)

    # Trims the conversation to the size that really fits, so the server never
    # has to truncate on its own. Priorities, from untouchable to expendable:
    # system prompt > your current message (with its note) > recent turns > old turns.
    #
    # Important: turns that don't fit are NOT removed from self.history or from
    # the JSON on disk. They're just not sent. The full conversation is still there.
    def _trim_to_budget(self, messages):
        if len(messages) < 2:
            return messages

        system = messages[0] if messages[0]["role"] == "system" else None
        last = messages[-1]
        body = messages[1:-1] if system else messages[:-1]

        fixed = self._message_tokens(last) + (self._message_tokens(system) if system else 0)
        reserved = self.max_response_tokens + int(self.max_context * self.SAFETY_MARGIN)
        available = self.max_context - reserved - fixed

        if available < 0:
            print(f"[!] The system prompt and your message don't fit in {self.max_context} tokens. "
                  "Lower max_response_tokens or increase the server's context.")

        # From the most recent backwards: the last thing said matters most
        kept = []
        for message in reversed(body):
            cost = self._message_tokens(message)
            if cost > available:
                break
            kept.append(message)
            available -= cost
        kept.reverse()

        # The first turn sent must not be an orphaned assistant reply: Gemma's
        # template requires the conversation to start with the user.
        while kept and kept[0]["role"] == "assistant":
            available += self._message_tokens(kept.pop(0))

        self._dropped_turns = len(body) - len(kept)
        used = self.max_context - reserved - available
        self._context_usage = max(0.0, min(1.0, used / max(1, self.max_context)))

        if self._dropped_turns:
            print(f"[i] Context full: {self._dropped_turns} old messages aren't being sent "
                  f"(they're still saved on disk). Usage: {self._context_usage:.0%}")

        return ([system] if system else []) + kept + [last]

    SUMMARIZE_AT = 0.70            # context usage from which it's time to summarize

    TARGET_AFTER_SUMMARY = 0.45    # how much it tries to free up in one pass

    PROTECTED_TURNS = 6            # recent messages that are never summarized

    MAX_SUMMARY_TOKENS = 400       # cap on the accumulated summary, so it doesn't grow forever

    MAX_FACTS_TOKENS = 400         # cap on the JSON list of durable facts

    # Time to summarize? Only if the context is getting full and there's enough
    # old material. Called after every turn, from a background thread.
    def _needs_summary(self):
        if self._summarizing or self._generating:
            return False
        if self._context_usage < self.SUMMARIZE_AT:
            return False
        pending = len(self.history) - self._summarized_index
        return pending > self.PROTECTED_TURNS + 2

    # Chooses which stretch gets summarized in this pass. Returns (start, end) as
    # indices into self.history. It always cuts right before a user message, so
    # what keeps being sent starts with a user turn (Gemma's template requires it).
    def _range_to_summarize(self):
        start = max(1, self._summarized_index)   # index 0 is the system prompt
        limit = len(self.history) - self.PROTECTED_TURNS
        if limit <= start:
            return None

        # Summarize until the gap between current usage and the target is freed
        to_free = int(self.max_context * (self._context_usage - self.TARGET_AFTER_SUMMARY))
        accumulated = 0
        end = start
        for i in range(start, limit):
            accumulated += self._message_tokens(self.history[i])
            end = i + 1
            if accumulated >= to_free:
                break

        # Align the cut to the next user message
        while end < limit and self.history[end]["role"] != "user":
            end += 1
        if end <= start:
            return None
        return start, end

    # Condenses an old stretch of the conversation and merges it with the previous
    # summary. Runs on a background thread, between turns, so it adds no latency
    # to the chat. It also extracts durable facts and sends them to the RAG
    # memory, which is permanent: that way what matters survives even if the
    # summary gets compressed later.
    def _summarize_in_background(self):
        try:
            with self._generation_lock:
                if not self._needs_summary():
                    return
                stretch = self._range_to_summarize()
                if not stretch:
                    return
                start, end = stretch
                fragment = [dict(m) for m in self.history[start:end]]
                previous_summary = self.session_summary
                self._summarizing = True

            self._ui(lambda: self.status_bar.configure(
                text="📝 Archiving the oldest part of the conversation...", text_color="#9b9b9b"))

            fragment_text = "\n".join(
                f"{self.persona.user if m['role'] == 'user' else self.persona.name}: {m['content']}" for m in fragment
            )
            request = (f"RESUMEN PREVIO:\n{previous_summary or '(todavía no hay)'}\n\n"
                       f"FRAGMENTO NUEVO:\n{fragment_text}")

            output = self._auxiliary_call(SUMMARY_INSTRUCTIONS, request,
                                          self.MAX_SUMMARY_TOKENS, 0.2)
            if output is None:
                print("[i] Summary aborted: you started a new turn. It will be retried later.")
                return
            if not output:
                print("[!] The summary came back empty; it will be retried after the next turn.")
                return

            # Reuse the filter that already knows how to separate the <memoria>
            # block from normal text, instead of parsing by hand.
            block_filter = HiddenBlockFilter()
            new_summary = (block_filter.feed(output) + block_filter.finish()).strip()
            new_summary = self._clean_summary(new_summary)

            if not new_summary:
                print("[!] The summary only contained the memory block, no prose; discarded.")
                return

            # Second call, with a single job: pull out the durable facts. It's the
            # last chance to save them, because these messages are about to stop
            # being sent. The summary gives continuity; RAG is what lets a fact
            # survive even if the summary is compressed later.
            facts = self._extract_facts(fragment_text)
            if facts is None:
                # Aborted by a turn of yours. The index isn't advanced: the summary
                # is discarded too and everything is retried later. Repeating a few
                # seconds of background work is better than folding messages
                # without having extracted their facts, since they won't be looked
                # at again.
                print("[i] Fact extraction aborted: you started a turn. It will be retried later.")
                return

            facts += block_filter.captured_facts
            for fact in facts:
                self.memory.add_fact(fact["type"], fact["text"], fact.get("context", ""))

            with self._generation_lock:
                self.session_summary = new_summary
                self._summarized_index = end
                self.update_system_prompt()   # the summary lives inside the system prompt
                self._save_session()

                # The context indicator is recalculated right away, without waiting
                # for the next turn: otherwise the bar would still show the 88% from
                # before folding.
                sent = [self.history[0]] + list(self.history[self._summarized_index:])
                used = sum(self._message_tokens(m) for m in sent)
                self._context_usage = max(0.0, min(1.0, used / max(1, self.max_context)))
                self._dropped_turns = 0

            folded = end - start
            print(f"[i] Summarized {folded} messages into {self._count_tokens(new_summary)} tokens. "
                  f"New facts in RAG memory: {len(facts)}.")
            for f in facts:
                print(f"    · ({f['type']}) {f['text']}")
            self._ui(self._reset_status_if_quiet)

        except Exception as e:
            print(f"[!] Could not summarize ({e}). The conversation is unchanged; it will be retried.")
            self._ui(self._reset_status_if_quiet)
        finally:
            self._summarizing = False

    # Model call for maintenance tasks (summarizing, extracting facts). It
    # streams even though nothing is shown, so it can be ABORTED as soon as you
    # start a new turn: koboldcpp serves one request at a time, and without this
    # your message would wait for the background work to finish.
    # Returns None if aborted, "" if it failed, or the generated text.
    def _auxiliary_call(self, instructions, request, max_tokens, temperature):
        stream = None
        try:
            stream = self.client.chat.completions.create(
                model="local-model",
                messages=[
                    {"role": "system", "content": self.persona.fill(instructions)},
                    {"role": "user", "content": request},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            parts = []
            for chunk in stream:
                if self._generating:
                    return None          # you always have priority
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0].delta, "content", None)
                if delta:
                    parts.append(delta)
            return "".join(parts).strip()
        except Exception as e:
            print(f"[!] A maintenance call failed ({e}).")
            return ""
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    # Dedicated call to extract durable facts for the RAG memory. Returns a list
    # of dicts ready for MemoryStore; if anything fails, an empty list. It never
    # breaks the summary, which is what matters.
    def _extract_facts(self, fragment_text):
        today = datetime.now().strftime("%d/%m/%Y")
        output = self._auxiliary_call(FACTS_INSTRUCTIONS,
                                      f"(Hoy es {today})\n\nFRAGMENTO:\n{fragment_text}",
                                      self.MAX_FACTS_TOKENS, 0.1)
        if output is None:
            return None      # aborted: the caller must discard the whole pass
        if not output:
            return []

        # The model often wraps the JSON in ```json ... ```; keep what's between
        # the first [ and the last ].
        start, end = output.find("["), output.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            data = json.loads(output[start:end + 1])
        except json.JSONDecodeError:
            print("[!] Fact extraction didn't return valid JSON; discarded.")
            return []

        facts = []
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and item.get("dato"):
                facts.append({
                    "type": str(item.get("tipo", "contexto_recurrente")),
                    "text": str(item["dato"]),
                    "context": "automatic summary",
                })
        return facts

    # The model sometimes wraps the summary in preambles ("Aquí tienes el
    # resumen:") or quotes. They're stripped so they don't end up inside the
    # system prompt as if they were part of the assistant's memories.
    def _clean_summary(self, text):
        text = re.sub(r'^\s*(aquí tienes|aqui tienes|este es|resumen actualizado|resumen)\s*[:\-–]\s*',
                      '', text, flags=re.IGNORECASE)
        text = text.strip().strip('"').strip()
        return text
