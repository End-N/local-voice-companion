"""
Long-term memory for the assistant.

Three independent pieces:

1. MemoryStore: stores "facts" (vocabulary that was taught, preferences,
   personal details, recurring topics) together with their embeddings, and
   finds the most relevant ones for a query text (RAG).

2. HiddenBlockFilter: a streaming filter that detects a
   <memoria>...</memoria> block in the text arriving token by token from the
   LLM, holds it back (it never reaches the UI or the TTS) and exposes its
   content, parsed as JSON, so MemoryStore can save it.

3. ReasoningFilter: a streaming filter that separates reasoning blocks
   (<think>...</think> and variants) from the text the assistant actually
   says, so they never reach the TTS.

Note: the <memoria> tag and the "tipo"/"dato" keys the model writes are in
Spanish on purpose, because the prompts that ask for them are in Spanish.
Facts are stored on disk with English keys (type, text, context, date).
"""

import os
import json
import numpy as np
from datetime import datetime

EMBEDDING_DIM = 384  # dimension of paraphrase-multilingual-MiniLM-L12-v2

# Fact types, as named in the (Spanish) prompts
VALID_TYPES = {"vocabulario", "preferencia", "dato_personal", "contexto_recurrente"}
DEFAULT_TYPE = "contexto_recurrente"


class MemoryStore:
    def __init__(self, folder="memory"):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.facts_path = os.path.join(folder, "facts.json")
        self.embeddings_path = os.path.join(folder, "embeddings.npy")

        self.facts = self._load_facts()
        self.embeddings = self._load_embeddings()

        # Assigned once the embedding model finishes loading in the background
        # (see companion/gui.py)
        self.model = None

    # --- Persistence ---

    def _load_facts(self):
        if os.path.exists(self.facts_path):
            try:
                with open(self.facts_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save_facts(self):
        with open(self.facts_path, "w", encoding="utf-8") as f:
            json.dump(self.facts, f, ensure_ascii=False, indent=2)

    def _load_embeddings(self):
        if os.path.exists(self.embeddings_path):
            try:
                arr = np.load(self.embeddings_path)
                if arr.shape[0] == len(self.facts):
                    return arr
            except (OSError, ValueError):
                pass
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    def _save_embeddings(self):
        np.save(self.embeddings_path, self.embeddings)

    # --- Writing ---

    def add_fact(self, fact_type, text, context=""):
        """Stores a new fact. Does nothing if the embedding model hasn't loaded yet."""
        if self.model is None or not text:
            return
        if fact_type not in VALID_TYPES:
            fact_type = DEFAULT_TYPE

        text_to_embed = f"{fact_type}: {text}"
        vector = self.model.encode([text_to_embed], normalize_embeddings=True)[0].astype(np.float32)

        self.facts.append({
            "type": fact_type,
            "text": text,
            "context": context,
            "date": datetime.now().isoformat(timespec="seconds"),
        })

        if self.embeddings.shape[0] == 0:
            self.embeddings = vector.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, vector])

        self._save_facts()
        self._save_embeddings()

    # --- Search (RAG) ---

    def find_relevant(self, query, top_k=5, threshold=0.35):
        """Returns the facts most semantically similar to the query."""
        if self.model is None or len(self.facts) == 0 or not query.strip():
            return []

        query_vector = self.model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        similarities = self.embeddings @ query_vector  # cosine, since vectors are normalized

        ranked = np.argsort(similarities)[::-1][:top_k]
        results = []
        for i in ranked:
            if similarities[i] >= threshold:
                results.append(self.facts[int(i)])
        return results


class HiddenBlockFilter:
    """
    Filters out a <memoria>[...]</memoria> block that may appear anywhere in
    the streamed text (usually at the start, as the system prompt asks).
    Everything outside the block passes through untouched; everything inside
    is held back and parsed as JSON.

    Usage:
        block_filter = HiddenBlockFilter()
        for delta in stream:
            visible = block_filter.feed(delta)
            if visible:
                ...show/speak visible...
        leftover = block_filter.finish()
        facts = block_filter.captured_facts  # list of dicts
    """

    START_TAG = "<memoria>"
    END_TAG = "</memoria>"

    def __init__(self):
        self._buffer = ""
        self._inside_block = False
        self._block_content = ""
        self.captured_facts = []

    def feed(self, delta):
        if not delta:
            return ""

        self._buffer += delta
        output = ""

        while True:
            if self._inside_block:
                end_idx = self._buffer.find(self.END_TAG)
                if end_idx != -1:
                    # Found the closing tag: split the JSON from whatever follows
                    self._block_content += self._buffer[:end_idx]
                    self._buffer = self._buffer[end_idx + len(self.END_TAG):]
                    self._parse_captured_json()
                    self._inside_block = False
                    self._block_content = ""
                    # Keep looping in case more text (or even another block) follows
                    continue
                else:
                    # The closing tag hasn't arrived yet. Keep everything except a
                    # small tail, in case the tag is split across two chunks.
                    margin = len(self.END_TAG) - 1
                    if len(self._buffer) > margin:
                        self._block_content += self._buffer[:-margin]
                        self._buffer = self._buffer[-margin:]
                    break
            else:
                start_idx = self._buffer.find(self.START_TAG)
                if start_idx != -1:
                    # Everything before the tag is safe to emit
                    output += self._buffer[:start_idx]
                    self._buffer = self._buffer[start_idx + len(self.START_TAG):]
                    self._inside_block = True
                    continue
                else:
                    # No opening tag yet. Emit everything except a small tail,
                    # in case the tag is split across two chunks.
                    margin = len(self.START_TAG) - 1
                    if len(self._buffer) > margin:
                        output += self._buffer[:-margin]
                        self._buffer = self._buffer[-margin:]
                    break

        return output

    def _parse_captured_json(self):
        try:
            data = json.loads(self._block_content.strip())
            if isinstance(data, dict):
                data = [data]
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "dato" in item:
                        self.captured_facts.append({
                            "type": item.get("tipo", DEFAULT_TYPE),
                            "text": str(item["dato"]),
                            "context": str(item.get("contexto", "")),
                        })
        except (json.JSONDecodeError, TypeError):
            # Invalid JSON from the model is simply dropped: it is never shown
            # to the user and doesn't break the conversation.
            pass

    def finish(self):
        """Call when the stream ends. Returns any text left in the buffer
        (outside a block) that was held back by the safety margin, and drops
        blocks that were never closed."""
        if self._inside_block:
            # The block was never closed properly: drop it, don't show it.
            self._inside_block = False
            self._block_content = ""
            self._buffer = ""
            return ""
        leftover = self._buffer
        self._buffer = ""
        return leftover


class ReasoningFilter:
    """
    Separates, while streaming, the reasoning blocks some models write *inside*
    the normal response text (<think>...</think> and variants) from the text
    the assistant should actually say.

    It's a safety net: even when the server is asked to disable reasoning, some
    models/templates emit it anyway, and that inner monologue must neither be
    shown as dialogue nor sent to the TTS.

    Usage:
        reasoning_filter = ReasoningFilter()
        for delta in stream:
            visible = reasoning_filter.feed(delta)
            thoughts = reasoning_filter.drain_reasoning()  # optional, to show it separately
        leftover = reasoning_filter.finish()
        reasoning_filter.had_reasoning  # True if the model reasoned anyway
    """

    TAG_PAIRS = [
        ("<think>", "</think>"),
        ("<thinking>", "</thinking>"),
        ("<reasoning>", "</reasoning>"),
    ]

    def __init__(self):
        self._buffer = ""
        self._current_pair = None
        # How much text to hold back in case an opening tag is split across
        # two streaming chunks.
        self._margin = max(len(pair[0]) for pair in self.TAG_PAIRS) - 1
        self._pending_reasoning = []
        self.had_reasoning = False

    def feed(self, delta):
        if not delta:
            return ""

        self._buffer += delta
        output = ""

        while True:
            if self._current_pair is not None:
                end_tag = self._current_pair[1]
                end_idx = self._buffer.find(end_tag)
                if end_idx != -1:
                    self._pending_reasoning.append(self._buffer[:end_idx])
                    self._buffer = self._buffer[end_idx + len(end_tag):]
                    self._current_pair = None
                    # More text (or even another block) may follow
                    continue
                else:
                    # Still inside the block: set everything aside except a tail,
                    # in case the closing tag is split across chunks.
                    margin = len(end_tag) - 1
                    if len(self._buffer) > margin:
                        self._pending_reasoning.append(self._buffer[:-margin])
                        self._buffer = self._buffer[-margin:]
                    break
            else:
                start_idx, pair = self._first_opening()
                if pair is not None:
                    output += self._buffer[:start_idx]
                    self._buffer = self._buffer[start_idx + len(pair[0]):]
                    self._current_pair = pair
                    self.had_reasoning = True
                    continue
                else:
                    if len(self._buffer) > self._margin:
                        output += self._buffer[:-self._margin]
                        self._buffer = self._buffer[-self._margin:]
                    break

        return output

    def _first_opening(self):
        """Returns (index, pair) of the earliest opening tag in the buffer, or
        (None, None) if none has appeared yet."""
        best_idx, best_pair = None, None
        for pair in self.TAG_PAIRS:
            idx = self._buffer.find(pair[0])
            if idx != -1 and (best_idx is None or idx < best_idx):
                best_idx, best_pair = idx, pair
        return best_idx, best_pair

    def drain_reasoning(self):
        """Returns (and clears) the reasoning text gathered so far. Useful to
        show it on screen separately when reasoning is enabled; if it's never
        called, the reasoning is simply discarded."""
        if not self._pending_reasoning:
            return ""
        text = "".join(self._pending_reasoning)
        self._pending_reasoning = []
        return text

    def finish(self):
        """Call when the stream ends. Returns the visible text held back by the
        safety margin. If a reasoning block was never closed, it's discarded
        entirely (it wasn't the assistant's dialogue)."""
        if self._current_pair is not None:
            self._pending_reasoning.append(self._buffer)
            self._current_pair = None
            self._buffer = ""
            return ""
        leftover = self._buffer
        self._buffer = ""
        return leftover
