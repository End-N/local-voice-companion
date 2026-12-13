"""HighlightText: a custom read-only text widget, drawn by hand on a Canvas.

It exists because Tk's Text widget can't paint a marker-style background word
by word without the color bleeding all the way to the right margin on lines
that end with a real line break (a Tk limitation with wrap="word", not a
matter of how the ranges are cut). Here each word is its own Canvas item, so
the marker is exactly as wide as the word and nothing can bleed.

Minimal usage:

    widget = HighlightText(window)
    widget.pack(fill="both", expand=True)
    widget.append("You: ", color="#1f538d")
    widget.append("Hello\n")
    indices = widget.word_indices()
    widget.highlight(indices[1])     # lights up "Hello" with the current style
    widget.unhighlight_all()

Highlight styles (widget.set_style):
    "marker"    → rounded amber background with dark letters, like a highlighter pen
    "glow"      → a colored halo around the letters
    "light_up"  → the letters fade to a bright color with a short animation

Japanese has no spaces between words, so every run of text first goes through
a segmenter (jp_tokenizer) that splits it into units the size of a spoken
word. Without it, a whole Japanese paragraph was a single "word" and the
highlighter lit it all at once. Spanish is unaffected: it comes out of the
segmenter exactly as it went in.

To sync with the TTS there's WordSynchronizer (below): XTTS doesn't report when
each word is spoken, so the time is split by how long each word takes to say
(letters in Spanish, morae in Japanese), using a per-language rate that can be
corrected with each sentence's real duration and improves with use.

Running this file directly opens a demo with a simulated voice:

    python -m companion.highlight_text
"""

import bisect
import re
import time
import tkinter as tk
from tkinter import font as tkfont

# Japanese is written without spaces, so splitting on whitespace left the whole
# paragraph as one "word" and the highlighter lit the entire block at once.
# jp_tokenizer splits it into spoken units and weighs each one in morae.
from .jp_tokenizer import segment as segment_text, text_weight, has_japanese


def _blend_color(c1, c2, t):
    """Interpolates two '#rrggbb' colors (t=0 → c1, t=1 → c2)."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


class HighlightText(tk.Canvas):
    """Read-only text area with word-by-word highlighting.

    Text is stored as a list of fragments (a word, a space run or a line
    break). Only words are drawn; spaces and line breaks just move the layout
    cursor. Each word knows its "pieces": usually just one, but a word wider
    than the line is split by characters and gets one piece per part.
    """

    STYLES = ("marker", "glow", "light_up")

    # Halo offsets for the "glow" style: a ring of copies of the word in the
    # glow color, underneath the real word.
    _HALO = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
             (-2, 0), (2, 0), (0, -2), (0, 2)]

    def __init__(self, master, font=("Segoe UI", 13),
                 bg_color="#1d1e1e", text_color="#ffffff",
                 marker_color="#ffd166", marked_text_color="#1f1f1f",
                 glow_color="#5eead4", light_up_color="#ffe38a",
                 selection_color="#2d4f77",
                 margin=14, line_spacing=6, radius=5, segmenter=None, **kwargs):
        super().__init__(master, bg=bg_color, highlightthickness=0, **kwargs)
        self.text_font = tkfont.Font(font=font)
        # How a run of text without spaces is split into highlightable units.
        # It can be replaced (e.g. with a dictionary tokenizer) as long as it
        # returns pieces that, concatenated, give back the original run.
        self.segmenter = segmenter or segment_text
        self.text_color = text_color
        self.marker_color = marker_color
        self.marked_text_color = marked_text_color
        self.glow_color = glow_color
        self.light_up_color = light_up_color
        self.selection_color = selection_color
        self.margin = margin
        self.radius = radius

        self._glyph_height = self.text_font.metrics("linespace")
        self._line_height = self._glyph_height + line_spacing
        self.configure(yscrollincrement=self._line_height)

        self._frags = []         # fragments in text order
        self._char_total = 0     # total characters inserted (global offset)
        self._highlighted = {}   # fragment idx → {"style", "extras", "anim"}
        self._style = "marker"
        self._end_y = self.margin
        self._prev_width = None
        self._pending_relayout = None

        # Automatic view following: while active, show_word anchors the view to
        # the word being spoken and auto_scroll_to_end follows new text down.
        # Any manual scroll (wheel or scrollbar) disables it; it re-engages when
        # the user goes back to the end, brings the live word back on screen,
        # or someone calls resume_following().
        self._following = True
        self._last_highlighted = None

        # Mouse text selection: global character range [a, b)
        self._sel = None
        self._sel_anchor = None

        self.bind("<Configure>", self._on_resize)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Double-Button-1>", self._on_double_click)
        self.bind("<Button-3>", self._on_right_click)
        self.bind("<Control-c>", lambda e: self.copy_selection())
        self.bind("<Control-a>", self._on_ctrl_a)

        self._menu = tk.Menu(self, tearoff=0, bg="#2a2b2b", fg="#dddddd",
                             activebackground="#3d5a80", activeforeground="#ffffff")
        self._menu.add_command(label="Copy", command=self.copy_selection)
        self._menu.add_command(label="Select all", command=self.select_all)
        self._menu.add_command(label="Copy all", command=self._copy_all)

    # ==================== Public API ====================

    def append(self, text, color=None):
        """Adds text at the end. Built for streaming: if a chunk cuts a word in
        half ("Hel" + "lo world"), it's stitched back together here.

        Each run without spaces goes through the segmenter before becoming
        fragments. For Spanish it returns the run untouched (spaces already
        separated everything); for Japanese it splits it into units the size of
        a spoken word, which is what the highlighter lights up.
        """
        if not text:
            return
        color = color or self.text_color
        text = text.replace("\r", "")
        start = len(self._frags)
        first = True
        for chunk in re.findall(r"\n|[^\S\n]+|\S+", text):
            is_word = not chunk.isspace()
            last = self._frags[-1] if self._frags else None
            if (first and is_word and last and last["word"]
                    and last["color"] == color):
                # Continuation of a word split across stream chunks. Only the
                # LAST fragment is re-segmented: earlier ones already have their
                # cut decided and their indices are in use (live highlights, a
                # running synchronizer), so they're left alone. The last one is
                # enough because the segmenter works left to right: new text
                # can only extend the open cut.
                start = min(start, len(self._frags) - 1)
                pending = self._frags.pop()
                # It leaves the list, so _layout can no longer erase its drawing:
                # it has to be removed here or it stays stuck at the bottom of
                # the Canvas forever, under the new text.
                for piece in pending["pieces"]:
                    self.delete(piece[3])
                self._add_word(pending["text"] + chunk, color, pending["char_start"])
            elif is_word:
                self._add_word(chunk, color, self._char_total)
            else:
                self._frags.append(self._new_frag(chunk, color, self._char_total))
            self._char_total += len(chunk)
            first = False
        self._layout(start)

    def _new_frag(self, chunk, color, char_start):
        return {
            "text": chunk, "color": color,
            "word": not chunk.isspace(), "newline": chunk == "\n",
            "char_start": char_start,
            "pieces": [], "end_x": 0, "end_y": 0,
        }

    def _add_word(self, chunk, color, char_start):
        """Adds a run without spaces as one or more fragments, as the segmenter
        decides. The pieces concatenated give back the whole run, so global
        character offsets keep lining up."""
        for piece in self.segmenter(chunk):
            self._frags.append(self._new_frag(piece, color, char_start))
            char_start += len(piece)

    def clear(self):
        """Erases all content and highlights."""
        for entry in self._highlighted.values():
            if entry["anim"]:
                self.after_cancel(entry["anim"])
        self._highlighted = {}
        self._frags = []
        self._char_total = 0
        self._end_y = self.margin
        self._sel = None
        self._sel_anchor = None
        self._last_highlighted = None
        self._following = True
        self.delete("all")
        self.configure(scrollregion=(0, 0, 0, 0))
        self.yview_moveto(0)

    def word_indices(self, start=0, end=None):
        """Indices of the fragments that are words, to highlight/sync them.
        Capture fragment_count() before and after inserting a sentence and pass
        them as start/end to get only that sentence's words."""
        end = len(self._frags) if end is None else end
        return [i for i in range(start, end) if self._frags[i]["word"]]

    def fragment_count(self):
        return len(self._frags)

    def char_count(self):
        """Characters inserted so far (global offset of the end of the text)."""
        return self._char_total

    def fragment_text(self, idx):
        return self._frags[idx]["text"]

    def words_in_range(self, start, end):
        """Indices of the words that fall (even partly) inside the global
        character range [start, end). Global offsets advance with each inserted
        character, so the inserter can note char_count() before and after a
        sentence and later ask for its words with this."""
        return [i for i, f in enumerate(self._frags)
                if f["word"] and f["char_start"] < end
                and f["char_start"] + len(f["text"]) > start]

    def set_style(self, name):
        if name not in self.STYLES:
            raise ValueError(f"Unknown style: {name!r} (use one of {self.STYLES})")
        self._style = name

    def highlight(self, idx, style=None):
        """Lights up word idx with the given style (or the current one)."""
        if not (0 <= idx < len(self._frags)) or not self._frags[idx]["word"]:
            return
        self.unhighlight(idx)
        style = style or self._style
        frag = self._frags[idx]
        entry = {"style": style, "extras": [], "anim": None}
        self._highlighted[idx] = entry
        self._last_highlighted = idx

        if style == "marker":
            for x, y, text, item in frag["pieces"]:
                w = self.text_font.measure(text)
                rect = self._rounded_rect(
                    x - 3, y - 1, x + w + 3, y + self._glyph_height + 1,
                    self.radius, fill=self.marker_color)
                self.tag_lower(rect, item)
                self.itemconfigure(item, fill=self.marked_text_color)
                entry["extras"].append(rect)
        elif style == "glow":
            for x, y, text, item in frag["pieces"]:
                for dx, dy in self._HALO:
                    halo = self.create_text(x + dx, y + dy, text=text,
                                            anchor="nw", font=self.text_font,
                                            fill=self.glow_color, tags="text")
                    self.tag_lower(halo, item)
                    entry["extras"].append(halo)
                self.itemconfigure(item, fill="#ffffff")
        else:  # light_up
            self._animate_light_up(idx, entry, step=0)

    def unhighlight(self, idx):
        """Turns off the highlight of word idx (if it had one)."""
        entry = self._highlighted.pop(idx, None)
        if not entry:
            return
        if entry["anim"]:
            self.after_cancel(entry["anim"])
        for item in entry["extras"]:
            self.delete(item)
        frag = self._frags[idx]
        for piece in frag["pieces"]:
            self.itemconfigure(piece[3], fill=frag["color"])

    def unhighlight_all(self):
        for idx in list(self._highlighted):
            self.unhighlight(idx)

    def scroll_to_end(self):
        self.yview_moveto(1.0)

    def auto_scroll_to_end(self):
        """Scrolls to the end only if automatic following is still on and no
        word being spoken is anchoring the view. Streaming inserters should use
        this instead of scroll_to_end(), so new text doesn't drag the screen
        while the user is reading or while the voice is further back."""
        if self._following and not self._highlighted:
            self.scroll_to_end()

    def resume_following(self):
        """Re-enables automatic following (e.g. when the user sends a message:
        that means they want to be back at the live edge of the chat)."""
        self._following = True

    def show_word(self, idx):
        """Keeps the word being spoken visible, centering it if it leaves the
        view. If the user took over with a manual scroll, it does nothing: the
        view is theirs until following re-engages."""
        if not self._following:
            return
        if not (0 <= idx < len(self._frags)) or not self._frags[idx]["pieces"]:
            return
        visible_height = self.winfo_height()
        if visible_height <= 1:
            return
        y = self._frags[idx]["pieces"][0][1]
        total_height = max(1, self._end_y + self._line_height + self.margin)
        top = self.yview()[0] * total_height
        if y < top or y + self._line_height > top + visible_height:
            self.yview_moveto(max(0.0, (y - visible_height / 2) / total_height))

    # ==================== Following vs. manual scrolling ====================

    def yview(self, *args):
        """The external scrollbar comes in through here: if there are arguments
        it's a user gesture, and following is re-evaluated after applying it."""
        result = super().yview(*args)
        if args:
            self._after_manual_scroll()
        return result

    def _after_manual_scroll(self):
        # The user is in charge. Following only re-engages if their gesture took
        # them back to the end of the chat or brought the live word back on screen.
        self._following = self._at_end() or self._highlight_visible()

    def _at_end(self):
        return self.yview()[1] >= 0.999

    def _highlight_visible(self):
        idx = self._last_highlighted
        if idx is None or not (0 <= idx < len(self._frags)):
            return False
        if not self._frags[idx]["pieces"]:
            return False
        visible_height = self.winfo_height()
        if visible_height <= 1:
            return False
        y = self._frags[idx]["pieces"][0][1]
        total_height = max(1, self._end_y + self._line_height + self.margin)
        top = self.yview()[0] * total_height
        return top <= y and y + self._line_height <= top + visible_height

    # ==================== Layout ====================

    def _usable_width(self):
        w = self.winfo_width()
        if w <= 1:
            # Not mapped on screen yet: use the width requested at creation
            try:
                w = int(self["width"])
            except (ValueError, tk.TclError):
                w = 600
        return w

    def _layout(self, start=0):
        """Positions and draws fragments from `start` to the end. Earlier ones
        aren't touched: inserting only lays out the tail, so the cost doesn't
        grow with the length of the chat."""
        for frag in self._frags[start:]:
            for piece in frag["pieces"]:
                self.delete(piece[3])
            frag["pieces"] = []

        if start == 0:
            x, y = self.margin, self.margin
        else:
            prev = self._frags[start - 1]
            x, y = prev["end_x"], prev["end_y"]

        width = self._usable_width()
        for i in range(start, len(self._frags)):
            frag = self._frags[i]
            # Every fragment's start position is stored (also for spaces and line
            # breaks, which aren't drawn): mouse selection and click → character
            # conversion use it.
            frag["x0"], frag["y0"] = x, y
            if frag["newline"]:
                x, y = self.margin, y + self._line_height
            elif not frag["word"]:
                # Spaces aren't drawn (the background is plain): they only move
                # the cursor. Overflowing the line doesn't matter, they're invisible.
                x += self.text_font.measure(frag["text"])
            else:
                x, y = self._place_word(frag, x, y, width)
            frag["end_x"], frag["end_y"] = x, y

        self._end_y = y
        self.configure(scrollregion=(0, 0, width, y + self._line_height + self.margin))

        # Highlights in the re-laid-out area pointed to deleted items: they're
        # applied again on the new ones.
        for idx in list(self._highlighted):
            if idx >= start:
                self.highlight(idx, self._highlighted[idx]["style"])

        # The selection is redrawn too: its rectangles depend on the layout
        self._draw_selection()

    def _place_word(self, frag, x, y, width):
        text = frag["text"]
        pieces = []
        while text:
            available = width - self.margin - x
            if self.text_font.measure(text) <= available:
                item = self.create_text(x, y, text=text, anchor="nw",
                                        font=self.text_font, fill=frag["color"],
                                        tags="text")
                pieces.append([x, y, text, item])
                x += self.text_font.measure(text)
                break
            if x > self.margin:
                # Doesn't fit: the whole word moves down to the next line
                x, y = self.margin, y + self._line_height
                continue
            # Already at the start of a line and it still doesn't fit: split by characters
            n = max(1, self._chars_that_fit(text, available))
            item = self.create_text(x, y, text=text[:n], anchor="nw",
                                    font=self.text_font, fill=frag["color"],
                                    tags="text")
            pieces.append([x, y, text[:n], item])
            text = text[n:]
            x, y = self.margin, y + self._line_height
        frag["pieces"] = pieces
        return x, y

    def _chars_that_fit(self, text, available):
        n, lo, hi = 0, 1, len(text)
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.text_font.measure(text[:mid]) <= available:
                n, lo = mid, mid + 1
            else:
                hi = mid - 1
        return n

    # ==================== Drawing details ====================

    def _rounded_rect(self, x1, y1, x2, y2, r, **kwargs):
        r = min(r, (x2 - x1) / 2, (y2 - y1) / 2)
        points = (x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
                  x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1)
        return self.create_polygon(points, smooth=True, outline="", **kwargs)

    def _animate_light_up(self, idx, entry, step):
        steps = 5
        frag = self._frags[idx]
        color = _blend_color(frag["color"], self.light_up_color, step / steps)
        for piece in frag["pieces"]:
            self.itemconfigure(piece[3], fill=color)
        if step < steps:
            entry["anim"] = self.after(28, self._animate_light_up, idx, entry, step + 1)
        else:
            entry["anim"] = None

    # ==================== Events ====================

    def _on_resize(self, event):
        if event.width == self._prev_width:
            return
        self._prev_width = event.width
        # Slightly delayed: dragging the window border fires dozens of events in
        # a row, and re-laying out everything on each one stalls the UI.
        if self._pending_relayout:
            self.after_cancel(self._pending_relayout)
        self._pending_relayout = self.after(80, self._relayout_all)

    def _relayout_all(self):
        self._pending_relayout = None
        self._layout(0)

    def _on_wheel(self, event):
        self.yview_scroll(-1 if event.delta > 0 else 1, "units")
        self._after_manual_scroll()

    # ==================== Selection and copying ====================

    def _on_press(self, event):
        self.focus_set()  # so Ctrl+C reaches the widget
        self._sel_anchor = self._char_at_xy(event.x, self.canvasy(event.y))
        self.clear_selection()

    def _on_drag(self, event):
        if self._sel_anchor is None:
            return
        current = self._char_at_xy(event.x, self.canvasy(event.y))
        a, b = min(self._sel_anchor, current), max(self._sel_anchor, current)
        self._sel = (a, b) if a < b else None
        self._draw_selection()

    def _on_release(self, event):
        if self._sel and self._sel[0] >= self._sel[1]:
            self.clear_selection()

    def _on_double_click(self, event):
        pos = self._char_at_xy(event.x, self.canvasy(event.y))
        for frag in self._frags:
            c0 = frag["char_start"]
            if frag["word"] and c0 <= pos <= c0 + len(frag["text"]):
                self._sel = (c0, c0 + len(frag["text"]))
                self._sel_anchor = None
                self._draw_selection()
                return

    def _on_right_click(self, event):
        self.focus_set()
        state = "normal" if self._sel else "disabled"
        self._menu.entryconfigure("Copy", state=state)
        self._menu.tk_popup(event.x_root, event.y_root)

    def _on_ctrl_a(self, event):
        self.select_all()
        return "break"

    def set_selection(self, start, end):
        start = max(0, min(start, self._char_total))
        end = max(0, min(end, self._char_total))
        self._sel = (start, end) if start < end else None
        self._draw_selection()

    def select_all(self):
        self.set_selection(0, self._char_total)

    def clear_selection(self):
        self._sel = None
        self.delete("selection")

    def text_in_range(self, start, end):
        parts = []
        for frag in self._frags:
            c0 = frag["char_start"]
            c1 = c0 + len(frag["text"])
            if c1 <= start or c0 >= end:
                continue
            parts.append(frag["text"][max(0, start - c0):end - c0])
        return "".join(parts)

    def selected_text(self):
        if not self._sel:
            return ""
        return self.text_in_range(*self._sel)

    def copy_selection(self):
        text = self.selected_text()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
        return text

    def _copy_all(self):
        text = self.text_in_range(0, self._char_total)
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)

    def _char_at_xy(self, x, y):
        """Converts a canvas point (already in scroll coordinates) into the
        nearest global character position."""
        if not self._frags:
            return 0
        if y < self.margin:
            return 0
        if y > self._end_y + self._line_height:
            return self._char_total
        line_y = self.margin + int((y - self.margin) // self._line_height) * self._line_height

        # Text segments on that line: (x, width, char_start, text)
        segments = []
        next_line_char = None  # first character of a later line (fallback)
        for frag in self._frags:
            if frag["word"]:
                offset = 0
                for px, py, ptxt, _item in frag["pieces"]:
                    if py == line_y:
                        segments.append((px, self.text_font.measure(ptxt),
                                         frag["char_start"] + offset, ptxt))
                    elif py > line_y and next_line_char is None:
                        next_line_char = frag["char_start"] + offset
                    offset += len(ptxt)
            else:
                y0 = frag.get("y0", 0)
                if y0 == line_y and not frag["newline"]:
                    segments.append((frag["x0"], self.text_font.measure(frag["text"]),
                                     frag["char_start"], frag["text"]))
                elif y0 > line_y and next_line_char is None:
                    next_line_char = frag["char_start"]

        if not segments:
            # Blank line: the nearest character is where the next one starts
            return next_line_char if next_line_char is not None else self._char_total

        segments.sort()
        if x <= segments[0][0]:
            return segments[0][2]
        last = segments[-1]
        if x >= last[0] + last[1]:
            return last[2] + len(last[3])
        for sx, width, char, text in segments:
            if sx <= x < sx + width:
                n = self._chars_that_fit(text, x - sx)
                # Round to the nearest character edge, like an editor does
                if (n < len(text)
                        and (x - sx) - self.text_font.measure(text[:n])
                        > self.text_font.measure(text[:n + 1]) - (x - sx)):
                    n += 1
                return char + n
        return last[2] + len(last[3])

    def _draw_selection(self):
        self.delete("selection")
        if not self._sel:
            return
        a, b = self._sel
        lines = {}  # y → [x_min, x_max]
        for frag in self._frags:
            c0 = frag["char_start"]
            c1 = c0 + len(frag["text"])
            if c1 <= a or c0 >= b or frag["newline"]:
                continue
            if frag["word"]:
                offset = 0
                for px, py, ptxt, _item in frag["pieces"]:
                    p0, p1 = c0 + offset, c0 + offset + len(ptxt)
                    offset += len(ptxt)
                    s0, s1 = max(a, p0), min(b, p1)
                    if s0 >= s1:
                        continue
                    x_start = px + self.text_font.measure(ptxt[:s0 - p0])
                    x_end = px + self.text_font.measure(ptxt[:s1 - p0])
                    self._extend_line(lines, py, x_start, x_end)
            else:
                s0, s1 = max(a, c0), min(b, c1)
                x_start = frag["x0"] + self.text_font.measure(frag["text"][:s0 - c0])
                x_end = frag["x0"] + self.text_font.measure(frag["text"][:s1 - c0])
                self._extend_line(lines, frag.get("y0", 0), x_start, x_end)
        for y, (x1, x2) in lines.items():
            self.create_rectangle(x1 - 1, y - 1, x2 + 1, y + self._glyph_height + 1,
                                  fill=self.selection_color, outline="",
                                  tags="selection")
        # Text always above the blue selection
        self.tag_raise("text")

    @staticmethod
    def _extend_line(lines, y, x_start, x_end):
        if y in lines:
            lines[y][0] = min(lines[y][0], x_start)
            lines[y][1] = max(lines[y][1], x_end)
        else:
            lines[y] = [x_start, x_end]


class WordSynchronizer:
    """Lights up word by word in step with a playback clock.

    The TTS doesn't report when each word is spoken, so time is split by each
    word's spoken weight over the audio timeline:

    - If `total_duration` (a callable → seconds, or None while unknown) becomes
      known, the split is EXACT: fraction of audio played → fraction of the
      sentence. With streaming, the duration is known as soon as the download
      ends (well before playback ends), and with a WAV from the start, so the
      highlight can't fall behind.
    - Until it's known, it's estimated with a characters-per-second rate that
      is refined by calling learn() with the real duration of each finished
      sentence, so it improves with use.

    `clock` is a callable that returns the seconds of the sentence's audio
    already played (or None if it hasn't started yet, e.g. while pre-buffering).
    Everything runs on the UI thread via widget.after: start() and stop() must
    be called from that thread (use self.after from other threads).
    """

    global_rate = 15.0     # spoken characters per second (Spanish)
    global_rate_jp = 7.5   # spoken morae per second (Japanese)

    def __init__(self, widget, indices, clock, on_finish=None,
                 rate=None, interval_ms=50, total_duration=None):
        self.widget = widget
        self.indices = list(indices)
        self.clock = clock
        self.total_duration = total_duration
        self.on_finish = on_finish
        self.interval_ms = interval_ms
        # Time is split by spoken weight, not characters (see text_weight): in
        # Japanese a kanji is worth about two morae and small kana none, so
        # counting characters ran ahead on kanji chunks and behind on kana ones.
        cumulative, total = [], 0
        for i in self.indices:
            total += text_weight(widget.fragment_text(i))
            cumulative.append(total)
        # Spanish and Japanese aren't spoken at the same pace or in the same
        # units, so each language refines its own rate.
        self.mode = "jp" if any(has_japanese(widget.fragment_text(i))
                                for i in self.indices) else "es"
        self.rate = rate or type(self).rate_for(self.mode)
        self._cumulative = cumulative
        self._current = None
        self._after_id = None
        self._active = False
        self._end_notified = False

    def start(self):
        if not self.indices:
            if self.on_finish:
                self.on_finish()
            return
        self._active = True
        self._tick()

    def _tick(self):
        if not self._active:
            return
        seconds = self.clock()
        if seconds is not None:
            duration = self.total_duration() if self.total_duration else None
            if duration:
                # Exact duration known: map audio → sentence directly
                target = self._cumulative[-1] * min(1.0, seconds / duration)
            else:
                target = seconds * self.rate
            # When the estimate reaches the end, the last word stays lit (it
            # doesn't turn itself off): the real audio may last a bit longer and
            # turning it off early is noticeable. The player calls stop() when
            # the audio really ends, and that's when it goes off.
            pos = min(bisect.bisect_right(self._cumulative, target),
                      len(self.indices) - 1)
            if pos != self._current:
                if self._current is not None:
                    self.widget.unhighlight(self.indices[self._current])
                self._current = pos
                self.widget.highlight(self.indices[pos])
                self.widget.show_word(self.indices[pos])
            if target >= self._cumulative[-1] and not self._end_notified:
                self._end_notified = True
                if self.on_finish:
                    self.on_finish()
        self._after_id = self.widget.after(self.interval_ms, self._tick)

    def stop(self, real_duration=None):
        """Stops following and turns off what's lit. If the audio's real
        duration (seconds) is given, it's used to refine the global rate for
        the following sentences."""
        self._active = False
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        if self._current is not None:
            self.widget.unhighlight(self.indices[self._current])
            self._current = None
        if real_duration and self._cumulative:
            type(self).learn(self._cumulative[-1], real_duration, self.mode)

    @classmethod
    def rate_for(cls, mode):
        return cls.global_rate_jp if mode == "jp" else cls.global_rate

    @classmethod
    def learn(cls, weight, seconds, mode="es"):
        """Refines the language's rate with how long a spoken sentence really took."""
        if weight > 0 and seconds > 0:
            new_rate = cls.rate_for(mode) * 0.7 + (weight / seconds) * 0.3
            if mode == "jp":
                cls.global_rate_jp = new_rate
            else:
                cls.global_rate = new_rate


# ==================== Demo ====================

def _demo():
    BG = "#161717"
    root = tk.Tk()
    root.title("HighlightText — demo")
    root.geometry("560x520")
    root.configure(bg=BG)

    widget = HighlightText(root, width=540, height=420)
    widget.pack(fill="both", expand=True, padx=10, pady=(10, 4))

    widget.append("You: ", color="#4d8fd1")
    widget.append("Tell me what you can do with this new highlighting.\n\n",
                  color="#c9d4de")
    widget.append("Aria: ", color="#ff69b4")
    start = widget.fragment_count()
    widget.append(
        "Well, now every word lights up right when I say it, like a "
        "highlighter pen following my voice along the line. You can change "
        "the style with the buttons below and see how the glow or the "
        "light-up looks, even when the sentence wraps or the window "
        "is resized.\n\n")
    indices = widget.word_indices(start)

    # Japanese has no spaces: what lights up are the units the segmenter
    # produces (see jp_tokenizer), not the whole paragraph at once.
    widget.append("Aria: ", color="#ff69b4")
    start_jp = widget.fragment_count()
    widget.append(
        "「お呼びいただき、ありがとうございます。今日もお話しできて、"
        "とても嬉しいです。分からないことがあれば、"
        "何でも気軽に聞いてくださいね。」\n")
    indices_jp = widget.word_indices(start_jp)

    bar = tk.Frame(root, bg=BG)
    bar.pack(fill="x", padx=10, pady=(0, 10))

    style_var = tk.StringVar(value="marker")
    for name in HighlightText.STYLES:
        tk.Radiobutton(
            bar, text=name.replace("_", " ").capitalize(), value=name, variable=style_var,
            command=lambda: widget.set_style(style_var.get()),
            bg=BG, fg="#dddddd", selectcolor="#2a2b2b",
            activebackground=BG, activeforeground="#ffffff",
        ).pack(side="left")

    state = {"sync": None}

    def stop():
        if state["sync"]:
            state["sync"].stop()
            state["sync"] = None

    def speak(which):
        stop()
        t0 = time.monotonic()
        # In the real app stop() is called by the player when the audio ends;
        # here there's no audio, so it turns off shortly after the last word.
        state["sync"] = WordSynchronizer(
            widget, which, clock=lambda: time.monotonic() - t0,
            on_finish=lambda: root.after(500, stop))
        state["sync"].start()

    tk.Button(bar, text="⏹", command=stop, bg="#2a2b2b", fg="white",
              activebackground="#3a3b3b", relief="flat", padx=10).pack(side="right")
    tk.Button(bar, text="▶ 日本語", command=lambda: speak(indices_jp),
              bg="#2a2b2b", fg="white", activebackground="#3a3b3b",
              relief="flat", padx=10).pack(side="right", padx=6)
    tk.Button(bar, text="▶ English", command=lambda: speak(indices),
              bg="#2a2b2b", fg="white", activebackground="#3a3b3b",
              relief="flat", padx=10).pack(side="right", padx=6)

    root.mainloop()


if __name__ == "__main__":
    _demo()
