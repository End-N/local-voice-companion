"""Deciding what gets spoken, and where a sentence ends.

Pure text functions, with no UI or audio: they decide which part of the
model's streamed text is sent to the TTS (dialogue only, never roleplay
*actions* or decorative symbols) and where each sentence can be cut, so the
audio and the word highlighting stay aligned with what's on screen.
"""

import re


# Marks that end a sentence in Japanese, and the run of marks that must NOT
# be split. JP_SENTENCE_BREAKS triggers the cut; JP_END_MARKS are the ones
# that, attached to it, are still part of the same sentence
# (「まさか！？」 goes to the TTS whole).
JP_SENTENCE_BREAKS = ('。', '！', '？', '!', '?')


JP_END_MARKS = ('。', '！', '？', '!', '?', '…', '‥', '.', '～', '〜', 'ー')


# Only speak what has at least one real character: a stretch of pure marks
# (「……！」) would reach the TTS and sound like a loose exclamation. It's
# measured on the text without silent symbols, because a lone 「♡」 has
# nothing to say either (before, it passed and came out as a lonely "heart").
def worth_speaking_jp(text):
    clean = strip_silent_symbols(text)
    return bool(clean) and bool(re.search(r'\w', clean))


# Sentence terminators in Spanish, and the characters that, attached to
# them, still close the same sentence (more marks, quotes, brackets and the
# '*' that closes a roleplay action).
ES_TERMINATORS = ('.', '!', '?', '\n')


ES_FOLLOWERS = '.!?\n)]}»”’"\'*…'


# Decides how much of the buffer can be sent to be spoken. Returns the end
# index (exclusive) of the last COMPLETE sentence, or None if there's nothing
# to close yet. Two rules, one per bug they fixed:
#   1. It cuts right after the mark, not at the end of the buffer: whatever
#      comes after ("...felicidad. ¿Hay algo") stays for the next sentence,
#      instead of leaking into the audio and highlight of the one that closed.
#   2. If the run of marks reaches the end of the buffer, it does NOT cut yet:
#      the next delta may bring another mark ('!' + '!'). Waiting for a normal
#      character, "¡Qué sorpresa!!!" comes out as one audio clip instead of
#      leaving a loose "!!" that the TTS would say separately.
# The period only counts if it does NOT fall inside a roleplay *action*, and
# that's measured with the asterisks up to the cut (not the whole buffer): so
# "Claro que sí. *sonríe*" cuts after the period even though the action is
# still open, instead of waiting for it to close and misaligning the
# sentence's tag with what's already drawn.
# And a run only closes a sentence if it's ATTACHED to a word: an ellipsis
# that starts a line ("Te esperaba. —...Ho-la.") doesn't end anything, it
# starts something; taken as a sentence end, that "—..." would go to the
# previous audio and XTTS would try to pronounce it (it comes out as
# babbling). When the run doesn't count, the previous one is tried, which is
# the one that really closed the sentence.
def es_cut_point(buffer):
    i = max(buffer.rfind(p) for p in ES_TERMINATORS)
    while i >= 0:
        end = i + 1
        while end < len(buffer) and buffer[end] in ES_FOLLOWERS:
            end += 1
        if end >= len(buffer):
            return None  # the run reaches the end: it can still grow

        # Start of the run, to see what's right before it
        start = i
        while start > 0 and buffer[start - 1] in ES_FOLLOWERS:
            start -= 1
        j = start
        while j > 0 and buffer[j - 1].isspace():
            j -= 1

        if j > 0 and buffer[j - 1].isalnum() and buffer[:end].count('*') % 2 == 0:
            return end
        # Loose run, or inside an *action*: doesn't close a sentence. Try the previous one.
        i = max(buffer.rfind(p, 0, start) for p in ES_TERMINATORS)
    return None


# Decorative symbols the assistant writes that are NOT part of what it says.
# The ♡ in affectionate sentences reached the TTS as is and VITS read it as
# "heart" (XTTS too), so you'd hear "te quiero heart". The whole Unicode
# emoji and pictograph blocks are covered, plus the modifiers (skin tone,
# ZWJ, variation selector) so a composite emoji leaves no residue.
# Be careful with what's NOT here, and mustn't be: the ellipsis (…), Japanese
# punctuation (。、) and the long bar (ー) are spoken or set the rhythm.
# They're written as codepoint numbers and not raw because several of these
# characters are invisible in source code (the variation selector, the ZWJ):
# written as is, the range looks like a gap and any edit breaks it.
SILENT_RANGES = (
    (0x2190, 0x21FF),   # arrows
    (0x2300, 0x23FF),   # technical symbols (watch, hourglass)
    (0x2600, 0x27BF),   # misc symbols and dingbats: the white heart, the note, the star
    (0x2B00, 0x2BFF),   # stars and wide arrows
    (0x2934, 0x2935),   # curved arrows
    (0x3030, 0x3030), (0x303D, 0x303D),
    (0x00A9, 0x00A9), (0x00AE, 0x00AE), (0x2122, 0x2122),   # (c) (r) (tm)
    (0x1F000, 0x1FAFF), # the whole modern emoji plane (faces, hearts, flowers...)
    (0xFE00, 0xFE0F),   # variation selectors (the invisible one after an emoji)
    (0x200D, 0x200D),   # zero-width joiner, glues composite emoji together
    (0x20E3, 0x20E3),   # keycap
)


SILENT_SYMBOLS_RE = re.compile(
    "[" + "".join(chr(a) if a == b else chr(a) + "-" + chr(b)
                  for a, b in SILENT_RANGES) + "]"
)


# Leaves the text exactly as it should be heard. Besides removing the
# symbols, it closes the gap they leave: "querida ♡ mía" would get two spaces
# in a row, and a TTS with odd spacing pauses where it shouldn't.
def strip_silent_symbols(text):
    clean = SILENT_SYMBOLS_RE.sub('', text or '')
    clean = re.sub(r'[^\S\n]{2,}', ' ', clean)
    return clean.strip()


# Filler XTTS can't pronounce. Loose before a sentence ("—...Ho-la") it tries
# to voice it anyway and it comes out as babbling.
ES_UNSPOKEN = '.…‥·—–-'


# Trims that filler from the indices that will be spoken, so it neither
# reaches the TTS nor gets highlighted. Only at the edges:
#   - at the front, up to the first real letter;
#   - at the back, only if the run is LOOSE ("frase. ..." is removed;
#     "frase..." isn't, there the ellipsis nicely draws out the ending).
# Hyphens in the middle aren't touched: "Ho-la" is said syllable by syllable.
def trim_unspoken_es(indices, text):
    i = 0
    while i < len(indices) and (text[indices[i]].isspace() or text[indices[i]] in ES_UNSPOKEN):
        i += 1
    indices = indices[i:]

    # In a loop, because several can come in a row ("hola ...\n... ")
    end = len(indices)
    while True:
        while end > 0 and text[indices[end - 1]].isspace():
            end -= 1
        run = end
        while run > 0 and text[indices[run - 1]] in ES_UNSPOKEN:
            run -= 1
        if run == end or not (run == 0 or text[indices[run - 1]].isspace()):
            break
        end = run
    return indices[:end]


# Isolates the spoken dialogue of a Spanish sentence and returns both the
# clean text and the (start, end) spans of raw_text that survived the
# filtering, which is exactly what gets sent to be spoken. That way the
# on-screen highlight only lights up those spans and doesn't drag in the
# roleplay *actions* in between. The regex steps track indices instead of
# rebuilding the string, so the original positions stay aligned.
def spoken_spans_es(raw_text):
    n = len(raw_text)
    keep = [True] * n
    indices = list(range(n))  # original position of each character of the current "reduced" text

    def reduced_text():
        return "".join(raw_text[i] for i in indices)

    def exclude_match(match):
        for k in range(match.start(), match.end()):
            keep[indices[k]] = False

    # Step 1: complete *action* pairs
    for m in re.finditer(r'\*[^*]*?\*', raw_text, flags=re.DOTALL):
        for k in range(m.start(), m.end()):
            keep[k] = False
    indices = [i for i in range(n) if keep[i]]

    # Step 2: the rest of an action that closed at the start (left over from a previous chunk)
    m2 = re.match(r'^[^*]+\S\*(?=\s|$)', reduced_text(), flags=re.DOTALL)
    if m2:
        exclude_match(m2)
        indices = [i for i in range(n) if keep[i]]

    # Step 3: an action left open until the end
    m3 = re.search(r'\*.*$', reduced_text(), flags=re.DOTALL)
    if m3:
        exclude_match(m3)
        indices = [i for i in range(n) if keep[i]]

    # Remove decorative symbols (♡, emoji). This goes AFTER the asterisk steps
    # on purpose: removed earlier, "abrázame♡ *se sonroja*" would leave
    # "abrázame *" and step 2's regex (which requires a non-space attached to
    # the asterisk) would no longer recognize the action. They're removed from
    # the indices, not just the text, so a lone ♡ doesn't count as a word when
    # highlighting either: the synchronizer splits the audio's duration among
    # the span's words, and one that isn't pronounced shifts all the others.
    for m in SILENT_SYMBOLS_RE.finditer(raw_text):
        for k in range(m.start(), m.end()):
            keep[k] = False
    indices = [i for i in indices if keep[i]]

    # Remove the filler XTTS can't pronounce (see trim_unspoken_es)
    indices = trim_unspoken_es(indices, raw_text)

    # Group the surviving original indices into contiguous spans
    spans = []
    if indices:
        start = prev = indices[0]
        for idx in indices[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                spans.append((start, prev + 1))
                start = prev = idx
        spans.append((start, prev + 1))

    spoken_text = reduced_text()
    for char in ['『', '』', '【', '】', '「', '」']:
        spoken_text = spoken_text.replace(char, '')
    # The symbols are already out of the indices; this only closes the gap
    # they left ("querida ♡ mía" -> "querida mía"), which would otherwise reach
    # the TTS as a double space and turn into a pause nobody wrote.
    spoken_text = strip_silent_symbols(spoken_text)

    if not re.search(r'\w', spoken_text):
        return None, []
    return spoken_text, spans
