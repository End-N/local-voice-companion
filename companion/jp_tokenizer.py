# -*- coding: utf-8 -*-
"""Japanese segmenter that splits text into highlightable chunks (bunsetsu-style).

Japanese is written without spaces, so HighlightText's whitespace splitting
left a whole paragraph as a single "word": the highlighter lit up the entire
block at once and never moved forward. This module splits that block into
units about the size of a spoken word.

It doesn't use MeCab or any dictionary: it cuts where the character type
changes, which is a hint the writing system gives for free. The base rule is
that a content word (kanji, katakana, digits) starts a chunk and takes the
hiragana that follows it (okurigana + particles):

    私は学校に行きます  →  私は / 学校に / 行きます
    「そう、あなたが来るのを待っていたのよ」
        →  「そう、 / あなたが / 来るのを / 待っていたのよ」

That gives *bunsetsu*-like units (phrases), which work better for following a
voice than the separate morphemes of a dictionary tokenizer
(私/は/学校/に/行き/ます flickers too much). For dictionary-level precision,
swap `segment_japanese` for a call to fugashi/janome: the interface is the same
(text → list of chunks that, concatenated, give back the original text).

`text_weight` estimates how long each chunk takes to say in morae, not
characters: a kanji is usually worth two morae, and small kana (ゃゅょ) are
worth none because they merge with the previous mora. That lets the
highlighter split the audio time the way it actually sounds.
"""

import re

# ---- Character classes ----------------------------------------------------

_OPENING = "「『（《〈【〔［｛(["
_CLOSING = "」』）》〉】〕］｝)]"
_PAUSE = "、。，．！？!?…‥・：；:;〜～"

# Small kana: not a mora of their own, they attach to the previous one (きゃ = 1 mora)
_SMALL_KANA = "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ"

# Particles where a run of kana that is too long is preferably split.
# と and か are left out on purpose: they appear inside common words
# (ありがとう, しかし) and split them in half.
_PARTICLES = "はがをにでもねよ"

_MAX_LENGTH = 12     # chunks longer than this are split (long runs of kana)
_TARGET_LENGTH = 8   # size the pieces aim for when splitting
_MIN_CUT = 5         # don't cut this close to the start: it would split a word

# Kanji that are really suffixes: they don't start a new word, they stay with
# what comes before them (田中様 is one unit, not 田中 + 様).
_SUFFIXES = "様殿君氏達等々中的性化"

# Kana words that start a phrase. Without a dictionary, hiragana always
# attaches to what precedes it (correct for okurigana and particles), so these
# must be recognized by hand or they get stuck to the previous word:
# 私にとって+この上ない → 私にとって / この上ない.
_WORD_STARTS = (
    "この", "その", "あの", "どの", "これ", "それ", "あれ", "ここ", "そこ",
    "そして", "しかし", "だから", "つまり", "でも", "また", "まだ", "もう",
    "もし", "なぜ", "ただ", "とても", "やはり", "ちょっと", "いつも", "すべて",
    "あなた", "わたし",
)
# ...but only when what precedes them ends a phrase, not mid-word
# (so どこの isn't split into ど / この).
_PHRASE_ENDINGS = "てでにはがをもとねよからし"

_JAPANESE_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")


def has_japanese(text):
    """Is there any kana or kanji here? If not, there's nothing to segment."""
    return bool(_JAPANESE_RE.search(text))


def _char_class(ch):
    """Character type: 'K' kanji, 'h' hiragana, 'k' katakana, 'L' Latin/digit,
    'A' opening bracket, 'C' closing bracket, 'P' pause, 'X' anything else."""
    o = ord(ch)
    if ch in _OPENING:
        return "A"
    if ch in _CLOSING:
        return "C"
    if ch in _PAUSE:
        return "P"
    if 0x3041 <= o <= 0x309F:
        return "h"
    # ー (0x30FC) falls here on purpose: it lengthens the vowel, it doesn't break the word
    if 0x30A0 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF:
        return "k"
    if (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF
            or ch in "々〆〇ヶ"):
        return "K"
    if ch.isdigit() or ch.isalpha():
        return "L"
    return "X"


def segment_japanese(text):
    """Splits `text` into chunks about the size of a spoken word.

    The chunks, concatenated, give back the original text character by
    character: the highlighter's offsets depend on that.
    """
    if not text:
        return []

    chunks = []
    current = ""
    prev_class = None
    prev_char = ""
    cut_next = False   # a pause mark (、。！) closes the chunk after it

    for i, ch in enumerate(text):
        cls = _char_class(ch)

        if not current:
            cut = False
        elif cls in ("C", "P", "X"):
            # 」、。！ stay attached to what they close, and a run of marks
            # (！！, ……) isn't split into single marks
            cut = False
        elif cut_next:
            cut = True              # the previous mark closed the phrase
        elif cls == "A":
            cut = True              # 「 starts a chunk with whatever follows it
        elif cls == "h":
            # Hiragana: okurigana or a particle, it continues the previous chunk...
            # unless it's one of the words that start a phrase
            cut = (prev_class == "h" and prev_char in _PHRASE_ENDINGS
                   and text.startswith(_WORD_STARTS, i))
        elif ch in _SUFFIXES and prev_class in ("h", "k", "K", "L"):
            cut = False             # 田中様: the suffix doesn't start a word
        elif prev_class == "h":
            # The particles are over: new word... unless the kana left behind is
            # the honorific お/ご of THIS word (「お呼び)
            cut = not _only_honorific(current)
        elif prev_class in ("A", "X", None):
            cut = False             # never cut right after 「
        elif cls == prev_class:
            cut = False             # kanji with kanji, katakana with katakana
        elif prev_class == "L" and prev_char.isdigit() and cls == "K":
            cut = False             # 3週間: the number goes with its counter
        else:
            cut = True              # change of script = new word

        if cut:
            # A loose honorific prefix (お/ご) at the end of the previous chunk
            # belongs to the word that's starting (そのお + 言葉 → その + お言葉).
            # Only when it follows other kana: in 「お, what's before it is the
            # bracket, which must stay with the word, not become a loose chunk.
            if (len(current) >= 2 and current[-1] in "おご" and cls in ("K", "k")
                    and _char_class(current[-2]) == "h"):
                chunks.append(current[:-1])
                current = current[-1]
            else:
                chunks.append(current)
                current = ""

        current += ch
        cut_next = cls in ("P", "C")
        prev_class = cls
        prev_char = ch

    if current:
        chunks.append(current)

    chunks = _merge_loose_kana(chunks)
    return [piece for chunk in chunks for piece in _split_long(chunk)]


def _only_honorific(current):
    """Is the current chunk just the honorific お/ご (plus any marks before it)?
    Then it doesn't close anything: it's the start of the next word."""
    return current.lstrip(_OPENING + _PAUSE + " 　") in ("お", "ご", "御")


def _merge_loose_kana(chunks):
    """A single kana left as its own chunk (the と in 『…』と表現) isn't a unit
    worth highlighting separately: it's attached to the next chunk."""
    output = []
    pending = ""
    for chunk in chunks:
        chunk, pending = pending + chunk, ""
        if len(chunk) == 1 and _char_class(chunk) == "h":
            pending = chunk
            continue
        output.append(chunk)
    if pending:
        if output:
            output[-1] += pending
        else:
            output.append(pending)
    return output


def _split_long(chunk):
    """Splits chunks that are too long (runs of kana no kanji breaks up).
    Cutting after a particle is preferred; otherwise it cuts at a fixed size."""
    if len(chunk) <= _MAX_LENGTH:
        return [chunk]
    pieces = []
    while len(chunk) > _MAX_LENGTH:
        cut_at = 0
        for i in range(min(_TARGET_LENGTH + 2, len(chunk) - 1), _MIN_CUT - 1, -1):
            if chunk[i - 1] in _PARTICLES:
                cut_at = i
                break
        pieces.append(chunk[:cut_at or _TARGET_LENGTH])
        chunk = chunk[cut_at or _TARGET_LENGTH:]
    if chunk:
        pieces.append(chunk)
    return pieces


def segment(text):
    """General-purpose segmenter: only touches text with kana or kanji.
    Spanish (and any language with spaces) comes out exactly as it went in."""
    if not has_japanese(text):
        return [text]
    return segment_japanese(text)


# ---- Spoken weight ----------------------------------------------------------

def text_weight(text):
    """How long a chunk takes to say, in units comparable with each other.

    In Japanese it's counted in morae (a kanji ≈ 2, a kana ≈ 1, small kana 0),
    because speech goes by morae, not characters. In any other language the
    usual rule applies: letters + 1 for the space that follows.
    """
    if not has_japanese(text):
        return float(len(text) + 1)
    total = 0.0
    for ch in text:
        if ch in _SMALL_KANA:
            continue
        cls = _char_class(ch)
        if cls == "K":
            total += 2.0
        elif cls in ("h", "k"):
            total += 1.0
        elif cls == "P":
            total += 1.0 if ch in "。！？!?…‥" else 0.6
        elif cls in ("A", "C"):
            total += 0.0
        else:
            total += 0.5
    return max(total, 0.5)
