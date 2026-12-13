from companion.speech_text import (
    es_cut_point, spoken_spans_es, strip_silent_symbols, worth_speaking_jp,
)


def spoken_parts(text):
    """What the highlighter would light up: the raw text inside each spoken span."""
    _, spans = spoken_spans_es(text)
    return [text[a:b] for a, b in spans]


# --- Where a Spanish sentence can be cut -------------------------------------

def test_no_cut_until_a_sentence_closes():
    assert es_cut_point("Hola, ¿cómo") is None


def test_cut_right_after_the_period_not_at_the_end_of_the_buffer():
    buffer = "Me alegra verte. ¿Hay algo"
    assert buffer[:es_cut_point(buffer)] == "Me alegra verte."


def test_a_run_of_marks_at_the_end_waits_for_more():
    # The next chunk may bring another "!" — don't cut "!!" off on its own
    assert es_cut_point("¡Qué sorpresa!!") is None
    buffer = "¡Qué sorpresa!!! Ven"
    assert buffer[:es_cut_point(buffer)] == "¡Qué sorpresa!!!"


def test_period_inside_a_roleplay_action_does_not_close_the_sentence():
    assert es_cut_point("Claro *se ríe. Luego") is None


def test_ellipsis_that_starts_a_line_is_not_a_sentence_end():
    buffer = "Te esperaba. —...Bueno, mira"
    assert buffer[:es_cut_point(buffer)] == "Te esperaba."


# --- What gets spoken ----------------------------------------------------------

def test_roleplay_actions_are_not_spoken():
    text, _ = spoken_spans_es("¡Hola! *sonríe* ¿Cómo estás?")
    assert "*" not in text and "sonríe" not in text
    assert spoken_parts("¡Hola! *sonríe* ¿Cómo estás?") == ["¡Hola! ", " ¿Cómo estás?"]


def test_decorative_symbols_are_not_spoken_or_highlighted():
    text, _ = spoken_spans_es("Te quiero ♡ mucho.")
    assert text == "Te quiero mucho."
    assert all("♡" not in part for part in spoken_parts("Te quiero ♡ mucho."))


def test_leading_filler_is_trimmed():
    text, _ = spoken_spans_es("—...Bueno, cuéntame.")
    assert text == "Bueno, cuéntame."


def test_a_sentence_with_only_an_action_has_nothing_to_say():
    assert spoken_spans_es("*asiente en silencio*") == (None, [])


def test_strip_silent_symbols_closes_the_gap():
    assert strip_silent_symbols("querida ♡ mía 🌸") == "querida mía"


def test_japanese_marks_alone_are_not_worth_speaking():
    assert not worth_speaking_jp("……！")
    assert not worth_speaking_jp("♡")
    assert worth_speaking_jp("うん…♡")
