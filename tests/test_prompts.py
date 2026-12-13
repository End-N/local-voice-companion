from companion.persona import Persona
from companion.prompts import build_system_prompt, build_turn_note

PERSONA = Persona({"name": "Aria", "name_jp": "アリア", "user": "Alex", "user_jp": "アレックス"})


def test_placeholders_are_filled_and_json_examples_survive():
    prompt = build_system_prompt(PERSONA, "es", reasoning_enabled=False)
    assert "{assistant}" not in prompt and "{user}" not in prompt
    assert "Aria" in prompt and "Alex" in prompt
    assert '<memoria>[{"tipo": "preferencia"' in prompt


def test_spanish_mode_has_no_kana_in_the_memory_example():
    prompt = build_system_prompt(PERSONA, "es", reasoning_enabled=False)
    assert "猫" not in prompt
    assert "猫" in build_system_prompt(PERSONA, "jp", reasoning_enabled=False)


def test_direct_mode_only_when_reasoning_is_off():
    assert "MODO RESPUESTA DIRECTA" in build_system_prompt(PERSONA, "es", reasoning_enabled=False)
    assert "MODO RESPUESTA DIRECTA" not in build_system_prompt(PERSONA, "es", reasoning_enabled=True)


def test_session_summary_travels_inside_the_system_prompt():
    prompt = build_system_prompt(PERSONA, "jp", False, session_summary="Hablaron del examen.")
    assert "Hablaron del examen." in prompt


def test_turn_note_includes_language_rule_and_memories():
    note = build_turn_note(PERSONA, "es", [{"type": "preferencia", "text": "le gusta el té"}])
    assert "ESPAÑOL" in note and "Alex" in note
    assert "(preferencia) le gusta el té" in note
    assert "JAPONÉS" in build_turn_note(PERSONA, "jp", [])
