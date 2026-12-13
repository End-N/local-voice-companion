import json

from companion.persona import Persona, load_persona


def test_fill_replaces_every_placeholder():
    p = Persona({"name": "Aria", "name_jp": "アリア", "user": "Alex", "user_jp": ""})
    text = p.fill("{assistant_jp}/{assistant} habla con {user_jp}/{user}")
    # An empty Japanese name falls back to the regular one
    assert text == "アリア/Aria habla con Alex/Alex"


def test_missing_keys_use_defaults():
    p = Persona({"name": "Kai"})
    assert p.name == "Kai" and p["color"].startswith("#")


def test_load_persona_prefers_the_users_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "persona.example.json").write_text(json.dumps({"name": "Example"}))
    assert load_persona().name == "Example"
    (tmp_path / "config" / "persona.json").write_text(json.dumps({"name": "Mine"}))
    assert load_persona().name == "Mine"
