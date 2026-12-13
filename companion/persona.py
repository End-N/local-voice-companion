"""
Loads the persona (name, personality, default voices) from a JSON file.

The engine knows nothing about any particular character: everything that
defines *who* is answering lives in config/persona.json. If that file doesn't
exist, config/persona.example.json is used, which ships a neutral example
assistant.

Persona texts (and the engine's internal instructions) can use these
placeholders, which are replaced when the prompts are built:

    {assistant}     the assistant's name              (e.g. "Aria")
    {assistant_jp}  the name in Japanese, if any      (e.g. "アリア")
    {user}          what to call the user             (e.g. "Alex")
    {user_jp}       the user's name in Japanese
"""

import json
import os

CONFIG_FOLDER = "config"
PERSONA_PATH = os.path.join(CONFIG_FOLDER, "persona.json")
EXAMPLE_PERSONA_PATH = os.path.join(CONFIG_FOLDER, "persona.example.json")

# Minimum values so the app starts even if the JSON is incomplete.
# The description and style are written in Spanish because the rest of the
# model's prompts are in Spanish (see companion/gui.py).
DEFAULTS = {
    "name": "Aria",
    "name_jp": "アリア",
    "user": "Usuario",
    "user_jp": "ユーザー",
    "description_es": "Eres {assistant}, una asistente de voz amable, curiosa y paciente. "
                      "Hablas con {user}. Enfócate en ser conversacional.",
    "description_jp": "Eres {assistant_jp} ({assistant}), una asistente de voz amable, curiosa y "
                      "paciente. Hablas con {user_jp} ({user}). Enfócate en ser conversacional.",
    "style_es": "Mantén un estilo cálido, claro y natural.",
    "input_placeholder": "Type a message...",
    "color": "#ff69b4",
    "voice_es": "",
    "voice_jp": "",
    "voice_jp_id": 0,
    "memory_example_es": '<memoria>[{"tipo": "preferencia", "dato": "a {user} le gusta el té de jazmín"}]</memoria>',
    "memory_example_jp": '<memoria>[{"tipo": "vocabulario", "dato": "猫 (neko) = gato"}]</memoria>',
}


class Persona:
    def __init__(self, data):
        self.data = {**DEFAULTS, **data}

    def __getitem__(self, key):
        return self.data[key]

    @property
    def name(self):
        return self.data["name"]

    @property
    def user(self):
        return self.data["user"]

    def fill(self, text):
        """Replaces the {assistant}, {user}, ... placeholders. Uses str.replace
        instead of str.format because the instructions contain literal JSON braces."""
        for placeholder, key in (("{assistant_jp}", "name_jp"), ("{user_jp}", "user_jp"),
                                 ("{assistant}", "name"), ("{user}", "user")):
            value = self.data[key] or self.data[key.replace("_jp", "")]
            text = text.replace(placeholder, value)
        return text


def load_persona():
    """Reads config/persona.json or, if it doesn't exist, the example shipped with the repo."""
    for path in (PERSONA_PATH, EXAMPLE_PERSONA_PATH):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                print(f"[i] Persona loaded from {path}")
                return Persona(data)
            except (OSError, json.JSONDecodeError) as e:
                print(f"[!] Could not read {path}: {e}")
    print("[i] No persona file found; using the default persona.")
    return Persona({})
