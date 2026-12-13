"""Everything the model reads, in one place.

The texts are deliberately in Spanish: they're tuned so the model follows the
formatting rules, and the assistant speaks Spanish and Japanese. Placeholders
like {assistant} and {user} are filled in from the persona (see persona.py).
"""


# Shared instructions for the memory system (hidden block)
MEMORY_INSTRUCTIONS = """

SISTEMA DE MEMORIA (usar con moderación, solo si hay algo genuinamente memorable):
Si en tu turno enseñaste una palabra nueva de japonés, descubriste una preferencia
de {user}, un dato personal suyo, o notaste un tema recurrente de conversación,
comienza tu respuesta ÚNICAMENTE con este bloque, ANTES de cualquier diálogo:
__MEMORY_EXAMPLE__
Reglas estrictas:
- El bloque debe ser JSON válido (una lista de objetos) en una sola línea.
- "tipo" debe ser uno de: vocabulario, preferencia, dato_personal, contexto_recurrente.
- Si no hay nada memorable en este turno específico, NO incluyas el bloque en
  absoluto: empieza directo con tu respuesta normal.
- Jamás menciones ni leas en voz alta este bloque ni su contenido."""


# Instruction added to the system prompt when reasoning is off. It's the layer
# that works with ANY model, even if the server ignores the parameters below.
NO_REASONING_INSTRUCTIONS = """

MODO RESPUESTA DIRECTA (obligatorio):
- No razones, deliberes ni planifiques antes de contestar. Nada de bloques
  <think>, <thinking> o similares, ni borradores, ni monólogos internos.
- Empieza tu respuesta en personaje desde la primerísima palabra."""


# Parameter combinations that ask the SERVER not to reason. Each backend
# understands its own (LM Studio, llama.cpp/koboldcpp, Ollama...) and the
# others return 400, so they're tried in order and the first one that works
# is remembered. The last one ({}) is "send nothing": then only the prompt
# instruction and the output filter remain.
NO_REASONING_OPTIONS = [
    {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"},
    {"chat_template_kwargs": {"enable_thinking": False}},
    {"reasoning_effort": "none"},
    {},
]


SUMMARY_INSTRUCTIONS = """Eres un archivador silencioso. Tu tarea NO es conversar ni interpretar a nadie.

Vas a recibir el resumen previo de una conversación (puede estar vacío) y un fragmento nuevo de esa misma conversación entre {user} y {assistant} (su asistente de IA). Devuelve UN SOLO resumen actualizado que funda ambas cosas.

Responde únicamente con el resumen en prosa, en español, en tercera persona, de 150 palabras como máximo.

Reglas:
- Conserva: qué se contaron, decisiones y promesas, estado emocional, y en qué punto quedó la escena.
- Prioriza lo que haga falta para dar continuidad natural a la conversación.
- Nada de diálogo literal, nada inventado, nada de comentarios tuyos, nada de preámbulos.
- Si el resumen previo ya cubría algo, intégralo en vez de repetirlo."""


# Fact extraction gets its OWN call. Asking a 12B model for a prose summary
# and structured JSON in the same answer doesn't work: in testing it
# returned a perfect summary and always skipped the memory block. One job
# per call. Since this runs in the background, the cost doesn't matter.
FACTS_INSTRUCTIONS = """Extraes hechos duraderos sobre {user} a partir de un fragmento de conversación suya con {assistant}.

Responde ÚNICAMENTE con una lista JSON válida. Sin texto alrededor, sin markdown, sin explicaciones.
Cada elemento tiene esta forma: {"tipo": "...", "dato": "..."}

"tipo" debe ser uno de:
- vocabulario: palabra o expresión japonesa que se le enseñó, con su significado.
- preferencia: algo que le gusta o le disgusta.
- dato_personal: hecho estable de su vida (familia, estudios, trabajo, fechas señaladas).
- contexto_recurrente: tema que aparece una y otra vez.

Reglas:
- Solo hechos que sigan siendo ciertos dentro de un mes. Nada de estados de ánimo puntuales ni de lo que pasó "hoy".
- Cada "dato" debe entenderse por sí solo, sin el contexto de la conversación, y con las fechas resueltas: "su hermana Carla cumplió 22 años el 3 de agosto de 2026", nunca "su hermana cumple años mañana".
- Si no hay ningún hecho duradero, responde exactamente: []"""


# The memory block example changes with the language. In Spanish mode, putting
# kana/kanji in the prompt (even just as an example) pushes small models to
# answer in Japanese.
def memory_instructions(persona, engine):
    key = "memory_example_jp" if engine == "jp" else "memory_example_es"
    return MEMORY_INSTRUCTIONS.replace("__MEMORY_EXAMPLE__", persona[key])


def build_system_prompt(persona, engine, reasoning_enabled, session_summary=""):
    """The full system prompt for the current language and settings, with the
    persona's placeholders already filled in."""
    return persona.fill(_raw_system_prompt(persona, engine, reasoning_enabled, session_summary))


def _raw_system_prompt(persona, engine, reasoning_enabled, session_summary):
    # In Spanish mode the names go without kana: writing them in Japanese
    # here pushes small models toward Japanese right when Spanish is asked for.
    if engine == "jp":
        base = persona["description_jp"]
    else:
        base = persona["description_es"]

    # Suffix shared by both languages (memory + direct mode if reasoning is off)
    extras = memory_instructions(persona, engine)
    if not reasoning_enabled:
        extras += NO_REASONING_INSTRUCTIONS

    # The summary of what no longer fits in context travels INSIDE the
    # system prompt. That way it doesn't add messages (it doesn't break the
    # role alternation Gemma requires) and, since it only changes every few
    # turns, the server's KV cache stays valid almost always.
    if session_summary:
        extras += ("\n\nLO QUE YA HA PASADO EN ESTA CONVERSACIÓN (resumen de los "
                   "mensajes más antiguos, que ya no se te muestran enteros):\n"
                   f"{session_summary}\n"
                   "Trátalo como recuerdos tuyos: da continuidad sin mencionar que "
                   "es un resumen ni que olvidaste nada.")

    if engine == "jp":
        return base + "\n\n" + """REGLAS ESTRICTAS DE FORMATO:

Reglas estrictas para japonés (VITS):
- Responde **SIEMPRE y ÚNICAMENTE en japonés**.
- Absolutamente todo lo que {assistant} pronuncie y sonido que salga de su boca debe estar entre 「 」.
- Las acciones, descripciones y narración también van en japonés, pero sin 「 」.
- Nunca uses español ni inglés en tu respuesta.""" + extras

    else:
        return base + "\n\n" + """REGLAS ESTRICTAS DE FORMATO:

Reglas para español (XTTS):
- Responde **SIEMPRE y ÚNICAMENTE en español**. Excepción: si {user} te escribe en inglés o te pide hablar en inglés, respóndele en inglés.
- **Prohibido el japonés en este modo**: ni hiragana, ni katakana, ni kanji, ni los corchetes japoneses, ni palabras japonesas en romaji. Ni siquiera para saludos, honoríficos o interjecciones.
- Si los mensajes anteriores de esta conversación estaban en japonés, ignóralos como referencia de idioma: a partir de ahora hablas español (o inglés si {user} lo usa).
- Diálogos activos de {assistant} van en texto normal.
- Todas las acciones, pensamientos y narración deben ir entre asteriscos *así* si quieres destacar algo y lo vas a hablar, usa "así" o -así-.
- """ + persona["style_es"] + extras


# Block of "this turn" instructions attached to the user message. It's
# ephemeral: never saved in self.history or in chats/*.json.
# (Its text is in Spanish, like the rest of the prompts.)
def build_turn_note(persona, engine, memories):
    lines = ["[Instrucciones del sistema para este turno — jamás las menciones, ni las cites, ni las leas en voz alta]"]

    if engine == "jp":
        lines.append("- Idioma obligatorio de esta respuesta: JAPONÉS. Nada de español ni inglés.")
        lines.append(f"- Todo lo que {persona.name} pronuncie va entre 「 」; la narración, en japonés sin 「 」.")
    else:
        lines.append(f"- Idioma obligatorio de esta respuesta: ESPAÑOL (o inglés, si {persona.user} acaba de escribirte en inglés).")
        lines.append("- Prohibido el japonés: nada de hiragana, katakana ni kanji, ni siquiera en saludos, honoríficos o interjecciones.")
        lines.append("- Da igual en qué idioma estén los mensajes anteriores: este turno va en español.")

    if memories:
        lines.append(f"- Recuerdos relevantes de conversaciones pasadas con {persona.user} (úsalos con naturalidad, no los recites literalmente):")
        lines.extend(f"    · ({m['type']}) {m['text']}" for m in memories)

    return "\n".join(lines)
