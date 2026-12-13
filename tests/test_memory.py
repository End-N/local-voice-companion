import numpy as np

from companion.memory import HiddenBlockFilter, ReasoningFilter, MemoryStore


def feed_in_chunks(f, text, size):
    out = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size))
    return out + f.finish()


def test_memory_block_is_hidden_and_parsed_even_when_split_across_chunks():
    text = 'Hola <memoria>[{"tipo": "preferencia", "dato": "le gusta el té"}]</memoria>qué tal'
    for size in (1, 3, 7, 50):
        f = HiddenBlockFilter()
        assert feed_in_chunks(f, text, size) == "Hola qué tal"
        assert f.captured_facts == [{"type": "preferencia", "text": "le gusta el té", "context": ""}]


def test_invalid_memory_json_is_dropped_silently():
    f = HiddenBlockFilter()
    assert feed_in_chunks(f, "A<memoria>{roto</memoria>B", 2) == "AB"
    assert f.captured_facts == []


def test_unclosed_memory_block_is_never_shown():
    f = HiddenBlockFilter()
    assert feed_in_chunks(f, "Hola <memoria>[{", 4) == "Hola "


def test_reasoning_is_separated_from_the_answer():
    text = "<think>hmm, veamos</think>Claro que sí."
    for size in (1, 4, 100):
        f = ReasoningFilter()
        visible = ""
        thoughts = ""
        for i in range(0, len(text), size):
            visible += f.feed(text[i:i + size])
            thoughts += f.drain_reasoning()
        visible += f.finish()
        thoughts += f.drain_reasoning()
        assert visible == "Claro que sí."
        assert thoughts == "hmm, veamos"
        assert f.had_reasoning


class FakeEmbedder:
    """Deterministic stand-in for the sentence-transformer: one axis per keyword."""
    KEYWORDS = ["té", "examen", "perro"]

    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for t in texts:
            v = np.zeros(384, dtype=np.float32)
            for i, k in enumerate(self.KEYWORDS):
                if k in t:
                    v[i] = 1.0
            v[-1] = 0.1  # so no vector is all zeros
            vectors.append(v / np.linalg.norm(v))
        return np.array(vectors)


def test_memory_store_saves_and_retrieves_relevant_facts(tmp_path):
    store = MemoryStore(folder=str(tmp_path))
    store.model = FakeEmbedder()
    store.add_fact("preferencia", "le gusta el té de jazmín")
    store.add_fact("dato_personal", "tiene un perro llamado Max")
    store.add_fact("tipo_inventado", "estudia para un examen")

    found = store.find_relevant("¿quieres un té?")
    assert [f["text"] for f in found][0] == "le gusta el té de jazmín"
    # Unknown types fall back to the default one
    assert store.facts[2]["type"] == "contexto_recurrente"

    # Facts and embeddings survive a restart
    reloaded = MemoryStore(folder=str(tmp_path))
    assert len(reloaded.facts) == 3 and reloaded.embeddings.shape == (3, 384)


def test_memory_store_does_nothing_until_the_model_is_loaded(tmp_path):
    store = MemoryStore(folder=str(tmp_path))
    store.add_fact("preferencia", "algo")
    assert store.facts == [] and store.find_relevant("algo") == []
