import pytest

from companion.jp_tokenizer import segment, text_weight, has_japanese

SAMPLES = [
    "私は学校に行きます",
    "「そう、あなたが来るのを待っていたのよ」",
    "3週間前に田中様とそのお言葉を",
    "ありがとうございますありがとうございますね",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_chunks_rebuild_the_original_text(text):
    # The highlighter's character offsets depend on this
    assert "".join(segment(text)) == text


def test_splits_into_phrase_sized_chunks():
    assert segment("私は学校に行きます") == ["私は", "学校に", "行きます"]
    assert segment("「そう、あなたが来るのを待っていたのよ」") == [
        "「そう、", "あなたが", "来るのを", "待っていたのよ」"]


def test_suffixes_and_counters_stay_with_their_word():
    chunks = segment("3週間前に田中様と")
    assert any("田中様" in c for c in chunks)
    assert any(c.startswith("3週間") for c in chunks)


def test_text_without_japanese_is_left_alone():
    assert not has_japanese("Hola mundo")
    assert segment("Hola mundo") == ["Hola mundo"]


def test_weight_counts_morae_not_characters():
    # 今日 = 2 kanji ≈ 4 morae; きょう = 2 morae (the small ょ adds nothing)
    assert text_weight("今日") == 4.0
    assert text_weight("きょう") == 2.0
