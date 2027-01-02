from __future__ import annotations

from pathlib import Path

from core.text_normalizer import (
    DEFAULT_PRONUNCIATION_DICT,
    compute_segment_pauses,
    count_spoken_units,
    load_pronunciation_dict,
    normalize_text,
    save_pronunciation_dict,
    split_sentences,
)


def test_pronunciation_dict_longest_match_and_roundtrip(tmp_path: Path) -> None:
    dict_path = tmp_path / "pron.json"
    saved = save_pronunciation_dict(dict_path, {"薄暮": "博暮", "薄暮区": "博暮区测试", "360°": "三百六十度"})
    loaded = load_pronunciation_dict(dict_path)
    assert loaded == saved

    norm = normalize_text("欢迎来到**海特洛市**薄暮区，体验 360° 全景！", loaded)
    assert "博暮区测试" in norm
    assert "三百六十度" in norm
    assert "**" not in norm


def test_split_sentences_handles_long_narration() -> None:
    text = (
        "欢迎来到海特洛市三百六十度真全景街景图寻！"
        "这里有一条非常非常长的测试语句，包含了多个逗号停顿，用来验证超长旁白在超过字符上限时能够按照逗号自然切分，而不会让推理模型出现吞字或者加速问题。"
        "\n第二段短句。"
    )
    norm = normalize_text(text, DEFAULT_PRONUNCIATION_DICT)
    sents = split_sentences(norm, max_chars=40)
    assert len(sents) >= 4
    assert all(len(s) <= 45 for s in sents)
    assert sents[-1] == "第二段短句。"


def test_japanese_spoken_units_and_splitting() -> None:
    jp_text = "おはようございます！今日はヘテロシティを一緒に探検しましょうね"
    assert count_spoken_units(jp_text) >= 25
    sents = split_sentences(jp_text, max_chars=48)
    assert sents == ["おはようございます！", "今日はヘテロシティを一緒に探検しましょうね。"]


def test_comma_clause_splitting_and_differential_pauses() -> None:
    text = "第一句。你好，欢迎来到海特洛市！哇，太棒了！"
    sents = split_sentences(text, max_chars=48)
    assert sents == ["第一句。", "你好，", "欢迎来到海特洛市！", "哇，太棒了！"]
    pauses = compute_segment_pauses(sents, sentence_pause_ms=280)
    assert pauses == [280, 118, 280]
