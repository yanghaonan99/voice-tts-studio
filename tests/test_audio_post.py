from __future__ import annotations

from pathlib import Path

from core.audio_post import (
    concat_wavs_with_silence,
    finalize_audio,
    probe_duration_sec,
    synthesize_mock_tone_wav,
)


def test_concat_and_finalize_wav_mp3_opus(tmp_path: Path) -> None:
    c1 = synthesize_mock_tone_wav("第一句测试台词", tmp_path / "c1.wav")
    c2 = synthesize_mock_tone_wav("第二句测试台词更长一点", tmp_path / "c2.wav")

    merged = concat_wavs_with_silence([c1, c2], tmp_path / "merged.wav", pause_ms=300)
    merged_dur = probe_duration_sec(merged)
    assert merged_dur > probe_duration_sec(c1) + probe_duration_sec(c2) + 0.15

    for fmt in ("wav", "mp3", "opus"):
        out = finalize_audio(
            merged,
            tmp_path / f"final.{fmt}",
            output_format=fmt,
            normalize_loudness=True,
            target_lufs=-16.0,
        )
        assert out.exists() and out.stat().st_size > 100
        assert probe_duration_sec(out) > 1.0
