from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List, Optional


class AudioPostError(RuntimeError):
    """Raised when FFmpeg post-processing fails."""


def get_ffmpeg_bin(explicit_bin: Optional[str] = None) -> str:
    if explicit_bin:
        return explicit_bin
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise AudioPostError(
            "未找到 ffmpeg。请安装 ffmpeg 并加入 PATH，或安装 Python 包 `imageio-ffmpeg`。"
        ) from exc


def _run_ffmpeg(args: list, ffmpeg_bin: Optional[str] = None) -> subprocess.CompletedProcess:
    exe = get_ffmpeg_bin(ffmpeg_bin)
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error"] + args
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise AudioPostError(f"FFmpeg 执行失败: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc


def probe_duration_sec(media_path: Path, ffmpeg_bin: Optional[str] = None) -> float:
    if not media_path.exists():
        raise AudioPostError(f"音频文件不存在: {media_path}")
    exe = get_ffmpeg_bin(ffmpeg_bin)
    proc = subprocess.run(
        [exe, "-hide_banner", "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise AudioPostError(f"无法读取音频时长: {media_path}")
    hours, minutes, seconds = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return round(hours * 3600.0 + minutes * 60.0 + seconds, 3)


def _write_silence_wav(path: Path, duration_ms: int, sample_rate: int = 32000) -> Path:
    n_frames = max(1, int(sample_rate * duration_ms / 1000.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


def concat_wavs_with_silence(
    wav_paths: List[Path],
    output_wav: Path,
    pause_ms: int = 280,
    sample_rate: int = 32000,
    ffmpeg_bin: Optional[str] = None,
    pauses_ms: Optional[List[int]] = None,
) -> Path:
    """Standardize and concatenate multiple sentence WAV clips with natural silence gaps."""
    if not wav_paths:
        raise AudioPostError("没有可拼接的音频片段")
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="tts_concat_"))
    try:
        std_clips: List[Path] = []
        for idx, src in enumerate(wav_paths):
            dst = tmp_dir / f"seg_{idx:04d}.wav"
            seg_dur = 0.0
            try:
                seg_dur = probe_duration_sec(src, ffmpeg_bin=ffmpeg_bin)
            except AudioPostError:
                seg_dur = 0.0

            # Remove DC offset (<35Hz) and apply gentle edge fades to eliminate splice clicks/glitches
            af_parts = ["highpass=f=35"]
            if seg_dur >= 0.08:
                fade_in = min(0.015, seg_dur * 0.15)
                fade_out = min(0.025, seg_dur * 0.2)
                fade_out_st = max(0.0, seg_dur - fade_out)
                af_parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
                af_parts.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}")

            _run_ffmpeg(
                [
                    "-i",
                    str(src),
                    "-af",
                    ",".join(af_parts),
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    str(dst),
                ],
                ffmpeg_bin=ffmpeg_bin,
            )
            std_clips.append(dst)

        if len(std_clips) == 1:
            shutil.copy2(std_clips[0], output_wav)
            return output_wav

        gap_list = (
            pauses_ms
            if pauses_ms is not None and len(pauses_ms) == len(std_clips) - 1
            else [pause_ms] * (len(std_clips) - 1)
        )
        silence_cache: dict[int, Path] = {}
        concat_list = tmp_dir / "list.txt"
        lines: List[str] = []
        for idx, clip in enumerate(std_clips):
            safe_clip = str(clip.resolve()).replace("'", "'\\''")
            lines.append(f"file '{safe_clip}'")
            if idx < len(std_clips) - 1:
                gap_ms = max(0, int(gap_list[idx]))
                if gap_ms > 0:
                    if gap_ms not in silence_cache:
                        silence_cache[gap_ms] = _write_silence_wav(
                            tmp_dir / f"silence_{gap_ms}ms.wav", gap_ms, sample_rate
                        )
                    safe_sil = str(silence_cache[gap_ms].resolve()).replace("'", "'\\''")
                    lines.append(f"file '{safe_sil}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _run_ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                str(output_wav),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return output_wav
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def finalize_audio(
    input_wav: Path,
    output_path: Path,
    output_format: str = "wav",
    normalize_loudness: bool = True,
    target_lufs: float = -16.0,
    ffmpeg_bin: Optional[str] = None,
) -> Path:
    """Normalize loudness (LUFS) with tail padding and encode to wav / mp3 / opus."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(input_wav)]

    dur = 0.0
    try:
        dur = probe_duration_sec(input_wav, ffmpeg_bin=ffmpeg_bin)
    except AudioPostError:
        dur = 0.0

    # Pad 120ms gentle silence tail so codec / loudnorm never clips the last syllable
    filters = ["apad=pad_dur=0.12"]
    if normalize_loudness and dur >= 2.0:
        filters.append(f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11")
    args += ["-af", ",".join(filters)]

    fmt = output_format.lower()
    if fmt == "wav":
        args += ["-acodec", "pcm_s16le", "-ar", "32000", "-ac", "1", str(output_path)]
    elif fmt == "mp3":
        args += ["-c:a", "libmp3lame", "-b:a", "128k", "-ar", "32000", "-ac", "1", str(output_path)]
    elif fmt == "opus":
        args += ["-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-ac", "1", str(output_path)]
    else:
        raise AudioPostError(f"不支持的输出音频格式: {output_format}")

    _run_ffmpeg(args, ffmpeg_bin=ffmpeg_bin)
    return output_path


def synthesize_mock_tone_wav(text: str, output_wav: Path, sample_rate: int = 32000) -> Path:
    """Generate a short pleasant placeholder WAV proportional to text length (Mock mode)."""
    dur_sec = max(0.6, min(4.0, len(text.strip()) * 0.08))
    n_frames = int(sample_rate * dur_sec)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        buf = bytearray()
        for i in range(n_frames):
            t = i / sample_rate
            # Gentle melodic chime with fade-in/out so mock playback isn't harsh
            env = min(1.0, t / 0.05) * min(1.0, max(0.0, (dur_sec - t) / 0.08))
            freq = 440.0 + 90.0 * math.sin(2.0 * math.pi * 2.5 * t)
            sample = int(8000.0 * env * math.sin(2.0 * math.pi * freq * t))
            buf.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(buf))
    return output_wav
