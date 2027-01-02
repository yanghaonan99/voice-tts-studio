from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.audio_post import concat_wavs_with_silence, finalize_audio
from core.config import load_settings
from core.text_normalizer import (
    compute_segment_pauses,
    load_pronunciation_dict,
    normalize_text,
    split_sentences,
)
from web.worker_client import TTSWorkerClient


def load_script_items(script_path: Path) -> List[Dict[str, str]]:
    if script_path.suffix.lower() == ".json":
        data = json.loads(script_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON 批量脚本必须是数组: [{'id': '...', 'text': '...', 'ref_id': '...'}]")
        return [dict(item) for item in data]

    items: List[Dict[str, str]] = []
    with script_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            if not text:
                continue
            items.append(
                {
                    "id": (row.get("id") or f"line_{idx:03d}").strip(),
                    "text": text,
                    "ref_id": (row.get("ref_id") or "").strip(),
                }
            )
    return items


def run_batch_synthesis(
    items: List[Dict[str, str]],
    speaker_id: str,
    out_dir: Path,
    output_format: str = "opus",
    resume: bool = True,
    dry_run: bool = False,
    speed_factor: float = 1.0,
    pause_ms: int = 240,
    settings=None,
    worker_client=None,
) -> Path:
    cfg = settings or load_settings()
    client = worker_client or TTSWorkerClient(cfg)
    pron_dict = load_pronunciation_dict(cfg.pronunciation_dict_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[dict] = []

    for idx, item in enumerate(items, start=1):
        item_id = str(item["id"]).strip()
        raw_text = str(item["text"]).strip()
        ref_id = str(item.get("ref_id") or "").strip() or None
        norm_text = normalize_text(raw_text, pron_dict)
        sentences = split_sentences(norm_text, max_chars=48)
        filename = f"{item_id}.{output_format}"
        target_path = out_dir / filename

        manifest.append(
            {
                "id": item_id,
                "file": filename,
                "ref_id": ref_id,
                "raw_text": raw_text,
                "normalized_text": norm_text,
            }
        )

        if dry_run:
            continue
        if resume and target_path.exists() and target_path.stat().st_size > 0:
            print(f"[{idx}/{len(items)}] ⏭️ 已存在跳过: {filename}")
            continue

        print(f"[{idx}/{len(items)}] 🎙️ 合成 {filename}: {norm_text[:36]}...")
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"batch_{item_id}_"))
        try:
            seg_wavs: List[Path] = []
            for s_idx, sent in enumerate(sentences):
                seg_wav = tmp_dir / f"s_{s_idx:03d}.wav"
                client.synthesize_sentence(
                    speaker_id=speaker_id,
                    ref_id=ref_id,
                    text=sent,
                    output_wav=seg_wav,
                    speed_factor=speed_factor,
                )
                seg_wavs.append(seg_wav)

            merged = tmp_dir / "merged.wav"
            concat_wavs_with_silence(
                seg_wavs,
                merged,
                pause_ms=pause_ms,
                pauses_ms=compute_segment_pauses(sentences, pause_ms),
                ffmpeg_bin=cfg.ffmpeg_bin,
            )
            finalize_audio(
                merged,
                target_path,
                output_format=output_format,
                normalize_loudness=True,
                target_lufs=cfg.target_lufs,
                ffmpeg_bin=cfg.ffmpeg_bin,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "speaker_id": speaker_id,
                "format": output_format,
                "count": len(manifest),
                "items": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="通用批量文字配音脚本（支持 JSON / CSV + 断点续传）")
    parser.add_argument("--input", required=True, help="输入台词 JSON 或 CSV 文件路径")
    parser.add_argument("--speaker", required=True, help="声源 ID（如 elyms）")
    parser.add_argument("--out-dir", required=True, help="音频输出目录")
    parser.add_argument("--format", default="opus", choices=["wav", "mp3", "opus"])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-resume", action="store_true", help="强制覆盖已有文件")
    parser.add_argument("--dry-run", action="store_true", help="仅导出预览 manifest.json 不调用合成")
    args = parser.parse_args()

    items = load_script_items(Path(args.input))
    manifest = run_batch_synthesis(
        items=items,
        speaker_id=args.speaker,
        out_dir=Path(args.out_dir),
        output_format=args.format,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        speed_factor=args.speed,
    )
    print(f"✅ 完成！清单已保存到: {manifest}")


if __name__ == "__main__":
    main()
