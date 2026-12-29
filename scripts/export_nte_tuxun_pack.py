from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_tts import run_batch_synthesis

DEFAULT_SPOTS_JSON = Path(r"D:\hn的代码仓库\nte-tuxun\data\spots.json")
TROLL_HINT_TEXT = "我在整你还想要提示？"
GRADE_LINES = [
    ("grade_S", "哇，满分级的海特洛活地图！你是不是住在街上的呀？", "excited"),
    ("grade_A", "很厉害嘛，资深异象街溜子就是不一样！", "excited"),
    ("grade_B", "不错不错，街头巡游熟客水平，再多逛两圈就能拿满啦！", "normal"),
    ("grade_C", "刚领证的新人吗？别灰心，多看招牌和罗盘准没错～", "normal"),
    ("grade_D", "哎呀，迷失在薄暮区啦？下次记得多点我拿提示哦！", "troll"),
]


def extract_nte_tuxun_lines(spots_json: Path) -> List[Dict[str, str]]:
    """Extract deduplicated YerMu assistant hint lines + troll taunt + grade lines."""
    raw = json.loads(spots_json.read_text(encoding="utf-8"))
    spots = raw.get("spots", []) if isinstance(raw, dict) else []

    items: List[Dict[str, str]] = [
        {"id": "troll_hint", "text": TROLL_HINT_TEXT, "ref_id": "troll"}
    ]
    for gid, gtext, gref in GRADE_LINES:
        items.append({"id": gid, "text": gtext, "ref_id": gref})

    for spot in spots:
        if not isinstance(spot, dict):
            continue
        spot_id = str(spot.get("id") or "").strip()
        if not spot_id:
            continue
        if (spot.get("difficulty") or "normal") == "troll":
            # All troll spots reuse the single shared troll_hint audio file!
            continue

        hints = spot.get("hints")
        clean_hints: List[str] = []
        if isinstance(hints, list):
            clean_hints = [str(h).strip() for h in hints if str(h).strip()][:2]
        if not clean_hints:
            fallback = str(spot.get("hint") or "").strip()
            if fallback:
                clean_hints = [fallback]

        for h_idx, text in enumerate(clean_hints, start=1):
            items.append(
                {
                    "id": f"{spot_id}_hint{h_idx}",
                    "text": text,
                    "ref_id": "normal",
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="一键扫描 nte-tuxun/data/spots.json 并批量生成曳尔沐小助手语音包"
    )
    parser.add_argument(
        "--spots-json",
        default=str(DEFAULT_SPOTS_JSON),
        help="nte-tuxun 的 spots.json 路径",
    )
    parser.add_argument("--speaker", default="yermu", help="声源 ID（默认 yermu）")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data" / "exports" / "nte_tuxun_yermu"),
        help="语音包导出目录（可直接复制到 nte-tuxun/assets/audio/yermu/）",
    )
    parser.add_argument("--format", default="opus", choices=["opus", "mp3", "wav"])
    parser.add_argument("--dry-run", action="store_true", help="只导出台词清单预览，不调用 TTS")
    parser.add_argument("--no-resume", action="store_true", help="强制重合成已有文件")
    args = parser.parse_args()

    items = extract_nte_tuxun_lines(Path(args.spots_json))
    print(f"从 {args.spots_json} 共提取 {len(items)} 条曳尔沐语音台词（整人题已自动去重复用）。")
    manifest = run_batch_synthesis(
        items=items,
        speaker_id=args.speaker,
        out_dir=Path(args.out_dir),
        output_format=args.format,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(f"✅ 语音包处理完成！清单文件: {manifest}")


if __name__ == "__main__":
    main()
