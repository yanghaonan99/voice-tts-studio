from __future__ import annotations

import json
from pathlib import Path

from core.config import load_settings
from scripts.batch_tts import run_batch_synthesis
from scripts.export_nte_tuxun_pack import DEFAULT_SPOTS_JSON, extract_nte_tuxun_lines


def test_extract_nte_tuxun_lines_and_batch_resume(tmp_path: Path) -> None:
    if DEFAULT_SPOTS_JSON.exists():
        items = extract_nte_tuxun_lines(DEFAULT_SPOTS_JSON)
        assert len(items) > 20
        assert items[0]["id"] == "troll_hint"
        assert items[0]["ref_id"] == "troll"
        sample_items = items[:3]
    else:
        sample_items = [
            {"id": "troll_hint", "text": "我在整你还想要提示？", "ref_id": "troll"},
            {"id": "spot_01_hint1", "text": "留意远处雪山和薄暮区招牌！", "ref_id": "normal"},
        ]

    cfg = load_settings(data_dir=tmp_path / "data")
    cfg.worker_mode = "mock"
    out_dir = tmp_path / "exported_pack"

    # Dry run creates manifest without audio files
    manifest_path = run_batch_synthesis(
        items=sample_items,
        speaker_id="yermu",
        out_dir=out_dir,
        output_format="opus",
        dry_run=True,
        settings=cfg,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["count"] == len(sample_items)
    assert not (out_dir / f"{sample_items[0]['id']}.opus").exists()

    # Real synthesis in Mock mode
    run_batch_synthesis(
        items=sample_items,
        speaker_id="yermu",
        out_dir=out_dir,
        output_format="opus",
        dry_run=False,
        resume=True,
        settings=cfg,
    )
    first_file = out_dir / f"{sample_items[0]['id']}.opus"
    assert first_file.exists() and first_file.stat().st_size > 100
    mtime_before = first_file.stat().st_mtime

    # Resume skips existing files without regenerating
    run_batch_synthesis(
        items=sample_items,
        speaker_id="yermu",
        out_dir=out_dir,
        output_format="opus",
        dry_run=False,
        resume=True,
        settings=cfg,
    )
    assert first_file.stat().st_mtime == mtime_before
