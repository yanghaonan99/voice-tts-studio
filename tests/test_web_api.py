from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from core.config import load_settings
from web.app import create_web_app


def test_web_studio_pronunciation_preview_and_tts_generation(tmp_path: Path) -> None:
    cfg = load_settings(data_dir=tmp_path / "data")
    cfg.worker_mode = "mock"
    app = create_web_app(settings=cfg)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/worker/config").json()["mode"] == "mock"

    # Update pronunciation dict
    put_resp = client.put(
        "/api/pronunciation-dict",
        json={"entries": {"薄暮区": "博暮区", "360°": "三百六十度"}},
    )
    assert put_resp.status_code == 200

    # Preview text normalization + sentence split
    prev = client.post(
        "/api/tts/preview-text",
        json={"text": "海特洛市薄暮区360°全景！第二句测试。"},
    ).json()
    assert "博暮区" in prev["normalized_text"]
    assert len(prev["sentences"]) == 2

    # Generate multi-sentence Opus audio with loudnorm
    gen = client.post(
        "/api/tts/generate",
        json={
            "speaker_id": "yermu",
            "ref_id": "troll",
            "text": "我在整你还想要提示？海特洛市薄暮区可不好找哦！",
            "output_format": "opus",
            "normalize_loudness": True,
        },
    )
    assert gen.status_code == 200, gen.text
    rec = gen.json()
    assert rec["sentences_count"] == 2
    assert rec["output_format"] == "opus"
    assert rec["duration_sec"] > 0.5
    assert client.get(rec["audio_url"]).status_code == 200
    assert list(cfg.tmp_dir.iterdir()) == []

    # History list & delete
    assert len(client.get("/api/outputs").json()) == 1
    assert client.delete(f"/api/outputs/{rec['job_id']}").status_code == 200
    assert client.get("/api/outputs").json() == []
