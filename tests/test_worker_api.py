from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from core.audio_post import synthesize_mock_tone_wav
from worker.app import create_worker_app
from worker.speaker_registry import ResolvedSpeakerAssets, SpeakerRegistry


class _StubBridge:
    def __init__(self) -> None:
        self.last_speaker = ""
        self.last_ref = ""

    def is_ready(self) -> bool:
        return True

    def synthesize(self, assets: ResolvedSpeakerAssets, text: str, output_wav: Path, **kwargs) -> Path:
        self.last_speaker = assets.info.speaker_id
        self.last_ref = assets.ref.ref_id
        return synthesize_mock_tone_wav(text, output_wav)


def _setup_fake_speaker(root: Path) -> None:
    sp = root / "elyms"
    (sp / "weights").mkdir(parents=True)
    (sp / "refs").mkdir(parents=True)
    (sp / "weights" / "elyms-e12.ckpt").write_bytes(b"fake_gpt")
    (sp / "weights" / "elyms_e8.pth").write_bytes(b"fake_sovits")
    (sp / "refs" / "normal.wav").write_bytes(b"RIFF_REF_NORMAL")
    (sp / "refs" / "troll.wav").write_bytes(b"RIFF_REF_TROLL")
    (sp / "refs" / "refs.json").write_text(
        json.dumps(
            [
                {
                    "ref_id": "normal",
                    "label": "俏皮日常",
                    "audio_filename": "normal.wav",
                    "prompt_text": "看看周围的招牌吧！",
                    "prompt_lang": "zh",
                },
                {
                    "ref_id": "troll",
                    "label": "嫌弃嘲讽",
                    "audio_filename": "troll.wav",
                    "prompt_text": "我在整你还想要提示？",
                    "prompt_lang": "zh",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (sp / "profile.json").write_text(
        json.dumps({"speaker_id": "elyms", "display_name": "曳尔沐", "default_ref_id": "normal"}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_speaker_registry_and_worker_async_tts(tmp_path: Path) -> None:
    speakers_root = tmp_path / "drive_speakers"
    cache_root = tmp_path / "local_ssd_cache"
    _setup_fake_speaker(speakers_root)

    reg = SpeakerRegistry(speakers_dir=speakers_root, local_cache_dir=cache_root)
    speakers = reg.list_speakers()
    assert len(speakers) == 1
    assert speakers[0].display_name == "曳尔沐"
    assert speakers[0].has_gpt_weights and speakers[0].has_sovits_weights
    assert len(speakers[0].refs) == 2

    bridge = _StubBridge()
    app = create_worker_app(
        token="tts-secret",
        registry=reg,
        bridge=bridge,  # type: ignore[arg-type]
        work_dir=tmp_path / "worker_out",
    )
    client = TestClient(app)
    headers = {"Authorization": "Bearer tts-secret"}

    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/speakers").status_code == 401
    assert client.get("/api/v1/speakers", headers={"Authorization": "Bearer nope"}).status_code == 403
    assert client.get("/api/v1/speakers", headers=headers).status_code == 200

    submit = client.post(
        "/api/v1/jobs/tts",
        headers=headers,
        json={"speaker_id": "elyms", "ref_id": "troll", "text": "我在整你还想要提示？"},
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    status = None
    for _ in range(50):
        st = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
        if st["status"] in ("completed", "failed"):
            status = st
            break
        time.sleep(0.05)
    assert status is not None and status["status"] == "completed"
    assert bridge.last_speaker == "elyms" and bridge.last_ref == "troll"

    audio = client.get(f"/api/v1/jobs/{job_id}/result?consume=true", headers=headers)
    assert audio.status_code == 200 and len(audio.content) > 100
    assert client.get(f"/api/v1/jobs/{job_id}/result", headers=headers).status_code == 404
    app.state.job_manager.shutdown()
