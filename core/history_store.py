from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from core.schemas import TTSRecord

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def validate_safe_id(value: str, label: str = "id") -> str:
    if not SAFE_ID_RE.match(value):
        raise ValueError(f"非法的 {label}: {value}")
    return value


def generate_job_id(prefix: str = "tts_") -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}{stamp}_{uuid.uuid4().hex[:6]}"


class HistoryStore:
    """Persists synthesized TTS outputs and metadata locally."""

    def __init__(self, outputs_dir: Path) -> None:
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def record_dir(self, job_id: str) -> Path:
        validate_safe_id(job_id, "job_id")
        return self.outputs_dir / job_id

    def save_record(self, record: TTSRecord) -> Path:
        rdir = self.record_dir(record.job_id)
        rdir.mkdir(parents=True, exist_ok=True)
        meta_path = rdir / "meta.json"
        meta_path.write_text(
            json.dumps(record.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return meta_path

    def get_record(self, job_id: str) -> Optional[TTSRecord]:
        meta_path = self.record_dir(job_id) / "meta.json"
        if not meta_path.exists():
            return None
        return TTSRecord(**json.loads(meta_path.read_text(encoding="utf-8")))

    def list_records(self, speaker_id: Optional[str] = None) -> List[TTSRecord]:
        items: List[TTSRecord] = []
        if not self.outputs_dir.exists():
            return items
        for child in self.outputs_dir.iterdir():
            if not child.is_dir():
                continue
            meta_path = child / "meta.json"
            if not meta_path.exists():
                continue
            try:
                rec = TTSRecord(**json.loads(meta_path.read_text(encoding="utf-8")))
                if speaker_id and rec.speaker_id != speaker_id:
                    continue
                items.append(rec)
            except Exception:
                continue
        items.sort(key=lambda r: r.created_at, reverse=True)
        return items

    def delete_record(self, job_id: str) -> bool:
        rdir = self.record_dir(job_id)
        if not rdir.exists():
            return False
        shutil.rmtree(rdir)
        return True
