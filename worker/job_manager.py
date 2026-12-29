from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional

from core.schemas import WorkerJobStatus


@dataclass
class _TTSJobRecord:
    job_id: str
    fn: Callable[[], Path]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stage: str = "排队等待 GPU"
    error: Optional[str] = None
    result_path: Optional[Path] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class AsyncTTSJobManager:
    """Single-GPU serial queue with automatic result TTL cleanup."""

    def __init__(self, result_ttl_sec: int = 600) -> None:
        self.result_ttl_sec = result_ttl_sec
        self._lock = threading.Lock()
        self._jobs: Dict[str, _TTSJobRecord] = {}
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="tts-gpu-worker", daemon=True
        )
        self._thread.start()

    def submit(self, fn: Callable[[], Path]) -> WorkerJobStatus:
        self.cleanup_expired()
        job_id = f"tts_{uuid.uuid4().hex[:10]}"
        rec = _TTSJobRecord(job_id=job_id, fn=fn)
        with self._lock:
            self._jobs[job_id] = rec
        self._queue.put(job_id)
        return self._to_status(rec)

    def get_status(self, job_id: str) -> Optional[WorkerJobStatus]:
        self.cleanup_expired()
        with self._lock:
            rec = self._jobs.get(job_id)
            return self._to_status(rec) if rec else None

    def get_result_path(self, job_id: str) -> Optional[Path]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec or rec.status != "completed" or not rec.result_path:
                return None
            if not rec.result_path.exists():
                return None
            return rec.result_path

    def remove_result(self, job_id: str) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            path = rec.result_path
            rec.result_path = None
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    def queue_size(self) -> int:
        with self._lock:
            return sum(
                1 for r in self._jobs.values() if r.status in ("queued", "running")
            )

    def cleanup_expired(self) -> None:
        now = time.time()
        to_delete: List[Path] = []
        with self._lock:
            expired = [
                jid
                for jid, rec in self._jobs.items()
                if rec.finished_at is not None and (now - rec.finished_at) > self.result_ttl_sec
            ]
            for jid in expired:
                rec = self._jobs.pop(jid)
                if rec.result_path:
                    to_delete.append(rec.result_path)
        for p in to_delete:
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def shutdown(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            if job_id is None:
                self._queue.task_done()
                break
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec:
                    rec.status = "running"
                    rec.stage = "正在运行 GPT-SoVITS 合成语音"
            if not rec:
                self._queue.task_done()
                continue
            try:
                out_path = rec.fn()
                with self._lock:
                    rec.result_path = out_path
                    rec.status = "completed"
                    rec.stage = "合成完成"
                    rec.finished_at = time.time()
            except Exception as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.stage = "合成失败"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
            finally:
                self._queue.task_done()

    @staticmethod
    def _to_status(rec: _TTSJobRecord) -> WorkerJobStatus:
        return WorkerJobStatus(
            job_id=rec.job_id,
            status=rec.status,
            stage=rec.stage,
            error=rec.error,
        )
