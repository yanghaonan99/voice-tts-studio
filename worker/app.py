from __future__ import annotations

import os
import secrets
import tempfile
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from core.schemas import SpeakerInfo, WorkerHealth, WorkerJobStatus
from worker.gptsovits_bridge import GPTSoVITSBridge
from worker.job_manager import AsyncTTSJobManager
from worker.speaker_registry import SpeakerRegistry


class WorkerTTSJobPayload(BaseModel):
    speaker_id: str
    ref_id: Optional[str] = None
    text: str = Field(min_length=1, max_length=2000)
    text_lang: str = "zh"
    speed_factor: float = 1.0
    top_k: int = 10
    top_p: float = 1.0
    temperature: float = 1.0


def _detect_gpu_name() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
        return "CPU (CUDA unavailable)"
    except Exception:
        return "CPU (torch not installed)"


def create_worker_app(
    token: Optional[str] = None,
    registry: Optional[SpeakerRegistry] = None,
    bridge: Optional[GPTSoVITSBridge] = None,
    work_dir: Optional[Path] = None,
    result_ttl_sec: int = 600,
) -> FastAPI:
    expected_token = token if token is not None else os.environ.get("WORKER_TOKEN", "")
    if not expected_token:
        expected_token = secrets.token_urlsafe(24)

    speakers_root = Path(
        os.environ.get("SPEAKERS_DIR", "/content/drive/MyDrive/voice_tts_studio/speakers")
    )
    reg = registry or SpeakerRegistry(speakers_dir=speakers_root)
    br = bridge or GPTSoVITSBridge(
        api_base=os.environ.get("GPTSOVITS_API_BASE", "http://127.0.0.1:9880")
    )
    out_dir = Path(work_dir or Path(tempfile.gettempdir()) / "voice_tts_worker_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = AsyncTTSJobManager(result_ttl_sec=result_ttl_sec)

    app = FastAPI(title="Voice TTS Studio GPU Worker", version="0.1.0")
    app.state.job_manager = jobs
    app.state.worker_token = expected_token

    def verify_token(authorization: Optional[str] = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="缺少 Bearer Token")
        provided = authorization[len("Bearer ") :].strip()
        if not secrets.compare_digest(provided, expected_token):
            raise HTTPException(status_code=403, detail="Worker Token 校验失败")

    @app.get("/health", response_model=WorkerHealth)
    def health() -> WorkerHealth:
        return WorkerHealth(
            status="ok",
            mode="remote",
            gpu=_detect_gpu_name(),
            gptsovits_ready=br.is_ready(),
            queue_size=jobs.queue_size(),
            speakers=reg.list_speakers(),
        )

    @app.get(
        "/api/v1/speakers",
        response_model=List[SpeakerInfo],
        dependencies=[Depends(verify_token)],
    )
    def list_speakers() -> List[SpeakerInfo]:
        return reg.list_speakers()

    @app.post(
        "/api/v1/jobs/tts",
        status_code=202,
        response_model=WorkerJobStatus,
        dependencies=[Depends(verify_token)],
    )
    def submit_tts(payload: WorkerTTSJobPayload) -> WorkerJobStatus:
        out_wav = out_dir / f"synth_{uuid.uuid4().hex[:10]}.wav"

        def run_job() -> Path:
            assets = reg.resolve_and_cache(payload.speaker_id, payload.ref_id)
            return br.synthesize(
                assets=assets,
                text=payload.text,
                output_wav=out_wav,
                text_lang=payload.text_lang,
                speed_factor=payload.speed_factor,
                top_k=payload.top_k,
                top_p=payload.top_p,
                temperature=payload.temperature,
            )

        return jobs.submit(run_job)

    @app.get(
        "/api/v1/jobs/{job_id}",
        response_model=WorkerJobStatus,
        dependencies=[Depends(verify_token)],
    )
    def get_job(job_id: str) -> WorkerJobStatus:
        st = jobs.get_status(job_id)
        if not st:
            raise HTTPException(status_code=404, detail="任务不存在或已过期")
        return st

    @app.get(
        "/api/v1/jobs/{job_id}/result",
        dependencies=[Depends(verify_token)],
    )
    def get_result(
        job_id: str,
        consume: bool = Query(default=True),
    ) -> FileResponse:
        path = jobs.get_result_path(job_id)
        if not path:
            raise HTTPException(status_code=404, detail="结果尚未就绪或已被清理")
        bg = BackgroundTask(jobs.remove_result, job_id) if consume else None
        return FileResponse(
            path=str(path),
            media_type="audio/wav",
            filename=path.name,
            background=bg,
        )

    return app


app = create_worker_app()
