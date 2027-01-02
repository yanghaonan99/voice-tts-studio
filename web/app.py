from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.audio_post import (
    AudioPostError,
    concat_wavs_with_silence,
    finalize_audio,
    probe_duration_sec,
)
from core.config import AppSettings, load_settings
from core.history_store import HistoryStore, generate_job_id
from core.schemas import (
    PronunciationDictUpdate,
    TTSRecord,
    TTSRequest,
    TextPreviewRequest,
    TextPreviewResponse,
    WorkerConfigUpdate,
    WorkerHealth,
)
from core.text_normalizer import (
    compute_segment_pauses,
    count_spoken_units,
    load_pronunciation_dict,
    normalize_text,
    save_pronunciation_dict,
    split_sentences,
)
from web.worker_client import TTSWorkerClient, TTSWorkerClientError

MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
}


def create_web_app(
    settings: Optional[AppSettings] = None,
    worker_client: Optional[TTSWorkerClient] = None,
) -> FastAPI:
    cfg = settings or load_settings()
    cfg.ensure_dirs()
    store = HistoryStore(cfg.outputs_dir)
    client = worker_client or TTSWorkerClient(cfg)

    app = FastAPI(title="Voice TTS Studio · 多声源文字配音工坊", version="0.1.0")
    app.state.settings = cfg
    app.state.store = store
    app.state.worker_client = client

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(static_dir / "index.html"))

    # ---- Worker Connection ----

    @app.get("/api/worker/config")
    def get_worker_config() -> dict:
        health: WorkerHealth = client.health()
        return {
            "mode": cfg.worker_mode,
            "url": cfg.worker_url,
            "has_token": bool(cfg.worker_token),
            "health": health.model_dump(),
        }

    @app.post("/api/worker/config")
    def update_worker_config(body: WorkerConfigUpdate) -> dict:
        token = body.token if body.token != "" else cfg.worker_token
        cfg.save_runtime_worker_config(
            mode=body.mode,
            url=body.url.strip(),
            token=token.strip(),
        )
        health: WorkerHealth = client.health()
        return {
            "mode": cfg.worker_mode,
            "url": cfg.worker_url,
            "has_token": bool(cfg.worker_token),
            "health": health.model_dump(),
        }

    # ---- Pronunciation Dictionary & Text Preview ----

    @app.get("/api/pronunciation-dict")
    def get_pronunciation_dict() -> Dict[str, str]:
        return load_pronunciation_dict(cfg.pronunciation_dict_path)

    @app.put("/api/pronunciation-dict")
    def put_pronunciation_dict(body: PronunciationDictUpdate) -> Dict[str, str]:
        return save_pronunciation_dict(cfg.pronunciation_dict_path, body.entries)

    @app.post("/api/tts/preview-text", response_model=TextPreviewResponse)
    def preview_text(body: TextPreviewRequest) -> TextPreviewResponse:
        pron = load_pronunciation_dict(cfg.pronunciation_dict_path) if body.apply_pronunciation_dict else {}
        norm = normalize_text(body.text, pron)
        sents = split_sentences(norm, max_chars=body.max_chars_per_sentence)
        return TextPreviewResponse(normalized_text=norm, sentences=sents)

    # ---- TTS Generation ----

    @app.post("/api/tts/generate", response_model=TTSRecord)
    def generate_tts(body: TTSRequest) -> TTSRecord:
        pron = load_pronunciation_dict(cfg.pronunciation_dict_path) if body.apply_pronunciation_dict else {}
        norm_text = normalize_text(body.text, pron)
        sentences = split_sentences(norm_text, max_chars=48)
        if not sentences:
            raise HTTPException(status_code=400, detail="输入文本为空，请输入需要合成的台词或旁白。")

        job_id = generate_job_id("tts_")
        tmp_dir = cfg.tmp_dir / f"gen_{job_id}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_dir = store.record_dir(job_id)

        # Resolve display name nicely if available
        health = client.health()
        sp = next((s for s in health.speakers if s.speaker_id == body.speaker_id), None)
        speaker_name = sp.display_name if sp else body.speaker_id
        resolved_ref = body.ref_id or (sp.default_ref_id if sp and sp.default_ref_id else "default")

        try:
            seg_wavs: List[Path] = []
            for idx, sent in enumerate(sentences):
                seg_path = tmp_dir / f"seg_{idx:04d}.wav"
                units = count_spoken_units(sent)
                min_expected_sec = (
                    max(0.50, (units * 0.115) / max(body.speed_factor, 0.6))
                    if (cfg.worker_mode == "remote" and units >= 4)
                    else 0.0
                )
                max_attempts = 3 if min_expected_sec > 0 else 1
                best_wav: Optional[Path] = None
                best_dur = -1.0

                for attempt in range(max_attempts):
                    cand_path = tmp_dir / f"seg_{idx:04d}_try{attempt}.wav"
                    client.synthesize_sentence(
                        speaker_id=body.speaker_id,
                        ref_id=body.ref_id,
                        text=sent,
                        output_wav=cand_path,
                        text_lang=body.text_lang,
                        speed_factor=body.speed_factor,
                        top_k=body.top_k,
                        top_p=body.top_p,
                        temperature=body.temperature,
                    )
                    cand_dur = probe_duration_sec(cand_path, ffmpeg_bin=cfg.ffmpeg_bin)
                    if cand_dur > best_dur:
                        best_dur = cand_dur
                        best_wav = cand_path
                    if cand_dur >= min_expected_sec:
                        break

                assert best_wav is not None
                shutil.copy2(best_wav, seg_path)
                seg_wavs.append(seg_path)

            merged_wav = tmp_dir / "merged.wav"
            concat_wavs_with_silence(
                seg_wavs,
                merged_wav,
                pause_ms=body.sentence_pause_ms,
                pauses_ms=compute_segment_pauses(sentences, body.sentence_pause_ms),
                ffmpeg_bin=cfg.ffmpeg_bin,
            )

            out_dir.mkdir(parents=True, exist_ok=True)
            final_audio = out_dir / f"audio.{body.output_format}"
            finalize_audio(
                merged_wav,
                final_audio,
                output_format=body.output_format,
                normalize_loudness=body.normalize_loudness,
                target_lufs=cfg.target_lufs,
                ffmpeg_bin=cfg.ffmpeg_bin,
            )
            dur = probe_duration_sec(final_audio, ffmpeg_bin=cfg.ffmpeg_bin)

            record = TTSRecord(
                job_id=job_id,
                speaker_id=body.speaker_id,
                speaker_name=speaker_name,
                ref_id=resolved_ref,
                raw_text=body.text.strip(),
                normalized_text=norm_text,
                sentences_count=len(sentences),
                audio_url=f"/api/outputs/{job_id}/audio",
                output_format=body.output_format,
                duration_sec=dur,
                worker_mode=cfg.worker_mode,  # type: ignore[arg-type]
                created_at=datetime.now().isoformat(timespec="seconds"),
            )
            store.save_record(record)
            return record
        except (TTSWorkerClientError, AudioPostError) as exc:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ---- Outputs History ----

    @app.get("/api/outputs", response_model=List[TTSRecord])
    def list_outputs(speaker_id: Optional[str] = Query(default=None)) -> List[TTSRecord]:
        return store.list_records(speaker_id=speaker_id)

    @app.delete("/api/outputs/{job_id}")
    def delete_output(job_id: str) -> dict:
        try:
            ok = store.delete_record(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="配音记录不存在")
        return {"deleted": True, "job_id": job_id}

    @app.get("/api/outputs/{job_id}/audio")
    def get_output_audio(job_id: str) -> FileResponse:
        try:
            rec = store.get_record(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rec:
            raise HTTPException(status_code=404, detail="配音记录不存在")
        audio_path = store.record_dir(job_id) / f"audio.{rec.output_format}"
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="音频文件不存在")
        return FileResponse(
            path=str(audio_path),
            media_type=MEDIA_TYPES.get(rec.output_format, "application/octet-stream"),
            filename=f"{rec.speaker_id}_{rec.job_id}.{rec.output_format}",
        )

    return app


app = create_web_app()
