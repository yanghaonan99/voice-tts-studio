from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class EmotionRef(BaseModel):
    ref_id: str
    label: str
    audio_filename: str
    prompt_text: str
    prompt_lang: str = "zh"


class SpeakerInfo(BaseModel):
    speaker_id: str
    display_name: str
    has_gpt_weights: bool = False
    has_sovits_weights: bool = False
    default_ref_id: Optional[str] = None
    refs: List[EmotionRef] = Field(default_factory=list)


class TTSRequest(BaseModel):
    speaker_id: str = Field(min_length=1, max_length=64)
    ref_id: Optional[str] = None
    text: str = Field(min_length=1, max_length=4000)
    text_lang: Literal["zh", "ja", "en", "all_zh", "all_ja", "auto"] = "zh"
    speed_factor: float = Field(default=1.0, ge=0.6, le=1.6)
    top_k: int = Field(default=15, ge=1, le=30)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    temperature: float = Field(default=1.0, ge=0.1, le=1.5)
    sentence_pause_ms: int = Field(default=280, ge=0, le=1500)
    output_format: Literal["wav", "mp3", "opus"] = "wav"
    normalize_loudness: bool = True
    apply_pronunciation_dict: bool = True


class TTSRecord(BaseModel):
    job_id: str
    speaker_id: str
    speaker_name: str
    ref_id: str
    raw_text: str
    normalized_text: str
    sentences_count: int
    audio_url: str
    output_format: Literal["wav", "mp3", "opus"]
    duration_sec: float
    worker_mode: Literal["mock", "remote"]
    created_at: str


class WorkerHealth(BaseModel):
    status: str
    mode: Literal["mock", "remote"]
    gpu: str
    gptsovits_ready: bool
    queue_size: int = 0
    speakers: List[SpeakerInfo] = Field(default_factory=list)
    detail: Optional[str] = None


class WorkerJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str = ""
    error: Optional[str] = None


class WorkerConfigUpdate(BaseModel):
    mode: Literal["mock", "remote"]
    url: str = ""
    token: str = ""


class PronunciationDictUpdate(BaseModel):
    entries: Dict[str, str]


class TextPreviewRequest(BaseModel):
    text: str = Field(default="", max_length=4000)
    apply_pronunciation_dict: bool = True
    max_chars_per_sentence: int = Field(default=48, ge=20, le=200)


class TextPreviewResponse(BaseModel):
    normalized_text: str
    sentences: List[str]
