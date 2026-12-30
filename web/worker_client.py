from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import httpx

from core.audio_post import synthesize_mock_tone_wav
from core.config import AppSettings
from core.schemas import EmotionRef, SpeakerInfo, WorkerHealth


class TTSWorkerClientError(RuntimeError):
    """Raised when communicating with the remote Colab TTS worker fails."""


MOCK_SPEAKERS: List[SpeakerInfo] = [
    SpeakerInfo(
        speaker_id="elyms",
        display_name="曳尔沐（Mock 演示声源）",
        has_gpt_weights=True,
        has_sovits_weights=True,
        default_ref_id="normal",
        refs=[
            EmotionRef(
                ref_id="normal",
                label="俏皮提示",
                audio_filename="normal.wav",
                prompt_text="转一圈看看四周的招牌和建筑轮廓吧！",
                prompt_lang="zh",
            ),
            EmotionRef(
                ref_id="troll",
                label="整人嘲讽",
                audio_filename="troll.wav",
                prompt_text="我在整你还想要提示？",
                prompt_lang="zh",
            ),
            EmotionRef(
                ref_id="excited",
                label="惊喜播报",
                audio_filename="excited.wav",
                prompt_text="哇，这里居然藏着这么显眼的地标！",
                prompt_lang="zh",
            ),
        ],
    )
]


class TTSWorkerClient:
    """Async HTTP client for Colab Pro GPT-SoVITS worker with Windows proxy fallback & retry."""

    def __init__(
        self,
        settings: AppSettings,
        poll_interval_sec: float = 0.8,
        job_timeout_sec: float = 300.0,
    ) -> None:
        self.settings = settings
        self.poll_interval_sec = poll_interval_sec
        self.job_timeout_sec = job_timeout_sec
        self._prefer_trust_env: Optional[bool] = None

    def _headers(self) -> dict:
        headers = {"X-Pinggy-No-Screen": "1"}
        if self.settings.worker_token:
            headers["Authorization"] = f"Bearer {self.settings.worker_token}"
        return headers

    def _ordered_trust_env(self) -> List[bool]:
        if self._prefer_trust_env is not None:
            return [self._prefer_trust_env, not self._prefer_trust_env]
        return [False, True]

    def _run_with_client(self, timeout: float, fn):
        last_exc: Optional[Exception] = None
        retryable = (
            httpx.ConnectError,
            httpx.ProxyError,
            httpx.ConnectTimeout,
            httpx.RemoteProtocolError,
            httpx.ReadError,
            httpx.WriteError,
        )
        attempts = self._ordered_trust_env() + [self._ordered_trust_env()[0]]
        for idx, trust_env in enumerate(attempts):
            try:
                with httpx.Client(timeout=timeout, trust_env=trust_env) as client:
                    result = fn(client)
                self._prefer_trust_env = trust_env
                return result
            except retryable as exc:
                last_exc = exc
                if idx < len(attempts) - 1:
                    time.sleep(0.5)
                continue
            except httpx.HTTPError as exc:
                raise TTSWorkerClientError(f"请求 Colab TTS Worker 异常: {exc}") from exc
        raise TTSWorkerClientError(
            f"连接 Colab TTS Worker 时网络中断或隧道断开（请确认 Colab 正在运行并重试）: {last_exc}"
        ) from last_exc

    def health(self) -> WorkerHealth:
        if self.settings.worker_mode == "mock":
            return WorkerHealth(
                status="ok",
                mode="mock",
                gpu="Local Mock（无 GPU 联调模式，输出占位提示音）",
                gptsovits_ready=True,
                queue_size=0,
                speakers=MOCK_SPEAKERS,
                detail="可在顶部粘贴 Colab Pro 临时链接随时切换为真实 GPT-SoVITS GPU 算力。",
            )

        if not self.settings.worker_url:
            return WorkerHealth(
                status="unconfigured",
                mode="remote",
                gpu="未连接",
                gptsovits_ready=False,
                queue_size=0,
                speakers=[],
                detail="请运行 notebooks/03_colab_tts_worker.ipynb 并将临时 HTTPS 地址粘贴到此处。",
            )

        try:
            def _check(client: httpx.Client) -> dict:
                resp = client.get(f"{self.settings.worker_url}/health")
                resp.raise_for_status()
                return resp.json()

            data = self._run_with_client(15.0, _check)
            return WorkerHealth(**data)
        except Exception as exc:
            return WorkerHealth(
                status="unreachable",
                mode="remote",
                gpu="连接失败",
                gptsovits_ready=False,
                queue_size=0,
                speakers=[],
                detail=f"无法连接 Colab TTS Worker ({self.settings.worker_url}): {exc}",
            )

    def synthesize_sentence(
        self,
        speaker_id: str,
        ref_id: Optional[str],
        text: str,
        output_wav: Path,
        text_lang: str = "zh",
        speed_factor: float = 1.0,
        top_k: int = 10,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> Path:
        if self.settings.worker_mode == "mock":
            return synthesize_mock_tone_wav(text, output_wav)

        if not self.settings.worker_url:
            raise TTSWorkerClientError("Remote 模式下尚未配置 WORKER_URL。")

        payload = {
            "speaker_id": speaker_id,
            "ref_id": ref_id,
            "text": text,
            "text_lang": text_lang,
            "speed_factor": speed_factor,
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
        }

        def _submit(client: httpx.Client) -> str:
            resp = client.post(
                f"{self.settings.worker_url}/api/v1/jobs/tts",
                headers=self._headers(),
                json=payload,
            )
            self._raise_for_error(resp, "提交 TTS 合成任务失败")
            return resp.json()["job_id"]

        job_id = self._run_with_client(30.0, _submit)
        self._poll_and_download(job_id, output_wav)
        return output_wav

    def _poll_and_download(self, job_id: str, dest_wav: Path) -> None:
        deadline = time.time() + self.job_timeout_sec
        trust_env = self._prefer_trust_env if self._prefer_trust_env is not None else False
        net_errors = 0
        with httpx.Client(timeout=30.0, trust_env=trust_env) as client:
            while time.time() < deadline:
                try:
                    resp = client.get(
                        f"{self.settings.worker_url}/api/v1/jobs/{job_id}",
                        headers=self._headers(),
                    )
                    net_errors = 0
                except httpx.HTTPError as exc:
                    net_errors += 1
                    if net_errors >= 4:
                        raise TTSWorkerClientError(
                            f"轮询 Colab TTS 任务 ({job_id}) 多次网络中断: {exc}"
                        ) from exc
                    time.sleep(1.2)
                    continue

                self._raise_for_error(resp, "查询 TTS 任务状态失败")
                data = resp.json()
                status = data.get("status")
                if status == "completed":
                    break
                if status == "failed":
                    raise TTSWorkerClientError(
                        f"Colab TTS 合成失败: {data.get('error') or '未知错误'}"
                    )
                time.sleep(self.poll_interval_sec)
            else:
                raise TTSWorkerClientError(f"等待 TTS 任务 ({job_id}) 超时")

            try:
                with client.stream(
                    "GET",
                    f"{self.settings.worker_url}/api/v1/jobs/{job_id}/result",
                    params={"consume": "true"},
                    headers=self._headers(),
                    timeout=120.0,
                ) as stream_resp:
                    self._raise_for_error(stream_resp, "下载合成音频失败")
                    dest_wav.parent.mkdir(parents=True, exist_ok=True)
                    with dest_wav.open("wb") as out:
                        for chunk in stream_resp.iter_bytes():
                            out.write(chunk)
            except httpx.HTTPError as exc:
                raise TTSWorkerClientError(f"下载合成音频时网络中断: {exc}") from exc

    @staticmethod
    def _raise_for_error(resp: httpx.Response, prefix: str) -> None:
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise TTSWorkerClientError(f"{prefix} (HTTP {resp.status_code}): {detail}")
