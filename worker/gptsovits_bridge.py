from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx

from worker.speaker_registry import ResolvedSpeakerAssets


class GPTSoVITSBridgeError(RuntimeError):
    """Raised when the local GPT-SoVITS api_v2.py backend returns an error."""


class GPTSoVITSBridge:
    """HTTP bridge talking to local GPT-SoVITS api_v2.py (default 127.0.0.1:9880)."""

    def __init__(self, api_base: str = "http://127.0.0.1:9880") -> None:
        self.api_base = api_base.rstrip("/")
        self._active_gpt: Optional[str] = None
        self._active_sovits: Optional[str] = None

    def is_ready(self) -> bool:
        try:
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                resp = client.get(f"{self.api_base}/")
                # api_v2.py returns 404 on "/" when alive; any HTTP response proves server is up
                return resp.status_code < 500
        except Exception:
            return False

    def _ensure_weights(self, assets: ResolvedSpeakerAssets) -> None:
        with httpx.Client(timeout=120.0, trust_env=False) as client:
            if assets.gpt_path:
                gpt_str = str(assets.gpt_path)
                if self._active_gpt != gpt_str:
                    resp = client.get(
                        f"{self.api_base}/set_gpt_weights",
                        params={"weights_path": gpt_str},
                    )
                    if resp.status_code >= 400:
                        raise GPTSoVITSBridgeError(
                            f"切换 GPT 权重失败 ({resp.status_code}): {resp.text}"
                        )
                    self._active_gpt = gpt_str

            if assets.sovits_path:
                sovits_str = str(assets.sovits_path)
                if self._active_sovits != sovits_str:
                    resp = client.get(
                        f"{self.api_base}/set_sovits_weights",
                        params={"weights_path": sovits_str},
                    )
                    if resp.status_code >= 400:
                        raise GPTSoVITSBridgeError(
                            f"切换 SoVITS 权重失败 ({resp.status_code}): {resp.text}"
                        )
                    self._active_sovits = sovits_str

    def synthesize(
        self,
        assets: ResolvedSpeakerAssets,
        text: str,
        output_wav: Path,
        text_lang: str = "zh",
        speed_factor: float = 1.0,
        top_k: int = 15,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> Path:
        self._ensure_weights(assets)

        payload = {
            "text": text,
            "text_lang": text_lang,
            "ref_audio_path": str(assets.ref_audio_path),
            "prompt_text": assets.ref.prompt_text,
            "prompt_lang": assets.ref.prompt_lang or "zh",
            "top_k": top_k,
            "top_p": top_p,
            "temperature": temperature,
            "text_split_method": "cut0",
            "batch_size": 1,
            "speed_factor": speed_factor,
            "fragment_interval": 0.3,
            "seed": -1,
            "parallel_infer": False,
            "repetition_penalty": 1.35,
            "media_type": "wav",
            "streaming_mode": False,
        }

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=180.0, trust_env=False) as client:
            resp = client.post(f"{self.api_base}/tts", json=payload)
            if resp.status_code >= 400:
                raise GPTSoVITSBridgeError(
                    f"GPT-SoVITS 合成失败 (HTTP {resp.status_code}): {resp.text[:400]}"
                )
            output_wav.write_bytes(resp.content)
        return output_wav
