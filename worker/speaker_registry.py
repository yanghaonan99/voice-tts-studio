from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from core.schemas import EmotionRef, SpeakerInfo

_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _infer_prompt_lang(text: str, fallback: str = "zh") -> str:
    if _KANA_RE.search(text or ""):
        return "ja"
    return fallback or "zh"


@dataclass
class ResolvedSpeakerAssets:
    info: SpeakerInfo
    gpt_path: Optional[Path]
    sovits_path: Optional[Path]
    ref: EmotionRef
    ref_audio_path: Path


def _latest_file(folder: Path, patterns: Tuple[str, ...]) -> Optional[Path]:
    if not folder.exists():
        return None
    matches: List[Path] = []
    for pat in patterns:
        matches.extend(folder.glob(pat))
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


class SpeakerRegistry:
    """Discovers reusable speaker profiles in Google Drive and caches assets on local SSD."""

    def __init__(
        self,
        speakers_dir: Path,
        local_cache_dir: Optional[Path] = None,
    ) -> None:
        self.speakers_dir = Path(speakers_dir)
        self.local_cache_dir = Path(
            local_cache_dir or Path(tempfile.gettempdir()) / "voice_tts_speaker_cache"
        )

    def _load_refs(self, refs_dir: Path) -> List[EmotionRef]:
        refs: List[EmotionRef] = []
        seen_files = set()
        manifest = refs_dir / "refs.json"
        if manifest.exists():
            try:
                raw = json.loads(manifest.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        ref = EmotionRef(**item)
                        if (refs_dir / ref.audio_filename).exists():
                            refs.append(ref)
                            seen_files.add(ref.audio_filename)
            except Exception:
                pass

        # Auto-discover any extra *.wav paired with *.txt dropped directly into refs/
        default_lang = refs[0].prompt_lang if refs else "zh"
        if refs_dir.exists():
            for wav in sorted(refs_dir.glob("*.wav")):
                if wav.name in seen_files:
                    continue
                txt_path = wav.with_suffix(".txt")
                prompt_text = (
                    txt_path.read_text(encoding="utf-8").strip()
                    if txt_path.exists()
                    else ""
                )
                refs.append(
                    EmotionRef(
                        ref_id=wav.stem,
                        label=wav.stem,
                        audio_filename=wav.name,
                        prompt_text=prompt_text,
                        prompt_lang=_infer_prompt_lang(prompt_text, fallback=default_lang),
                    )
                )
                seen_files.add(wav.name)
        return refs

    def list_speakers(self) -> List[SpeakerInfo]:
        results: List[SpeakerInfo] = []
        if not self.speakers_dir.exists():
            return results

        for child in sorted(self.speakers_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            speaker_id = child.name
            profile: dict = {}
            profile_path = child / "profile.json"
            if profile_path.exists():
                try:
                    profile = json.loads(profile_path.read_text(encoding="utf-8"))
                except Exception:
                    profile = {}

            weights_dir = child / "weights"
            refs_dir = child / "refs"
            gpt_file = _latest_file(weights_dir, ("*.ckpt",))
            sovits_file = _latest_file(weights_dir, ("*.pth",))
            refs = self._load_refs(refs_dir)

            # A speaker is usable once it has at least one clean reference audio
            # (supports both zero-shot baseline testing and fine-tuned weights!)
            if not refs:
                continue

            default_ref = str(profile.get("default_ref_id") or refs[0].ref_id)
            if not any(r.ref_id == default_ref for r in refs):
                default_ref = refs[0].ref_id

            results.append(
                SpeakerInfo(
                    speaker_id=speaker_id,
                    display_name=str(profile.get("display_name") or speaker_id),
                    has_gpt_weights=gpt_file is not None,
                    has_sovits_weights=sovits_file is not None,
                    default_ref_id=default_ref,
                    refs=refs,
                )
            )
        return results

    def _sync_to_cache(self, src: Path, dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (
            not dst.exists()
            or dst.stat().st_mtime < src.stat().st_mtime
            or dst.stat().st_size != src.stat().st_size
        ):
            shutil.copy2(src, dst)
        return dst

    def resolve_and_cache(
        self, speaker_id: str, ref_id: Optional[str] = None
    ) -> ResolvedSpeakerAssets:
        if "/" in speaker_id or "\\" in speaker_id or ".." in speaker_id:
            raise ValueError(f"非法的声源 ID: {speaker_id}")

        speakers = {s.speaker_id: s for s in self.list_speakers()}
        info = speakers.get(speaker_id)
        if not info:
            raise ValueError(f"未在 Google Drive 找到可用声源 '{speaker_id}'（请检查 refs/ 目录）")

        chosen_ref_id = ref_id or info.default_ref_id
        chosen_ref = next((r for r in info.refs if r.ref_id == chosen_ref_id), None)
        if not chosen_ref:
            chosen_ref = info.refs[0]

        src_dir = self.speakers_dir / speaker_id
        cache_dir = self.local_cache_dir / speaker_id

        gpt_src = _latest_file(src_dir / "weights", ("*.ckpt",))
        sovits_src = _latest_file(src_dir / "weights", ("*.pth",))
        ref_src = src_dir / "refs" / chosen_ref.audio_filename

        cached_gpt = (
            self._sync_to_cache(gpt_src, cache_dir / "weights" / gpt_src.name)
            if gpt_src
            else None
        )
        cached_sovits = (
            self._sync_to_cache(sovits_src, cache_dir / "weights" / sovits_src.name)
            if sovits_src
            else None
        )
        cached_ref = self._sync_to_cache(
            ref_src, cache_dir / "refs" / chosen_ref.audio_filename
        )

        return ResolvedSpeakerAssets(
            info=info,
            gpt_path=cached_gpt,
            sovits_path=cached_sovits,
            ref=chosen_ref,
            ref_audio_path=cached_ref,
        )
