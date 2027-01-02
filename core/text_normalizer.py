from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List


DEFAULT_PRONUNCIATION_DICT: Dict[str, str] = {
    "薄暮区": "博暮区",
    "薄暮": "博暮",
    "360°": "三百六十度",
    "4K": "四K",
    "E.T.D": "E T D",
    "NTE": "异环",
    "AI": "A I",
    "Q版": "Q 版",
    "PK": "P K",
    "UID": "U I D",
    "0/2": "零杠二",
    "1/2": "一杠二",
    "2/2": "二杠二",
}

_STRONG_SPLIT_RE = re.compile(r"([。！？!?…]+)")
_WEAK_SPLIT_RE = re.compile(r"([，,、；;：:])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_TERMINAL_PUNCT = set("。！？!?…～~，,；;")
_CLAUSE_END_PUNCT = set("，,、；;：:")
_SPOKEN_UNIT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]|[A-Za-z0-9]+")


def ensure_terminal_punctuation(sentence: str) -> str:
    """Ensure every sentence ends with punctuation so GPT-SoVITS does not emit early EOS."""
    s = sentence.strip()
    if not s:
        return s
    if s[-1] not in _TERMINAL_PUNCT:
        return s + "。"
    return s


def count_spoken_units(text: str) -> int:
    """Count CJK/Kana characters and alphanumeric words for truncation detection."""
    return len(_SPOKEN_UNIT_RE.findall(text))


def load_pronunciation_dict(dict_path: Path) -> Dict[str, str]:
    if not dict_path.exists():
        return dict(DEFAULT_PRONUNCIATION_DICT)
    try:
        raw = json.loads(dict_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                str(k).strip(): str(v).strip()
                for k, v in raw.items()
                if str(k).strip()
            }
    except Exception:
        pass
    return dict(DEFAULT_PRONUNCIATION_DICT)


def save_pronunciation_dict(dict_path: Path, entries: Dict[str, str]) -> Dict[str, str]:
    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in entries.items()
        if str(k).strip()
    }
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cleaned


def normalize_text(text: str, pron_dict: Dict[str, str]) -> str:
    """Clean whitespace/markup and apply longest-first pronunciation dictionary replacements."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Strip markdown bold/code wrappers if user pasted from docs
    cleaned = re.sub(r"[`*_]{1,3}", "", cleaned)
    # Collapse excess spaces per line
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in cleaned.split("\n")]
    cleaned = "\n".join(ln for ln in lines if ln)

    if pron_dict:
        # Longest keys first so e.g. '薄暮区' is applied before '薄暮'
        for src in sorted(pron_dict.keys(), key=len, reverse=True):
            dst = pron_dict[src]
            if src and src in cleaned:
                cleaned = cleaned.replace(src, dst)
    return cleaned


def compute_segment_pauses(sentences: List[str], sentence_pause_ms: int) -> List[int]:
    """Compute per-gap pause durations: shorter natural breath after commas, full pause after periods."""
    if len(sentences) <= 1:
        return []
    if sentence_pause_ms <= 0:
        return [0] * (len(sentences) - 1)
    clause_pause = max(60, min(140, int(round(sentence_pause_ms * 0.42))))
    pauses: List[int] = []
    for seg in sentences[:-1]:
        s = seg.strip()
        if s and s[-1] in _CLAUSE_END_PUNCT:
            pauses.append(clause_pause)
        else:
            pauses.append(sentence_pause_ms)
    return pauses


def _split_long_clause(
    clause: str,
    max_chars: int,
    split_clauses: bool = True,
    min_clause_units: int = 2,
) -> List[str]:
    tokens = _WEAK_SPLIT_RE.split(clause)
    pieces: List[str] = []
    i = 0
    while i < len(tokens):
        part = tokens[i]
        punct = tokens[i + 1] if (i + 1) < len(tokens) else ""
        combined = (part + punct).strip()
        if combined:
            pieces.append(combined)
        i += 2

    if not pieces:
        return []

    # Merge tiny 1-unit fragments (e.g. "哇，" / "喂，") with neighbor so GPT-SoVITS never gets micro-clips
    merged_pieces: List[str] = []
    pending_prefix = ""
    for piece in pieces:
        candidate = pending_prefix + piece
        if count_spoken_units(candidate) < min_clause_units:
            pending_prefix = candidate
            continue
        merged_pieces.append(candidate)
        pending_prefix = ""
    if pending_prefix:
        if merged_pieces:
            merged_pieces[-1] += pending_prefix
        else:
            merged_pieces.append(pending_prefix)

    # Split at commas by default to prevent cross-lingual early EOS at mid-sentence commas
    if split_clauses and len(merged_pieces) > 1:
        chunks: List[str] = []
        for piece in merged_pieces:
            if len(piece) > max_chars:
                for start in range(0, len(piece), max_chars):
                    chunks.append(piece[start : start + max_chars])
            else:
                chunks.append(piece)
        return chunks

    if len(clause) <= max_chars:
        return [clause]

    chunks = []
    buf = ""
    for piece in merged_pieces:
        if len(piece) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            # Hard slice very long punctuation-free string safely
            for start in range(0, len(piece), max_chars):
                chunks.append(piece[start : start + max_chars])
            continue
        if buf and len(buf) + len(piece) > max_chars:
            chunks.append(buf)
            buf = piece
        else:
            buf += piece
    if buf:
        chunks.append(buf)
    return chunks


def split_sentences(
    text: str,
    max_chars: int = 48,
    split_clauses: bool = True,
) -> List[str]:
    """Split narration text into TTS-friendly clauses/sentences without losing punctuation."""
    if not text.strip():
        return []

    sentences: List[str] = []
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        tokens = _STRONG_SPLIT_RE.split(paragraph)
        i = 0
        while i < len(tokens):
            body = tokens[i].strip()
            punct = tokens[i + 1].strip() if (i + 1) < len(tokens) else ""
            unit = (body + punct).strip()
            if unit:
                for sub in _split_long_clause(unit, max_chars=max_chars, split_clauses=split_clauses):
                    cleaned_sub = ensure_terminal_punctuation(sub)
                    if cleaned_sub:
                        sentences.append(cleaned_sub)
            i += 2
    return sentences
