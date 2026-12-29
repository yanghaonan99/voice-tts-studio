from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_settings


def main() -> None:
    cfg = load_settings()
    print("=" * 60)
    print("🎙️ Voice TTS Studio · 多声源文字配音工坊 (GPT-SoVITS v2Pro)")
    print(f"   本地访问地址 : http://{cfg.web_host}:{cfg.web_port}")
    print(f"   当前算力模式 : {cfg.worker_mode}")
    print("=" * 60)
    uvicorn.run("web.app:app", host=cfg.web_host, port=cfg.web_port, reload=False)


if __name__ == "__main__":
    main()
