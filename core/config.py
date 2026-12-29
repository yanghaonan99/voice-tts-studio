from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_file(dotenv_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not dotenv_path.exists():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass
class AppSettings:
    project_root: Path
    data_dir: Path
    outputs_dir: Path
    exports_dir: Path
    tmp_dir: Path
    pronunciation_dict_path: Path
    runtime_config_path: Path
    worker_mode: str
    worker_url: str
    worker_token: str
    web_host: str
    web_port: int
    target_lufs: float
    ffmpeg_bin: Optional[str]

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.outputs_dir,
            self.exports_dir,
            self.tmp_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def save_runtime_worker_config(self, mode: str, url: str, token: str) -> None:
        self.worker_mode = mode
        self.worker_url = url.rstrip("/")
        self.worker_token = token
        self.ensure_dirs()
        payload = {
            "worker_mode": self.worker_mode,
            "worker_url": self.worker_url,
            "worker_token": self.worker_token,
        }
        self.runtime_config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_settings(
    project_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> AppSettings:
    root = (project_root or PROJECT_ROOT).resolve()
    env_file = _load_dotenv_file(root / ".env")

    def get_env(key: str, default: str = "") -> str:
        if key in os.environ:
            return os.environ[key]
        return env_file.get(key, default)

    resolved_data = (data_dir or (root / "data")).resolve()
    runtime_cfg_path = resolved_data / "runtime_config.json"

    worker_url = get_env("WORKER_URL", "").strip().rstrip("/")
    worker_token = get_env("WORKER_TOKEN", "").strip()
    default_mode = "remote" if worker_url else "mock"
    worker_mode = get_env("WORKER_MODE", default_mode).strip().lower() or default_mode

    if runtime_cfg_path.exists():
        try:
            saved = json.loads(runtime_cfg_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                worker_mode = str(saved.get("worker_mode", worker_mode)).lower()
                worker_url = str(saved.get("worker_url", worker_url)).rstrip("/")
                worker_token = str(saved.get("worker_token", worker_token))
        except Exception:
            pass

    if worker_mode not in ("mock", "remote"):
        worker_mode = "mock"

    settings = AppSettings(
        project_root=root,
        data_dir=resolved_data,
        outputs_dir=resolved_data / "outputs",
        exports_dir=resolved_data / "exports",
        tmp_dir=resolved_data / "tmp",
        pronunciation_dict_path=resolved_data / "pronunciation_dict.json",
        runtime_config_path=runtime_cfg_path,
        worker_mode=worker_mode,
        worker_url=worker_url,
        worker_token=worker_token,
        web_host=get_env("WEB_HOST", "127.0.0.1"),
        web_port=int(get_env("WEB_PORT", "8010")),
        target_lufs=float(get_env("TARGET_LUFS", "-16.0")),
        ffmpeg_bin=get_env("FFMPEG_BIN", "").strip() or None,
    )
    settings.ensure_dirs()
    return settings
