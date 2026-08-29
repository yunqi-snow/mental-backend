from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias


RuntimePath: TypeAlias = Path | str


def _read_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    database_path: RuntimePath
    feature_work_dir: Path
    video_upload_dir: Path
    external_model_endpoint: str | None
    external_model_token: str | None
    external_model_timeout_seconds: int
    model_result_callback_path: str
    live_url_template: str | None
    live_url_expires_seconds: int
    cors_allow_origins: tuple[str, ...]
    family_api_token: str
    internal_api_token: str

    @classmethod
    def load(cls) -> "Settings":
        base_dir = Path(__file__).resolve().parents[1]
        _read_env_file(base_dir / ".env")

        def path_from_env(name: str, default: str = "") -> Path | None:
            value = os.environ.get(name, default).strip()
            if not value:
                return None
            path = Path(value)
            return path if path.is_absolute() else (base_dir / path).resolve()

        def database_path_from_env() -> RuntimePath:
            value = os.environ.get("DATABASE_PATH", "./runtime/mental_module.sqlite3").strip()
            if value in {":memory:"} or value.startswith("file:"):
                return value
            path = Path(value)
            return path if path.is_absolute() else (base_dir / path).resolve()

        def optional_text(name: str) -> str | None:
            value = os.environ.get(name, "").strip()
            return value or None

        def text_tuple(name: str, default: str) -> tuple[str, ...]:
            value = os.environ.get(name, default).strip()
            return tuple(item.strip() for item in value.split(",") if item.strip())

        database_path = database_path_from_env()

        feature_work_dir = path_from_env("FEATURE_WORK_DIR", "./runtime/video_features")
        assert feature_work_dir is not None

        video_upload_dir = path_from_env("VIDEO_UPLOAD_DIR", "./runtime/uploads")
        assert video_upload_dir is not None

        return cls(
            base_dir=base_dir,
            database_path=database_path,
            feature_work_dir=feature_work_dir,
            video_upload_dir=video_upload_dir,
            external_model_endpoint=optional_text("EXTERNAL_MODEL_ENDPOINT"),
            external_model_token=optional_text("EXTERNAL_MODEL_TOKEN"),
            external_model_timeout_seconds=int(os.environ.get("EXTERNAL_MODEL_TIMEOUT_SECONDS", "30")),
            model_result_callback_path=os.environ.get(
                "MODEL_RESULT_CALLBACK_PATH",
                "/api/v1/internal/mental/model-results",
            ),
            live_url_template=optional_text("LIVE_URL_TEMPLATE"),
            live_url_expires_seconds=int(os.environ.get("LIVE_URL_EXPIRES_SECONDS", "1800")),
            cors_allow_origins=text_tuple("CORS_ALLOW_ORIGINS", "*"),
            family_api_token=os.environ.get("FAMILY_API_TOKEN", "dev-family-token"),
            internal_api_token=os.environ.get("INTERNAL_API_TOKEN", "dev-internal-token"),
        )


settings = Settings.load()
