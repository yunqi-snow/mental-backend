from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mental_backend.config import settings


def installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


payload = {
    "databasePath": str(settings.database_path),
    "videoUploadDir": str(settings.video_upload_dir),
    "featureWorkDir": str(settings.feature_work_dir),
    "externalModelConfigured": settings.external_model_endpoint is not None,
    "modelResultCallbackPath": settings.model_result_callback_path,
    "dependencies": {
        name: installed(name)
        for name in ["starlette", "pydantic", "uvicorn", "multipart", "yaml", "numpy", "cv2"]
    },
}

print(json.dumps(payload, ensure_ascii=False, indent=2))
