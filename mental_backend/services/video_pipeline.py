from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import settings
from ..schemas import VideoQualityReport


class PipelineUnavailable(RuntimeError):
    pass


@dataclass
class ModelPrediction:
    depressed: bool
    depression_probability: float
    windows_scored: int
    feature_root: Path | None = None
    model_version: str | None = None


@dataclass
class ModelSubmission:
    status: str
    message: str
    prediction: ModelPrediction | None = None


class ExternalModelGateway:
    """Runtime adapter for a separately deployed mental-health model service."""

    def __init__(self) -> None:
        self.endpoint = settings.external_model_endpoint
        self.token = settings.external_model_token
        self.timeout = settings.external_model_timeout_seconds
        self.callback_path = settings.model_result_callback_path

    def submit_video(
        self,
        *,
        analysis_id: str,
        elder_id: str,
        video_path: Path,
        place: str | None,
        event_time: str,
        video_quality: VideoQualityReport,
    ) -> ModelSubmission:
        if not self.endpoint:
            return ModelSubmission(
                status="pending_model",
                message=(
                    "外部模型服务端点未配置。视频已保存，等待模型服务通过 "
                    f"{self.callback_path} 回填 depressionProbability。"
                ),
            )

        payload = {
            "analysisId": analysis_id,
            "elderId": elder_id,
            "videoPath": str(video_path.resolve()),
            "place": place,
            "eventTime": event_time,
            "callbackPath": self.callback_path,
            "videoQuality": video_quality.model_dump(mode="json"),
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw_body = response.read().decode("utf-8").strip()
                data = json.loads(raw_body) if raw_body else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise PipelineUnavailable(f"外部模型服务返回 HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise PipelineUnavailable(f"无法连接外部模型服务: {exc.reason}") from exc
        except TimeoutError as exc:
            raise PipelineUnavailable(f"外部模型服务调用超过 {self.timeout} 秒") from exc
        except json.JSONDecodeError as exc:
            raise PipelineUnavailable(f"外部模型服务返回非 JSON 响应: {exc}") from exc

        prediction = self._prediction_from_payload(data)
        if prediction is not None:
            return ModelSubmission(status="completed", message="外部模型同步返回推理结果", prediction=prediction)
        return ModelSubmission(status="pending_model", message=data.get("message") or "外部模型已接收视频分析任务")

    def _prediction_from_payload(self, payload: dict[str, Any]) -> ModelPrediction | None:
        probability = payload.get("depressionProbability")
        if probability is None:
            probability = payload.get("depression_probability")
        if probability is None:
            return None
        probability = float(probability)
        if not 0.0 <= probability <= 1.0:
            raise PipelineUnavailable("外部模型返回的 depressionProbability 必须在 0 到 1 之间")
        depressed = payload.get("depressed")
        if depressed is None:
            depressed = probability >= 0.5
        feature_root = payload.get("featureRoot") or payload.get("feature_root")
        return ModelPrediction(
            depressed=bool(depressed),
            depression_probability=probability,
            windows_scored=int(payload.get("windowsScored") or payload.get("windows_scored") or 0),
            feature_root=Path(feature_root) if feature_root else None,
            model_version=payload.get("modelVersion") or payload.get("model_version"),
        )
