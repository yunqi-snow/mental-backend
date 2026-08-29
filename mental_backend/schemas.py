from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


RiskLevel = Literal["未评估", "较低", "中等", "偏高", "高", "low", "medium", "high", "critical"]
RiskTone = Literal["gray", "green", "amber", "orange", "red"]


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    return str(value)


def _stringify_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [f"{key}: {_stringify(item)}" for key, item in value.items()]
    if isinstance(value, list):
        return [_stringify(item) for item in value]
    return [_stringify(value)]


class ApiResponse(BaseModel):
    code: int = 0
    message: str = "success"
    data: Any
    traceId: str


class ApiError(BaseModel):
    code: int
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    traceId: str


class MentalRiskDetail(BaseModel):
    riskType: Literal["mental"] = "mental"
    name: str = "心理健康"
    score: int = Field(ge=0, le=100)
    level: RiskLevel
    trend: str
    tone: RiskTone
    stage: str
    brief: str
    reason: str
    features: list[str]
    actions: list[str]
    updatedAt: str


class BehaviorObservationIn(BaseModel):
    elderId: str
    observedAt: datetime
    activityMinutes: float | None = Field(default=None, ge=0)
    roomTransitionCount: int | None = Field(default=None, ge=0)
    contactCount: int | None = Field(default=None, ge=0)
    callDurationMinutes: float | None = Field(default=None, ge=0)
    sleepFragmentation: float | None = Field(default=None, ge=0)
    responseLatencySeconds: float | None = Field(default=None, ge=0)
    outsideRoomMinutes: float | None = Field(default=None, ge=0)
    notes: str | None = None


class BehaviorObservationStored(BaseModel):
    observationId: int
    elderId: str
    observedAt: str


class ExternalRiskResultIn(BaseModel):
    elderId: str
    riskType: Literal["fall", "mental", "fraud"]
    score: int = Field(ge=0, le=100)
    level: RiskLevel
    reason: str
    features: list[str]
    actions: list[str]
    eventTime: datetime
    source: str = "external"
    brief: str | None = None
    trend: str | None = None
    stage: str | None = None
    tone: RiskTone | None = None

    @field_validator("level", mode="before")
    @classmethod
    def normalize_level(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        mapping = {
            "none": "未评估",
            "unknown": "未评估",
            "low": "较低",
            "normal": "较低",
            "medium": "中等",
            "moderate": "中等",
            "elevated": "偏高",
            "warning": "偏高",
            "high": "高",
            "critical": "高",
        }
        return mapping.get(value.strip().lower(), value)

    @field_validator("reason", mode="before")
    @classmethod
    def normalize_reason(cls, value: Any) -> str:
        if isinstance(value, list):
            return "；".join(_stringify(item) for item in value)
        return _stringify(value)

    @field_validator("features", "actions", mode="before")
    @classmethod
    def normalize_string_list(cls, value: Any) -> list[str]:
        return _stringify_list(value)

    @field_validator("trend", mode="before")
    @classmethod
    def normalize_trend(cls, value: Any) -> Any:
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, list):
            parts = []
            for item in value:
                if isinstance(item, dict) and "date" in item and "score" in item:
                    parts.append(f"{item['date']}:{item['score']}")
                else:
                    parts.append(_stringify(item))
            return " -> ".join(parts)
        return _stringify(value)


class VideoAnalysisResponse(BaseModel):
    analysisId: str
    elderId: str
    status: Literal["completed", "pending_model", "failed"]
    riskResult: MentalRiskDetail | None = None
    modelProbability: float | None = None
    windowsScored: int | None = None
    error: str | None = None


class VideoAnalysisStatus(BaseModel):
    analysisId: str
    elderId: str
    status: str
    startedAt: str
    finishedAt: str | None
    error: str | None
    modelProbability: float | None
    windowsScored: int | None
    riskResultId: int | None


class ModelResultIn(BaseModel):
    analysisId: str
    depressionProbability: float = Field(ge=0.0, le=1.0)
    depressed: bool | None = None
    windowsScored: int = Field(default=0, ge=0)
    featureRoot: str | None = None
    modelVersion: str | None = None
    eventTime: datetime | None = None
    features: list[str] = Field(default_factory=list)

    @field_validator("features", mode="before")
    @classmethod
    def normalize_features(cls, value: Any) -> list[str]:
        return _stringify_list(value)


class VideoQualityReport(BaseModel):
    readable: bool
    frameCount: int
    fps: float
    durationSeconds: float
    sampledFrames: int
    meanMotion: float
    darkFrameRatio: float
    blurryFrameRatio: float
    warnings: list[str]
