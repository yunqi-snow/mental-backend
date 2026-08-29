from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .auth import AuthError, require_family_access, require_internal_access
from .config import settings
from .schemas import (
    ApiError,
    ApiResponse,
    BehaviorObservationIn,
    BehaviorObservationStored,
    ExternalRiskResultIn,
    ModelResultIn,
    VideoAnalysisResponse,
    VideoAnalysisStatus,
)
from .storage import decode_json_list, now_text, store
from .services.behavior import BehaviorRiskAnalyzer
from .services.risk import MentalRiskBuilder, row_to_detail
from .services.video_pipeline import ExternalModelGateway, ModelPrediction, PipelineUnavailable
from .services.video_quality import VideoQualityAnalyzer


RISK_META = {
    "fall": {"name": "跌倒风险", "defaultBrief": "暂无跌倒风险分析数据。"},
    "mental": {"name": "心理健康", "defaultBrief": "暂无心理健康分析数据，等待视频或行为观察数据接入。"},
    "fraud": {"name": "防诈风险", "defaultBrief": "暂无防诈风险分析数据。"},
}

LEVEL_TEXT = {
    "low": "低",
    "medium": "中等",
    "high": "偏高",
    "critical": "紧急",
    "未评估": "未评估",
    "较低": "低",
    "中等": "中等",
    "偏高": "偏高",
    "高": "高",
}

STATUS_TEXT = {
    "pending": "待处理",
    "confirmed": "已确认",
    "handled": "已处理",
    "ignored": "已忽略",
    "online": "在线",
    "offline": "离线",
}

DEVICE_TYPE_TEXT = {
    "camera": "摄像机",
    "door_sensor": "门磁",
    "env_sensor": "环境监测器",
    "other": "其他",
}

ALERT_HANDLE_ACTIONS = ("confirmed", "handled", "ignored")


def trace_id() -> str:
    return f"trace_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"


def ok(data: Any, status: int = 200, trace: str | None = None) -> JSONResponse:
    response = ApiResponse(data=data, traceId=trace or trace_id())
    return JSONResponse(response.model_dump(mode="json"), status_code=status)


def fail(code: int, message: str, status: int, trace: str | None = None, data: dict[str, Any] | None = None) -> JSONResponse:
    response = ApiError(code=code, message=message, data=data or {}, traceId=trace or trace_id())
    return JSONResponse(response.model_dump(mode="json"), status_code=status)


async def read_json_object(request: Request) -> dict[str, Any] | None:
    """Parse the request body as a JSON object; return None for invalid JSON or non-object bodies."""
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def parse_positive_int(raw: str | None, default: int) -> int | None:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def tone_for_score(score: int) -> str:
    if score >= 80:
        return "red"
    if score >= 60:
        return "orange"
    if score >= 35:
        return "amber"
    return "green"


def stage_for_score(score: int) -> str:
    if score >= 80:
        return "重点干预"
    if score >= 60:
        return "连续关注"
    if score >= 35:
        return "趋势观察"
    return "日常观察"


def api_level(value: str, score: int | None = None) -> str:
    mapping = {
        "未评估": "low",
        "较低": "low",
        "中等": "medium",
        "偏高": "high",
        "高": "critical",
        "low": "low",
        "medium": "medium",
        "high": "high",
        "critical": "critical",
    }
    if value in mapping:
        return mapping[value]
    if score is None:
        return "low"
    if score >= 85:
        return "critical"
    if score >= 60:
        return "high"
    if score >= 35:
        return "medium"
    return "low"


def default_risk_summary(risk_type: str) -> dict[str, Any]:
    meta = RISK_META[risk_type]
    return {
        "riskType": risk_type,
        "name": meta["name"],
        "score": 0,
        "level": "low",
        "levelText": "未评估",
        "brief": meta["defaultBrief"],
        "trend": "暂无",
        "updatedAt": "",
    }


def risk_summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    risk_type = row["risk_type"]
    score = int(row["score"])
    level = api_level(row["level"], score)
    return {
        "riskType": risk_type,
        "name": RISK_META.get(risk_type, {}).get("name", risk_type),
        "score": score,
        "level": level,
        "levelText": LEVEL_TEXT.get(row["level"], LEVEL_TEXT.get(level, row["level"])),
        "brief": row["brief"],
        "trend": row["trend"],
        "updatedAt": row["event_time"],
    }


def evidence_from_features(features: list[str]) -> list[dict[str, str]]:
    evidence = []
    for item in features:
        if ":" in item:
            label, value = item.split(":", 1)
            evidence.append({"label": label, "value": value.strip()})
        else:
            evidence.append({"label": "特征", "value": item})
    return evidence


def risk_detail_from_row(row: sqlite3.Row) -> dict[str, Any]:
    risk_type = row["risk_type"]
    score = int(row["score"])
    level = api_level(row["level"], score)
    features = decode_json_list(row, "features_json")
    actions = decode_json_list(row, "actions_json")
    return {
        "riskType": risk_type,
        "name": RISK_META.get(risk_type, {}).get("name", risk_type),
        "score": score,
        "level": level,
        "levelText": LEVEL_TEXT.get(row["level"], LEVEL_TEXT.get(level, row["level"])),
        "trend": row["trend"],
        "brief": row["brief"],
        "reason": row["reason"],
        "suggestions": actions,
        "evidence": evidence_from_features(features),
        "features": features,
        "actions": actions,
        "updatedAt": row["event_time"],
    }


def default_risk_detail(risk_type: str) -> dict[str, Any]:
    summary = default_risk_summary(risk_type)
    return {
        **summary,
        "reason": "当前暂无该类风险分析结果。",
        "suggestions": ["等待设备事件、模型服务或内部风险结果接入。"],
        "evidence": [],
        "features": [],
        "actions": ["等待设备事件、模型服务或内部风险结果接入。"],
    }


def mask_serial(serial: str) -> str:
    if len(serial) <= 8:
        return serial[:2] + "****" + serial[-2:]
    return serial[:4] + "****" + serial[-4:]


def aggregate_rooms(devices: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Group devices by place and derive per-room online counts."""
    rooms: dict[str, dict[str, Any]] = {}
    for device in devices:
        place = device["place"]
        room = rooms.setdefault(place, {"roomId": f"room_{place}", "name": place, "deviceNames": [], "onlineDeviceCount": 0})
        room["deviceNames"].append(device["device_name"])
        if device["status"] == "online":
            room["onlineDeviceCount"] += 1
    return list(rooms.values())


def alert_row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "alertId": row["alert_id"],
        "title": row["title"],
        "riskType": row["risk_type"],
        "riskName": RISK_META.get(row["risk_type"], {}).get("name", row["risk_type"]),
        "level": row["level"],
        "levelText": LEVEL_TEXT.get(row["level"], row["level"]),
        "place": row["place"],
        "description": row["description"],
        "suggestion": row["suggestion"],
        "handlerName": row["handler_name"] or "",
        "status": row["status"],
        "statusText": STATUS_TEXT.get(row["status"], row["status"]),
        "occurredAt": row["occurred_at"],
    }


def alert_row_to_detail(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "alertId": row["alert_id"],
        "title": row["title"],
        "riskType": row["risk_type"],
        "level": row["level"],
        "place": row["place"],
        "description": row["description"],
        "suggestions": decode_json_list(row, "suggestions_json"),
        "status": row["status"],
        "occurredAt": row["occurred_at"],
        "handledAt": row["handled_at"],
        "handleRemark": row["handle_remark"] or "",
    }


def device_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "deviceId": row["device_id"],
        "deviceName": row["device_name"],
        "deviceType": row["device_type"],
        "deviceTypeText": DEVICE_TYPE_TEXT.get(row["device_type"], "其他"),
        "place": row["place"],
        "deviceSerial": row["device_serial"],
        "maskedSerial": mask_serial(row["device_serial"]),
        "channelNo": int(row["channel_no"]),
        "status": row["status"],
        "statusText": STATUS_TEXT.get(row["status"], row["status"]),
        "remark": row["remark"] or "",
        "createdAt": row["created_at"],
    }


def current_user_payload() -> dict[str, Any]:
    return {
        "user": {"userId": "user_001", "nickname": "张女士", "role": "family"},
        "defaultElderId": "elder_001",
        "elders": [{"elderId": "elder_001", "name": "张奶奶", "relationship": "母亲"}],
    }


async def health(_: Request) -> JSONResponse:
    return ok(
        {
            "module": "mental-health",
            "status": "ok",
            "databasePath": str(settings.database_path),
            "externalModelConfigured": settings.external_model_endpoint is not None,
            "modelResultCallbackPath": settings.model_result_callback_path,
        }
    )


async def post_wechat_login(request: Request) -> JSONResponse:
    payload = await read_json_object(request)
    if payload is None:
        return fail(40001, "登录参数错误", 400)
    if not str(payload.get("code") or "").strip():
        return fail(40001, "登录参数错误", 400, data={"field": "code"})
    nickname = str(payload.get("nickname") or "张女士")
    data = current_user_payload()
    data["token"] = settings.family_api_token
    data["expiresIn"] = 7200
    data["user"]["nickname"] = nickname
    return ok(data)


async def get_me(request: Request) -> JSONResponse:
    require_family_access(request)
    return ok(current_user_payload())


async def get_risks(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    latest = store.latest_risk_results(elder_id)
    items = []
    for risk_type in ("fall", "mental", "fraud"):
        row = latest.get(risk_type)
        items.append(risk_summary_from_row(row) if row is not None else default_risk_summary(risk_type))
    return ok({"list": items})


def risk_detail_for(elder_id: str, risk_type: str) -> dict[str, Any]:
    latest = store.latest_risk_result(elder_id, risk_type)
    return risk_detail_from_row(latest) if latest is not None else default_risk_detail(risk_type)


async def get_mental_risk(request: Request) -> JSONResponse:
    # 兼容旧版前端的专用路径，行为与通用风险详情接口保持一致。
    require_family_access(request)
    return ok(risk_detail_for(request.path_params["elder_id"], "mental"))


async def get_risk_detail(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    risk_type = request.path_params["risk_type"]
    if risk_type not in RISK_META:
        return fail(40402, "不支持的风险类型", 404)
    return ok(risk_detail_for(elder_id, risk_type))


async def get_dashboard(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    latest = store.latest_risk_results(elder_id)
    risks = [risk_summary_from_row(latest[risk_type]) if risk_type in latest else default_risk_summary(risk_type) for risk_type in ("fall", "mental", "fraud")]
    pending_alerts = store.list_alerts(elder_id, status="pending")
    devices = store.list_devices(elder_id)
    video_count = sum(1 for device in devices if device["device_type"] == "camera" and device["status"] == "online")
    rooms = aggregate_rooms(devices)

    return ok(
        {
            "elder": {"elderId": elder_id, "name": "张奶奶", "age": 78, "statusText": "居家状态正常"},
            "summary": {
                "pendingAlertCount": len(pending_alerts),
                "onlineDeviceCount": sum(1 for device in devices if device["status"] == "online"),
                "onlineVideoCount": video_count,
                "roomCount": len(rooms),
            },
            "risks": risks,
            "latestAlerts": [alert_row_to_summary(row) for row in pending_alerts[:3]],
            "rooms": [
                {
                    "roomId": room["roomId"],
                    "name": room["name"],
                    "statusText": "正常",
                    "signal": f"{room['onlineDeviceCount']}/{len(room['deviceNames'])} 台设备在线",
                    "deviceNames": room["deviceNames"],
                }
                for room in rooms
            ],
        }
    )


async def post_behavior_observation(request: Request) -> JSONResponse:
    require_internal_access(request)
    try:
        payload = BehaviorObservationIn.model_validate(await request.json())
    except (ValidationError, json.JSONDecodeError) as exc:
        return fail(40001, "行为观察数据参数错误", 400, data={"detail": str(exc)})

    observation_id = store.insert_behavior_observation(
        {
            **payload.model_dump(mode="json"),
            "observedAt": payload.observedAt.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    return ok(
        BehaviorObservationStored(
            observationId=observation_id,
            elderId=payload.elderId,
            observedAt=payload.observedAt.strftime("%Y-%m-%d %H:%M:%S"),
        ).model_dump(mode="json"),
        status=201,
    )


async def post_external_risk_result(request: Request) -> JSONResponse:
    require_internal_access(request)
    try:
        payload = ExternalRiskResultIn.model_validate(await request.json())
    except (ValidationError, json.JSONDecodeError) as exc:
        return fail(40001, "风险结果参数错误", 400, data={"detail": str(exc)})

    current_trace = trace_id()
    risk_id = store.insert_risk_result(
        {
            "elder_id": payload.elderId,
            "risk_type": payload.riskType,
            "source": payload.source,
            "score": payload.score,
            "level": payload.level,
            "trend": payload.trend or "外部上报",
            "tone": payload.tone or tone_for_score(payload.score),
            "stage": payload.stage or stage_for_score(payload.score),
            "brief": payload.brief or f"外部算法服务上报{RISK_META[payload.riskType]['name']}分析结果。",
            "reason": payload.reason,
            "features": payload.features,
            "actions": payload.actions,
            "event_time": payload.eventTime.strftime("%Y-%m-%d %H:%M:%S"),
            "trace_id": current_trace,
        }
    )
    latest = store.latest_risk_result(payload.elderId, payload.riskType)
    return ok({"riskResultId": risk_id, "risk": risk_detail_from_row(latest)}, status=201, trace=current_trace)


async def get_alerts(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    status = request.query_params.get("status")
    risk_type = request.query_params.get("riskType")
    page = parse_positive_int(request.query_params.get("page"), 1)
    page_size = parse_positive_int(request.query_params.get("pageSize"), 20)
    if page is None or page_size is None:
        return fail(40001, "分页参数错误", 400, data={"field": "page" if page is None else "pageSize"})
    page_size = min(page_size, 100)
    rows = store.list_alerts(elder_id, status=status, risk_type=risk_type)
    start = (page - 1) * page_size
    return ok({"list": [alert_row_to_summary(row) for row in rows[start : start + page_size]], "page": page, "pageSize": page_size, "total": len(rows)})


async def get_alert_detail(request: Request) -> JSONResponse:
    require_family_access(request)
    row = store.get_alert(request.path_params["alert_id"])
    if row is None:
        return fail(40401, "预警记录不存在", 404)
    return ok(alert_row_to_detail(row))


async def post_handle_alert(request: Request) -> JSONResponse:
    require_family_access(request)
    alert_id = request.path_params["alert_id"]
    payload = await read_json_object(request)
    if payload is None:
        return fail(40001, "预警处理参数错误", 400)
    action = str(payload.get("action") or "").strip()
    if action not in ALERT_HANDLE_ACTIONS:
        return fail(40001, "不支持的预警处理动作", 400, data={"field": "action"})
    handled_at = str(payload.get("handledAt") or "").strip() or now_text()
    try:
        datetime.strptime(handled_at, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return fail(40001, "handledAt 格式应为 YYYY-MM-DD HH:MM:SS", 400, data={"field": "handledAt"})
    remark = str(payload.get("remark") or payload.get("result") or "")
    if not store.handle_alert(alert_id, action, handled_at, remark):
        return fail(40401, "预警记录不存在", 404)
    return ok({"alertId": alert_id, "status": action, "statusText": STATUS_TEXT.get(action, action), "handledAt": handled_at})


async def get_devices(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    rows = store.list_devices(elder_id)
    return ok({"list": [device_row_to_dict(row) for row in rows], "total": len(rows)})


async def post_device(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    payload = await read_json_object(request)
    if payload is None:
        return fail(40001, "设备参数错误", 400)
    required = ["deviceName", "deviceType", "place", "deviceSerial"]
    for field in required:
        if not str(payload.get(field) or "").strip():
            return fail(40001, "设备参数错误", 400, data={"field": field})
    device_type = str(payload["deviceType"]).strip()
    if device_type not in DEVICE_TYPE_TEXT:
        return fail(40001, "不支持的设备类型", 400, data={"field": "deviceType"})
    raw_channel_no = payload.get("channelNo")
    try:
        channel_no = int(raw_channel_no) if raw_channel_no is not None else 1
    except (TypeError, ValueError):
        return fail(40001, "通道号应为正整数", 400, data={"field": "channelNo"})
    if channel_no < 1:
        return fail(40001, "通道号应为正整数", 400, data={"field": "channelNo"})
    serial = str(payload["deviceSerial"]).strip()
    if store.get_device_by_serial(serial) is not None:
        return fail(40901, "该设备已添加", 409, data={"field": "deviceSerial"})
    device_id = f"device_{uuid.uuid4().hex[:10]}"
    row = {
        "device_id": device_id,
        "elder_id": elder_id,
        "device_name": str(payload["deviceName"]).strip(),
        "device_type": device_type,
        "place": str(payload["place"]).strip(),
        "device_serial": serial,
        "channel_no": channel_no,
        "status": "online",
        "remark": str(payload.get("remark") or ""),
        "created_at": now_text(),
    }
    try:
        store.insert_device(row)
    except sqlite3.IntegrityError:
        return fail(40901, "该设备已添加", 409, data={"field": "deviceSerial"})
    saved = store.get_device(device_id)
    result = device_row_to_dict(saved)
    result["statusText"] = "已接入"
    return ok(result, status=201)


async def delete_device(request: Request) -> JSONResponse:
    require_family_access(request)
    device_id = request.path_params["device_id"]
    deleted = store.delete_device(device_id)
    if not deleted:
        return fail(40401, "设备不存在", 404)
    return ok({"deviceId": device_id, "deleted": True})


async def post_refresh_device_status(request: Request) -> JSONResponse:
    require_family_access(request)
    device = store.get_device(request.path_params["device_id"])
    if device is None:
        return fail(40401, "设备不存在", 404)
    # 厂商平台接入前，刷新只回读库中保存的在线状态，不伪造在线结果。
    return ok(
        {
            "deviceId": device["device_id"],
            "status": device["status"],
            "statusText": STATUS_TEXT.get(device["status"], device["status"]),
            "checkedAt": now_text(),
        }
    )


async def get_video_channels(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    devices = [row for row in store.list_devices(elder_id) if row["device_type"] == "camera"]
    items = [
        {
            "channelId": f"channel_{row['device_id']}_{row['channel_no']}",
            "deviceId": row["device_id"],
            "deviceName": row["device_name"],
            "place": row["place"],
            "channelNo": int(row["channel_no"]),
            "status": row["status"],
            "statusText": STATUS_TEXT.get(row["status"], row["status"]),
            "coverUrl": "",
        }
        for row in devices
    ]
    return ok({"list": items, "total": len(items)})


async def post_live_url(request: Request) -> JSONResponse:
    require_family_access(request)
    channel_id = request.path_params["channel_id"]
    payload = await read_json_object(request) or {}
    protocol = str(payload.get("protocol") or "hls")
    parts = channel_id.split("_")
    device_id = "_".join(parts[1:-1]) if len(parts) >= 3 and parts[0] == "channel" else channel_id
    device = store.get_device(device_id)
    if device is None:
        return fail(40401, "视频通道不存在", 404)
    if device["status"] != "online":
        return fail(40902, "设备离线，暂时无法查看画面", 409)
    if not settings.live_url_template:
        return fail(50301, "视频厂商播放地址服务未配置", 503)
    play_url = settings.live_url_template.format(channelId=channel_id, deviceId=device_id, channelNo=device["channel_no"], protocol=protocol)
    expires_at = datetime.now() + timedelta(seconds=settings.live_url_expires_seconds)
    return ok({"channelId": channel_id, "playUrl": play_url, "protocol": protocol, "expiresAt": expires_at.strftime("%Y-%m-%d %H:%M:%S")})


async def get_rooms(request: Request) -> JSONResponse:
    require_family_access(request)
    elder_id = request.path_params["elder_id"]
    rooms = [
        {
            "roomId": room["roomId"],
            "name": room["name"],
            "statusText": "正常",
            "deviceCount": len(room["deviceNames"]),
        }
        for room in aggregate_rooms(store.list_devices(elder_id))
    ]
    return ok({"list": rooms})


async def get_contacts(request: Request) -> JSONResponse:
    require_family_access(request)
    return ok(
        {
            "list": [
                {
                    "contactId": "contact_001",
                    "name": "李女士",
                    "relationship": "女儿",
                    "phoneMasked": "138****1234",
                    "isEmergency": True,
                }
            ]
        }
    )


async def post_notification(request: Request) -> JSONResponse:
    require_internal_access(request)
    payload = await read_json_object(request)
    if payload is None:
        return fail(40001, "通知参数错误", 400)
    notification_id = f"notification_{uuid.uuid4().hex[:10]}"
    store.insert_notification(
        {
            "notification_id": notification_id,
            "elder_id": str(payload.get("elderId") or ""),
            "alert_id": payload.get("alertId"),
            "contact_id": payload.get("contactId"),
            "channel": str(payload.get("channel") or "wechat"),
            "content": str(payload.get("content") or ""),
            "status": "sent",
            "created_at": now_text(),
        }
    )
    return ok({"notificationId": notification_id, "status": "sent"}, status=201)


async def post_device_event(request: Request) -> JSONResponse:
    require_internal_access(request)
    payload = await read_json_object(request)
    if payload is None:
        return fail(40001, "设备事件参数错误", 400)
    event_id = f"event_{uuid.uuid4().hex[:10]}"
    event_time = str(payload.get("eventTime") or now_text())
    elder_id = str(payload.get("elderId") or "elder_001")
    store.insert_device_event(
        {
            "event_id": event_id,
            "device_id": payload.get("deviceId"),
            "elder_id": elder_id,
            "event_type": str(payload.get("eventType") or "device_event"),
            "event_time": event_time,
            "payload": payload.get("payload") or {},
            "created_at": now_text(),
        }
    )
    if str(payload.get("eventType") or "").lower() in {"motion_detected", "fall_risk", "fall_warning"}:
        place = str((payload.get("payload") or {}).get("place") or "未知位置")
        store.upsert_alert(
            {
                "alert_id": f"alert_{uuid.uuid4().hex[:10]}",
                "elder_id": elder_id,
                "title": "设备事件提示需关注",
                "risk_type": "fall",
                "level": "high",
                "place": place,
                "description": "设备上报异常事件，建议及时确认老人状态。",
                "suggestion": "建议家属电话确认老人状态",
                "suggestions": ["电话确认老人状态", "必要时通知社区人员"],
                "handler_name": "",
                "status": "pending",
                "occurred_at": event_time,
                "handled_at": None,
                "handle_remark": "",
            }
        )
    return ok({"eventId": event_id, "accepted": True}, status=201)


def video_quality_from_row(row: sqlite3.Row | None) -> dict[str, Any]:
    raw = row["video_quality_json"] if row and row["video_quality_json"] else None
    if not raw:
        return {}
    try:
        decoded = json.loads(raw)
        return decoded if isinstance(decoded, dict) else {}
    except json.JSONDecodeError:
        return {}


def create_risk_from_prediction(
    *,
    analysis_id: str,
    elder_id: str,
    event_time_text: str,
    prediction: ModelPrediction,
    video_quality: dict[str, Any],
    source: str,
    extra_features: list[str] | None = None,
) -> tuple[int, Any, str]:
    behavior_rows = store.list_behavior_observations(elder_id)
    behavior = BehaviorRiskAnalyzer().analyze(behavior_rows)
    builder = MentalRiskBuilder()
    built = builder.build(
        model_probability=prediction.depression_probability,
        model_label=prediction.depressed,
        behavior=behavior,
        video_warnings=list(video_quality.get("warnings") or []),
    )
    if extra_features:
        built.features = (built.features + extra_features)[:8]

    current_trace = trace_id()
    previous = store.latest_risk_result(elder_id, "mental")
    trend = builder.trend(int(previous["score"]) if previous else None, built.score)
    risk_id = store.insert_risk_result(
        {
            "elder_id": elder_id,
            "risk_type": "mental",
            "source": source,
            "score": built.score,
            "level": built.level,
            "trend": trend,
            "tone": built.tone,
            "stage": built.stage,
            "brief": built.brief,
            "reason": built.reason,
            "features": built.features,
            "actions": built.actions,
            "model_probability": prediction.depression_probability,
            "model_label": prediction.depressed,
            "behavior_score": built.behavior_score,
            "video_quality": video_quality,
            "event_time": event_time_text,
            "trace_id": current_trace,
        }
    )
    store.finish_video_analysis(
        analysis_id=analysis_id,
        status="completed",
        model_probability=prediction.depression_probability,
        model_label=prediction.depressed,
        windows_scored=prediction.windows_scored,
        feature_root=str(prediction.feature_root) if prediction.feature_root else None,
        video_quality=video_quality,
        risk_result_id=risk_id,
    )
    latest = store.latest_risk_result(elder_id, "mental")
    return risk_id, row_to_detail(latest), current_trace


async def post_video_analysis(request: Request) -> JSONResponse:
    require_internal_access(request)
    form = await request.form()
    elder_id = str(form.get("elderId") or "").strip()
    if not elder_id:
        return fail(40001, "elderId 不能为空", 400)
    upload = form.get("video")
    if not isinstance(upload, UploadFile):
        return fail(40001, "video 文件不能为空", 400)

    place = str(form.get("place") or "").strip() or None
    raw_event_time = str(form.get("eventTime") or "").strip()
    try:
        event_time = datetime.strptime(raw_event_time, "%Y-%m-%d %H:%M:%S") if raw_event_time else datetime.now()
    except ValueError:
        return fail(40001, "eventTime 格式应为 YYYY-MM-DD HH:MM:SS", 400)

    analysis_id = uuid.uuid4().hex
    settings.video_upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.filename or "").suffix or ".mp4"
    video_path = settings.video_upload_dir / f"{analysis_id}{suffix}"
    with video_path.open("wb") as target:
        shutil.copyfileobj(upload.file, target)

    event_time_text = event_time.strftime("%Y-%m-%d %H:%M:%S")
    store.create_video_analysis(analysis_id, elder_id, str(video_path), place, event_time_text)
    quality = VideoQualityAnalyzer().analyze(video_path)

    try:
        submission = ExternalModelGateway().submit_video(
            analysis_id=analysis_id,
            elder_id=elder_id,
            video_path=video_path,
            place=place,
            event_time=event_time_text,
            video_quality=quality,
        )
        if submission.prediction is not None:
            _, detail, current_trace = create_risk_from_prediction(
                analysis_id=analysis_id,
                elder_id=elder_id,
                event_time_text=event_time_text,
                prediction=submission.prediction,
                video_quality=quality.model_dump(mode="json"),
                source="external-model-sync",
            )
            response = VideoAnalysisResponse(
                analysisId=analysis_id,
                elderId=elder_id,
                status="completed",
                riskResult=detail,
                modelProbability=submission.prediction.depression_probability,
                windowsScored=submission.prediction.windows_scored,
            )
            return ok(response.model_dump(mode="json"), status=201, trace=current_trace)

        store.finish_video_analysis(
            analysis_id=analysis_id,
            status="pending_model",
            error=submission.message,
            video_quality=quality.model_dump(mode="json"),
        )
        return ok(
            VideoAnalysisResponse(
                analysisId=analysis_id,
                elderId=elder_id,
                status="pending_model",
                error=submission.message,
            ).model_dump(mode="json"),
            status=202,
        )
    except PipelineUnavailable as exc:
        store.finish_video_analysis(
            analysis_id=analysis_id,
            status="failed",
            error=str(exc),
            video_quality=quality.model_dump(mode="json"),
        )
        return ok(
            VideoAnalysisResponse(
                analysisId=analysis_id,
                elderId=elder_id,
                status="failed",
                error=str(exc),
            ).model_dump(mode="json"),
            status=202,
        )


async def post_model_result(request: Request) -> JSONResponse:
    require_internal_access(request)
    try:
        payload = ModelResultIn.model_validate(await request.json())
    except (ValidationError, json.JSONDecodeError) as exc:
        return fail(40001, "模型结果参数错误", 400, data={"detail": str(exc)})

    row = store.get_video_analysis(payload.analysisId)
    if row is None:
        return fail(40401, "视频分析记录不存在，无法回填模型结果", 404)

    probability = payload.depressionProbability
    prediction = ModelPrediction(
        depressed=payload.depressed if payload.depressed is not None else probability >= 0.5,
        depression_probability=probability,
        windows_scored=payload.windowsScored,
        feature_root=Path(payload.featureRoot) if payload.featureRoot else None,
        model_version=payload.modelVersion,
    )
    event_time_text = payload.eventTime.strftime("%Y-%m-%d %H:%M:%S") if payload.eventTime else row["event_time"]
    source = f"external-model:{payload.modelVersion}" if payload.modelVersion else "external-model-callback"
    _, detail, current_trace = create_risk_from_prediction(
        analysis_id=payload.analysisId,
        elder_id=row["elder_id"],
        event_time_text=event_time_text,
        prediction=prediction,
        video_quality=video_quality_from_row(row),
        source=source,
        extra_features=payload.features,
    )
    response = VideoAnalysisResponse(
        analysisId=payload.analysisId,
        elderId=row["elder_id"],
        status="completed",
        riskResult=detail,
        modelProbability=prediction.depression_probability,
        windowsScored=prediction.windows_scored,
    )
    return ok(response.model_dump(mode="json"), status=201, trace=current_trace)


async def get_video_analysis(request: Request) -> JSONResponse:
    require_internal_access(request)
    analysis_id = request.path_params["analysis_id"]
    row = store.get_video_analysis(analysis_id)
    if row is None:
        return fail(40401, "视频分析记录不存在", 404)
    return ok(
        VideoAnalysisStatus(
            analysisId=row["analysis_id"],
            elderId=row["elder_id"],
            status=row["status"],
            startedAt=row["started_at"],
            finishedAt=row["finished_at"],
            error=row["error"],
            modelProbability=row["model_probability"],
            windowsScored=row["windows_scored"],
            riskResultId=row["risk_result_id"],
        ).model_dump(mode="json")
    )


async def app_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, AuthError):
        return fail(40101, str(exc), 401)
    if isinstance(exc, HTTPException):
        if exc.status_code == 404:
            return fail(40401, "接口不存在", 404)
        return fail(40001, str(exc.detail), exc.status_code)
    return fail(50001, "后端服务异常", 500, data={"detail": str(exc)})


routes = [
    Route("/api/v1/health", health, methods=["GET"]),
    Route("/api/v1/auth/wechat-login", post_wechat_login, methods=["POST"]),
    Route("/api/v1/me", get_me, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/dashboard", get_dashboard, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/risks", get_risks, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/risks/mental", get_mental_risk, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/risks/{risk_type}", get_risk_detail, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/alerts", get_alerts, methods=["GET"]),
    Route("/api/v1/alerts/{alert_id}", get_alert_detail, methods=["GET"]),
    Route("/api/v1/alerts/{alert_id}/handle", post_handle_alert, methods=["POST"]),
    Route("/api/v1/elders/{elder_id}/devices", get_devices, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/devices", post_device, methods=["POST"]),
    Route("/api/v1/devices/{device_id}", delete_device, methods=["DELETE"]),
    Route("/api/v1/devices/{device_id}/refresh-status", post_refresh_device_status, methods=["POST"]),
    Route("/api/v1/elders/{elder_id}/video/channels", get_video_channels, methods=["GET"]),
    Route("/api/v1/video/channels/{channel_id}/live-url", post_live_url, methods=["POST"]),
    Route("/api/v1/elders/{elder_id}/rooms", get_rooms, methods=["GET"]),
    Route("/api/v1/elders/{elder_id}/contacts", get_contacts, methods=["GET"]),
    Route("/api/v1/notifications", post_notification, methods=["POST"]),
    Route("/api/v1/internal/device-events", post_device_event, methods=["POST"]),
    Route("/api/v1/internal/mental/behavior-observations", post_behavior_observation, methods=["POST"]),
    Route("/api/v1/internal/mental/video-analyses", post_video_analysis, methods=["POST"]),
    Route("/api/v1/internal/mental/video-analyses/{analysis_id}", get_video_analysis, methods=["GET"]),
    Route("/api/v1/internal/mental/model-results", post_model_result, methods=["POST"]),
    Route("/api/v1/internal/risk-results", post_external_risk_result, methods=["POST"]),
]

app = Starlette(
    debug=False,
    routes=routes,
    exception_handlers={
        Exception: app_exception_handler,
        HTTPException: app_exception_handler,
        AuthError: app_exception_handler,
    },
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_allow_origins),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Client"],
)
