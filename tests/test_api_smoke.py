import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starlette.testclient import TestClient

from mental_backend.app import app
from mental_backend.config import settings


def test_health_and_auth_flow():
    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    unauthorized = client.get("/api/v1/elders/elder_001/risks")
    assert unauthorized.status_code == 401
    unknown_route = client.get("/api/v1/nonexistent")
    assert unknown_route.status_code == 404
    assert unknown_route.json()["code"] == 40401
    authorized = client.get(
        "/api/v1/elders/elder_001/risks",
        headers={"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"},
    )
    assert authorized.status_code == 200
    payload = authorized.json()
    assert [item["riskType"] for item in payload["data"]["list"]] == ["fall", "mental", "fraud"]


def test_internal_risk_result_can_be_read_by_family_api():
    client = TestClient(app)
    elder_id = "elder_smoke_mental"
    posted = client.post(
        "/api/v1/internal/risk-results",
        headers={"Authorization": "Bearer dev-internal-token"},
        json={
            "elderId": elder_id,
            "riskType": "mental",
            "score": 71,
            "level": "偏高",
            "reason": "近期香港抑郁筛查、视频非语言线索与居家行为变化提示心理风险升高。",
            "features": ["面部表情活跃度下降", "互动频次低于个人基线"],
            "actions": ["通知家属电话确认", "建议社区人员安排一次心理关怀回访"],
            "eventTime": "2026-08-03 09:30:00",
        },
    )
    assert posted.status_code == 201
    assert posted.json()["data"]["risk"]["riskType"] == "mental"

    detail = client.get(
        f"/api/v1/elders/{elder_id}/risks/mental",
        headers={"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"},
    )
    assert detail.status_code == 200
    payload = detail.json()["data"]
    assert payload["score"] == 71
    assert payload["level"] == "high"
    assert payload["levelText"] == "偏高"
    assert payload["features"] == ["面部表情活跃度下降", "互动频次低于个人基线"]

    generic_detail = client.get(
        f"/api/v1/elders/{elder_id}/risks/mental",
        headers={"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"},
    )
    assert generic_detail.status_code == 200
    assert generic_detail.json()["data"]["riskType"] == "mental"

    fall_detail = client.get(
        f"/api/v1/elders/{elder_id}/risks/fall",
        headers={"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"},
    )
    assert fall_detail.status_code == 200
    assert fall_detail.json()["data"]["riskType"] == "fall"


def test_dashboard_and_cors_preflight():
    client = TestClient(app)
    dashboard = client.get(
        "/api/v1/elders/elder_dashboard/dashboard",
        headers={"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"},
    )
    assert dashboard.status_code == 200
    payload = dashboard.json()["data"]
    assert payload["elder"]["elderId"] == "elder_dashboard"
    assert [item["riskType"] for item in payload["risks"]] == ["fall", "mental", "fraud"]

    preflight = client.options(
        "/api/v1/elders/elder_dashboard/risks",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization,x-client",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "*"


def test_platform_missing_interfaces_are_available():
    client = TestClient(app)
    no_code = client.post("/api/v1/auth/wechat-login", json={"nickname": "张女士"})
    assert no_code.status_code == 400
    assert no_code.json()["data"]["field"] == "code"

    login = client.post("/api/v1/auth/wechat-login", json={"code": "wx_login_code", "nickname": "张女士"})
    assert login.status_code == 200
    token = login.json()["data"]["token"]
    headers = {"Authorization": f"Bearer {token}", "X-Client": "mp-weixin"}
    elder_id = login.json()["data"]["defaultElderId"]

    me = client.get("/api/v1/me", headers=headers)
    assert me.status_code == 200

    device_payload = {
        "deviceName": "客厅摄像头",
        "deviceType": "camera",
        "place": "客厅",
        "deviceSerial": "C78957921",
        "deviceCode": "ABCDEF",
        "channelNo": 1,
        "remark": "老人卧室",
    }
    created = client.post(f"/api/v1/elders/{elder_id}/devices", json=device_payload, headers=headers)
    assert created.status_code in {201, 409}

    bad_type = client.post(
        f"/api/v1/elders/{elder_id}/devices",
        json={**device_payload, "deviceType": "rocket", "deviceSerial": "BADTYPE001"},
        headers=headers,
    )
    assert bad_type.status_code == 400
    assert bad_type.json()["data"]["field"] == "deviceType"

    bad_channel = client.post(
        f"/api/v1/elders/{elder_id}/devices",
        json={**device_payload, "channelNo": "abc", "deviceSerial": "BADCH001"},
        headers=headers,
    )
    assert bad_channel.status_code == 400
    assert bad_channel.json()["data"]["field"] == "channelNo"

    devices = client.get(f"/api/v1/elders/{elder_id}/devices", headers=headers)
    assert devices.status_code == 200
    assert "list" in devices.json()["data"]
    device_id = next(item["deviceId"] for item in devices.json()["data"]["list"] if item["deviceSerial"] == "C78957921")

    refreshed = client.post(f"/api/v1/devices/{device_id}/refresh-status", headers=headers)
    assert refreshed.status_code == 200
    assert refreshed.json()["data"]["status"] == "online"

    channels = client.get(f"/api/v1/elders/{elder_id}/video/channels", headers=headers)
    assert channels.status_code == 200
    assert "list" in channels.json()["data"]
    channel_id = next(item["channelId"] for item in channels.json()["data"]["list"] if item["deviceId"] == device_id)

    live = client.post(f"/api/v1/video/channels/{channel_id}/live-url", headers=headers, json={"protocol": "hls"})
    if settings.live_url_template:
        assert live.status_code == 200
        expires_at = datetime.strptime(live.json()["data"]["expiresAt"], "%Y-%m-%d %H:%M:%S")
        assert expires_at > datetime.now()
    else:
        assert live.status_code == 503
        assert live.json()["code"] == 50301

    rooms = client.get(f"/api/v1/elders/{elder_id}/rooms", headers=headers)
    assert rooms.status_code == 200

    contacts = client.get(f"/api/v1/elders/{elder_id}/contacts", headers=headers)
    assert contacts.status_code == 200
    assert contacts.json()["data"]["list"][0]["contactId"] == "contact_001"

    event = client.post(
        "/api/v1/internal/device-events",
        headers={"Authorization": "Bearer dev-internal-token"},
        json={
            "deviceId": "device_001",
            "elderId": elder_id,
            "eventType": "motion_detected",
            "eventTime": "2026-08-06 15:20:00",
            "payload": {"place": "卫生间", "durationSeconds": 720},
        },
    )
    assert event.status_code == 201

    alerts = client.get(f"/api/v1/elders/{elder_id}/alerts", headers=headers)
    assert alerts.status_code == 200
    assert alerts.json()["data"]["total"] >= 1
    alert_id = alerts.json()["data"]["list"][0]["alertId"]

    bad_page = client.get(f"/api/v1/elders/{elder_id}/alerts?page=abc", headers=headers)
    assert bad_page.status_code == 400
    assert bad_page.json()["code"] == 40001

    detail = client.get(f"/api/v1/alerts/{alert_id}", headers=headers)
    assert detail.status_code == 200

    bad_action = client.post(f"/api/v1/alerts/{alert_id}/handle", headers=headers, json={"action": "bogus"})
    assert bad_action.status_code == 400
    assert bad_action.json()["data"]["field"] == "action"

    handled = client.post(
        f"/api/v1/alerts/{alert_id}/handle",
        headers=headers,
        json={"action": "handled", "remark": "已电话联系老人，状态正常。", "handledAt": "2026-08-06 15:25:00"},
    )
    assert handled.status_code == 200
    assert handled.json()["data"]["status"] == "handled"

    notification = client.post(
        "/api/v1/notifications",
        headers={"Authorization": "Bearer dev-internal-token"},
        json={"elderId": elder_id, "alertId": alert_id, "contactId": "contact_001", "channel": "wechat", "content": "请及时确认。"},
    )
    assert notification.status_code == 201


def test_mental_risk_detail_matches_generic_route_when_empty():
    client = TestClient(app)
    headers = {"Authorization": "Bearer dev-family-token", "X-Client": "mp-weixin"}
    elder_id = "elder_empty_detail"

    mental = client.get(f"/api/v1/elders/{elder_id}/risks/mental", headers=headers)
    assert mental.status_code == 200
    assert mental.json()["data"]["riskType"] == "mental"
    assert mental.json()["data"]["levelText"] == "未评估"

    generic = client.get(f"/api/v1/elders/{elder_id}/risks/fall", headers=headers)
    assert generic.status_code == 200
    assert generic.json()["data"]["riskType"] == "fall"


def test_video_analysis_waits_for_external_model_callback():
    client = TestClient(app)
    elder_id = "elder_video_callback"

    created = client.post(
        "/api/v1/internal/mental/video-analyses",
        headers={"Authorization": "Bearer dev-internal-token"},
        data={"elderId": elder_id, "eventTime": "2026-08-03 10:00:00", "place": "客厅"},
        files={"video": ("sample.mp4", b"not-a-real-video", "video/mp4")},
    )
    assert created.status_code == 202
    created_payload = created.json()["data"]
    assert created_payload["status"] == "pending_model"
    analysis_id = created_payload["analysisId"]

    status = client.get(
        f"/api/v1/internal/mental/video-analyses/{analysis_id}",
        headers={"Authorization": "Bearer dev-internal-token"},
    )
    assert status.status_code == 200
    assert status.json()["data"]["status"] == "pending_model"

    completed = client.post(
        "/api/v1/internal/mental/model-results",
        headers={"Authorization": "Bearer dev-internal-token"},
        json={
            "analysisId": analysis_id,
            "depressionProbability": 0.81,
            "depressed": True,
            "windowsScored": 4,
            "modelVersion": "external-dvlog-contract-v1",
            "features": ["外部模型完成多模态窗口推理"],
        },
    )
    assert completed.status_code == 201
    risk = completed.json()["data"]["riskResult"]
    assert risk["riskType"] == "mental"
    assert risk["features"][0] == "视频多模态模型抑郁类别概率为 81.0%"


if __name__ == "__main__":
    test_health_and_auth_flow()
    test_internal_risk_result_can_be_read_by_family_api()
    test_dashboard_and_cors_preflight()
    test_platform_missing_interfaces_are_available()
    test_mental_risk_detail_matches_generic_route_when_empty()
    test_video_analysis_waits_for_external_model_callback()
    print("api smoke tests passed")
