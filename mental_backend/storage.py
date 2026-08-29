from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .config import settings


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, database_path: Path | str = settings.database_path):
        raw_path = str(database_path)
        self._sqlite_uri = False
        self._anchor_conn: sqlite3.Connection | None = None
        if raw_path == ":memory:":
            self.database_path: Path | str = "file:mental_backend?mode=memory&cache=shared"
            self._sqlite_uri = True
            self._anchor_conn = sqlite3.connect(self.database_path, uri=True)
        elif raw_path.startswith("file:"):
            self.database_path = raw_path
            self._sqlite_uri = True
        else:
            self.database_path = Path(database_path)
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.database_path, uri=self._sqlite_uri)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS risk_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    elder_id TEXT NOT NULL,
                    risk_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    level TEXT NOT NULL,
                    trend TEXT NOT NULL,
                    tone TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    brief TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    model_probability REAL,
                    model_label INTEGER,
                    behavior_score REAL,
                    video_quality_json TEXT,
                    event_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    trace_id TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_risk_results_elder_type_time
                ON risk_results(elder_id, risk_type, event_time DESC, id DESC);

                CREATE TABLE IF NOT EXISTS behavior_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    elder_id TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    activity_minutes REAL,
                    room_transition_count INTEGER,
                    contact_count INTEGER,
                    call_duration_minutes REAL,
                    sleep_fragmentation REAL,
                    response_latency_seconds REAL,
                    outside_room_minutes REAL,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_behavior_elder_time
                ON behavior_observations(elder_id, observed_at DESC);

                CREATE TABLE IF NOT EXISTS video_analyses (
                    analysis_id TEXT PRIMARY KEY,
                    elder_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    place TEXT,
                    event_time TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    error TEXT,
                    model_probability REAL,
                    model_label INTEGER,
                    windows_scored INTEGER,
                    feature_root TEXT,
                    video_quality_json TEXT,
                    risk_result_id INTEGER,
                    FOREIGN KEY(risk_result_id) REFERENCES risk_results(id)
                );

                CREATE INDEX IF NOT EXISTS idx_video_analyses_elder_time
                ON video_analyses(elder_id, event_time DESC);

                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    elder_id TEXT NOT NULL,
                    device_name TEXT NOT NULL,
                    device_type TEXT NOT NULL,
                    place TEXT NOT NULL,
                    device_serial TEXT NOT NULL UNIQUE,
                    channel_no INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    remark TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_devices_elder
                ON devices(elder_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    elder_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    risk_type TEXT NOT NULL,
                    level TEXT NOT NULL,
                    place TEXT NOT NULL,
                    description TEXT NOT NULL,
                    suggestion TEXT NOT NULL,
                    suggestions_json TEXT NOT NULL,
                    handler_name TEXT,
                    status TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    handled_at TEXT,
                    handle_remark TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_elder_time
                ON alerts(elder_id, occurred_at DESC);

                CREATE TABLE IF NOT EXISTS notifications (
                    notification_id TEXT PRIMARY KEY,
                    elder_id TEXT NOT NULL,
                    alert_id TEXT,
                    contact_id TEXT,
                    channel TEXT NOT NULL,
                    content TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS device_events (
                    event_id TEXT PRIMARY KEY,
                    device_id TEXT,
                    elder_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def insert_behavior_observation(self, payload: dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO behavior_observations (
                    elder_id, observed_at, activity_minutes, room_transition_count,
                    contact_count, call_duration_minutes, sleep_fragmentation,
                    response_latency_seconds, outside_room_minutes, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["elderId"],
                    payload["observedAt"],
                    payload.get("activityMinutes"),
                    payload.get("roomTransitionCount"),
                    payload.get("contactCount"),
                    payload.get("callDurationMinutes"),
                    payload.get("sleepFragmentation"),
                    payload.get("responseLatencySeconds"),
                    payload.get("outsideRoomMinutes"),
                    payload.get("notes"),
                    now_text(),
                ),
            )
            return int(cur.lastrowid)

    def list_behavior_observations(self, elder_id: str, limit: int = 120) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return list(
                conn.execute(
                    """
                    SELECT * FROM behavior_observations
                    WHERE elder_id = ?
                    ORDER BY observed_at DESC, id DESC
                    LIMIT ?
                    """,
                    (elder_id, limit),
                )
            )

    def create_video_analysis(self, analysis_id: str, elder_id: str, video_path: str, place: str | None, event_time: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO video_analyses (
                    analysis_id, elder_id, status, video_path, place, event_time, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (analysis_id, elder_id, "running", video_path, place, event_time, now_text()),
            )

    def finish_video_analysis(
        self,
        analysis_id: str,
        status: str,
        error: str | None = None,
        model_probability: float | None = None,
        model_label: bool | None = None,
        windows_scored: int | None = None,
        feature_root: str | None = None,
        video_quality: dict[str, Any] | None = None,
        risk_result_id: int | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE video_analyses
                SET status = ?, finished_at = ?, error = ?, model_probability = ?,
                    model_label = ?, windows_scored = ?, feature_root = ?,
                    video_quality_json = ?, risk_result_id = ?
                WHERE analysis_id = ?
                """,
                (
                    status,
                    now_text(),
                    error,
                    model_probability,
                    int(model_label) if model_label is not None else None,
                    windows_scored,
                    feature_root,
                    json.dumps(video_quality, ensure_ascii=False) if video_quality else None,
                    risk_result_id,
                    analysis_id,
                ),
            )

    def get_video_analysis(self, analysis_id: str) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM video_analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()

    def insert_risk_result(self, payload: dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO risk_results (
                    elder_id, risk_type, source, score, level, trend, tone, stage,
                    brief, reason, features_json, actions_json, model_probability,
                    model_label, behavior_score, video_quality_json, event_time,
                    created_at, trace_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["elder_id"],
                    payload.get("risk_type", "mental"),
                    payload.get("source", "mental-module"),
                    payload["score"],
                    payload["level"],
                    payload["trend"],
                    payload["tone"],
                    payload["stage"],
                    payload["brief"],
                    payload["reason"],
                    json.dumps(payload["features"], ensure_ascii=False),
                    json.dumps(payload["actions"], ensure_ascii=False),
                    payload.get("model_probability"),
                    int(payload["model_label"]) if payload.get("model_label") is not None else None,
                    payload.get("behavior_score"),
                    json.dumps(payload.get("video_quality"), ensure_ascii=False) if payload.get("video_quality") else None,
                    payload["event_time"],
                    now_text(),
                    payload["trace_id"],
                ),
            )
            return int(cur.lastrowid)

    def latest_risk_result(self, elder_id: str, risk_type: str = "mental") -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT * FROM risk_results
                WHERE elder_id = ? AND risk_type = ?
                ORDER BY event_time DESC, id DESC
                LIMIT 1
                """,
                (elder_id, risk_type),
            ).fetchone()

    def latest_risk_results(self, elder_id: str) -> dict[str, sqlite3.Row]:
        results: dict[str, sqlite3.Row] = {}
        for risk_type in ("fall", "mental", "fraud"):
            row = self.latest_risk_result(elder_id, risk_type)
            if row is not None:
                results[risk_type] = row
        return results

    def insert_device(self, payload: dict[str, Any]) -> str:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (
                    device_id, elder_id, device_name, device_type, place,
                    device_serial, channel_no, status, remark, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["device_id"],
                    payload["elder_id"],
                    payload["device_name"],
                    payload["device_type"],
                    payload["place"],
                    payload["device_serial"],
                    payload["channel_no"],
                    payload["status"],
                    payload.get("remark"),
                    payload["created_at"],
                ),
            )
        return payload["device_id"]

    def list_devices(self, elder_id: str) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return list(conn.execute("SELECT * FROM devices WHERE elder_id = ? ORDER BY created_at DESC", (elder_id,)))

    def get_device(self, device_id: str) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,)).fetchone()

    def get_device_by_serial(self, serial: str) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM devices WHERE device_serial = ?", (serial,)).fetchone()

    def delete_device(self, device_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM devices WHERE device_id = ?", (device_id,))
            return cur.rowcount > 0

    def upsert_alert(self, payload: dict[str, Any]) -> str:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, elder_id, title, risk_type, level, place,
                    description, suggestion, suggestions_json, handler_name,
                    status, occurred_at, handled_at, handle_remark
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    title=excluded.title,
                    risk_type=excluded.risk_type,
                    level=excluded.level,
                    place=excluded.place,
                    description=excluded.description,
                    suggestion=excluded.suggestion,
                    suggestions_json=excluded.suggestions_json,
                    handler_name=excluded.handler_name,
                    status=excluded.status,
                    occurred_at=excluded.occurred_at,
                    handled_at=excluded.handled_at,
                    handle_remark=excluded.handle_remark
                """,
                (
                    payload["alert_id"],
                    payload["elder_id"],
                    payload["title"],
                    payload["risk_type"],
                    payload["level"],
                    payload["place"],
                    payload["description"],
                    payload["suggestion"],
                    json.dumps(payload["suggestions"], ensure_ascii=False),
                    payload.get("handler_name"),
                    payload["status"],
                    payload["occurred_at"],
                    payload.get("handled_at"),
                    payload.get("handle_remark", ""),
                ),
            )
        return payload["alert_id"]

    def list_alerts(self, elder_id: str, status: str | None = None, risk_type: str | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM alerts WHERE elder_id = ?"
        params: list[Any] = [elder_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        if risk_type:
            sql += " AND risk_type = ?"
            params.append(risk_type)
        sql += " ORDER BY occurred_at DESC"
        with self.connect() as conn:
            return list(conn.execute(sql, params))

    def get_alert(self, alert_id: str) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()

    def handle_alert(self, alert_id: str, status: str, handled_at: str, remark: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE alerts SET status = ?, handled_at = ?, handle_remark = ? WHERE alert_id = ?",
                (status, handled_at, remark, alert_id),
            )
            return cur.rowcount > 0

    def insert_notification(self, payload: dict[str, Any]) -> str:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO notifications (
                    notification_id, elder_id, alert_id, contact_id, channel, content, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["notification_id"],
                    payload["elder_id"],
                    payload.get("alert_id"),
                    payload.get("contact_id"),
                    payload["channel"],
                    payload["content"],
                    payload["status"],
                    payload["created_at"],
                ),
            )
        return payload["notification_id"]

    def insert_device_event(self, payload: dict[str, Any]) -> str:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO device_events (
                    event_id, device_id, elder_id, event_type, event_time, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["event_id"],
                    payload.get("device_id"),
                    payload["elder_id"],
                    payload["event_type"],
                    payload["event_time"],
                    json.dumps(payload.get("payload", {}), ensure_ascii=False),
                    payload["created_at"],
                ),
            )
        return payload["event_id"]


store = Store()


def decode_json_list(row: sqlite3.Row, column: str) -> list[str]:
    value = row[column]
    if not value:
        return []
    decoded = json.loads(value)
    return decoded if isinstance(decoded, list) else []
