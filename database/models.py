"""Lightweight repository helpers for SQLite persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.db import get_connection


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def log_audit_event(
    username: str,
    role: str,
    action: str,
    entity_type: str,
    entity_id: str = "",
    details: str = "",
    is_replay: bool = False,
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (event_time, username, role, action, entity_type, entity_id, details, is_replay)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (utc_now_iso(), username, role, action, entity_type, str(entity_id), details, int(is_replay)),
        )


def get_setting(key: str, default: str = "", db_path: Path | str | None = None) -> str:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM system_settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str, updated_by: str, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO system_settings (key, value, updated_by, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (key, str(value), updated_by, utc_now_iso()),
        )


def record_dataset(
    name: str,
    source_type: str,
    source_note: str,
    raw_path: str,
    processed_path: str | None,
    row_count: int,
    machine_count: int,
    failure_count: int,
    uploaded_by: str,
    quality_summary: dict[str, Any],
    db_path: Path | str | None = None,
) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO datasets (
                name, source_type, source_note, raw_path, processed_path,
                row_count, machine_count, failure_count, uploaded_by, uploaded_at, quality_summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                source_type,
                source_note,
                raw_path,
                processed_path,
                int(row_count),
                int(machine_count),
                int(failure_count),
                uploaded_by,
                utc_now_iso(),
                json.dumps(quality_summary, default=str),
            ),
        )
        return int(cur.lastrowid)


def list_datasets(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["quality_summary"] = json.loads(item.get("quality_summary_json") or "{}")
        result.append(item)
    return result


def list_model_versions(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metrics"] = json.loads(item.get("metrics_json") or "{}")
        item["feature_names"] = json.loads(item.get("feature_names_json") or "[]")
        result.append(item)
    return result


def get_active_model(db_path: Path | str | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["metrics"] = json.loads(item.get("metrics_json") or "{}")
    item["feature_names"] = json.loads(item.get("feature_names_json") or "[]")
    return item


def set_active_model(model_version_id: int, db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("UPDATE model_versions SET is_active = 0")
        conn.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (int(model_version_id),))


def list_audit_logs(limit: int = 200, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]
