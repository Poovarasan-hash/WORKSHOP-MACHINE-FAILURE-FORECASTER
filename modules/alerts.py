"""Actionable alert management module."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from database.db import get_connection
from database.models import utc_now_iso


def generate_alerts_from_predictions(
    predictions: list[dict[str, Any]],
    min_risk_levels: set[str] | None = None,
    dataset_id: int | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Create actionable alerts for HIGH/CRITICAL risk machines, scoped to dataset_id."""
    targets = min_risk_levels or {"HIGH RISK", "CRITICAL RISK"}
    created = 0
    with get_connection(db_path) as conn:
        for pred in predictions:
            risk = pred.get("risk_level", "")
            if risk not in targets:
                continue
            ds_id = dataset_id if dataset_id is not None else pred.get("dataset_id")
            code = f"ALT-{pred['machine_id']}-{uuid.uuid4().hex[:6].upper()}"
            conn.execute(
                """
                INSERT INTO alerts (
                    dataset_id, alert_code, machine_id, risk_level, failure_probability,
                    estimated_lead_hours, confidence_note, important_factors_json,
                    recommended_action, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    ds_id,
                    code,
                    str(pred["machine_id"]),
                    risk,
                    float(pred.get("failure_probability", 0.0)),
                    float(pred.get("estimated_lead_hours", 0.0)) if pred.get("estimated_lead_hours") is not None else None,
                    pred.get("confidence_note", ""),
                    json.dumps(pred.get("top_factors", [])),
                    pred.get("recommended_action", ""),
                    utc_now_iso(),
                ),
            )
            created += 1
    return created


def list_alerts(
    status_filter: str | None = None,
    dataset_id: int | None = None,
    limit: int = 200,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status_filter and status_filter != "all":
        clauses.append("status = ?")
        params.append(status_filter)
    if dataset_id is not None:
        clauses.append("dataset_id = ?")
        params.append(int(dataset_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM alerts {where_sql} ORDER BY id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["important_factors"] = json.loads(item.get("important_factors_json") or "[]")
        out.append(item)
    return out


def acknowledge_alert(
    alert_id: int,
    actor_username: str,
    note: str = "",
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE alerts
            SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ?, override_note = ?
            WHERE id = ?
            """,
            (actor_username, utc_now_iso(), note.strip(), int(alert_id)),
        )


def resolve_alert(
    alert_id: int,
    actor_username: str,
    note: str = "",
    db_path: Path | str | None = None,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE alerts
            SET status = 'resolved', acknowledged_by = ?, acknowledged_at = ?, override_note = ?
            WHERE id = ?
            """,
            (actor_username, utc_now_iso(), note.strip(), int(alert_id)),
        )
