"""Audit trail and offline replay helpers (NFR-03)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from database.models import list_audit_logs, log_audit_event


def record_event(
    user: dict[str, Any],
    action: str,
    entity_type: str,
    entity_id: str = "",
    details: str = "",
    is_replay: bool = False,
    db_path: Path | str | None = None,
) -> None:
    log_audit_event(
        username=user.get("username", "system"),
        role=user.get("role", "user"),
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        details=details,
        is_replay=is_replay,
        db_path=db_path,
    )


def get_audit_dataframe(limit: int = 250, db_path: Path | str | None = None) -> pd.DataFrame:
    rows = list_audit_logs(limit=limit, db_path=db_path)
    if not rows:
        return pd.DataFrame(
            columns=["id", "event_time", "username", "role", "action", "entity_type", "entity_id", "details", "is_replay"]
        )
    df = pd.DataFrame(rows)
    df["mode"] = df["is_replay"].map({1: "Offline Replay", 0: "Live"})
    return df
