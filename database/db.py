"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config.settings import DB_PATH


def get_db_path(custom_path: Path | str | None = None) -> Path:
    return Path(custom_path) if custom_path is not None else DB_PATH


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'user')) DEFAULT 'user',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_login TEXT
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK(source_type IN ('public_benchmark', 'user_uploaded', 'synthetic_demo')),
    source_note TEXT NOT NULL DEFAULT '',
    raw_path TEXT NOT NULL,
    processed_path TEXT,
    row_count INTEGER NOT NULL DEFAULT 0,
    machine_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    uploaded_by TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    quality_summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_tag TEXT NOT NULL UNIQUE,
    model_name TEXT NOT NULL,
    model_type TEXT NOT NULL,
    dataset_id INTEGER,
    artifact_path TEXT NOT NULL,
    split_strategy TEXT NOT NULL,
    horizon_hours REAL NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    feature_names_json TEXT NOT NULL DEFAULT '[]',
    trained_by TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    model_version_id INTEGER,
    machine_id TEXT NOT NULL,
    prediction_timestamp TEXT NOT NULL,
    horizon_hours REAL NOT NULL,
    failure_probability REAL NOT NULL,
    risk_level TEXT NOT NULL,
    confidence_note TEXT NOT NULL DEFAULT '',
    uncertainty_flag INTEGER NOT NULL DEFAULT 0,
    insufficient_history INTEGER NOT NULL DEFAULT 0,
    top_factors_json TEXT NOT NULL DEFAULT '[]',
    recommended_action TEXT NOT NULL DEFAULT '',
    human_override_risk TEXT,
    override_reason TEXT,
    overridden_by TEXT,
    created_by TEXT NOT NULL,
    is_replay INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE SET NULL,
    FOREIGN KEY (model_version_id) REFERENCES model_versions(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    alert_code TEXT NOT NULL UNIQUE,
    machine_id TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    failure_probability REAL NOT NULL,
    estimated_lead_hours REAL,
    confidence_note TEXT NOT NULL DEFAULT '',
    important_factors_json TEXT NOT NULL DEFAULT '[]',
    recommended_action TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN ('open', 'acknowledged', 'resolved', 'overridden')) DEFAULT 'open',
    acknowledged_by TEXT,
    acknowledged_at TEXT,
    override_note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inspection_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    total_technicians INTEGER NOT NULL,
    available_hours REAL NOT NULL,
    inspection_duration_hours REAL NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inspection_schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    config_id INTEGER,
    machine_id TEXT NOT NULL,
    priority_rank INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    failure_probability REAL NOT NULL,
    assigned_technician TEXT,
    estimated_hours REAL NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('scheduled', 'pending', 'unscheduled_capacity', 'completed')) DEFAULT 'scheduled',
    requirement_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (config_id) REFERENCES inspection_configs(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    action TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL DEFAULT '',
    details TEXT NOT NULL DEFAULT '',
    is_replay INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS system_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def init_db(db_path: Path | str | None = None) -> None:
    """Create all tables if they do not already exist and apply safe column migrations."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # Safe migration for existing databases missing alerts.dataset_id
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(alerts)").fetchall()}
        if "dataset_id" not in cols:
            conn.execute("ALTER TABLE alerts ADD COLUMN dataset_id INTEGER")
