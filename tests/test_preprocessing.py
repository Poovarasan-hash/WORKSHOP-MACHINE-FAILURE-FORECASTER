"""Preprocessing and leakage prevention tests (NFR-01, CP-2)."""

import pandas as pd

from modules.preprocessing import (
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    clean_dataset,
    engineer_features,
    inspect_leakage_audit,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"machine_id": "M-1", "timestamp": "2026-01-01 08:00", "operating_hours": 100, "temperature": 65, "vibration": 2.1, "load": 60, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},
            {"machine_id": "M-1", "timestamp": "2026-01-01 08:00", "operating_hours": 100, "temperature": 65, "vibration": 2.1, "load": 60, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},  # duplicate
            {"machine_id": "M-1", "timestamp": "2026-01-02 08:00", "operating_hours": 124, "temperature": 78, "vibration": 4.5, "load": 82, "maintenance_event": 0, "fault_date": "2026-01-02 08:00", "censoring_flag": 0},
            {"machine_id": "M-1", "timestamp": "2026-01-03 08:00", "operating_hours": 148, "temperature": 90, "vibration": 8.0, "load": 90, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},  # post-fault!
            {"machine_id": "M-1", "timestamp": "2026-01-04 08:00", "operating_hours": 172, "temperature": 60, "vibration": 1.9, "load": 55, "maintenance_event": 1, "fault_date": "", "censoring_flag": 1},
        ]
    )


def test_clean_removes_duplicates_and_flags_post_fault() -> None:
    cleaned, report = clean_dataset(_sample_df())
    assert report["duplicates_removed"] == 1
    assert report["post_fault_rows_flagged"] == 1
    # Row at 2026-01-03 should be flagged as post-fault
    post = cleaned[cleaned["timestamp"] == pd.Timestamp("2026-01-03 08:00")]
    assert int(post["is_post_fault"].iloc[0]) == 1


def test_leakage_audit_excludes_fault_date() -> None:
    cleaned, _ = clean_dataset(_sample_df())
    audit = inspect_leakage_audit(cleaned)
    assert audit["status"] == "PASS"
    assert audit["fault_date_excluded"] is True
    assert not set(FEATURE_COLUMNS).intersection(LEAKAGE_COLUMNS)

    feat = engineer_features(cleaned, horizon_hours=48.0, exclude_post_fault=True)
    assert int(feat["is_post_fault"].sum()) == 0
