"""AT-01: Maintenance reset boundary handling tests."""

import pandas as pd

from modules.maintenance import annotate_maintenance_cycles, verify_reset_boundary
from modules.preprocessing import engineer_features


def test_at01_maintenance_reset_boundary() -> None:
    df = pd.DataFrame(
        [
            {"machine_id": "M-101", "timestamp": "2026-01-01 00:00", "operating_hours": 100, "temperature": 65, "vibration": 3.0, "load": 65, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},
            {"machine_id": "M-101", "timestamp": "2026-01-02 00:00", "operating_hours": 124, "temperature": 72, "vibration": 5.5, "load": 78, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},
            {"machine_id": "M-101", "timestamp": "2026-01-03 00:00", "operating_hours": 148, "temperature": 79, "vibration": 7.0, "load": 85, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0},
            # Maintenance occurs and vibration drops sharply
            {"machine_id": "M-101", "timestamp": "2026-01-04 00:00", "operating_hours": 172, "temperature": 60, "vibration": 2.0, "load": 60, "maintenance_event": 1, "fault_date": "", "censoring_flag": 0},
            {"machine_id": "M-101", "timestamp": "2026-01-05 00:00", "operating_hours": 196, "temperature": 61, "vibration": 2.2, "load": 62, "maintenance_event": 0, "fault_date": "", "censoring_flag": 1},
        ]
    )

    annotated = annotate_maintenance_cycles(df)
    assert list(annotated["maintenance_cycle"]) == [0, 0, 0, 1, 1]
    assert float(annotated.loc[3, "hours_since_maintenance"]) == 0.0
    assert bool(annotated.loc[3, "post_maintenance_drop"]) is True

    # Rolling mean inside cycle 1 must NOT include pre-maintenance 7.0 vibration
    feat = engineer_features(df, horizon_hours=48.0, exclude_post_fault=True)
    cycle1_first_roll = float(feat.loc[3, "vib_roll_mean_3"])
    assert cycle1_first_roll == 2.0

    report = verify_reset_boundary(df)
    assert report["boundary_respected"] is True
    assert report["vibration_resets_detected"] == 1
