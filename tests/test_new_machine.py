"""AT-02: New machine with no failure history tests."""

import pandas as pd

from modules.preprocessing import assess_machine_history


def test_at02_new_machine_insufficient_history() -> None:
    df = pd.DataFrame(
        [
            {"machine_id": "M-NEW", "timestamp": f"2026-01-0{i} 08:00", "operating_hours": i * 12, "temperature": 62, "vibration": 2.1, "load": 58, "maintenance_event": 0, "fault_date": "", "censoring_flag": 0}
            for i in range(1, 7)
        ]
    )
    info = assess_machine_history(df, "M-NEW")
    assert info["insufficient_history"] is True
    assert info["failure_count"] == 0
    assert "no recorded failure history" in info["reason"].lower()
