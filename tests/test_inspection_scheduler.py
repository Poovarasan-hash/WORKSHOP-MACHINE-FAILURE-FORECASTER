"""AT-03: Reduced technician capacity & missed-event trade-off tests."""

from modules.inspection_scheduler import build_inspection_schedule


def test_at03_reduced_technician_capacity() -> None:
    preds = [
        {"machine_id": "M-1", "risk_level": "CRITICAL RISK", "failure_probability": 0.90},
        {"machine_id": "M-2", "risk_level": "HIGH RISK", "failure_probability": 0.72},
        {"machine_id": "M-3", "risk_level": "HIGH RISK", "failure_probability": 0.65},
        {"machine_id": "M-4", "risk_level": "MEDIUM RISK", "failure_probability": 0.40},
        {"machine_id": "M-5", "risk_level": "LOW RISK", "failure_probability": 0.12},
    ]

    ample = build_inspection_schedule(preds, total_technicians=3, available_hours=12.0, inspection_duration_hours=2.5)
    assert ample["scheduled_count"] == 4
    assert ample["unscheduled_high_risk_count"] == 0

    reduced = build_inspection_schedule(preds, total_technicians=1, available_hours=5.0, inspection_duration_hours=2.5)
    assert reduced["scheduled_count"] == 2
    assert reduced["unscheduled_high_risk_count"] == 1
    assert reduced["missed_expected_events"] > 0
    assert "capacity shortfall" in reduced["tradeoff_summary"].lower()
    # Highest-risk machines must be prioritized first
    assert [r["machine_id"] for r in reduced["scheduled"]] == ["M-1", "M-2"]
