"""Capacity-aware inspection scheduling system (AT-03, CP-4, CP-5).

Ranks machines by failure risk and optional priority multiplier, allocates
available technician hours honestly, and explicitly reports unscheduled
high-risk machines and missed-event trade-offs when capacity is limited.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from database.db import get_connection
from database.models import utc_now_iso


def build_inspection_schedule(
    predictions: list[dict[str, Any]],
    total_technicians: int,
    available_hours: float,
    inspection_duration_hours: float = 2.5,
    machine_priorities: dict[str, float] | None = None,
    requirement_notes: dict[str, str] | None = None,
    include_low_risk: bool = False,
) -> dict[str, Any]:
    """Compute a recommended inspection schedule under finite technician capacity.

    Never claims every high-risk machine can be inspected when hours are constrained.
    """
    tech_count = max(0, int(total_technicians))
    cap_hours = max(0.0, float(available_hours))
    duration = max(0.25, float(inspection_duration_hours))
    priorities = machine_priorities or {}
    notes = requirement_notes or {}

    effective_capacity = round(cap_hours, 2) if tech_count > 0 else 0.0
    max_inspections = int(effective_capacity // duration) if tech_count > 0 and duration > 0 else 0

    # Filter candidate machines
    candidates = []
    for p in predictions:
        risk = p.get("human_override_risk") or p.get("risk_level", "LOW RISK")
        if not include_low_risk and risk == "LOW RISK":
            continue
        mid = str(p["machine_id"])
        prob = float(p.get("failure_probability", 0.0))
        mult = float(priorities.get(mid, 1.0))
        priority_score = prob * mult
        candidates.append(
            {
                "machine_id": mid,
                "risk_level": risk,
                "failure_probability": prob,
                "priority_multiplier": mult,
                "priority_score": round(priority_score, 4),
                "requirement_note": notes.get(
                    mid,
                    "Vibration check, thermal scan, lubrication & bearing review"
                    if risk in ("CRITICAL RISK", "HIGH RISK")
                    else "Standard preventive checklist",
                ),
                "insufficient_history": bool(p.get("insufficient_history", False)),
            }
        )

    candidates.sort(key=lambda c: (c["priority_score"], c["failure_probability"]), reverse=True)

    tech_names = [f"Tech-{i + 1}" for i in range(tech_count)]
    tech_load = {t: 0.0 for t in tech_names}

    scheduled: list[dict[str, Any]] = []
    unscheduled: list[dict[str, Any]] = []
    used_hours = 0.0

    for rank, cand in enumerate(candidates, start=1):
        if len(scheduled) < max_inspections and tech_names and (used_hours + duration <= effective_capacity + 1e-9):
            # Assign to least-loaded technician
            assigned = min(tech_names, key=lambda t: tech_load[t])
            tech_load[assigned] += duration
            used_hours += duration
            scheduled.append(
                {
                    "priority_rank": rank,
                    "machine_id": cand["machine_id"],
                    "risk_level": cand["risk_level"],
                    "failure_probability": cand["failure_probability"],
                    "priority_score": cand["priority_score"],
                    "assigned_technician": assigned,
                    "estimated_hours": duration,
                    "status": "scheduled",
                    "requirement_note": cand["requirement_note"],
                }
            )
        else:
            unscheduled.append(
                {
                    "priority_rank": rank,
                    "machine_id": cand["machine_id"],
                    "risk_level": cand["risk_level"],
                    "failure_probability": cand["failure_probability"],
                    "priority_score": cand["priority_score"],
                    "assigned_technician": "Unassigned (Capacity Limit)",
                    "estimated_hours": duration,
                    "status": "unscheduled_capacity",
                    "requirement_note": cand["requirement_note"],
                }
            )

    high_risk_candidates = [c for c in candidates if c["risk_level"] in ("HIGH RISK", "CRITICAL RISK")]
    unscheduled_high_risk = [u for u in unscheduled if u["risk_level"] in ("HIGH RISK", "CRITICAL RISK")]
    missed_expected_events = round(sum(u["failure_probability"] for u in unscheduled), 2)
    utilization_pct = round((used_hours / effective_capacity * 100.0), 1) if effective_capacity > 0 else 0.0

    if unscheduled_high_risk:
        tradeoff_summary = (
            f"Capacity shortfall: {len(unscheduled_high_risk)} of {len(high_risk_candidates)} HIGH/CRITICAL "
            f"risk machine(s) cannot be inspected within {effective_capacity:.1f} available technician hours. "
            f"Estimated expected uninspected failure exposure: {missed_expected_events:.2f} event(s). "
            "Consider adding technician hours, shortening inspection scope, or deferring lower-risk units."
        )
    elif not candidates:
        tradeoff_summary = "No machines meet the selected risk criteria for inspection scheduling."
    else:
        tradeoff_summary = (
            f"All {len(high_risk_candidates)} HIGH/CRITICAL risk candidate(s) fit within the "
            f"{effective_capacity:.1f} hour capacity window ({utilization_pct:.1f}% utilized)."
        )

    return {
        "total_technicians": tech_count,
        "available_hours": effective_capacity,
        "inspection_duration_hours": duration,
        "max_inspections": max_inspections,
        "scheduled": scheduled,
        "unscheduled": unscheduled,
        "scheduled_count": len(scheduled),
        "pending_count": len(unscheduled),
        "unscheduled_high_risk_count": len(unscheduled_high_risk),
        "used_hours": round(used_hours, 2),
        "capacity_utilization_pct": utilization_pct,
        "missed_expected_events": missed_expected_events,
        "tradeoff_summary": tradeoff_summary,
        "technician_load": {k: round(v, 2) for k, v in tech_load.items()},
    }


def save_schedule_to_db(
    schedule_result: dict[str, Any],
    updated_by: str,
    db_path: Path | str | None = None,
) -> int:
    now = utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO inspection_configs (
                total_technicians, available_hours, inspection_duration_hours, updated_by, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                int(schedule_result["total_technicians"]),
                float(schedule_result["available_hours"]),
                float(schedule_result["inspection_duration_hours"]),
                updated_by,
                now,
            ),
        )
        config_id = int(cur.lastrowid)
        for row in schedule_result["scheduled"] + schedule_result["unscheduled"]:
            conn.execute(
                """
                INSERT INTO inspection_schedules (
                    config_id, machine_id, priority_rank, risk_level, failure_probability,
                    assigned_technician, estimated_hours, status, requirement_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config_id,
                    row["machine_id"],
                    int(row["priority_rank"]),
                    row["risk_level"],
                    float(row["failure_probability"]),
                    row["assigned_technician"],
                    float(row["estimated_hours"]),
                    row["status"],
                    row["requirement_note"],
                    now,
                ),
            )
    return config_id
