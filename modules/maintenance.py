"""Maintenance event detection and reset boundary handling (AT-01).

When a machine undergoes maintenance (`maintenance_event == 1`), a new
maintenance cycle begins so post-maintenance sensor readings (such as vibration)
are interpreted relative to the reset boundary rather than blended with
pre-maintenance wear trends.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def annotate_maintenance_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by machine and timestamp and assign maintenance reset cycle metadata.

    Adds columns:
    - maintenance_cycle: integer incrementing at each maintenance_event per machine.
    - hours_since_maintenance: operating hours elapsed since the start of the current cycle.
    - vib_baseline_in_cycle: first/baseline vibration reading of the current cycle.
    - vib_delta_from_cycle_start: current vibration minus cycle start vibration.
    - reset_boundary_flag: True on rows where a maintenance reset occurs.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["maintenance_event"] = pd.to_numeric(out["maintenance_event"], errors="coerce").fillna(0).astype(int)
    out["maintenance_event"] = (out["maintenance_event"] > 0).astype(int)
    out["operating_hours"] = pd.to_numeric(out["operating_hours"], errors="coerce")
    out["vibration"] = pd.to_numeric(out["vibration"], errors="coerce")

    out = out.sort_values(["machine_id", "timestamp", "operating_hours"], kind="mergesort").reset_index(drop=True)

    out["maintenance_cycle"] = out.groupby("machine_id")["maintenance_event"].cumsum()
    out["reset_boundary_flag"] = out["maintenance_event"] == 1

    cycle_start_hours = out.groupby(["machine_id", "maintenance_cycle"])["operating_hours"].transform("first")
    out["hours_since_maintenance"] = (out["operating_hours"] - cycle_start_hours).clip(lower=0.0)

    cycle_start_vib = out.groupby(["machine_id", "maintenance_cycle"])["vibration"].transform("first")
    out["vib_baseline_in_cycle"] = cycle_start_vib
    out["vib_delta_from_cycle_start"] = out["vibration"] - cycle_start_vib

    # Flag sharp post-maintenance vibration drop for verification reporting
    out["post_maintenance_drop"] = False
    prev_vib = out.groupby("machine_id")["vibration"].shift(1)
    drop_mask = out["reset_boundary_flag"] & prev_vib.notna() & (out["vibration"] < prev_vib * 0.85)
    out.loc[drop_mask, "post_maintenance_drop"] = True

    return out


def summarize_maintenance_history(df: pd.DataFrame, machine_id: str | None = None) -> pd.DataFrame:
    """Return a clean summary table of maintenance events and pre/post vibration."""
    annotated = annotate_maintenance_cycles(df)
    if machine_id is not None:
        annotated = annotated[annotated["machine_id"] == machine_id].copy()

    if annotated.empty:
        return pd.DataFrame(
            columns=[
                "machine_id",
                "timestamp",
                "operating_hours",
                "maintenance_cycle",
                "pre_maint_vibration",
                "post_maint_vibration",
                "vibration_change_pct",
                "reset_detected",
            ]
        )

    annotated["pre_maint_vibration"] = annotated.groupby("machine_id")["vibration"].shift(1)
    events = annotated[annotated["reset_boundary_flag"]].copy()
    if events.empty:
        return pd.DataFrame(
            columns=[
                "machine_id",
                "timestamp",
                "operating_hours",
                "maintenance_cycle",
                "pre_maint_vibration",
                "post_maint_vibration",
                "vibration_change_pct",
                "reset_detected",
            ]
        )

    events["post_maint_vibration"] = events["vibration"]
    denom = events["pre_maint_vibration"].replace(0, np.nan)
    events["vibration_change_pct"] = ((events["post_maint_vibration"] - events["pre_maint_vibration"]) / denom * 100.0).round(2)
    events["reset_detected"] = np.where(events["post_maintenance_drop"], "Yes (Vibration Reset)", "Cycle Reset Logged")

    cols = [
        "machine_id",
        "timestamp",
        "operating_hours",
        "maintenance_cycle",
        "pre_maint_vibration",
        "post_maint_vibration",
        "vibration_change_pct",
        "reset_detected",
    ]
    return events[cols].sort_values(["timestamp", "machine_id"], ascending=[False, True]).reset_index(drop=True)


def verify_reset_boundary(df_machine: pd.DataFrame) -> dict[str, Any]:
    """Inspect a single machine's trace to report maintenance reset behavior (AT-01)."""
    annotated = annotate_maintenance_cycles(df_machine)
    num_events = int(annotated["reset_boundary_flag"].sum())
    num_cycles = int(annotated["maintenance_cycle"].nunique()) if not annotated.empty else 0
    drops = int(annotated["post_maintenance_drop"].sum())

    return {
        "machine_id": str(annotated["machine_id"].iloc[0]) if not annotated.empty else "N/A",
        "maintenance_events": num_events,
        "distinct_cycles": num_cycles,
        "vibration_resets_detected": drops,
        "boundary_respected": num_cycles == (num_events + 1) or (num_events > 0 and num_cycles >= num_events),
        "message": (
            f"Detected {num_events} maintenance event(s) creating {num_cycles} isolated cycle(s); "
            f"{drops} showed a >=15% vibration drop confirming post-maintenance reset."
            if num_events > 0
            else "No maintenance events found in this machine trace."
        ),
    }
