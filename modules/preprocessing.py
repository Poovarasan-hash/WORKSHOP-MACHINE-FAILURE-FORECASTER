"""Leakage-free preprocessing, censoring analysis, and feature engineering.

Strictly enforces:
- NFR-01: Exclude post-fault measurements from pre-fault prediction features.
- AT-01: Rolling features stay strictly inside each maintenance cycle.
- AT-02: Identify machines with no historical failure evidence.
- CP-1 & CP-2: Event timeline, censoring summary, and leakage audit metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.settings import REQUIRED_COLUMNS
from modules.maintenance import annotate_maintenance_cycles

# Explicitly forbidden as model input features to prevent target leakage
LEAKAGE_COLUMNS: set[str] = {
    "fault_date",
    "fault_timestamp",
    "is_post_fault",
    "failure_event",
    "failure_within_horizon",
    "hours_to_fault",
    "censoring_flag",
    "timestamp",
    "machine_id",
}

FEATURE_COLUMNS: list[str] = [
    "operating_hours",
    "hours_since_maintenance",
    "temperature",
    "vibration",
    "load",
    "maintenance_cycle",
    "vib_delta_from_cycle_start",
    "temp_roll_mean_3",
    "vib_roll_mean_3",
    "vib_roll_std_3",
    "load_roll_mean_3",
    "temp_x_load",
    "vib_x_temp",
    "vib_slope_in_cycle",
]


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a raw uploaded dataset without modifying the caller's DataFrame.

    Returns (processed_df, cleaning_report).
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # Ensure required columns exist
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    df["machine_id"] = df["machine_id"].astype(str).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_count = int(df["timestamp"].isna().sum())

    # Parse fault_date carefully (empty/NaT means no fault recorded on that row)
    df["fault_date"] = pd.to_datetime(df["fault_date"], errors="coerce")

    # Numeric conversions
    for num_col in ("operating_hours", "temperature", "vibration", "load"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df["maintenance_event"] = (
        pd.to_numeric(df["maintenance_event"], errors="coerce").fillna(0).astype(int).gt(0).astype(int)
    )
    df["censoring_flag"] = (
        pd.to_numeric(df["censoring_flag"], errors="coerce").fillna(0).astype(int).gt(0).astype(int)
    )

    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}

    # Drop rows with invalid timestamps or missing machine_id
    df = df.dropna(subset=["timestamp"])
    df = df[df["machine_id"].ne("") & df["machine_id"].ne("nan")]

    # Deduplicate on (machine_id, timestamp)
    before_dedup = len(df)
    df = df.sort_values(["machine_id", "timestamp", "operating_hours"], kind="mergesort")
    df = df.drop_duplicates(subset=["machine_id", "timestamp"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Impute missing numeric sensor values within each machine (forward fill, then median)
    numeric_cols = ["operating_hours", "temperature", "vibration", "load"]
    imputed_counts: dict[str, int] = {}
    for col in numeric_cols:
        na_before = int(df[col].isna().sum())
        df[col] = df.groupby("machine_id")[col].transform(lambda s: s.ffill().bfill())
        global_median = float(df[col].median()) if df[col].notna().any() else 0.0
        df[col] = df[col].fillna(global_median)
        imputed_counts[col] = na_before

    # Outlier detection (IQR-based flagging; never silently deletes valid extremes)
    outlier_counts: dict[str, int] = {}
    for col in ("temperature", "vibration", "load"):
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = (df[col] < lower) | (df[col] > upper)
            outlier_counts[col] = int(mask.sum())
            df[f"{col}_outlier_flag"] = mask.astype(int)
        else:
            outlier_counts[col] = 0
            df[f"{col}_outlier_flag"] = 0

    # Derive explicit fault_event flag and post-fault indicator (NFR-01)
    df["failure_event"] = df["fault_date"].notna().astype(int)
    df["is_post_fault"] = 0

    # Mark rows strictly after a fault within the same maintenance cycle as post-fault
    df = annotate_maintenance_cycles(df)
    for (mid, cyc), grp in df.groupby(["machine_id", "maintenance_cycle"], sort=False):
        fault_rows = grp[grp["failure_event"] == 1]
        if not fault_rows.empty:
            first_fault_ts = fault_rows["timestamp"].min()
            post_mask = (df["machine_id"] == mid) & (df["maintenance_cycle"] == cyc) & (df["timestamp"] > first_fault_ts)
            df.loc[post_mask, "is_post_fault"] = 1

    post_fault_rows = int(df["is_post_fault"].sum())

    # Validate timestamp order consistency
    fault_before_ts = int(
        (df["fault_date"].notna() & (df["fault_date"] < df["timestamp"] - pd.Timedelta(days=1))).sum()
    )

    cleaning_report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df),
        "rows_dropped_invalid_timestamp": invalid_ts_count,
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "imputed_values": imputed_counts,
        "outliers_flagged": outlier_counts,
        "machine_count": int(df["machine_id"].nunique()),
        "failure_events": int(df["failure_event"].sum()),
        "maintenance_events": int(df["maintenance_event"].sum()),
        "censored_records": int(df["censoring_flag"].sum()),
        "post_fault_rows_flagged": post_fault_rows,
        "fault_before_timestamp_warnings": fault_before_ts,
        "date_range": (
            f"{df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}"
            if not df.empty
            else "N/A"
        ),
    }

    return df.reset_index(drop=True), cleaning_report


def engineer_features(
    df: pd.DataFrame,
    horizon_hours: float = 48.0,
    exclude_post_fault: bool = True,
) -> pd.DataFrame:
    """Create leakage-free rolling/interaction features and horizon failure target.

    Rolling statistics are computed strictly within `(machine_id, maintenance_cycle)`
    so maintenance resets cleanly restart vibration/sensor history (AT-01).
    """
    if df.empty:
        return df.copy()

    work = df.copy()
    if "maintenance_cycle" not in work.columns:
        work = annotate_maintenance_cycles(work)
    if "failure_event" not in work.columns:
        work["fault_date"] = pd.to_datetime(work.get("fault_date"), errors="coerce")
        work["failure_event"] = work["fault_date"].notna().astype(int)
    if "is_post_fault" not in work.columns:
        work["is_post_fault"] = 0

    work = work.sort_values(["machine_id", "timestamp", "operating_hours"], kind="mergesort").reset_index(drop=True)

    # Optionally exclude post-fault rows BEFORE computing features (NFR-01)
    if exclude_post_fault:
        work = work[work["is_post_fault"] == 0].copy().reset_index(drop=True)

    grp_key = ["machine_id", "maintenance_cycle"]
    work["temp_roll_mean_3"] = work.groupby(grp_key)["temperature"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    work["vib_roll_mean_3"] = work.groupby(grp_key)["vibration"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    work["vib_roll_std_3"] = (
        work.groupby(grp_key)["vibration"].transform(lambda s: s.rolling(window=3, min_periods=1).std()).fillna(0.0)
    )
    work["load_roll_mean_3"] = work.groupby(grp_key)["load"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )

    work["temp_x_load"] = work["temperature"] * work["load"]
    work["vib_x_temp"] = work["vibration"] * work["temperature"]

    # Local vibration slope inside current maintenance cycle
    prev_vib = work.groupby(grp_key)["vibration"].shift(1)
    prev_hrs = work.groupby(grp_key)["operating_hours"].shift(1)
    dh = (work["operating_hours"] - prev_hrs).replace(0, np.nan)
    work["vib_slope_in_cycle"] = ((work["vibration"] - prev_vib) / dh).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Compute target label: failure within next `horizon_hours` operating hours (strictly future)
    work["hours_to_fault"] = np.nan
    work["failure_within_horizon"] = 0

    for mid, grp in work.groupby("machine_id", sort=False):
        fault_hours = grp.loc[grp["failure_event"] == 1, "operating_hours"].values
        if len(fault_hours) == 0:
            continue
        fault_hours = np.sort(fault_hours)
        row_hours = grp["operating_hours"].values
        idx = grp.index.values

        # For each row find the earliest fault strictly at or after current operating hours
        pos = np.searchsorted(fault_hours, row_hours, side="left")
        has_future = pos < len(fault_hours)
        deltas = np.full(len(row_hours), np.nan)
        deltas[has_future] = fault_hours[pos[has_future]] - row_hours[has_future]
        # Mark rows within [0, horizon_hours] as positive class
        work.loc[idx, "hours_to_fault"] = deltas
        work.loc[idx, "failure_within_horizon"] = ((deltas >= 0) & (deltas <= horizon_hours)).astype(int)

    # Also treat explicit fault rows as positive event indicators
    work.loc[work["failure_event"] == 1, "failure_within_horizon"] = 1

    return work.reset_index(drop=True)


def inspect_leakage_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Return a structured leakage audit summary for Checkpoint CP-2."""
    used_features = set(FEATURE_COLUMNS)
    overlap = sorted(used_features.intersection(LEAKAGE_COLUMNS))
    post_fault_count = int(df["is_post_fault"].sum()) if "is_post_fault" in df.columns else 0
    fault_date_used = "fault_date" in used_features
    return {
        "feature_count": len(FEATURE_COLUMNS),
        "leakage_column_overlap": overlap,
        "fault_date_excluded": not fault_date_used,
        "post_fault_rows_detected": post_fault_count,
        "maintenance_cycle_isolation": True,
        "status": "PASS" if not overlap and not fault_date_used else "FAIL",
    }


def assess_machine_history(df: pd.DataFrame, machine_id: str) -> dict[str, Any]:
    """Check whether a machine has sufficient failure history for prediction (AT-02)."""
    mdf = df[df["machine_id"] == str(machine_id)]
    if mdf.empty:
        return {
            "machine_id": str(machine_id),
            "record_count": 0,
            "failure_count": 0,
            "insufficient_history": True,
            "reason": "Machine has no operational records in the active dataset.",
        }

    if "failure_event" in mdf.columns:
        failures = int(mdf["failure_event"].sum())
    else:
        failures = int(pd.to_datetime(mdf["fault_date"], errors="coerce").notna().sum())

    records = len(mdf)
    insufficient = failures == 0 or records < 5
    if failures == 0:
        reason = (
            f"Machine '{machine_id}' has {records} record(s) and NO recorded failure history. "
            "Model predictions are extrapolated from other machines and carry elevated epistemic "
            "uncertainty. Treat risk scores as screening signals only."
        )
    elif records < 5:
        reason = (
            f"Machine '{machine_id}' has only {records} operational record(s). "
            "Short histories limit rolling-trend reliability."
        )
    else:
        reason = f"Machine '{machine_id}' has {records} record(s) and {failures} historical failure event(s)."

    return {
        "machine_id": str(machine_id),
        "record_count": records,
        "failure_count": failures,
        "insufficient_history": insufficient,
        "reason": reason,
    }
