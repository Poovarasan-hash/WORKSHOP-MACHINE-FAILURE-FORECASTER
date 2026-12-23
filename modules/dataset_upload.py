"""CSV dataset upload, column mapping, validation, and data-quality reporting.

Preserves original raw CSV files separately from processed CSV files.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import (
    COLUMN_ALIASES,
    PROCESSED_UPLOAD_DIR,
    RAW_UPLOAD_DIR,
    REQUIRED_COLUMNS,
)
from database.models import record_dataset
from modules.preprocessing import clean_dataset


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_").lower() or "dataset"


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Automatically suggest reasonable mapping from uploaded CSV columns to required schema."""
    normalized = {c: re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in columns}
    mapping: dict[str, str | None] = {}

    for target in REQUIRED_COLUMNS:
        aliases = COLUMN_ALIASES.get(target, [target])
        match: str | None = None
        # Exact normalized match first
        for col, norm in normalized.items():
            if norm == target or norm in aliases:
                match = col
                break
        # Substring fallback
        if match is None:
            for col, norm in normalized.items():
                if any(alias in norm for alias in aliases):
                    match = col
                    break
        mapping[target] = match
    return mapping


def apply_column_mapping(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """Apply a user-verified mapping dictionary to produce a DataFrame with canonical columns."""
    out = pd.DataFrame()
    for target in REQUIRED_COLUMNS:
        src = mapping.get(target)
        if src and src in df.columns:
            out[target] = df[src]
        else:
            # Optional defaults only for fault_date / censoring_flag if absent
            if target == "fault_date":
                out[target] = pd.NaT
            elif target in ("maintenance_event", "censoring_flag"):
                out[target] = 0
            else:
                raise ValueError(f"Required column '{target}' is not mapped.")
    return out


def save_raw_and_processed_dataset(
    raw_bytes: bytes,
    raw_df: pd.DataFrame,
    mapping: dict[str, str | None],
    dataset_name: str,
    source_type: str,
    source_note: str,
    uploaded_by: str,
    db_path: Path | str | None = None,
) -> tuple[int, pd.DataFrame, dict[str, Any]]:
    """Persist raw CSV untouched, run cleaning, save processed CSV, and log metadata in SQLite."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(dataset_name)

    RAW_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    raw_file = RAW_UPLOAD_DIR / f"{slug}_{ts}_raw.csv"
    raw_file.write_bytes(raw_bytes)

    mapped_df = apply_column_mapping(raw_df, mapping)
    processed_df, cleaning_report = clean_dataset(mapped_df)

    processed_file = PROCESSED_UPLOAD_DIR / f"{slug}_{ts}_processed.csv"
    processed_df.to_csv(processed_file, index=False)

    dataset_id = record_dataset(
        name=dataset_name.strip() or f"Dataset {ts}",
        source_type=source_type,
        source_note=source_note.strip(),
        raw_path=str(raw_file),
        processed_path=str(processed_file),
        row_count=cleaning_report["cleaned_rows"],
        machine_count=cleaning_report["machine_count"],
        failure_count=cleaning_report["failure_events"],
        uploaded_by=uploaded_by,
        quality_summary=cleaning_report,
        db_path=db_path,
    )
    return dataset_id, processed_df, cleaning_report


def generate_data_quality_markdown(report: dict[str, Any], dataset_name: str, source_type: str) -> str:
    """Create a readable data quality report summary."""
    lines = [
        f"# Data Quality Report — {dataset_name}",
        f"- **Source Classification**: `{source_type}`",
        f"- **Initial Rows**: {report.get('initial_rows', 0)}",
        f"- **Cleaned Rows**: {report.get('cleaned_rows', 0)}",
        f"- **Unique Machines**: {report.get('machine_count', 0)}",
        f"- **Date Range**: {report.get('date_range', 'N/A')}",
        f"- **Invalid Timestamps Dropped**: {report.get('rows_dropped_invalid_timestamp', 0)}",
        f"- **Duplicate Records Removed**: {report.get('duplicates_removed', 0)}",
        f"- **Failure Events**: {report.get('failure_events', 0)}",
        f"- **Maintenance Events**: {report.get('maintenance_events', 0)}",
        f"- **Right-Censored Records**: {report.get('censored_records', 0)}",
        f"- **Post-Fault Rows Flagged (Excluded from Training)**: {report.get('post_fault_rows_flagged', 0)}",
        "",
        "## Imputed Missing Values",
    ]
    for col, cnt in (report.get("imputed_values") or {}).items():
        lines.append(f"- `{col}`: {cnt}")
    lines.append("")
    lines.append("## Outliers Flagged (IQR Rule)")
    for col, cnt in (report.get("outliers_flagged") or {}).items():
        lines.append(f"- `{col}`: {cnt}")
    return "\n".join(lines)
