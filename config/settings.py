"""Application settings and paths.

Uses relative paths from the project root so the application runs cleanly
both locally and on Streamlit Community Cloud.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
UPLOAD_DATA_DIR: Path = DATA_DIR / "uploads"
RAW_UPLOAD_DIR: Path = UPLOAD_DATA_DIR / "raw"
PROCESSED_UPLOAD_DIR: Path = UPLOAD_DATA_DIR / "processed"

MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
DATABASE_DIR: Path = BASE_DIR / "database"
ASSETS_DIR: Path = BASE_DIR / "assets"
IMAGES_DIR: Path = ASSETS_DIR / "images"

DB_PATH: Path = Path(os.getenv("WMFF_DB_PATH", str(DATABASE_DIR / "wmff.db")))

# Ensure required runtime directories exist
for _directory in (
    SAMPLE_DATA_DIR,
    UPLOAD_DATA_DIR,
    RAW_UPLOAD_DIR,
    PROCESSED_UPLOAD_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    DATABASE_DIR,
    IMAGES_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Application metadata
APP_NAME = "Workshop Machine Failure Forecaster"
APP_SHORT_NAME = "WMFF · Industrial AI"
PROJECT_CODE = "PREDICTIVE AI"
DOMAIN = "Predictive Maintenance & Uncertainty"

# Environment-based initial admin configuration (never hardcode production secrets)
INITIAL_ADMIN_USERNAME = os.getenv("WMFF_ADMIN_USERNAME", "admin")
INITIAL_ADMIN_EMAIL = os.getenv("WMFF_ADMIN_EMAIL", "admin@workshop.local")
INITIAL_ADMIN_PASSWORD = os.getenv("WMFF_ADMIN_PASSWORD", "")

# Required minimum dataset schema
REQUIRED_COLUMNS: list[str] = [
    "machine_id",
    "timestamp",
    "operating_hours",
    "temperature",
    "vibration",
    "load",
    "maintenance_event",
    "fault_date",
    "censoring_flag",
]

# Flexible column aliases for CSV mapping
COLUMN_ALIASES: dict[str, list[str]] = {
    "machine_id": ["machine_id", "machine", "asset_id", "equipment_id", "unit_id", "udi", "product_id"],
    "timestamp": ["timestamp", "time", "datetime", "date", "recorded_at", "event_time"],
    "operating_hours": ["operating_hours", "run_hours", "hours", "usage_hours", "age_hours", "tool_wear_min", "tool_wear"],
    "temperature": ["temperature", "temp", "process_temperature", "air_temperature", "process_temp_k", "temp_c"],
    "vibration": ["vibration", "vib", "vibration_rms", "vib_level", "torque_nm", "torque"],
    "load": ["load", "machine_load", "load_pct", "power_load", "rotational_speed_rpm", "speed"],
    "maintenance_event": ["maintenance_event", "maintenance", "maint_flag", "maint_event", "service_event", "is_maintenance"],
    "fault_date": ["fault_date", "failure_date", "fault_time", "failure_timestamp", "breakdown_date"],
    "censoring_flag": ["censoring_flag", "censored", "is_censored", "right_censored", "censor_flag", "machine_failure"],
}

# Risk classification thresholds (probability of failure within horizon)
RISK_THRESHOLDS = {
    "LOW": 0.25,
    "MEDIUM": 0.50,
    "HIGH": 0.75,
}

# Operational defaults
DEFAULT_HORIZON_HOURS = int(os.getenv("WMFF_DEFAULT_HORIZON_HOURS", "48"))
DEFAULT_TECHNICIANS = int(os.getenv("WMFF_DEFAULT_TECHNICIANS", "3"))
DEFAULT_TECH_HOURS = float(os.getenv("WMFF_DEFAULT_TECH_HOURS", "16.0"))
DEFAULT_INSPECTION_DURATION = float(os.getenv("WMFF_DEFAULT_INSPECTION_DURATION", "2.5"))

# Safety & uncertainty disclaimer (NFR-02)
UNCERTAINTY_DISCLAIMER = (
    "Predictions are probabilistic estimates conditioned on historical operational data and "
    "sensor distributions. This platform does NOT guarantee prevention of physical machine "
    "failures. Always combine model outputs with engineering judgment, physical inspection, "
    "and safety protocols."
)
