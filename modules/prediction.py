"""Failure prediction module with honest uncertainty & AT-02 handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config.settings import RISK_THRESHOLDS
from database.db import get_connection
from database.models import utc_now_iso
from modules.preprocessing import assess_machine_history, engineer_features

FEATURE_LABELS: dict[str, str] = {
    "operating_hours": "Extended operating hours",
    "hours_since_maintenance": "Hours since last maintenance reset",
    "temperature": "High operating temperature",
    "vibration": "Elevated vibration level",
    "load": "Sustained machine load",
    "maintenance_cycle": "Cumulative maintenance cycles",
    "vib_delta_from_cycle_start": "Rising vibration since maintenance reset",
    "temp_roll_mean_3": "Rising temperature trend (3-step mean)",
    "vib_roll_mean_3": "Increasing vibration trend (3-step mean)",
    "vib_roll_std_3": "Unstable vibration variance",
    "load_roll_mean_3": "Sustained rolling load",
    "temp_x_load": "Combined thermal-load stress",
    "vib_x_temp": "Combined vibration-thermal stress",
    "vib_slope_in_cycle": "Accelerating vibration growth rate",
}


def classify_risk(probability: float) -> str:
    if probability >= RISK_THRESHOLDS["HIGH"]:
        return "CRITICAL RISK"
    if probability >= RISK_THRESHOLDS["MEDIUM"]:
        return "HIGH RISK"
    if probability >= RISK_THRESHOLDS["LOW"]:
        return "MEDIUM RISK"
    return "LOW RISK"


def recommended_action_for_risk(risk_level: str, insufficient_history: bool = False) -> str:
    if insufficient_history:
        return (
            "Collect additional baseline telemetry and perform a manual verification inspection. "
            "Do not rely solely on automated probability due to insufficient failure history."
        )
    if risk_level == "CRITICAL RISK":
        return "Immediate priority inspection required. Verify vibration, bearings, and thermal limits before next heavy shift."
    if risk_level == "HIGH RISK":
        return "Schedule preventive inspection within the current maintenance window and monitor sensor drift closely."
    if risk_level == "MEDIUM RISK":
        return "Increase monitoring frequency and queue for routine upcoming preventive maintenance."
    return "Continue normal operation with scheduled routine checks."


def load_model_bundle(artifact_path: str | Path) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def _compute_top_factors(
    row: pd.Series,
    feature_names: list[str],
    importances: dict[str, float],
    reference_means: dict[str, float],
    reference_stds: dict[str, float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for f in feature_names:
        val = float(row.get(f, 0.0)) if pd.notna(row.get(f, 0.0)) else 0.0
        mean = reference_means.get(f, 0.0)
        std = reference_stds.get(f, 1.0) or 1.0
        z = abs(val - mean) / std
        imp = float(importances.get(f, 0.0))
        score = imp * (1.0 + min(z, 3.0))
        scored.append(
            (
                score,
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f.replace("_", " ").title()),
                    "value": round(val, 3),
                    "importance": round(imp, 4),
                    "contribution_score": round(score, 4),
                },
            )
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def predict_machines(
    processed_df: pd.DataFrame,
    model_bundle: dict[str, Any],
    dataset_id: int | None = None,
    model_version_id: int | None = None,
    machine_ids: list[str] | None = None,
    horizon_hours: float | None = None,
    created_by: str = "system",
    is_replay: bool = False,
    persist: bool = False,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run real model inference on the latest pre-fault snapshot for each selected machine."""
    if processed_df.empty:
        return []

    eff_horizon = float(horizon_hours if horizon_hours is not None else model_bundle.get("horizon_hours", 48.0))
    pipe = model_bundle["pipeline"]
    feature_names: list[str] = model_bundle["feature_names"]
    importances: dict[str, float] = model_bundle.get("feature_importances", {})

    feat_df = engineer_features(processed_df, horizon_hours=eff_horizon, exclude_post_fault=True)
    if feat_df.empty:
        return []

    # Reference distribution for factor attribution
    ref_means = {f: float(feat_df[f].mean()) if f in feat_df.columns else 0.0 for f in feature_names}
    ref_stds = {f: float(feat_df[f].std()) if f in feat_df.columns and feat_df[f].std() > 0 else 1.0 for f in feature_names}

    target_machines = machine_ids if machine_ids else sorted(feat_df["machine_id"].unique().tolist())
    results: list[dict[str, Any]] = []

    for mid in target_machines:
        mdf = feat_df[feat_df["machine_id"] == str(mid)].sort_values("timestamp")
        if mdf.empty:
            continue
        latest = mdf.iloc[-1]
        X_row = pd.DataFrame([{f: latest.get(f, np.nan) for f in feature_names}])
        prob = float(pipe.predict_proba(X_row)[0, 1])
        prob = max(0.0, min(1.0, prob))

        hist = assess_machine_history(processed_df, str(mid))
        insufficient = bool(hist["insufficient_history"])
        risk_level = classify_risk(prob)

        # Estimate confidence band honestly based on probability extremity & history
        distance_from_mid = abs(prob - 0.5) * 2.0  # 0..1
        if insufficient:
            confidence_note = "Low confidence (insufficient failure history — applicability limited)."
            uncertainty_flag = True
        elif distance_from_mid >= 0.6:
            confidence_note = "Moderate-High model separation (probabilistic estimate, not certainty)."
            uncertainty_flag = False
        else:
            confidence_note = "Moderate-Low separation near decision boundary (elevated uncertainty)."
            uncertainty_flag = True

        top_factors = _compute_top_factors(latest, feature_names, importances, ref_means, ref_stds, top_k=3)
        rec_action = recommended_action_for_risk(risk_level, insufficient_history=insufficient)

        # Simple estimated lead time heuristic tied to horizon & probability
        est_lead_hours = round(max(4.0, eff_horizon * (1.0 - 0.65 * prob)), 1)

        item = {
            "machine_id": str(mid),
            "prediction_timestamp": utc_now_iso(),
            "last_sensor_timestamp": str(latest["timestamp"]),
            "operating_hours": round(float(latest.get("operating_hours", 0.0)), 1),
            "horizon_hours": eff_horizon,
            "failure_probability": round(prob, 4),
            "risk_level": risk_level,
            "confidence_note": confidence_note,
            "uncertainty_flag": uncertainty_flag,
            "insufficient_history": insufficient,
            "history_note": hist["reason"],
            "top_factors": top_factors,
            "recommended_action": rec_action,
            "estimated_lead_hours": est_lead_hours,
            "model_name": model_bundle.get("model_name", "ML Model"),
            "is_replay": is_replay,
        }

        if persist:
            with get_connection(db_path) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO predictions (
                        dataset_id, model_version_id, machine_id, prediction_timestamp,
                        horizon_hours, failure_probability, risk_level, confidence_note,
                        uncertainty_flag, insufficient_history, top_factors_json,
                        recommended_action, created_by, is_replay
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dataset_id,
                        model_version_id,
                        item["machine_id"],
                        item["prediction_timestamp"],
                        item["horizon_hours"],
                        item["failure_probability"],
                        item["risk_level"],
                        item["confidence_note"],
                        int(item["uncertainty_flag"]),
                        int(item["insufficient_history"]),
                        json.dumps(item["top_factors"]),
                        item["recommended_action"],
                        created_by,
                        int(is_replay),
                    ),
                )
                item["id"] = int(cur.lastrowid)

        results.append(item)

    results.sort(key=lambda r: r["failure_probability"], reverse=True)
    return results


def list_predictions(
    limit: int = 200,
    dataset_id: int | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        if dataset_id is not None:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE dataset_id = ? ORDER BY id DESC LIMIT ?",
                (int(dataset_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["top_factors"] = json.loads(item.get("top_factors_json") or "[]")
        out.append(item)
    return out


def apply_human_override(
    prediction_id: int,
    override_risk: str,
    reason: str,
    actor_username: str,
    db_path: Path | str | None = None,
) -> None:
    """Allow authorized human override of an automated risk classification (NFR-03)."""
    valid = {"LOW RISK", "MEDIUM RISK", "HIGH RISK", "CRITICAL RISK"}
    if override_risk not in valid:
        raise ValueError(f"Invalid risk level: {override_risk}")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE predictions
            SET human_override_risk = ?, override_reason = ?, overridden_by = ?
            WHERE id = ?
            """,
            (override_risk, reason.strip(), actor_username, int(prediction_id)),
        )
