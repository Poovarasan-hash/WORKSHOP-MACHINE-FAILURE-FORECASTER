"""Real end-to-end ML training pipeline with leakage-free splits.

Implements three model families:
1. Usage-Age Baseline (Logistic regression on operating hours & cycle age only)
2. Classification Model: Logistic Regression & Random Forest
3. Gradient Boosting Classifier

Uses time-ordered or machine-held-out evaluation to avoid temporal leakage.
Saves trained artifacts with Joblib and records version metadata in SQLite.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import MODELS_DIR
from database.db import get_connection
from database.models import utc_now_iso
from modules.model_evaluation import compute_metrics
from modules.preprocessing import FEATURE_COLUMNS, engineer_features

USAGE_AGE_FEATURES: list[str] = ["operating_hours", "hours_since_maintenance"]


def split_dataset(
    feat_df: pd.DataFrame,
    strategy: str = "time_ordered",
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split engineered dataset without random temporal leakage.

    Supported strategies:
    - 'time_ordered': earliest rows train, latest rows test.
    - 'machine_held_out': hold out a subset of machines completely for testing.
    """
    if feat_df.empty:
        raise ValueError("Cannot split an empty dataset.")

    if strategy == "machine_held_out":
        machines = sorted(feat_df["machine_id"].unique().tolist())
        if len(machines) < 3:
            # Fallback to time_ordered if too few machines to hold out cleanly
            strategy = "time_ordered"
        else:
            n_test = max(1, int(round(len(machines) * test_fraction)))
            # Prefer holding out machines that contain at least some positives if possible
            pos_by_m = feat_df.groupby("machine_id")["failure_within_horizon"].sum().to_dict()
            sorted_m = sorted(machines, key=lambda m: (pos_by_m.get(m, 0) > 0, m), reverse=True)
            test_machines = set(sorted_m[:n_test])
            # Ensure train also has positives
            train_df = feat_df[~feat_df["machine_id"].isin(test_machines)].copy()
            test_df = feat_df[feat_df["machine_id"].isin(test_machines)].copy()
            if train_df["failure_within_horizon"].nunique() == 2 and test_df["failure_within_horizon"].nunique() >= 1:
                return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
            strategy = "time_ordered"

    # Default: strictly time-ordered split
    ordered = feat_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_fraction))
    split_idx = max(1, min(split_idx, len(ordered) - 1))
    return ordered.iloc[:split_idx].copy().reset_index(drop=True), ordered.iloc[split_idx:].copy().reset_index(drop=True)


def _build_pipeline(model_key: str, random_state: int = 42) -> tuple[str, list[str], Pipeline]:
    if model_key == "usage_age_baseline":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
            ]
        )
        return "Usage-Age Baseline", list(USAGE_AGE_FEATURES), pipe

    if model_key == "logistic_regression":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=0.8, random_state=random_state)),
            ]
        )
        return "Logistic Regression", list(FEATURE_COLUMNS), pipe

    if model_key == "random_forest":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        max_depth=8,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        return "Random Forest", list(FEATURE_COLUMNS), pipe

    if model_key == "gradient_boosting":
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=140,
                        learning_rate=0.06,
                        max_depth=4,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        return "Gradient Boosting", list(FEATURE_COLUMNS), pipe

    raise ValueError(f"Unknown model key: {model_key}")


def _extract_feature_importances(pipe: Pipeline, feature_names: list[str]) -> dict[str, float]:
    clf = pipe.named_steps.get("clf")
    importances: np.ndarray | None = None
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_[0], dtype=float))

    if importances is None or len(importances) != len(feature_names):
        return {f: 0.0 for f in feature_names}
    total = float(importances.sum())
    if total > 0:
        importances = importances / total
    pairs = sorted(zip(feature_names, importances.tolist()), key=lambda x: x[1], reverse=True)
    return {k: round(float(v), 4) for k, v in pairs}


def train_and_compare_models(
    processed_df: pd.DataFrame,
    dataset_id: int | None,
    trained_by: str,
    split_strategy: str = "time_ordered",
    horizon_hours: float = 48.0,
    test_fraction: float = 0.25,
    threshold: float = 0.5,
    model_keys: list[str] | None = None,
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Train baseline + ML models, evaluate cleanly, save Joblib artifacts, and log versions."""
    if model_keys is None:
        model_keys = ["usage_age_baseline", "logistic_regression", "random_forest", "gradient_boosting"]

    feat_df = engineer_features(processed_df, horizon_hours=horizon_hours, exclude_post_fault=True)
    if feat_df["failure_within_horizon"].nunique() < 2:
        raise ValueError(
            "Dataset needs both normal and failure examples within the chosen horizon to train classifiers."
        )

    train_df, test_df = split_dataset(feat_df, strategy=split_strategy, test_fraction=test_fraction)
    if train_df["failure_within_horizon"].nunique() < 2:
        raise ValueError(
            "Training split contains only one class. Try increasing the horizon hours or switching split strategy."
        )

    y_train = train_df["failure_within_horizon"].values.astype(int)
    y_test = test_df["failure_within_horizon"].values.astype(int)

    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    results: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_version_id: int | None = None

    for key in model_keys:
        display_name, feat_names, pipe = _build_pipeline(key)
        X_train = train_df[feat_names]
        X_test = test_df[feat_names]

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(test_df, y_test, y_prob, threshold=threshold)
        importances = _extract_feature_importances(pipe, feat_names)
        metrics["feature_importances"] = importances
        metrics["train_rows"] = int(len(train_df))
        metrics["train_positives"] = int(y_train.sum())
        metrics["split_strategy"] = split_strategy

        version_tag = f"{key}_{ts_tag}"
        artifact_path = target_dir / f"{version_tag}.joblib"
        bundle = {
            "pipeline": pipe,
            "model_name": display_name,
            "model_type": key,
            "feature_names": feat_names,
            "horizon_hours": float(horizon_hours),
            "split_strategy": split_strategy,
            "threshold": float(threshold),
            "feature_importances": importances,
            "trained_at": utc_now_iso(),
            "metrics": metrics,
        }
        joblib.dump(bundle, artifact_path)

        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, model_name, model_type, dataset_id, artifact_path,
                    split_strategy, horizon_hours, metrics_json, feature_names_json,
                    trained_by, trained_at, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    version_tag,
                    display_name,
                    key,
                    dataset_id,
                    str(artifact_path),
                    split_strategy,
                    float(horizon_hours),
                    json.dumps(metrics),
                    json.dumps(feat_names),
                    trained_by,
                    utc_now_iso(),
                ),
            )
            version_id = int(cur.lastrowid)

        # Track best non-baseline model by F1 (falling back to event recall)
        score = metrics["f1"] + 0.1 * metrics["event_level_recall"]
        if key != "usage_age_baseline" and score > best_f1:
            best_f1 = score
            best_version_id = version_id
        elif best_version_id is None:
            best_version_id = version_id

        results.append(
            {
                "id": version_id,
                "version_tag": version_tag,
                "model_name": display_name,
                "model_type": key,
                "artifact_path": str(artifact_path),
                "metrics": metrics,
                "feature_names": feat_names,
                "split_strategy": split_strategy,
                "horizon_hours": float(horizon_hours),
            }
        )

    if best_version_id is not None:
        with get_connection(db_path) as conn:
            conn.execute("UPDATE model_versions SET is_active = 0")
            conn.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (best_version_id,))

    return results
