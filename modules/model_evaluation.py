"""Evaluation metrics tailored to predictive maintenance (CP-3).

Computes standard classification metrics plus operational metrics:
- False alarms per day
- Event-level recall (did an alert fire before each distinct fault?)
- Average prediction lead time (operating hours before fault)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute row-level and event-level predictive maintenance metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    roc_auc: float | None = None
    if len(np.unique(y_true)) == 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            roc_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Operational span in days for false alarms/day
    if "timestamp" in test_df.columns and not test_df.empty:
        ts = pd.to_datetime(test_df["timestamp"], errors="coerce").dropna()
        span_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1.0) if len(ts) >= 2 else 1.0
    else:
        span_days = 1.0
    false_alarms_per_day = float(fp / span_days)

    # Event-level recall & lead time
    event_recall = 0.0
    avg_lead_hours: float | None = None
    total_events = 0
    detected_events = 0
    lead_times: list[float] = []

    if not test_df.empty and "machine_id" in test_df.columns and "failure_event" in test_df.columns:
        eval_df = test_df.copy()
        eval_df["_y_pred"] = y_pred
        for mid, grp in eval_df.groupby("machine_id"):
            grp = grp.sort_values("operating_hours")
            fault_rows = grp[grp["failure_event"] == 1]
            for _, frow in fault_rows.iterrows():
                total_events += 1
                f_hrs = float(frow["operating_hours"])
                # Alerts within 96 operating hours prior to or at fault
                prior_alerts = grp[
                    (grp["_y_pred"] == 1)
                    & (grp["operating_hours"] <= f_hrs)
                    & (grp["operating_hours"] >= f_hrs - 96.0)
                ]
                if not prior_alerts.empty:
                    detected_events += 1
                    earliest_alert_hrs = float(prior_alerts["operating_hours"].min())
                    lead_times.append(max(f_hrs - earliest_alert_hrs, 0.0))

        event_recall = float(detected_events / total_events) if total_events > 0 else rec
        avg_lead_hours = float(np.mean(lead_times)) if lead_times else None
    else:
        event_recall = rec

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": round(float(threshold), 3),
        "false_alarms_per_day": round(false_alarms_per_day, 3),
        "event_level_recall": round(event_recall, 4),
        "total_fault_events_eval": total_events,
        "detected_fault_events_eval": detected_events,
        "avg_lead_time_hours": round(avg_lead_hours, 2) if avg_lead_hours is not None else None,
        "test_rows": int(len(y_true)),
        "test_positives": int(y_true.sum()),
    }
