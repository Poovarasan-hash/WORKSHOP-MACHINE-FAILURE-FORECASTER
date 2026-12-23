"""End-to-end ML training & prediction tests."""

from pathlib import Path

import pandas as pd

from data.sample.generate_demo_csv import generate_synthetic_demo_csv
from database.db import init_db
from modules.model_training import train_and_compare_models
from modules.prediction import load_model_bundle, predict_machines
from modules.preprocessing import clean_dataset


def test_end_to_end_training_and_prediction(tmp_path: Path) -> None:
    db_file = tmp_path / "ml_test.db"
    models_dir = tmp_path / "models"
    csv_path = tmp_path / "demo.csv"

    init_db(db_file)
    generate_synthetic_demo_csv(csv_path, seed=7)

    raw_df = pd.read_csv(csv_path)
    processed_df, _ = clean_dataset(raw_df)

    results = train_and_compare_models(
        processed_df=processed_df,
        dataset_id=None,
        trained_by="pytest",
        split_strategy="time_ordered",
        horizon_hours=48.0,
        model_keys=["usage_age_baseline", "random_forest"],
        db_path=db_file,
        models_dir=models_dir,
    )
    assert len(results) == 2
    rf_result = next(r for r in results if r["model_type"] == "random_forest")
    assert Path(rf_result["artifact_path"]).exists()
    assert 0.0 <= rf_result["metrics"]["event_level_recall"] <= 1.0

    bundle = load_model_bundle(rf_result["artifact_path"])
    preds = predict_machines(
        processed_df=processed_df,
        model_bundle=bundle,
        model_version_id=rf_result["id"],
        created_by="pytest",
        persist=True,
        db_path=db_file,
    )
    assert len(preds) == processed_df["machine_id"].nunique()
    new_m = next(p for p in preds if p["machine_id"] == "M-NEW-01")
    assert new_m["insufficient_history"] is True
    assert new_m["uncertainty_flag"] is True
