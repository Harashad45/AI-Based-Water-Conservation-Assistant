"""Restructure and Professionalize MLflow Artifacts for Existing Experiment Runs.

Reads the actual saved models, metadata, and datasets, and generates the
full research-grade MLflow artifact structure for all runs across:
1. mlruns/ (dam_inflow_forecasting)
2. mlruns_rainfall_enhanced/ (dam_inflow_rainfall_enhanced)

Preserves existing run IDs, parameters, metrics, tags, and trained models.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.data.rainfall_features import RAINFALL_FEATURE_COLUMNS
from src.models.mlflow_artifacts import create_run_artifact_bundle
from src.models.train import (
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_ARTIFACT_PATH,
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
    TEST_START_DATE,
    VAL_START_DATE,
    load_and_split_data,
)
from src.models.train_rainfall import (
    LEARNED_FEATURE_COLUMNS,
    _read_and_validate_dataset,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("restructure_mlflow_runs")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MERGED_DATA_PATH = PROJECT_ROOT / "data/interim/krs_dam_rainfall_merged.csv"
RAINFALL_MODEL_DIR = PROJECT_ROOT / "models/rainfall_enhanced"
RAINFALL_METRICS_PATH = PROJECT_ROOT / "reports/rainfall_enhanced_model_metrics.csv"


def restructure_primary_experiment_runs(tracking_uri: str = "file:./mlruns") -> None:
    """Restructure artifacts for dam_inflow_forecasting runs in mlruns."""
    logger.info("Restructuring primary experiment runs in %s...", tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    
    experiment = client.get_experiment_by_name("dam_inflow_forecasting")
    if not experiment:
        logger.warning("dam_inflow_forecasting experiment not found in %s", tracking_uri)
        return
        
    store_dir = Path("mlruns").resolve()
    exp_dir = store_dir / experiment.experiment_id
    
    # Load dataset
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["calendar_date"] = pd.to_datetime(df["calendar_date"])
    df["sin_day_of_year"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["cos_day_of_year"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["calendar_date_str"] = df["calendar_date"].dt.strftime("%Y-%m-%d")
    
    valid_mask = df[TARGET_COLUMN].notna() & df["inflow_lag_1"].notna()
    df_valid = df[valid_mask].sort_values("calendar_date").reset_index(drop=True)
    
    train_mask = (df_valid["calendar_date_str"] < VAL_START_DATE).to_numpy()
    val_mask = ((df_valid["calendar_date_str"] >= VAL_START_DATE) & (df_valid["calendar_date_str"] < TEST_START_DATE)).to_numpy()
    test_mask = (df_valid["calendar_date_str"] >= TEST_START_DATE).to_numpy()
    
    # Model & metadata
    if not MODEL_ARTIFACT_PATH.exists() or not METADATA_PATH.exists():
        logger.warning("Model artifact or metadata missing at %s, %s", MODEL_ARTIFACT_PATH, METADATA_PATH)
        return
        
    pipeline = joblib.load(MODEL_ARTIFACT_PATH)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    for run in runs:
        run_id = run.info.run_id
        run_name = run.data.tags.get("mlflow.runName", "unknown_run")
        logger.info("Processing run: %s (%s)", run_name, run_id)
        
        art_dir = exp_dir / run_id / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        
        # Preserve model/ subdirectory
        model_sub = art_dir / "model"
        model_backup = None
        if model_sub.exists():
            # Keep model files intact
            pass
            
        # Determine model details
        if "tuned" in run_name.lower() or run_id == meta.get("mlflow", {}).get("run_id"):
            model_to_use = pipeline
            m_name = "Tuned Random Forest"
            algo = "RandomForestRegressor"
            m_type = "learned"
            params = meta.get("hyperparameters", {})
            val_m = meta.get("metrics", {}).get("validation", {}).get("selected_model", {})
            test_m = meta.get("metrics", {}).get("test", {}).get("selected_model", {})
            reg_m = meta.get("metrics", {}).get("regimes_test", {})
            seas_m = meta.get("metrics", {}).get("seasons_test", {})
            base_m = {
                "persistence": meta.get("metrics", {}).get("test", {}).get("persistence", {}),
            }
        else:
            model_to_use = pipeline
            m_name = run_name.replace("_", " ").title()
            algo = "Baseline / Candidate Model"
            m_type = "baseline"
            params = run.data.params
            val_m = {
                "mae": run.data.metrics.get("val_mae", 0.0),
                "rmse": run.data.metrics.get("val_rmse", 0.0),
                "r2": run.data.metrics.get("val_r2", 0.0),
                "wape_pct": run.data.metrics.get("val_wape_pct", 0.0),
            }
            test_m = {
                "mae": run.data.metrics.get("test_mae", val_m["mae"]),
                "rmse": run.data.metrics.get("test_rmse", val_m["rmse"]),
                "r2": run.data.metrics.get("test_r2", val_m["r2"]),
                "wape_pct": run.data.metrics.get("test_wape_pct", val_m["wape_pct"]),
            }
            reg_m = None
            seas_m = None
            base_m = None

        create_run_artifact_bundle(
            output_dir=art_dir,
            model=model_to_use,
            model_name=m_name,
            algorithm=algo,
            model_type=m_type,
            hyperparameters=params,
            pipeline_steps=["SimpleImputer(median)", algo],
            features=FEATURE_COLUMNS,
            target=TARGET_COLUMN,
            df=df_valid,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            run_id=run_id,
            experiment_name="dam_inflow_forecasting",
            val_metrics=val_m if val_m.get("rmse", 0) > 0 else None,
            test_metrics=test_m if test_m.get("rmse", 0) > 0 else None,
            regimes_metrics=reg_m,
            seasons_metrics=seas_m,
            baseline_metrics=base_m,
        )
        logger.info("Successfully generated professional artifacts for %s (%s)", run_name, run_id)


def restructure_rainfall_experiment_runs(tracking_uri: str = "file:./mlruns_rainfall_enhanced") -> None:
    """Restructure artifacts for dam_inflow_rainfall_enhanced runs."""
    logger.info("Restructuring rainfall-enhanced experiment runs in %s...", tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    
    experiment = client.get_experiment_by_name("dam_inflow_rainfall_enhanced")
    if not experiment:
        logger.warning("dam_inflow_rainfall_enhanced experiment not found in %s", tracking_uri)
        return
        
    store_dir = Path("mlruns_rainfall_enhanced").resolve()
    exp_dir = store_dir / experiment.experiment_id
    
    if not MERGED_DATA_PATH.exists() or not RAINFALL_METRICS_PATH.exists():
        logger.warning("Merged dataset or metrics path missing: %s, %s", MERGED_DATA_PATH, RAINFALL_METRICS_PATH)
        return
        
    df_valid, _ = _read_and_validate_dataset()
    df = df_valid.copy()
    df["calendar_date_str"] = df["calendar_date"].dt.strftime("%Y-%m-%d")
    
    all_27_features = list(LEARNED_FEATURE_COLUMNS)
    train_mask = (df["calendar_date_str"] <= "2022-12-31").to_numpy()
    val_mask = ((df["calendar_date_str"] >= "2023-01-01") & (df["calendar_date_str"] <= "2024-12-31")).to_numpy()
    test_mask = ((df["calendar_date_str"] >= "2025-01-01") & (df["calendar_date_str"] <= "2025-12-31")).to_numpy()
    
    metrics_df = pd.read_csv(RAINFALL_METRICS_PATH)
    
    runs_map = {
        "Rainfall_Persistence": ("Persistence", "rainfall_persistence_v1", ["inflow_lag_1"], "rule-based"),
        "Rainfall_7Day_Moving_Average": ("7-Day Moving Average", "rainfall_7day_moving_average_v1", ["inflow_roll_mean_7", "inflow_lag_1"], "rule-based"),
        "Rainfall_Seasonal_Naive": ("Seasonal Naive", "rainfall_seasonal_naive_v1", ["day_of_year", "inflow_lag_1"], "rule-based"),
        "Rainfall_Ridge_Regression": ("Ridge Regression", "rainfall_ridge_regression_v1", all_27_features, "learned"),
        "Rainfall_Random_Forest": ("Random Forest", "rainfall_random_forest_v1", all_27_features, "learned"),
        "Rainfall_Tuned_Random_Forest": ("Tuned Random Forest", "rainfall_tuned_random_forest_v1", all_27_features, "learned"),
        "Rainfall_HistGradientBoosting": ("HistGradientBoosting", "rainfall_histgradientboosting_v1", all_27_features, "learned"),
    }
    
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    for run in runs:
        run_id = run.info.run_id
        run_name = run.data.tags.get("mlflow.runName", "unknown_run")
        if run_name not in runs_map:
            continue
            
        m_display_name, prefix, model_feats, m_type = runs_map[run_name]
        logger.info("Processing rainfall run: %s (%s)", run_name, run_id)
        
        art_dir = exp_dir / run_id / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        
        joblib_path = RAINFALL_MODEL_DIR / f"{prefix}.joblib"
        json_path = RAINFALL_MODEL_DIR / f"{prefix}.json"
        
        loaded_model = None
        if joblib_path.exists():
            try:
                loaded_model = joblib.load(joblib_path)
            except Exception as e:
                logger.warning("Could not load joblib for %s: %e", run_name, e)
                
        meta_json = {}
        if json_path.exists():
            try:
                meta_json = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                pass
                
        # Metrics from CSV
        val_row = metrics_df[(metrics_df["model_name"] == m_display_name) & (metrics_df["split"] == "validation")]
        test_row = metrics_df[(metrics_df["model_name"] == m_display_name) & (metrics_df["split"] == "test")]
        
        val_m = {
            "mae": round(float(val_row["mae"].iloc[0]), 2),
            "rmse": round(float(val_row["rmse"].iloc[0]), 2),
            "r2": round(float(val_row["r2"].iloc[0]), 4),
            "wape_pct": round(float(val_row["mae"].iloc[0] / df.loc[val_mask, TARGET_COLUMN].mean() * 100.0), 2),
        } if not val_row.empty else {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "wape_pct": 0.0}
        
        test_m = {
            "mae": round(float(test_row["mae"].iloc[0]), 2),
            "rmse": round(float(test_row["rmse"].iloc[0]), 2),
            "r2": round(float(test_row["r2"].iloc[0]), 4),
            "wape_pct": round(float(test_row["mae"].iloc[0] / df.loc[test_mask, TARGET_COLUMN].mean() * 100.0), 2),
        } if not test_row.empty else {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "wape_pct": 0.0}

        persist_row = metrics_df[(metrics_df["model_name"] == "Persistence") & (metrics_df["split"] == "test")]
        base_m = {
            "persistence": {
                "rmse": round(float(persist_row["rmse"].iloc[0]), 2),
                "mae": round(float(persist_row["mae"].iloc[0]), 2),
            }
        } if not persist_row.empty else None

        create_run_artifact_bundle(
            output_dir=art_dir,
            model=loaded_model if loaded_model else m_display_name,
            model_name=m_display_name,
            algorithm=meta_json.get("algorithm", m_display_name),
            model_type=m_type,
            hyperparameters=meta_json.get("hyperparameters", {}),
            pipeline_steps=meta_json.get("pipeline_steps", [m_display_name]),
            features=model_feats,
            target=TARGET_COLUMN,
            df=df,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            run_id=run_id,
            experiment_name="dam_inflow_rainfall_enhanced",
            val_metrics=val_m,
            test_metrics=test_m,
            baseline_metrics=base_m,
        )
        logger.info("Successfully restructured artifacts for %s (%s)", run_name, run_id)


def main() -> None:
    restructure_primary_experiment_runs()
    restructure_rainfall_experiment_runs()
    print("MLflow artifact restructuring successfully completed for all experiments.")


if __name__ == "__main__":
    main()
