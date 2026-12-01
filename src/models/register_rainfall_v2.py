"""Register the pre-trained Rainfall-Enhanced (v2) model in MLflow Model Registry.

Logs the existing fitted 27-feature pipeline
(models/rainfall_enhanced/rainfall_tuned_random_forest_v1.joblib) into the
default MLflow store (file:./mlruns) without retraining, and registers it as
Version 2 of KRS_Dam_Inflow_Forecaster with alias @production while keeping
Version 1 (@candidate) intact.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.entities.model_registry import ModelVersion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_registry import REGISTERED_MODEL_NAME, get_registry_client
from src.models.predict import patch_sklearn_estimator
from src.models.train import MLFLOW_TRACKING_URI, TARGET_COLUMN

V2_ARTIFACT_PATH = PROJECT_ROOT / "models" / "rainfall_enhanced" / "rainfall_tuned_random_forest_v1.joblib"
V2_METADATA_PATH = PROJECT_ROOT / "models" / "rainfall_enhanced" / "rainfall_tuned_random_forest_v1.json"
RAINFALL_EXPERIMENT_NAME = "dam_inflow_rainfall_enhanced"
PRODUCTION_ALIAS = "production"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Artifact not found: {file_path}")
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _find_existing_v2_version(
    client: Any,
    model_name: str,
    expected_sha256: str,
) -> ModelVersion | None:
    """Return an existing ModelVersion if this exact v2 SHA-256 is already registered."""
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return None
    for mv in versions:
        if mv.tags.get("artifact_sha256") == expected_sha256:
            return mv
    return None


def register_rainfall_enhanced_v2(
    model_name: str = REGISTERED_MODEL_NAME,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    joblib_path: Path = V2_ARTIFACT_PATH,
    metadata_path: Path = V2_METADATA_PATH,
    alias: str = PRODUCTION_ALIAS,
) -> Tuple[ModelVersion, bool]:
    """Log and register the existing fitted v2 Rainfall-Enhanced model in MLflow.

    Does NOT retrain or mutate the disk .joblib file.

    Returns:
        Tuple of (ModelVersion, was_created_boolean).
    """
    if not joblib_path.exists():
        raise FileNotFoundError(f"v2 model artifact not found at {joblib_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"v2 model metadata not found at {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    actual_sha256 = compute_sha256(joblib_path)

    mlflow.set_tracking_uri(tracking_uri)
    client = get_registry_client(tracking_uri)

    test_m = metadata["metrics"]["test"]
    val_m = metadata["metrics"]["validation"]
    mae_val = f"{float(test_m['mae']):.2f}"
    rmse_val = f"{float(test_m['rmse']):.2f}"
    r2_val = f"{float(test_m['r2']):.4f}"
    val_mae_val = f"{float(val_m['mae']):.2f}"
    val_rmse_val = f"{float(val_m['rmse']):.2f}"
    val_r2_val = f"{float(val_m['r2']):.4f}"

    tags: Dict[str, str] = {
        "project": "KRS_Dam_Water_Conservation_Assistant",
        "model_variant": "KRS_Dam_Inflow_Rainfall_Enhanced",
        "model_type": "Rainfall_Enhanced_Tuned_Random_Forest",
        "prediction_target": TARGET_COLUMN,
        "feature_count": str(metadata.get("feature_count", 27)),
        "rainfall_features_used": "true",
        "quality_status": "PRODUCTION_APPROVED",
        "deployment_approved": "true",
        "intended_use": "Historical and catchment rainfall-enhanced inflow forecasting",
        "evaluation_period": "2025-01-01_to_2025-12-31",
        "rmse": rmse_val,
        "mae": mae_val,
        "r2": r2_val,
        "val_rmse": val_rmse_val,
        "val_mae": val_mae_val,
        "val_r2": val_r2_val,
        "artifact_sha256": actual_sha256,
        "artifact_path": "models/rainfall_enhanced/rainfall_tuned_random_forest_v1.joblib",
        "registration_stage": "production_registry",
        "training_timestamp_utc": str(metadata.get("training_timestamp_utc", "")),
    }

    existing_mv = _find_existing_v2_version(client, model_name, actual_sha256)
    if existing_mv is not None:
        version_num = existing_mv.version
        tags["training_run_id"] = str(existing_mv.run_id or "")
        version_description = (
            f"Version {version_num} (Rainfall-Enhanced v2, 27 features) registered from "
            f"pre-trained artifact SHA-256 {actual_sha256} without retraining. "
            f"Test RMSE: {rmse_val} cfs, MAE: {mae_val} cfs, R²: {r2_val}."
        )
        client.update_model_version(model_name, version_num, description=version_description)
        for k, v in tags.items():
            client.set_model_version_tag(model_name, version_num, k, v)
        client.set_registered_model_alias(model_name, alias, version_num)
        return client.get_model_version(model_name, version_num), False

    # Load fitted pipeline without modifying disk file
    pipeline = patch_sklearn_estimator(joblib.load(joblib_path))

    # Ensure experiment exists in default store
    exp = client.get_experiment_by_name(RAINFALL_EXPERIMENT_NAME)
    exp_id = exp.experiment_id if exp is not None else client.create_experiment(RAINFALL_EXPERIMENT_NAME)

    params: Dict[str, Any] = {
        "model_name": "KRS_Dam_Inflow_Rainfall_Enhanced",
        "algorithm": metadata.get("algorithm", "Tuned Random Forest"),
        "feature_count": int(metadata.get("feature_count", 27)),
        "rainfall_features_used": True,
        "target": metadata.get("target", TARGET_COLUMN),
        "dataset_path": metadata.get("dataset_path", "data/interim/krs_dam_rainfall_merged.csv"),
        "dataset_sha256": metadata.get("dataset_sha256", ""),
        "train_sample_count": int(metadata["sample_counts"]["train"]),
        "validation_sample_count": int(metadata["sample_counts"]["validation"]),
        "test_sample_count": int(metadata["sample_counts"]["test"]),
        "logging_provenance": "pre-trained artifact registered without retraining",
    }
    for hp_k, hp_v in metadata.get("hyperparameters", {}).items():
        params[f"hyperparameter_{hp_k}"] = hp_v

    metrics: Dict[str, float] = {
        "val_mae": float(val_m["mae"]),
        "val_rmse": float(val_m["rmse"]),
        "val_r2": float(val_m["r2"]),
        "test_mae": float(test_m["mae"]),
        "test_rmse": float(test_m["rmse"]),
        "test_r2": float(test_m["r2"]),
    }

    with mlflow.start_run(experiment_id=exp_id, run_name="Rainfall_Tuned_Random_Forest_v2") as active_run:
        mlflow.set_tags(
            {
                "project": "KRS_Dam_Water_Conservation_Assistant",
                "model_variant": "v2_rainfall_enhanced",
                "rainfall_features_used": "true",
                "artifact_sha256": actual_sha256,
                "logging_provenance": "existing completed experiment; no retraining",
            }
        )
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")
        run_id = active_run.info.run_id

    # Ensure RegisteredModel exists (create if absent, preserve if present)
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(
            model_name,
            description=(
                "KRS Dam inflow forecasting models (Cauvery Basin): "
                "Version 1 (19-feature dam-only baseline) and Version 2 (27-feature catchment rainfall-enhanced)."
            ),
        )

    tags["training_run_id"] = run_id
    model_source_uri = f"runs:/{run_id}/model"
    mv = client.create_model_version(
        name=model_name,
        source=model_source_uri,
        run_id=run_id,
        tags=tags,
    )

    version_description = (
        f"Version {mv.version} (Rainfall-Enhanced v2, 27 features) registered from "
        f"pre-trained artifact SHA-256 {actual_sha256} without retraining. "
        f"Test RMSE: {rmse_val} cfs, MAE: {mae_val} cfs, R²: {r2_val}."
    )
    client.update_model_version(model_name, mv.version, description=version_description)
    client.set_registered_model_alias(model_name, alias, mv.version)

    return client.get_model_version(model_name, mv.version), True


def verify_v2_equivalence(
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = PRODUCTION_ALIAS,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    joblib_path: Path = V2_ARTIFACT_PATH,
) -> Dict[str, Any]:
    """Verify MLflow-registered v2 produces identical predictions to disk .joblib."""
    mlflow.set_tracking_uri(tracking_uri)
    disk_model = patch_sklearn_estimator(joblib.load(joblib_path))
    reg_model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")

    replay_path = PROJECT_ROOT / "data" / "monitoring" / "replay_batch_2025.csv"
    df_sample = pd.read_csv(replay_path).head(50)
    features = list(disk_model.feature_names_in_)
    X_sample = df_sample[features]

    pred_disk = np.clip(disk_model.predict(X_sample), a_min=0.0, a_max=None)
    pred_reg = np.clip(reg_model.predict(X_sample), a_min=0.0, a_max=None)
    max_diff = float(np.max(np.abs(pred_disk - pred_reg)))

    return {
        "max_abs_diff": max_diff,
        "is_equivalent": max_diff <= 1e-5,
        "sample_count": len(X_sample),
    }


if __name__ == "__main__":
    mv, created = register_rainfall_enhanced_v2()
    action = "NEWLY REGISTERED" if created else "ALREADY REGISTERED (UPDATED)"
    print(f"Registered: {REGISTERED_MODEL_NAME} Version {mv.version} (@{PRODUCTION_ALIAS}) [{action}]")
    equiv = verify_v2_equivalence()
    print(f"Equivalence check: {equiv}")
