"""Tests for Phase 3 Productionization: Model Registry, Drift Monitor & Governance."""

import hashlib
import json
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_model_registry_integrity():
    """Verify models/model_registry.json schema, versions, and cryptographic SHA-256 integrity."""
    registry_path = PROJECT_ROOT / "models" / "model_registry.json"
    assert registry_path.is_file(), "models/model_registry.json does not exist"

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert "registered_models" in registry
    assert len(registry["registered_models"]) >= 2

    # Check v1 and v2
    v1_entry = next((m for m in registry["registered_models"] if m.get("model_version") == "v1"), None)
    v2_entry = next((m for m in registry["registered_models"] if m.get("model_version") == "v2"), None)
    assert v1_entry is not None, "v1 model entry missing in registry"
    assert v2_entry is not None, "v2 model entry missing in registry"

    assert v1_entry["feature_count"] == 19
    assert v2_entry["feature_count"] == 27
    assert v2_entry["status"] == "Production"

    # Verify sha256 against actual file on disk
    v2_file = PROJECT_ROOT / v2_entry["artifact_path"]
    assert v2_file.is_file(), f"v2 artifact missing: {v2_file}"
    computed_sha256 = hashlib.sha256(v2_file.read_bytes()).hexdigest()
    assert v2_entry["sha256"] == computed_sha256, "Cryptographic hash mismatch for v2 model"


def test_monitoring_datasets_exist():
    """Verify that reference and monitoring batches exist with 27 features."""
    import pandas as pd

    ref_path = PROJECT_ROOT / "data" / "reference" / "reference_2025.csv"
    replay_path = PROJECT_ROOT / "data" / "monitoring" / "replay_batch_2025.csv"
    drift_path = PROJECT_ROOT / "data" / "monitoring" / "synthetic_drift_batch.csv"

    for path in (ref_path, replay_path, drift_path):
        assert path.is_file(), f"Dataset file missing: {path}"
        df = pd.read_csv(path, nrows=5)
        assert "target_inflow_next_day_cusecs" in df.columns
        assert "inflow_cusecs" in df.columns
        assert "data_source_label" in df.columns
        assert len(df.columns) >= 28


def test_drift_monitor_execution():
    """Verify that run_drift_and_prediction_check executes cleanly on replay and synthetic batches."""
    from src.drift_monitor import run_drift_and_prediction_check

    res = run_drift_and_prediction_check(batch_type="replay", window_size=30, save_report=False)
    assert isinstance(res, dict)
    for key in (
        "dataset_drift",
        "drift_share",
        "input_drift_detected",
        "output_drift_detected",
        "concept_drift_detected",
        "baseline_rmse",
        "current_rmse",
        "v1_rmse",
        "sha256_verified",
        "governance_action",
        "v2_metrics",
        "governance",
    ):
        assert key in res, f"Missing expected key: {key}"
    assert res["sha256_verified"] is True
    assert res["governance"]["model_sha256_verified"] is True
    assert res["input_drift_detected"] is False
    assert res["output_drift_detected"] is False
    assert res["concept_drift_detected"] is False

    res_syn = run_drift_and_prediction_check(batch_type="synthetic", window_size=None, save_report=False)
    assert res_syn["input_drift_detected"] is True
    assert res_syn["output_drift_detected"] is True
    assert res_syn["concept_drift_detected"] is True
    assert res_syn["governance_action"] == "ALERT_LOGGED_HUMAN_REVIEW_REQUIRED"
