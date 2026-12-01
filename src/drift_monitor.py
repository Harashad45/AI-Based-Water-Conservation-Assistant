"""Evidently AI 3-Pillar Drift & Governance Monitoring Engine for KRS Dam Forecasting.

Evaluates reference baseline vs. incoming monitoring batches (Historical Replay or Synthetic Drift):
1. Input Data Drift: Evidently AI DataDriftPreset across all 27 production features.
2. Output (Prediction) Drift: Evidently AI ColumnDriftMetric on model predictions (y_pred).
3. Concept Drift & Degradation: Evidently AI target drift + RegressionPreset + RMSE degradation check
   against the verified v2 test baseline (5934.02 cusecs).

Verifies cryptographic SHA-256 artifact integrity, compares v2 (Rainfall-Enhanced) vs. v1 (Dam-Only),
saves the interactive HTML report to reports/latest_drift_report.html, and logs every evaluation
to reports/drift_history.csv and reports/audit_log.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import patch_sklearn_estimator

try:
    from evidently.metric_preset import DataDriftPreset, RegressionPreset
    from evidently.metrics import ColumnDriftMetric
    from evidently.pipeline.column_mapping import ColumnMapping
    from evidently.report import Report
except ImportError:
    from evidently.legacy.metric_preset import DataDriftPreset, RegressionPreset
    from evidently.legacy.metrics import ColumnDriftMetric
    from evidently.legacy.pipeline.column_mapping import ColumnMapping
    from evidently.legacy.report import Report

REFERENCE_PATH = PROJECT_ROOT / "data" / "reference" / "reference_2025.csv"
REPLAY_PATH = PROJECT_ROOT / "data" / "monitoring" / "replay_batch_2025.csv"
DRIFT_PATH = PROJECT_ROOT / "data" / "monitoring" / "synthetic_drift_batch.csv"

V1_MODEL_PATH = PROJECT_ROOT / "models" / "inflow_forecaster.joblib"
V2_MODEL_PATH = PROJECT_ROOT / "models" / "rainfall_enhanced" / "rainfall_tuned_random_forest_v1.joblib"
REGISTRY_PATH = PROJECT_ROOT / "models" / "model_registry.json"

REPORT_HTML_PATH = PROJECT_ROOT / "reports" / "latest_drift_report.html"
DRIFT_HISTORY_PATH = PROJECT_ROOT / "reports" / "drift_history.csv"
AUDIT_LOG_PATH = PROJECT_ROOT / "reports" / "audit_log.jsonl"

BASELINE_V2_RMSE = 5934.02
CONCEPT_DRIFT_RMSE_FACTOR = 1.25  # 25% degradation threshold -> 7417.53 cusecs

HISTORY_COLUMNS = [
    "timestamp_utc",
    "batch_name",
    "sample_count",
    "dataset_drift",
    "input_drift_detected",
    "output_drift_detected",
    "concept_drift_detected",
    "drift_share",
    "drifted_features_count",
    "drifted_features",
    "v2_rmse",
    "v2_mae",
    "current_r2",
    "v1_rmse",
    "v1_mae",
    "v2_mean_pred",
    "v2_max_pred",
    "sha256_verified",
    "governance_action",
]


def compute_file_sha256(file_path: Path) -> str:
    """Compute sha256 hex digest for a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_model_integrity(
    model_path: Path = V2_MODEL_PATH,
    registry_path: Path = REGISTRY_PATH,
) -> Tuple[bool, str, str]:
    """Verify that the v2 production model on disk matches its registered SHA-256 hash."""
    if not model_path.exists() or not registry_path.exists():
        return False, "", "Missing artifact or registry"
    current_hash = compute_file_sha256(model_path)
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        registered_hash = reg.get("models", {}).get("v2", {}).get("sha256", "")
        if not registered_hash:
            for item in reg.get("registered_models", []):
                if item.get("model_version") == "v2":
                    registered_hash = item.get("sha256", "")
                    break
        is_valid = bool(registered_hash and current_hash == registered_hash)
        return is_valid, current_hash, registered_hash
    except Exception as exc:
        return False, current_hash, str(exc)


def _extract_feature_names(pipeline: Any) -> List[str]:
    """Extract ordered feature names expected by a fitted sklearn Pipeline."""
    if hasattr(pipeline, "feature_names_in_"):
        return list(pipeline.feature_names_in_)
    return list(pipeline.named_steps["imputer"].feature_names_in_)


def _append_history_csv(history_record: Dict[str, Any], path: Path = DRIFT_HISTORY_PATH) -> None:
    """Append a monitoring record cleanly, migrating older CSV schemas if present."""
    df_new = pd.DataFrame([history_record], columns=HISTORY_COLUMNS)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df_new.to_csv(path, index=False)
        return

    try:
        existing_cols = list(pd.read_csv(path, nrows=0).columns)
        if existing_cols == HISTORY_COLUMNS:
            df_new.to_csv(path, mode="a", header=False, index=False)
            return
        df_old = pd.read_csv(path)
        for col in HISTORY_COLUMNS:
            if col not in df_old.columns:
                if col == "input_drift_detected" and "dataset_drift" in df_old.columns:
                    df_old[col] = df_old["dataset_drift"]
                elif col in ("output_drift_detected", "concept_drift_detected"):
                    df_old[col] = False
                elif col == "sha256_verified":
                    df_old[col] = True
                elif col == "governance_action":
                    df_old[col] = "LEGACY_LOG_ENTRY"
                else:
                    df_old[col] = np.nan
        df_combined = pd.concat([df_old[HISTORY_COLUMNS], df_new], ignore_index=True)
        df_combined.to_csv(path, index=False)
    except Exception:
        df_new.to_csv(path, index=False)


def run_drift_and_prediction_check(
    batch_type: str = "replay",
    window_size: Optional[int] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Execute 3-pillar Evidently AI monitoring (Input, Output, Concept Drift) and governance checks.

    Args:
        batch_type: 'replay' for Historical Replay (2025) or 'synthetic' for Synthetic Drift Test.
        window_size: Optional integer to slice the tail of the batch (e.g. 90 or 30 days).
        save_report: Whether to write reports/latest_drift_report.html and append to logs.

    Returns:
        Structured dictionary with Input Drift, Output Drift, Concept Drift, v1 vs v2 metrics,
        prediction arrays for visualization, and SHA-256 governance provenance.
    """
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference dataset not found at {REFERENCE_PATH}")

    batch_path = DRIFT_PATH if batch_type.lower() in ("synthetic", "drift") else REPLAY_PATH
    if not batch_path.exists():
        raise FileNotFoundError(f"Monitoring batch dataset not found at {batch_path}")

    # 1. Load reference and selected current batch
    df_ref = pd.read_csv(REFERENCE_PATH)
    df_curr = pd.read_csv(batch_path)

    batch_label = (
        "Synthetic / Controlled Drift Test"
        if "synthetic" in batch_type.lower() or "drift" in batch_type.lower()
        else "Historical Replay (2025)"
    )

    if window_size is not None and window_size > 0 and len(df_curr) > window_size:
        df_curr = df_curr.tail(window_size).copy().reset_index(drop=True)

    # 2. Verify SHA-256 before inference and load v1 / v2 pipelines
    hash_ok, curr_hash, reg_hash = verify_model_integrity()
    v1_pipeline = patch_sklearn_estimator(joblib.load(V1_MODEL_PATH))
    v2_pipeline = patch_sklearn_estimator(joblib.load(V2_MODEL_PATH))

    v2_features = _extract_feature_names(v2_pipeline)
    v1_features = _extract_feature_names(v1_pipeline)

    # 3. Run v2 inference on BOTH reference and current batches, plus v1 on current batch
    ref_preds_raw = np.clip(v2_pipeline.predict(df_ref[v2_features]), a_min=0.0, a_max=None)
    curr_preds_raw = np.clip(v2_pipeline.predict(df_curr[v2_features]), a_min=0.0, a_max=None)
    v1_preds_raw = np.clip(v1_pipeline.predict(df_curr[v1_features]), a_min=0.0, a_max=None)

    ref_eval = df_ref[v2_features].copy().fillna(0.0)
    ref_eval["target"] = (
        pd.to_numeric(df_ref["target_inflow_next_day_cusecs"], errors="coerce")
        if "target_inflow_next_day_cusecs" in df_ref.columns
        else np.nan
    )
    ref_eval["prediction"] = ref_preds_raw
    ref_eval = ref_eval.dropna(subset=["target", "prediction"]).reset_index(drop=True)

    curr_eval = df_curr[v2_features].copy().fillna(0.0)
    curr_eval["target"] = (
        pd.to_numeric(df_curr["target_inflow_next_day_cusecs"], errors="coerce")
        if "target_inflow_next_day_cusecs" in df_curr.columns
        else np.nan
    )
    curr_eval["prediction"] = curr_preds_raw
    has_target = bool(curr_eval["target"].notna().any())
    if has_target:
        valid_curr_mask = curr_eval["target"].notna() & curr_eval["prediction"].notna()
        curr_eval_evidently = curr_eval.loc[valid_curr_mask].reset_index(drop=True)
    else:
        curr_eval_evidently = curr_eval.copy()

    # 4. Build unified Evidently AI report (Input Data Drift + Output Prediction Drift + Concept/Regression Drift)
    stattest_thresh = 0.55 if not window_size else 0.70
    col_mapping = ColumnMapping(
        target="target" if has_target else None,
        prediction="prediction",
        numerical_features=v2_features,
    )

    metrics_to_run: List[Any] = [
        DataDriftPreset(
            columns=v2_features,
            num_stattest="wasserstein",
            num_stattest_threshold=stattest_thresh,
            drift_share=0.35,
        ),
        ColumnDriftMetric(
            column_name="prediction",
            stattest="wasserstein",
            stattest_threshold=stattest_thresh,
        ),
    ]
    if has_target and len(curr_eval_evidently) >= 3:
        metrics_to_run.append(
            ColumnDriftMetric(
                column_name="target",
                stattest="wasserstein",
                stattest_threshold=stattest_thresh,
            )
        )
        metrics_to_run.append(RegressionPreset())

    drift_report = Report(metrics=metrics_to_run)
    drift_report.run(reference_data=ref_eval, current_data=curr_eval_evidently, column_mapping=col_mapping)
    report_dict = drift_report.as_dict()

    # 5. Parse Input Drift, Output Prediction Drift, and Concept/Target Drift metrics
    input_drift_detected = False
    drift_share = 0.0
    number_of_drifted_columns = 0
    drift_by_column: Dict[str, Any] = {}
    drifted_features: List[str] = []

    output_drift_detected = False
    output_drift_score = 0.0
    output_stat_test = "Wasserstein"

    target_drift_detected = False
    target_drift_score = 0.0
    evidently_reg_current: Dict[str, Any] = {}

    for metric_entry in report_dict.get("metrics", []):
        m_name = metric_entry.get("metric")
        res = metric_entry.get("result", {})
        if m_name == "DatasetDriftMetric":
            number_of_drifted_columns = int(res.get("number_of_drifted_columns", 0) or 0)
            raw_share = res.get("share_of_drifted_columns")
            drift_share = (
                float(raw_share)
                if raw_share is not None
                else float(number_of_drifted_columns / float(len(v2_features)))
            )
            input_drift_detected = bool(res.get("dataset_drift", drift_share >= 0.35))
        elif m_name == "DataDriftTable":
            col_drift = res.get("drift_by_columns", {})
            for col, col_info in col_drift.items():
                if col not in v2_features:
                    continue
                is_drifted = bool(col_info.get("drift_detected", False))
                score = float(col_info.get("drift_score", 0.0) or 0.0)
                stat_test = str(col_info.get("stat_test_name", "N/A"))
                drift_by_column[col] = {
                    "drift_detected": is_drifted,
                    "drift_score": round(score, 4),
                    "stat_test": stat_test,
                }
                if is_drifted and col not in drifted_features:
                    drifted_features.append(col)
        elif m_name == "ColumnDriftMetric":
            col_name = res.get("column_name")
            if col_name == "prediction":
                output_drift_detected = bool(res.get("drift_detected", False))
                output_drift_score = float(res.get("drift_score", 0.0) or 0.0)
                output_stat_test = str(res.get("stattest_name", "Wasserstein"))
            elif col_name == "target":
                target_drift_detected = bool(res.get("drift_detected", False))
                target_drift_score = float(res.get("drift_score", 0.0) or 0.0)
        elif m_name == "RegressionQualityMetric":
            evidently_reg_current = res.get("current", {}) or {}

    if not drifted_features and number_of_drifted_columns > 0:
        drifted_features = [col for col, info in drift_by_column.items() if info["drift_detected"]]

    # 6. Compute exact v2 & v1 evaluation metrics on the evaluated current batch
    v2_mean_pred = float(np.mean(curr_preds_raw))
    v2_max_pred = float(np.max(curr_preds_raw))
    v1_mean_pred = float(np.mean(v1_preds_raw))
    v1_max_pred = float(np.max(v1_preds_raw))

    current_rmse: Optional[float] = None
    current_mae: Optional[float] = None
    current_r2: Optional[float] = None
    v1_rmse: Optional[float] = None
    v1_mae: Optional[float] = None

    y_true_arr = curr_eval["target"].to_numpy()
    valid_mask = ~np.isnan(y_true_arr)
    if valid_mask.any():
        y_v = y_true_arr[valid_mask]
        p2_v = curr_preds_raw[valid_mask]
        p1_v = v1_preds_raw[valid_mask]
        current_rmse = round(float(np.sqrt(mean_squared_error(y_v, p2_v))), 2)
        current_mae = round(float(mean_absolute_error(y_v, p2_v)), 2)
        if len(y_v) >= 2:
            current_r2 = round(float(r2_score(y_v, p2_v)), 4)
        v1_rmse = round(float(np.sqrt(mean_squared_error(y_v, p1_v))), 2)
        v1_mae = round(float(mean_absolute_error(y_v, p1_v)), 2)

    # Concept drift triggers if target distribution shifted OR model error degraded >25% vs baseline RMSE (5934.02)
    rmse_degraded = bool(current_rmse is not None and current_rmse > (BASELINE_V2_RMSE * CONCEPT_DRIFT_RMSE_FACTOR))
    concept_drift_detected = bool(target_drift_detected or rmse_degraded)

    any_drift_alert = bool(input_drift_detected or output_drift_detected or concept_drift_detected)
    governance_action = (
        "ALERT_LOGGED_HUMAN_REVIEW_REQUIRED"
        if any_drift_alert
        else "NOMINAL_MONITORING_LOGGED"
    )

    now_utc = datetime.now(timezone.utc).isoformat()

    # 7. Save HTML report and append to drift_history.csv & audit_log.jsonl
    if save_report:
        REPORT_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
        drift_report.save_html(str(REPORT_HTML_PATH))

        history_record = {
            "timestamp_utc": now_utc,
            "batch_name": batch_label,
            "sample_count": len(df_curr),
            "dataset_drift": input_drift_detected,
            "input_drift_detected": input_drift_detected,
            "output_drift_detected": output_drift_detected,
            "concept_drift_detected": concept_drift_detected,
            "drift_share": round(drift_share, 4),
            "drifted_features_count": len(drifted_features),
            "drifted_features": "|".join(drifted_features),
            "v2_rmse": current_rmse if current_rmse is not None else 0.0,
            "v2_mae": current_mae if current_mae is not None else 0.0,
            "current_r2": current_r2 if current_r2 is not None else 0.0,
            "v1_rmse": v1_rmse if v1_rmse is not None else 0.0,
            "v1_mae": v1_mae if v1_mae is not None else 0.0,
            "v2_mean_pred": round(v2_mean_pred, 2),
            "v2_max_pred": round(v2_max_pred, 2),
            "sha256_verified": hash_ok,
            "governance_action": governance_action,
        }
        _append_history_csv(history_record, DRIFT_HISTORY_PATH)

        audit_entry = {
            "timestamp_utc": now_utc,
            "action": "EVIDENTLY_3_PILLAR_DRIFT_AUDIT",
            "batch_name": batch_label,
            "sample_count": len(df_curr),
            "input_drift_detected": input_drift_detected,
            "output_drift_detected": output_drift_detected,
            "concept_drift_detected": concept_drift_detected,
            "dataset_drift": input_drift_detected,
            "drift_share": round(drift_share, 4),
            "drifted_features_count": len(drifted_features),
            "drifted_features": drifted_features,
            "baseline_rmse": BASELINE_V2_RMSE,
            "current_rmse": current_rmse,
            "current_mae": current_mae,
            "current_r2": current_r2,
            "v1_rmse": v1_rmse,
            "v2_metrics": {"rmse": current_rmse, "mae": current_mae, "r2": current_r2, "mean_pred": round(v2_mean_pred, 2)},
            "v1_metrics": {"rmse": v1_rmse, "mae": v1_mae, "mean_pred": round(v1_mean_pred, 2)},
            "sha256_verified": hash_ok,
            "governance_action": governance_action,
            "governance": {
                "model_integrity_verified": hash_ok,
                "current_sha256": curr_hash,
                "registered_sha256": reg_hash,
                "human_in_the_loop_required": any_drift_alert,
            },
        }
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f_audit:
            f_audit.write(json.dumps(audit_entry) + "\n")

    curr_dates = (
        df_curr["calendar_date"].astype(str).tolist()
        if "calendar_date" in df_curr.columns
        else [str(i) for i in range(len(df_curr))]
    )

    return {
        "timestamp_utc": now_utc,
        "batch_name": batch_label,
        "batch_type": batch_type,
        "window_size": window_size,
        "sample_count": len(df_curr),
        # 3-pillar drift flags
        "input_drift_detected": input_drift_detected,
        "drifted_feature_count": len(drifted_features),
        "total_features": len(v2_features),
        "output_drift_detected": output_drift_detected,
        "output_drift_score": round(output_drift_score, 4),
        "output_stat_test": output_stat_test,
        "concept_drift_detected": concept_drift_detected,
        "target_drift_detected": target_drift_detected,
        "target_drift_score": round(target_drift_score, 4),
        "rmse_degraded": rmse_degraded,
        # Performance & comparison metrics
        "baseline_rmse": BASELINE_V2_RMSE,
        "current_rmse": current_rmse,
        "current_mae": current_mae,
        "current_r2": current_r2,
        "v1_rmse": v1_rmse,
        "v1_mae": v1_mae,
        "evidently_regression": {
            "rmse": round(float(evidently_reg_current.get("rmse", current_rmse or 0.0)), 2) if evidently_reg_current else current_rmse,
            "mae": round(float(evidently_reg_current.get("mean_abs_error", current_mae or 0.0)), 2) if evidently_reg_current else current_mae,
            "r2": round(float(evidently_reg_current.get("r2_score", current_r2 or 0.0)), 4) if evidently_reg_current else current_r2,
        },
        # Governance
        "sha256_verified": hash_ok,
        "governance_action": governance_action,
        # Prediction & actual arrays for distribution / scatter charts
        "ref_preds": np.round(ref_eval["prediction"].to_numpy(), 2).tolist(),
        "curr_preds": np.round(curr_preds_raw, 2).tolist(),
        "curr_y_true": [None if np.isnan(v) else round(float(v), 2) for v in y_true_arr],
        "curr_dates": curr_dates,
        # Backwards-compatible keys preserved for Tab 6 & existing tests
        "dataset_drift": input_drift_detected,
        "drift_share": round(drift_share, 4),
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_by_column": drift_by_column,
        "v2_metrics": {
            "rmse": current_rmse,
            "mae": current_mae,
            "r2": current_r2,
            "mean_pred": round(v2_mean_pred, 2),
            "max_pred": round(v2_max_pred, 2),
        },
        "v1_metrics": {
            "rmse": v1_rmse,
            "mae": v1_mae,
            "mean_pred": round(v1_mean_pred, 2),
            "max_pred": round(v1_max_pred, 2),
        },
        "governance": {
            "model_sha256_verified": hash_ok,
            "current_sha256": curr_hash,
            "registered_sha256": reg_hash,
            "governance_action": governance_action,
        },
        "report_html_path": str(REPORT_HTML_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently AI 3-Pillar Drift & Governance Monitor.")
    parser.add_argument("--batch", choices=["replay", "synthetic", "all"], default="all", help="Batch to test ('replay', 'synthetic', or 'all')")
    parser.add_argument("--window", type=int, default=None, help="Optional rolling window size (e.g. 90 or 30 days)")
    args = parser.parse_args()

    print("=" * 74)
    print("🔬 KRS Dam Phase 3 — 3-Pillar Drift & Governance Monitor")
    print("=" * 74)

    batches_to_run = ["replay", "synthetic"] if args.batch == "all" else [args.batch]

    for b in batches_to_run:
        print(f"\n▶️ Evaluating Batch: {b.upper()} (window={args.window})")
        res = run_drift_and_prediction_check(batch_type=b, window_size=args.window)

        in_flag = "🔴 DRIFT" if res["input_drift_detected"] else "🟢 STABLE"
        out_flag = "🔴 DRIFT" if res["output_drift_detected"] else "🟢 STABLE"
        con_flag = "🔴 DEGRADED" if res["concept_drift_detected"] else "🟢 STABLE"
        print(f"   1. Input Data Drift:    {in_flag} ({res['drifted_feature_count']}/{res['total_features']} features, {res['drift_share']:.1%})")
        print(f"   2. Output Pred Drift:   {out_flag} (Wasserstein score={res['output_drift_score']})")
        print(f"   3. Concept Drift:       {con_flag} (v2 RMSE={res['current_rmse']} vs baseline={res['baseline_rmse']} cfs, R²={res['current_r2']})")
        print(f"   v1 Baseline RMSE:       {res['v1_rmse']} cfs")
        print(f"   SHA-256 Verified:       {res['sha256_verified']} | Governance: {res['governance_action']}")

    print("\n" + "=" * 74)
    print(f"   Interactive HTML Report: {REPORT_HTML_PATH}")
    print(f"   Historical Log:          {DRIFT_HISTORY_PATH}")
    print(f"   Audit Log:               {AUDIT_LOG_PATH}")
    print("=" * 74)


if __name__ == "__main__":
    main()
