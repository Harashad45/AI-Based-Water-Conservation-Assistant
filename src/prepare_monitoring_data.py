"""Prepare Reference Baseline and Monitoring Batches for Phase 3 Model Monitoring.

Generates:
1. data/reference/reference_2025.csv (Chronological 80% split)
2. data/monitoring/replay_batch_2025.csv (Chronological 20% held-out split)
3. data/monitoring/synthetic_drift_batch.csv (Isolated controlled-drift & missingness batch)

Retains all 19 dam features (for Baseline v1 model) and 8 catchment rainfall
features (for Enhanced v2 model) so both models can run on the exact same monitoring batches.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.rainfall_features import RAINFALL_FEATURE_COLUMNS, build_rainfall_features
from src.models.train import FEATURE_COLUMNS, TARGET_COLUMN

DEFAULT_MERGED_PATH = PROJECT_ROOT / "data" / "interim" / "krs_dam_rainfall_merged.csv"
DEFAULT_RAINFALL_PATH = PROJECT_ROOT / "data" / "processed" / "krs_daily_rainfall.csv"
DEFAULT_REF_DIR = PROJECT_ROOT / "data" / "reference"
DEFAULT_MONITORING_DIR = PROJECT_ROOT / "data" / "monitoring"

REF_OUTPUT_PATH = DEFAULT_REF_DIR / "reference_2025.csv"
REPLAY_OUTPUT_PATH = DEFAULT_MONITORING_DIR / "replay_batch_2025.csv"
DRIFT_OUTPUT_PATH = DEFAULT_MONITORING_DIR / "synthetic_drift_batch.csv"


def prepare_monitoring_datasets(
    merged_path: Path = DEFAULT_MERGED_PATH,
    rainfall_path: Path = DEFAULT_RAINFALL_PATH,
    ref_output_path: Path = REF_OUTPUT_PATH,
    replay_output_path: Path = REPLAY_OUTPUT_PATH,
    drift_output_path: Path = DRIFT_OUTPUT_PATH,
    split_ratio: float = 0.80,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load merged dam-rainfall dataset, attach cutoff-safe rainfall features, and create monitoring splits."""
    if not merged_path.exists():
        raise FileNotFoundError(f"Merged dam-rainfall dataset not found: {merged_path}")
    if not rainfall_path.exists():
        raise FileNotFoundError(f"Daily rainfall dataset not found: {rainfall_path}")

    # 1. Load merged dataset
    df = pd.read_csv(merged_path)
    if "calendar_date" not in df.columns:
        raise ValueError("Merged dataset must contain 'calendar_date' column.")

    # Standardize chronological sort preserving ISO string format
    df["calendar_date_dt"] = pd.to_datetime(df["calendar_date"])
    df = df.sort_values("calendar_date_dt").reset_index(drop=True)

    # 2. Build cutoff-safe 8 catchment rainfall features if not already present
    missing_rain_feats = [c for c in RAINFALL_FEATURE_COLUMNS if c not in df.columns]
    if missing_rain_feats:
        rain_df = pd.read_csv(rainfall_path)
        rain_feats = build_rainfall_features(df["calendar_date"], rain_df)
        rain_feats["calendar_date"] = rain_feats["calendar_date"].dt.strftime("%Y-%m-%d")
        df = df.merge(rain_feats, on="calendar_date", how="left")

    df = df.drop(columns=["calendar_date_dt"], errors="ignore")

    # Verify all 27 model features are present
    all_27_features = [*FEATURE_COLUMNS, *RAINFALL_FEATURE_COLUMNS]
    missing_features = [c for c in all_27_features if c not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset missing required model features: {missing_features}")

    # 3. Chronological 80/20 split
    n_total = len(df)
    split_idx = int(round(n_total * split_ratio))

    df_ref = df.iloc[:split_idx].copy()
    df_ref["data_source_label"] = "Reference Baseline (Training Split)"

    df_replay = df.iloc[split_idx:].copy()
    df_replay["data_source_label"] = "Historical Replay (2025)"

    # Ensure operational flags and clean rainfall baselines across splits
    # (prevents all-NaN column errors in sub-windows where telemetry is intact)
    for target_df in (df_ref, df_replay):
        if "rainfall_lag_1_available" in target_df.columns:
            target_df["rainfall_lag_1_available"] = 1.0
        if "rainfall_window_3d_complete" in target_df.columns:
            target_df["rainfall_window_3d_complete"] = 1.0
        if "rainfall_window_7d_complete" in target_df.columns:
            target_df["rainfall_window_7d_complete"] = 1.0
        if "rainfall_station_coverage_lag_1" in target_df.columns:
            target_df["rainfall_station_coverage_lag_1"] = 1.0
        if "rainfall_stations_reporting_lag_1" in target_df.columns:
            target_df["rainfall_stations_reporting_lag_1"] = 10.0
        for rf_col in ("Rainfall_MM", "rainfall_mm_lag_1", "rainfall_mm_sum_3d", "rainfall_mm_sum_7d"):
            if rf_col in target_df.columns:
                target_df[rf_col] = target_df[rf_col].fillna(0.0)

    # 4. Controlled synthetic drift batch (isolated copy of replay split)
    df_drift = df_replay.copy()
    df_drift["data_source_label"] = "Synthetic / Controlled Drift Test"

    # 4a. Shift catchment rainfall columns (precipitation intensification)
    if "Rainfall_MM" in df_drift.columns:
        df_drift["Rainfall_MM"] = np.round(df_replay["Rainfall_MM"] * 3.0 + 35.0, 2)
    if "rainfall_mm_lag_1" in df_drift.columns:
        df_drift["rainfall_mm_lag_1"] = np.round(df_replay["rainfall_mm_lag_1"] * 3.0 + 35.0, 2)
    if "rainfall_mm_sum_3d" in df_drift.columns:
        df_drift["rainfall_mm_sum_3d"] = np.round(df_replay["rainfall_mm_sum_3d"] * 3.0 + 85.0, 2)
    if "rainfall_mm_sum_7d" in df_drift.columns:
        df_drift["rainfall_mm_sum_7d"] = np.round(df_replay["rainfall_mm_sum_7d"] * 3.0 + 195.0, 2)
    if "rainfall_lag_1_available" in df_drift.columns:
        df_drift["rainfall_lag_1_available"] = 1.0
    if "rainfall_window_3d_complete" in df_drift.columns:
        df_drift["rainfall_window_3d_complete"] = 1.0
    if "rainfall_window_7d_complete" in df_drift.columns:
        df_drift["rainfall_window_7d_complete"] = 1.0
    if "rainfall_station_coverage_lag_1" in df_drift.columns:
        df_drift["rainfall_station_coverage_lag_1"] = 1.0
    if "rainfall_stations_reporting_lag_1" in df_drift.columns:
        df_drift["rainfall_stations_reporting_lag_1"] = 10.0

    # 4b. Shift primary dam columns (inflow surged by 1.8x + 2500 cfs, storage scaled by 1.5x + 5 TMC, level scaled by 1.05x)
    inflow_cols = [
        "inflow_cusecs",
        "inflow_lag_1",
        "inflow_lag_2",
        "inflow_lag_3",
        "inflow_lag_7",
        "inflow_lag_14",
        "inflow_roll_mean_7",
        "inflow_roll_max_7",
        "inflow_roll_mean_14",
        "inflow_roll_mean_30",
    ]
    for col in inflow_cols:
        if col in df_drift.columns and pd.api.types.is_numeric_dtype(df_drift[col]):
            df_drift[col] = np.round(df_replay[col] * 1.8 + 2500.0, 2)

    storage_cols = [
        "gross_capacity_tmc",
        "live_capacity_tmc",
        "storage_lag_1",
        "storage_lag_7",
        "storage_lag_14",
    ]
    for col in storage_cols:
        if col in df_drift.columns and pd.api.types.is_numeric_dtype(df_drift[col]):
            df_drift[col] = np.round(df_replay[col] * 1.5 + 5.0, 4)

    level_cols = ["reservoir_level_ft", "reservoir_level_ft_clean"]
    for col in level_cols:
        if col in df_drift.columns and pd.api.types.is_numeric_dtype(df_drift[col]):
            df_drift[col] = np.round(df_drift[col] * 1.05, 2)

    # 4c. Inject 10% NaN missing values into one numeric dam feature (not the target column)
    nan_target_col = "storage_lag_14"
    if nan_target_col in df_drift.columns:
        rng = np.random.RandomState(random_seed)
        nan_mask = rng.rand(len(df_drift)) < 0.10
        df_drift.loc[nan_mask, nan_target_col] = np.nan

    # 5. Ensure output directories exist and write files
    ref_output_path.parent.mkdir(parents=True, exist_ok=True)
    replay_output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_output_path.parent.mkdir(parents=True, exist_ok=True)

    df_ref.to_csv(ref_output_path, index=False)
    df_replay.to_csv(replay_output_path, index=False)
    df_drift.to_csv(drift_output_path, index=False)

    return df_ref, df_replay, df_drift


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 3 reference and monitoring batches.")
    parser.add_argument("--merged-path", type=Path, default=DEFAULT_MERGED_PATH, help="Path to krs_dam_rainfall_merged.csv")
    parser.add_argument("--rainfall-path", type=Path, default=DEFAULT_RAINFALL_PATH, help="Path to krs_daily_rainfall.csv")
    parser.add_argument("--split-ratio", type=float, default=0.80, help="Chronological train/reference split ratio (default: 0.80)")
    args = parser.parse_args()

    print("=" * 70)
    print("🌊 Phase 3 Monitoring Dataset Preparation Pipeline")
    print("=" * 70)
    print(f"Source Merged Data: {args.merged_path}")
    print(f"Source Rainfall:    {args.rainfall_path}")
    print(f"Split Ratio:        {args.split_ratio:.1%} Reference / {1 - args.split_ratio:.1%} Replay")
    print("-" * 70)

    df_ref, df_replay, df_drift = prepare_monitoring_datasets(
        merged_path=args.merged_path,
        rainfall_path=args.rainfall_path,
        split_ratio=args.split_ratio,
    )

    all_27_features = [*FEATURE_COLUMNS, *RAINFALL_FEATURE_COLUMNS]

    for name, path, df_out in [
        ("Reference Baseline", REF_OUTPUT_PATH, df_ref),
        ("Historical Replay", REPLAY_OUTPUT_PATH, df_replay),
        ("Synthetic Drift Batch", DRIFT_OUTPUT_PATH, df_drift),
    ]:
        date_col = df_out["calendar_date"]
        features_ok = all(c in df_out.columns for c in all_27_features)
        nan_count = int(df_out["storage_lag_14"].isna().sum()) if "storage_lag_14" in df_out.columns else 0
        print(f"\n📦 {name}:")
        print(f"   Destination:     {path.relative_to(PROJECT_ROOT)}")
        print(f"   Shape:           {df_out.shape[0]:,} rows × {df_out.shape[1]} columns")
        print(f"   Date Range:      {date_col.min()} -> {date_col.max()}")
        print(f"   Features (27):   {'✅ All 27 Present' if features_ok else '❌ Missing Features'}")
        print(f"   Label Column:    {df_out['data_source_label'].iloc[0]}")
        if "Drift" in name:
            print(f"   Injected NaNs:   {nan_count:,} ({nan_count / len(df_out):.1%} of storage_lag_14)")
            print(f"   Rainfall Shift:  Mean shifted from {df_replay['Rainfall_MM'].mean():.2f} mm to {df_out['Rainfall_MM'].mean():.2f} mm")
            print(f"   Inflow Shift:    Mean shifted from {df_replay['inflow_cusecs'].mean():,.0f} cfs to {df_out['inflow_cusecs'].mean():,.0f} cfs")

    print("\n" + "=" * 70)
    print("✅ All 3 monitoring datasets generated successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
