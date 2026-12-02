"""Streamlit dashboard for Dam Water Conservation Assistant (Layer A and Layer B).

Provides interactive reservoir monitoring, historical hydrological trends,
machine learning inflow forecasting with uncertainty intervals and dynamic freshness,
statistical anomaly review flags, water-balance diagnostics, and explainable
conservation decision support and hypothetical scenario calculations.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import joblib

# Ensure project root is in sys.path and current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
try:
    os.chdir(PROJECT_ROOT)
except Exception:
    pass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src.models.predict import InflowForecaster, patch_sklearn_estimator
from src.services.api_client import get_api_base_url, get_inflow_forecast
from src.drift_monitor import (
    AUDIT_LOG_PATH,
    DRIFT_HISTORY_PATH,
    REGISTRY_PATH,
    REPORT_HTML_PATH,
    run_drift_and_prediction_check,
)
from src.models.conservation_assessment import (
    assess_reservoir_condition,
    detect_abnormal_flow_patterns,
    assess_water_shortage_risk,
)
from src.models.conservation_recommender import generate_conservation_recommendations
from src.models.storage_analysis import extract_storage_summary, load_reservoir_config
from src.models.water_balance import compute_water_balance_interval, load_water_balance_config
from src.models.water_budget import (
    KRS_DEAD_STORAGE_TMC,
    KRS_DESIGN_GROSS_CAPACITY_TMC,
    KRS_DESIGN_LIVE_CAPACITY_TMC,
    compare_conservation_scenarios,
    cusec_day_to_tmc,
    simulate_conservation_scenario,
)
from src.services.ai_advisor import (
    generate_ai_conservation_briefing,
    is_gemini_configured,
)
from src.data.rainfall_features import build_rainfall_features

PROCESSED_DATA_PATH = PROJECT_ROOT / "data/processed/krs_dam_processed.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/krs_dam_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models/inflow_forecaster.joblib"
METADATA_PATH = PROJECT_ROOT / "models/model_metadata.json"
CONVERSION_REPORT_PATH = PROJECT_ROOT / "reports/unit_conversion_validation.csv"
WATER_BALANCE_AUDIT_PATH = PROJECT_ROOT / "reports/water_balance_audit.csv"

RAINFALL_DATA_PATH = PROJECT_ROOT / "data/processed/krs_daily_rainfall.csv"
RAINFALL_METRICS_PATH = PROJECT_ROOT / "reports/rainfall_enhanced_model_metrics.csv"
RAINFALL_MODEL_DIR = PROJECT_ROOT / "models/rainfall_enhanced"
RAINFALL_MODEL_PATH = RAINFALL_MODEL_DIR / "rainfall_tuned_random_forest_v1.joblib"
RAINFALL_METADATA_PATH = RAINFALL_MODEL_DIR / "rainfall_tuned_random_forest_v1.json"

st.set_page_config(
    page_title="KRS Dam Water Conservation Assistant – Layer A and Layer B",
    page_icon="🌊",
    layout="wide",
)


def safe_dataframe(data: Any, **kwargs: Any) -> None:
    """Safely display a dataframe using st.dataframe, falling back to st.table on pyarrow error."""
    try:
        st.dataframe(data, **kwargs)
    except Exception:
        try:
            st.table(data)
        except Exception:
            st.write(data)


def safe_val(row_or_df: Any, col_name: str, default: Any = None) -> Any:
    """Safely extract a scalar value from a Series, DataFrame, or dict."""
    try:
        if row_or_df is None:
            return default
        if hasattr(row_or_df, "columns") and col_name not in row_or_df.columns:
            return default
        if not hasattr(row_or_df, "columns") and hasattr(row_or_df, "index") and col_name not in row_or_df.index:
            return default
        if isinstance(row_or_df, dict) and col_name not in row_or_df:
            return default
        val = row_or_df[col_name]
        if hasattr(val, "iloc"):
            if len(val) == 0:
                return default
            val = val.iloc[0]
        elif hasattr(val, "values") and hasattr(val, "__len__"):
            if len(val) == 0:
                return default
            val = val.values[0]
        if pd.isna(val):
            return default
        return val
    except Exception:
        return default


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely convert any scalar or 1-element Series/array to a native float."""
    try:
        if val is None or pd.isna(val):
            return default
        if hasattr(val, "item"):
            return float(val.item())
        if hasattr(val, "iloc"):
            if len(val) == 0:
                return default
            return float(val.iloc[0])
        if hasattr(val, "values") and hasattr(val, "__len__"):
            if len(val) == 0:
                return default
            return float(val.values[0])
        return float(val)
    except Exception:
        return default


@st.cache_data
def load_processed_data() -> pd.DataFrame:
    """Load cached processed data."""
    if not PROCESSED_DATA_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["calendar_date"] = pd.to_datetime(df["calendar_date"])
    return df


@st.cache_resource
def load_forecaster() -> Optional[InflowForecaster]:
    """Load cached model forecaster with fail-safe error handling."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None
    try:
        forecaster = InflowForecaster(MODEL_PATH, METADATA_PATH)
        if forecaster and hasattr(forecaster, "pipeline") and forecaster.pipeline is not None:
            patch_sklearn_estimator(forecaster.pipeline)
        return forecaster
    except Exception as exc:
        st.error(f"Failed to load forecaster: {exc}")
        return None


@st.cache_data
def load_rainfall_data() -> pd.DataFrame:
    """Load cached daily rainfall data with fail-safe error handling."""
    if not RAINFALL_DATA_PATH.exists():
        return pd.DataFrame()
    try:
        rain_df = pd.read_csv(RAINFALL_DATA_PATH)
        if "Monitoring Date" in rain_df.columns:
            rain_df["Monitoring Date"] = pd.to_datetime(rain_df["Monitoring Date"])
        return rain_df
    except Exception:
        return pd.DataFrame()


@st.cache_data
def load_rainfall_metrics() -> pd.DataFrame:
    """Load cached rainfall-enhanced model evaluation metrics."""
    if not RAINFALL_METRICS_PATH.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(RAINFALL_METRICS_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_resource
def load_rainfall_enhanced_model() -> Optional[Any]:
    """Load cached rainfall-enhanced tuned random forest model with fail-safe error handling."""
    if not RAINFALL_MODEL_PATH.exists():
        return None
    try:
        model = joblib.load(RAINFALL_MODEL_PATH)
        return patch_sklearn_estimator(model)
    except Exception:
        return None


@st.cache_data
def load_rainfall_metadata() -> dict[str, Any]:
    """Load cached rainfall model metadata."""
    if not RAINFALL_METADATA_PATH.exists():
        return {}
    try:
        with open(RAINFALL_METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def main() -> None:
    # Custom CSS for enhanced UI styling
    st.markdown(
        """
        <style>
        .report-card {
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 18px 22px;
            background: #ffffff;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            margin-bottom: 16px;
        }
        .metric-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .badge-red { background-color: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
        .badge-amber { background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
        .badge-green { background-color: #dcfce7; color: #166534; border: 1px solid #86efac; }
        .badge-blue { background-color: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }
        .badge-gray { background-color: #f3f4f6; color: #374151; border: 1px solid #d1d5db; }
        .advisory-box {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 5px solid #2563eb;
            border-radius: 8px;
            padding: 16px 20px;
            margin: 12px 0;
            line-height: 1.6;
        }
        .leakage-disclaimer-card {
            background-color: #f0fdf4;
            border: 1px solid #bbf7d0;
            border-left: 4px solid #16a34a;
            border-radius: 6px;
            padding: 12px 16px;
            margin: 10px 0;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🌊 K.R.Sagara Dam - Water Conservation Assistant")

    st.markdown(
        "**Student MLOps Project** · Explainable Decision-Support Prototype · "
        "*Cauvery Basin, Karnataka, India*\n\n"
        "*Layer A: Inflow Forecasting and MLOps Pipeline · "
        "Layer B: Reservoir Assessment and Conservation Decision Support*"
    )

    df = load_processed_data()
    forecaster = load_forecaster()
    reservoir_cfg = load_reservoir_config()

    if df.empty:
        st.error(
            "⚠️ Processed dataset not found. Please run the preprocessing pipeline first: "
            "`python -m src.data.preprocess`"
        )
        return

    # Ensure dataset is sorted chronologically and columns are unique
    if "calendar_date" in df.columns:
        df["calendar_date"] = pd.to_datetime(df["calendar_date"])
        df = df.sort_values("calendar_date").reset_index(drop=True)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    # Dynamic observation date and freshness calculation (scalar Series)
    latest_row = df.iloc[-1]
    latest_date = pd.to_datetime(safe_val(latest_row, "calendar_date"))
    latest_date_str = latest_date.strftime("%Y-%m-%d")

    # Evaluate dynamic data freshness against today
    today = pd.Timestamp.now().normalize()
    data_age_days = (today - latest_date).days
    is_stale = data_age_days > 1

    if is_stale:
        st.warning(
            f"⚠️ **Data Freshness Notice:** Latest observation in this archive is **{latest_date_str}** "
            f"({data_age_days} days old relative to system date {today.strftime('%Y-%m-%d')}). "
            "This application operates on a historical research archive; it is **not connected to live dam telemetry**."
        )
    else:
        st.success(
            f"✅ **Data Freshness:** Latest archive record is recent (**{latest_date_str}**, age $\\le$ 1 day). "
            "Data source: Historical Archive &middot; Live telemetry: Not configured (research prototype)."
        )

    # Initialize model forecast safely before tab rendering (FastAPI serving microservice with resilient in-memory fallback)
    forecast_res = None
    try:
        forecast_res = get_inflow_forecast(df, forecaster=forecaster)
    except Exception:
        forecast_res = None

    # Resilient in-memory fallback: predict directly from loaded dataframe and forecaster without requiring external network or disk calls
    if forecast_res is None and forecaster is not None and not df.empty:
        try:
            latest_row_df = df.iloc[[-1]]
            if hasattr(forecaster, "pipeline") and forecaster.pipeline is not None:
                patch_sklearn_estimator(forecaster.pipeline)
            preds, lowers, uppers = forecaster.predict_with_interval(latest_row_df)
            pred_val = float(preds[0])
            lower_val = float(lowers[0])
            upper_val = float(uppers[0])
            obs_date_str = str(latest_date_str)
            latest_inflow = safe_float(safe_val(latest_row, "inflow_cusecs"), 0.0)
            freshness_info = forecaster.evaluate_freshness(obs_date_str)
            forecast_res = {
                "forecast_horizon": "1 Day Ahead",
                "latest_observed_date": obs_date_str,
                "latest_observed_inflow_cusecs": latest_inflow,
                "forecast_origin_date": freshness_info.get("forecast_origin_date", obs_date_str),
                "forecast_target_date": freshness_info.get("target_date", obs_date_str),
                "forecast_inflow_cusecs": round(pred_val, 2),
                "interval_lower_cusecs": round(lower_val, 2),
                "interval_upper_cusecs": round(upper_val, 2),
                "confidence_level": "80% Empirical Residual Interval",
                "persistence_baseline_cusecs": round(latest_inflow, 2),
                "domain_warnings": forecaster.check_input_domain(latest_row_df),
                "freshness_status": freshness_info.get("freshness_status", "CURRENT"),
                "data_age_days": freshness_info.get("data_age_days", 0),
                "is_stale": freshness_info.get("is_stale", False),
                "freshness_note": freshness_info.get("freshness_note", ""),
                "model_type": forecaster.metadata.get("model_type", "Tuned Random Forest Regressor") if forecaster.metadata else "Tuned Random Forest Regressor",
                "features_used": forecaster.feature_columns,
                "inference_source": "Local Model Artifact (models/inflow_forecaster.joblib)",
                "backend_connected": False,
                "quality_status": "CONDITIONAL",
                "deployment_approved": False,
            }
        except Exception:
            forecast_res = None

    tabs = st.tabs([
        "📊 Reservoir Overview",
        "📈 Historical Trends",
        "🤖 Inflow Forecast",
        "🚩 Unusual Pattern Flags & Balance",
        "💧 Conservation Scenario Simulator",
        "📋 Data Quality & MLOps Status",
        "🛡️ Water Conservation Assistant",
        "🌧️ Catchment Rainfall & Enhanced Models",
        "🔬 Model Drift & Monitoring Governance",
    ])

    # -------------------------------------------------------------
    # TAB 1: Reservoir Overview
    # -------------------------------------------------------------
    with tabs[0]:
        st.subheader("Current Reservoir Status [OBSERVED HISTORICAL RECORD]")
        st.caption(f"Observation Date: **{latest_date_str}** (Status: {'HISTORICAL_STALE' if is_stale else 'CURRENT'})")

        storage_summary = extract_storage_summary(df, reservoir_cfg)
        live_val = storage_summary.get("current_live_storage_tmc")
        gross_val = storage_summary.get("current_gross_storage_tmc")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            label="Live Storage Above Sill (TMC)",
            value=f"{safe_float(live_val):.2f} TMC" if live_val is not None and not pd.isna(live_val) else "N/A",
            help="Candidate canonical live water storage available above sill level",
        )
        c2.metric(
            label="Gross Capacity (TMC)",
            value=f"{safe_float(gross_val):.2f} TMC" if gross_val is not None and not pd.isna(gross_val) else "N/A",
            help=f"Gross storage (Live + ~{KRS_DEAD_STORAGE_TMC} TMC dead storage)",
        )
        elev_val = safe_val(latest_row, "reservoir_level_ft")
        c3.metric(
            label="Reservoir Elevation (ft MSL)",
            value=f"{safe_float(elev_val):.1f} ft" if elev_val is not None and not pd.isna(elev_val) else "N/A",
            help="Normal Full Reservoir Level is ~2482.0 ft MSL",
        )
        c4.metric(
            label="Live Storage %",
            value="N/A (Denominator Unverified)",
            help="Percentage full denominator requires certified current bathymetry. Design gross reference is 49.452 TMC, design live is 45.051 TMC, and 2009 survey was 42.99 TMC.",
        )

        st.info(
            "📐 **Storage Semantics & Capacity References:**  \n"
            "- **Design Gross Reference:** `49.452 TMC` &middot; **Design Live Reference:** `45.051 TMC`  \n"
            "- **2009 Surveyed Live Reference:** `42.99 TMC` (historical hydrographic survey)  \n"
            f"- **Dead Storage Below Sill:** `~{KRS_DEAD_STORAGE_TMC} TMC` (gross - live above sill)  \n"
            "- *Percentage full is marked unverified/NA because no current authoritative operational denominator is certified.*"
        )

        st.markdown("---")
        st.subheader("Daily Flow Balance Rates [OBSERVED]")
        f1, f2, f3, f4 = st.columns(4)
        inflow_cfs = safe_float(safe_val(latest_row, "inflow_cusecs"))
        inflow_tmc = safe_float(safe_val(latest_row, "inflow_vol_tmc"))
        outflow_cfs = safe_float(safe_val(latest_row, "outflow_cusecs"))
        outflow_tmc = safe_float(safe_val(latest_row, "outflow_vol_tmc"))
        withdrawal_cfs = safe_float(safe_val(latest_row, "withdrawal_cusecs"))
        withdrawal_tmc = safe_float(safe_val(latest_row, "withdrawal_vol_tmc"))
        evap_raw = safe_val(latest_row, "evaporation_cusecs")

        f1.metric("River Inflow", f"{inflow_cfs:,.0f} cfs", f"{inflow_tmc:.4f} TMC/day")
        f2.metric("River Outflow", f"{outflow_cfs:,.0f} cfs", f"{outflow_tmc:.4f} TMC/day")
        f3.metric("Canal Withdrawal", f"{withdrawal_cfs:,.0f} cfs", f"{withdrawal_tmc:.4f} TMC/day")
        if evap_raw is None or pd.isna(evap_raw):
            f4.metric("Evaporation", "Missing / Unknown", "N/A")
        else:
            evap_num = safe_float(evap_raw)
            f4.metric("Evaporation", f"{evap_num:,.0f} cfs (Unverified)", "Unverified convention")

        st.caption(
            "Unit Rule: Flow rates in **cusecs** (cubic feet per second) represent daily mean rates. "
            "1 cusec-day = **0.0000864 TMC**. Evaporation measurement convention remains unverified at source."
        )

    # -------------------------------------------------------------
    # TAB 2: Historical Trends
    # -------------------------------------------------------------
    with tabs[1]:
        st.subheader("Historical Hydrological Trends [OBSERVED]")
        st.markdown("Explore observations across the 36-year chronological dataset (1990–2026):")

        years_available = sorted(df["calendar_date"].dt.year.unique())
        col_y1, col_y2 = st.columns(2)
        start_year = col_y1.selectbox("Start Year", years_available, index=max(0, len(years_available) - 6))
        end_year = col_y2.selectbox("End Year", years_available, index=len(years_available) - 1)

        filtered = df[
            (df["calendar_date"].dt.year >= start_year) & (df["calendar_date"].dt.year <= end_year)
        ]

        # Flow chart
        fig_flows = go.Figure()
        fig_flows.add_trace(go.Scatter(
            x=filtered["calendar_date"],
            y=filtered["inflow_cusecs"],
            name="Inflow (cusecs)",
            line=dict(color="#1f77b4", width=1.5),
        ))
        fig_flows.add_trace(go.Scatter(
            x=filtered["calendar_date"],
            y=filtered["outflow_cusecs"],
            name="River Outflow (cusecs)",
            line=dict(color="#ff7f0e", width=1.2),
        ))
        fig_flows.add_trace(go.Scatter(
            x=filtered["calendar_date"],
            y=filtered["withdrawal_cusecs"],
            name="Canal Withdrawal (cusecs)",
            line=dict(color="#2ca02c", width=1.2),
        ))
        fig_flows.update_layout(
            title=f"Daily Mean Flow Rates ({start_year} - {end_year})",
            xaxis_title="Date",
            yaxis_title="Flow Rate (cusecs)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=60, b=40),
            height=400,
        )
        st.plotly_chart(fig_flows, use_container_width=True)

        # Storage chart
        fig_storage = go.Figure()
        fig_storage.add_trace(go.Scatter(
            x=filtered["calendar_date"],
            y=filtered["gross_capacity_tmc"],
            name="Gross Storage (TMC)",
            line=dict(color="#3b5998", width=2),
            fill="tozeroy",
        ))
        if "live_above_cill_tmc" in filtered.columns:
            fig_storage.add_trace(go.Scatter(
                x=filtered["calendar_date"],
                y=filtered["live_above_cill_tmc"],
                name="Live Storage Above Sill (TMC)",
                line=dict(color="#2ca02c", width=1.5, dash="dot"),
            ))
        fig_storage.add_hline(
            y=KRS_DESIGN_GROSS_CAPACITY_TMC,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Design Gross Capacity Reference: {KRS_DESIGN_GROSS_CAPACITY_TMC} TMC",
            annotation_position="bottom right",
        )
        fig_storage.update_layout(
            title=f"Reservoir Storage Volume Series ({start_year} - {end_year})",
            xaxis_title="Date",
            yaxis_title="Storage Volume (TMC)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=40, t=60, b=40),
            height=380,
        )
        st.plotly_chart(fig_storage, use_container_width=True)

    # -------------------------------------------------------------
    # TAB 3: Inflow Forecast
    # -------------------------------------------------------------
    with tabs[2]:
        st.subheader("Machine Learning Inflow Forecast [CHRONOLOGICAL MODEL]")
        st.markdown(
            "**Forecast Target:** Next-Day River Inflow (`Inflow (t+1)` in cusecs) &middot; "
            "**Model Architectures:** Compare production Baseline Dam-Only Model vs Enhanced Dam + Catchment Rainfall Model."
        )

        # Model Architecture Selection Toggle
        c_arch1, c_arch2 = st.columns([2, 1])
        with c_arch1:
            selected_model_arch = st.radio(
                "**Select Forecast Model:**",
                [
                    "🏛️ Baseline: Dam-Only Model (v1)",
                    "🌧️ Enhanced: Dam + Catchment Rainfall Model (v2)",
                ],
                horizontal=True,
                key="inflow_model_architecture_choice",
                help="Switch between the production baseline (19 dam lag features) and the enhanced model (27 features including upstream precipitation).",
            )
        with c_arch2:
            st.caption("ℹ️ **Backward-Looking Protocol:** Both architectures use only historical observations through day $t$ (zero target leakage).")

        if forecaster is None:
            st.warning("⚠️ Model forecaster or metadata artifact not found. Please run training pipeline.")
        else:
            if forecast_res is None:
                # Guaranteed in-tab fallback to eliminate blank / warning state
                try:
                    latest_row_df = df.iloc[[-1]]
                    if hasattr(forecaster, "pipeline") and forecaster.pipeline is not None:
                        patch_sklearn_estimator(forecaster.pipeline)
                    preds, lowers, uppers = forecaster.predict_with_interval(latest_row_df)
                    pred_val = float(preds[0])
                    lower_val = float(lowers[0])
                    upper_val = float(uppers[0])
                    obs_date_str = str(latest_date_str)
                    latest_inflow = safe_float(safe_val(latest_row, "inflow_cusecs"), 0.0)
                    freshness_info = forecaster.evaluate_freshness(obs_date_str)
                    forecast_res = {
                        "forecast_horizon": "1 Day Ahead",
                        "latest_observed_date": obs_date_str,
                        "latest_observed_inflow_cusecs": latest_inflow,
                        "forecast_origin_date": freshness_info.get("forecast_origin_date", obs_date_str),
                        "forecast_target_date": freshness_info.get("target_date", obs_date_str),
                        "forecast_inflow_cusecs": round(pred_val, 2),
                        "interval_lower_cusecs": round(lower_val, 2),
                        "interval_upper_cusecs": round(upper_val, 2),
                        "confidence_level": "80% Empirical Residual Interval",
                        "persistence_baseline_cusecs": round(latest_inflow, 2),
                        "domain_warnings": forecaster.check_input_domain(latest_row_df),
                        "freshness_status": freshness_info.get("freshness_status", "CURRENT"),
                        "data_age_days": freshness_info.get("data_age_days", 0),
                        "is_stale": freshness_info.get("is_stale", False),
                        "freshness_note": freshness_info.get("freshness_note", ""),
                        "model_type": forecaster.metadata.get("model_type", "Tuned Random Forest Regressor") if forecaster.metadata else "Tuned Random Forest Regressor",
                        "features_used": forecaster.feature_columns,
                        "inference_source": "Local Model Pipeline (In-Memory)",
                        "backend_connected": False,
                        "quality_status": "CONDITIONAL",
                        "deployment_approved": False,
                        "backend_detail": "Direct in-memory inference pipeline active",
                    }
                except Exception as compute_err:
                    st.error(f"⚠️ Forecast computation error: {compute_err}")

            if forecast_res is None:
                st.warning("⚠️ Forecast could not be generated from latest features.")
            else:
                latest_features = df.iloc[[-1]]

                origin_date = forecast_res.get("forecast_origin_date", str(latest_date_str))
                target_date = forecast_res.get("forecast_target_date", str(latest_date_str))
                baseline_pred_val = forecast_res.get("forecast_inflow_cusecs", 0.0)
                lower_val = forecast_res.get("interval_lower_cusecs", 0.0)
                upper_val = forecast_res.get("interval_upper_cusecs", 0.0)
                persistence_val = forecast_res.get("persistence_baseline_cusecs", 0.0)

                # Evaluate enhanced rainfall model if selected
                use_enhanced = False
                enhanced_pred_val = None
                if "Enhanced" in selected_model_arch:
                    if not RAINFALL_MODEL_PATH.exists() or not RAINFALL_DATA_PATH.exists():
                        st.warning("⚠️ Catchment rainfall dataset or rainfall-enhanced model file not found on disk. Falling back to Baseline Dam-Only forecast.")
                    else:
                        try:
                            rain_df = load_rainfall_data()
                            rain_model = load_rainfall_enhanced_model()
                            rain_meta = load_rainfall_metadata()
                            if not rain_df.empty and rain_model is not None:
                                patch_sklearn_estimator(rain_model)
                                rain_feats = build_rainfall_features(df["calendar_date"], rain_df)
                                merged_row = df.merge(rain_feats, on="calendar_date").iloc[[-1]]
                                feat_cols = rain_meta.get("input_feature_names", [])
                                if feat_cols:
                                    enhanced_pred_val = float(rain_model.predict(merged_row[feat_cols])[0])
                                    use_enhanced = True
                        except Exception as exc:
                            st.warning(f"⚠️ Could not compute enhanced rainfall forecast ({exc}). Showing Baseline forecast.")

                active_pred_val = enhanced_pred_val if use_enhanced else baseline_pred_val

                if forecast_res.get("is_stale", False):
                    st.error(
                        f"🛑 **HISTORICAL EVALUATION ONLY (ARCHIVE IS {forecast_res.get('data_age_days', 0)} DAYS STALE):**  \n"
                        f"- Forecast Origin Date: **`{origin_date}`**  \n"
                        f"- Forecast Target Date: **`{target_date}`** (Historical target, NOT tomorrow)  \n"
                        f"- *{forecast_res.get('freshness_note', '')}*"
                    )
                else:
                    st.success(f"Forecast Origin: `{origin_date}` &middot; Target Date: `{target_date}`")

                # Domain boundary warnings
                for w in forecast_res.get("domain_warnings", []):
                    st.warning(f"⚠️ **Domain Notice:** {w}")

                # Model inference source provenance
                if use_enhanced:
                    st.info(
                        "🌧️ **Active Inference Model:** `Rainfall_Tuned_Random_Forest (v2)` &middot; "
                        "Features: **27** (19 Dam lags/calendar + 8 Catchment Rainfall signals) &middot; "
                        "Source: `models/rainfall_enhanced/rainfall_tuned_random_forest_v1.joblib` &middot; "
                        "Validation RMSE Improvement: **22.2% vs Baseline**"
                    )
                else:
                    inference_source = forecast_res.get("inference_source", "Local Model Pipeline")
                    backend_url = forecast_res.get("backend_url", get_api_base_url())
                    if forecast_res.get("backend_connected"):
                        st.info(
                            f"🌐 **Inference Source:** `{inference_source}` &middot; "
                            f"Backend URL: `{backend_url}` &middot; Model: `{forecast_res.get('model_name')}` (v{forecast_res.get('model_version')}) &middot; "
                            f"Status: **{forecast_res.get('quality_status')}** (Deployment Approved: `{forecast_res.get('deployment_approved')}`)"
                        )
                    else:
                        detail = forecast_res.get("backend_detail", f"Backend unreachable at {backend_url}")
                        st.caption(f"📁 **Inference Source:** `{inference_source}` &middot; {detail}")

                c_fc1, c_fc2, c_fc3, c_fc4 = st.columns(4)
                label_prefix = "[HISTORICAL]" if forecast_res.get("is_stale", False) else "[PREDICTED]"
                model_tag = "[Dam + Rainfall v2]" if use_enhanced else "[Dam-Only v1]"
                delta_label = f"{active_pred_val - baseline_pred_val:+,.0f} cfs vs Baseline v1" if use_enhanced else f"{active_pred_val - persistence_val:+,.0f} cfs vs origin"
                c_fc1.metric(
                    label=f"Next-Day Forecast {label_prefix} {model_tag}",
                    value=f"{active_pred_val:,.0f} cfs",
                    delta=delta_label,
                )
                c_fc2.metric(
                    label="80% Prediction Interval",
                    value=f"{lower_val:,.0f} - {upper_val:,.0f} cfs",
                    help="Empirical residual quantiles (10th and 90th percentiles) calibrated on 2023–2024 validation data",
                )
                c_fc3.metric(
                    label="Persistence Baseline",
                    value=f"{persistence_val:,.0f} cfs",
                    help="Assumes target inflow equals latest observed inflow",
                )
                recent_inflow_mean = df["inflow_cusecs"].tail(7).mean()
                c_fc4.metric(
                    label="7-Day Moving Average",
                    value=f"{recent_inflow_mean:,.0f} cfs",
                    help="Trailing 7-day average of observed inflows",
                )

                # Context plot
                recent_df = df.tail(30).copy()
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(
                    x=recent_df["calendar_date"],
                    y=recent_df["inflow_cusecs"],
                    name="Observed Inflow",
                    mode="lines+markers",
                    line=dict(color="#1f77b4", width=2),
                ))
                fig_fc.add_trace(go.Scatter(
                    x=[pd.to_datetime(target_date)],
                    y=[active_pred_val],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[max(0.0, upper_val - active_pred_val)],
                        arrayminus=[max(0.0, active_pred_val - lower_val)],
                        color="#10b981" if use_enhanced else "#d62728",
                        width=6,
                        thickness=2.5,
                    ),
                    name=f"Forecast ({target_date}) {'[Dam+Rainfall v2]' if use_enhanced else '[Dam-Only v1]'}",
                    mode="markers",
                    marker=dict(color="#10b981" if use_enhanced else "#d62728", size=14, symbol="star"),
                ))
                fig_fc.update_layout(
                    title=f"30-Day Trailing Observed Inflow and Forecast Target ({target_date})",
                    xaxis_title="Date",
                    yaxis_title="Inflow Rate (cusecs)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    height=420,
                )
                st.plotly_chart(fig_fc, use_container_width=True)

                # Side-by-side model comparison table expander
                with st.expander("📊 Side-by-Side Model Performance Benchmark (Dam-Only vs Dam+Rainfall)", expanded=False):
                    st.markdown(
                        """
                        | Evaluation Metric | Baseline Model (v1: Dam-Only) | Enhanced Model (v2: Dam + Catchment Rainfall) | Performance Impact |
                        | :--- | :--- | :--- | :--- |
                        | **Input Features** | 19 Dam Lag/Rolling/Calendar | 27 Features (19 Dam + 8 Catchment Rainfall) | **+8 Catchment Signals** |
                        | **Validation RMSE** | 7,438.16 cfs | 5,782.88 cfs | **-1,655.28 cfs (-22.2% Error Reduction)** |
                        | **Validation MAE** | 2,130.72 cfs | 1,692.18 cfs | **-438.54 cfs (-20.6% Error Reduction)** |
                        | **Validation R²** | 0.6417 | 0.7834 | **+0.1417 (+22.1% Explanatory Variance)** |
                        | **Held-Out Test RMSE** | 5,935.09 cfs | 5,934.02 cfs | Consistent Robust Generalization |
                        | **Held-Out Test R²** | 0.5899 | 0.7238 | **+0.1339 (+22.7% Higher Correlation)** |
                        | **Telemetry Source** | Reservoir Gauge Only | Reservoir Gauge + 10 Upstream Catchment Stations | Kodagu / Hassan / Mandya |
                        """
                    )

            st.caption(
                "⚠️ **Forecasting Scope & Limitations:**  \n"
                "- Models use strictly backward-looking lag and cyclical features through day $t$ (zero target leakage).  \n"
                "- Baseline (v1) relies on reservoir gauging; Enhanced (v2) incorporates upstream catchment rainfall telemetry.  \n"
                "- This prototype is an academic decision-support model; never use for official dam gate dispatch or emergency flood warnings."
            )

    # -------------------------------------------------------------
    # TAB 4: Unusual Pattern Flags & Balance Diagnostics
    # -------------------------------------------------------------
    with tabs[3]:
        st.subheader("Data-Quality Flags & Water-Balance Diagnostics [AUDITED]")
        st.markdown(
            "Distinct inspection rules scan the historical archive.  \n"
            "> [!IMPORTANT]  \n"
            "> **Discrepancy is NOT proof of leakage.** Departures from simplified daily mass balances reflect "
            "unmeasured catchment runoff, rainfall, timing lags, or gauge calibration factors."
        )

        col_dq1, col_dq2 = st.columns(2)
        with col_dq1:
            st.markdown("#### 1. Input Data-Quality Anomalies")
            st.write("- **Reservoir Level Typo:** 1 record on `1992-08-28` (`14,782.0 ft` vs FRL ~2,482 ft MSL). Flagged and raw record preserved.")
            st.write("- **Design Capacity Exceedance:** 5 records (1994, 1999, 2011) exceed design gross capacity (49.452 TMC), peaking at `69.322 TMC` on `2011-02-14`. Preserved without arbitrary clipping.")
            st.write("- **Negative Values:** None detected in flow series.")
            st.write("- **Missing Calendar Date:** Exactly 1 calendar date missing across 36 years (`2020-02-11`). Preserved without synthetic interpolation.")

        with col_dq2:
            st.markdown("#### 2. Water-Balance Completeness Status")
            st.write("- **Status:** `UNVERIFIED_EVAPORATION` (or `INCOMPLETE`)")
            st.write("- **Evaporation Policy:** Evaporation measurement convention is unverified at source (correlation: 0.5108 vs cumulative delta). Missing evaporation is unknown, never zeroed.")
            st.write("- **Discrepancy Policy:** Incomplete intervals never receive a numeric discrepancy. A diagnostic balance excluding evaporation is computed for engineering analysis only.")

        st.markdown("---")
        st.subheader("Historical Water-Balance Audit Summary")
        if WATER_BALANCE_AUDIT_PATH.exists():
            audit_df = pd.read_csv(WATER_BALANCE_AUDIT_PATH)
            st.write(f"- Total Evaluated Intervals: `{len(audit_df):,}`")
            safe_dataframe(audit_df["status"].value_counts().reset_index().rename(columns={"index": "Status", "count": "Interval Count"}), use_container_width=True)

            st.markdown("#### Recent 90 Days Diagnostic Discrepancy (Excluding Evaporation)")
            audit_tail = audit_df.tail(90).copy()
            fig_audit = px.bar(
                audit_tail,
                x="end_date",
                y="diagnostic_discrepancy_excluding_evap_tmc",
                title="Recent 90 Days Diagnostic Discrepancy [Observed Storage Change - (Inflow - Outflow - Withdrawal)] in TMC",
                labels={"end_date": "Date", "diagnostic_discrepancy_excluding_evap_tmc": "Diagnostic Discrepancy (TMC)"},
            )
            st.plotly_chart(fig_audit, use_container_width=True)

    # -------------------------------------------------------------
    # TAB 5: Hypothetical Conservation Scenario Simulator
    # -------------------------------------------------------------
    with tabs[4]:
        st.subheader("Hypothetical Conservation Scenario Simulator [HYPOTHETICAL SIMULATION]")
        st.markdown(
            "Simulate hypothetical operational adjustments (e.g. canal rationing during dry spells) "
            "using consistent physical units (**TMC** and **cusecs**).  \n"
            "*(Hypothetical decision-support calculation tool only. Advisory prototype; not connected to live dam telemetry or automated gate control.)*"
        )

        # Validate presence of required inputs from latest observation
        init_gross = safe_val(latest_row, "gross_capacity_tmc")
        init_inflow = safe_val(latest_row, "inflow_cusecs")
        init_outflow = safe_val(latest_row, "outflow_cusecs")
        init_with = safe_val(latest_row, "withdrawal_cusecs")

        def _as_finite_nonnegative(val, default=0.0):
            try:
                num = safe_float(val, default=default)
                return num if np.isfinite(num) and num >= 0 else default
            except (TypeError, ValueError):
                return default

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("##### Simulation Parameters")
            sim_days = st.slider("Simulation Horizon (Days)", min_value=1, max_value=30, value=7)
            ration_pct = st.slider("Canal Withdrawal Reduction (%)", min_value=0, max_value=50, value=15, step=5)
            curr_storage = st.number_input(
                "Starting Gross Storage (TMC)",
                min_value=0.0,
                max_value=float(KRS_DESIGN_GROSS_CAPACITY_TMC),
                value=float(round(_as_finite_nonnegative(init_gross, 25.0), 2)),
            )

        with col_s2:
            st.markdown("##### Boundary Inflows & Releases")
            sim_inflow = st.number_input(
                "Assumed Inflow Rate (cusecs)",
                min_value=0.0,
                value=float(round(_as_finite_nonnegative(init_inflow, 1000.0), 0)),
            )
            sim_outflow = st.number_input(
                "Assumed River Outflow Rate (cusecs)",
                min_value=0.0,
                value=float(round(_as_finite_nonnegative(init_outflow, 500.0), 0)),
            )
            sim_withdrawal = st.number_input(
                "Baseline Canal Withdrawal Rate (cusecs)",
                min_value=0.0,
                value=float(round(_as_finite_nonnegative(init_with, 1000.0), 0)),
            )

        try:
            res = simulate_conservation_scenario(
                current_storage_tmc=curr_storage,
                assumed_inflow_cusecs=sim_inflow,
                planned_outflow_cusecs=sim_outflow,
                baseline_withdrawal_cusecs=sim_withdrawal,
                reduction_percentage=float(ration_pct),
                simulation_days=sim_days,
                evaporation_cusecs=0.0,
                storage_basis="gross_capacity_tmc",
            )

            st.markdown("---")
            st.subheader("Scenario Results [HYPOTHETICAL]")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Water Conserved (Volume)", f"{res.water_saved_tmc:.4f} TMC")
            r2.metric("Savings vs Reservoir Capacity", f"{res.savings_as_pct_capacity:.2f}%")
            r3.metric("Projected Baseline Storage", f"{res.projected_baseline_storage_tmc:.2f} TMC")
            r4.metric("Projected Scenario Storage", f"{res.projected_scenario_storage_tmc:.2f} TMC")

            st.caption(
                "ℹ️ **Evaporation Note:** Evaporation is excluded from this scenario because its measurement "
                "convention is unverified; this does NOT mean actual evaporation is zero."
            )
            st.caption(f"🛡️ **Disclaimer:** {res.disclaimer}")
        except ValueError as exc:
            st.error(f"Scenario simulation error: {exc}")

    # -------------------------------------------------------------
    # TAB 6: Data Quality & MLOps Status
    # -------------------------------------------------------------
    with tabs[5]:
        st.subheader("Data Quality, Provenance, & MLOps Reproducibility Status")

        st.markdown("#### 1. Unit Conversion Validation Summary")
        if CONVERSION_REPORT_PATH.exists():
            conv_df = pd.read_csv(CONVERSION_REPORT_PATH)
            safe_dataframe(conv_df[["flow_type", "correlation", "validation_status", "engineering_note"]], use_container_width=True)

        st.markdown("---")
        st.markdown("#### 2. Model Evaluation Benchmarks (Chronological Held-Out Test Split)")
        if forecaster and forecaster.metadata:
            metrics = forecaster.metadata.get("metrics", {})
            m_rf = metrics.get("test", {}).get("selected_model", {})
            m_base = metrics.get("test", {}).get("persistence", {})
            split = forecaster.metadata.get("split", {})

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.write("**Evaluation Partitioning:**")
                st.write(f"- Test Date Range: `{split.get('test_range', ['N/A'])[0]}` to `{split.get('test_range', ['N/A'])[1]}`")
                st.write(f"- Held-Out Samples: `{split.get('test_samples', 'N/A')}` days")
                st.write(f"- Model Selection Split: Validation set (2023–2024), never test set")

            with col_m2:
                eval_table = pd.DataFrame([
                    {"Model": "Persistence Baseline (inflow_t)", "MAE (cfs)": m_base.get("mae"), "RMSE (cfs)": m_base.get("rmse"), "R²": m_base.get("r2")},
                    {"Model": "Tuned Random Forest", "MAE (cfs)": m_rf.get("mae"), "RMSE (cfs)": m_rf.get("rmse"), "R²": m_rf.get("r2")},
                ])
                st.table(eval_table)

        st.markdown("---")
        st.markdown("#### 3. MLOps Workflow Status")
        st.write("- **Airflow Orchestration:** DAG `krs_dam_inflow_mlops_pipeline` in `dags/krs_inflow_pipeline_dag.py` (orchestrates validation, preprocessing, water balance, and MLflow-tracked training).")
        st.write("- **DVC Stages:** `validate`, `validate_conversions`, `explore`, `preprocess`, `train` defined in `dvc.yaml`.")
        st.write("- **DVC Remote:** None configured (local cache only; no remote credentials provided).")
        st.write("- **MLflow:** Tracking URI `file:./mlruns`, Experiment `dam_inflow_forecasting`.")
        st.write("- **Rainfall Pipeline:** `BLOCKED (EXTERNAL SOURCE ABSENT)` &middot; No external rainfall dataset or telemetry feed present in repository.")

        st.markdown("---")
        st.markdown("#### 4. Serving & Deployment Architecture (Two-Tier)")
        st.write("- **Frontend Service:** Streamlit dashboard (`src/app.py`) listening on port `8501` (primary user-facing application).")
        st.write(f"- **Backend Serving Service:** FastAPI inference service (`src/api/main.py`) listening on port `8000` (target URL: `{get_api_base_url()}`).")
        backend_connected = bool(forecast_res.get("backend_connected", False)) if forecast_res else False
        status_badge = "🟢 Connected & Ready" if backend_connected else "🟡 Standalone / Fallback Active"
        st.write(f"- **Backend Connection Status:** {status_badge}")
        if forecast_res and forecast_res.get("model_name"):
            st.write(f"- **Serving Model:** `{forecast_res.get('model_name')}` (Version {forecast_res.get('model_version')}) &middot; Quality: **{forecast_res.get('quality_status')}** &middot; Approved for Production: `{forecast_res.get('deployment_approved')}`")

        st.markdown("---")
        st.markdown("#### 5. Phase 3: Production Drift Monitoring, Model Versioning & Governance")
        st.caption("Automated Evidently AI data drift monitoring, feature distribution shifts, production model provenance, and governance audit trails.")

        # 5a. Interactive Drift & Batch Simulator
        st.markdown("##### A. Production Drift & Monitoring Batch Simulator")
        col_sim1, col_sim2, col_sim3 = st.columns([2, 1.5, 1])

        with col_sim1:
            sim_batch_choice = st.radio(
                "Select Monitoring Batch:",
                options=[
                    "Historical Replay (2025) — Normal Flow",
                    "Synthetic / Controlled Drift Test — Induced Drift",
                ],
                key="phase3_sim_batch_choice",
                help="Historical Replay tests actual 2025-2026 data. Synthetic Drift tests induced catchment rainfall and telemetry anomalies.",
            )

        with col_sim2:
            sim_window_choice = st.selectbox(
                "Evaluation Time Window:",
                options=["Full Batch", "Last 60 Days", "Last 30 Days", "Last 14 Days"],
                key="phase3_sim_window_choice",
                help="Window size used for Evidently AI distribution comparison against the Reference Baseline.",
            )

        with col_sim3:
            st.write("")
            st.write("")
            run_check_clicked = st.button("⚡ Run Drift Check", key="phase3_run_drift_btn", use_container_width=True)

        batch_type_arg = "synthetic" if "Synthetic" in sim_batch_choice else "replay"
        window_map = {"Full Batch": None, "Last 60 Days": 60, "Last 30 Days": 30, "Last 14 Days": 14}
        window_size_arg = window_map.get(sim_window_choice)

        sim_selection_key = f"{sim_batch_choice}::{sim_window_choice}"
        prev_selection_key = st.session_state.get("phase3_sim_selection_key")

        # Automatically re-evaluate whenever user selects a different batch or window, or clicks Run
        if run_check_clicked or prev_selection_key != sim_selection_key or "phase3_latest_drift" not in st.session_state:
            with st.spinner("Analyzing data drift and running comparative model inference..."):
                try:
                    drift_eval_res = run_drift_and_prediction_check(
                        batch_type=batch_type_arg,
                        window_size=window_size_arg,
                        save_report=True,
                    )
                    st.session_state["phase3_latest_drift"] = drift_eval_res
                    st.session_state["phase3_sim_selection_key"] = sim_selection_key
                except Exception as exc:
                    st.error(f"Error executing drift monitor: {exc}")
                    drift_eval_res = None
        else:
            drift_eval_res = st.session_state.get("phase3_latest_drift")

        # 5b. Live Status Badges & Metrics
        if drift_eval_res:
            st.markdown("##### B. Live Drift Diagnostics & Comparative Performance")
            d_col1, d_col2, d_col3, d_col4 = st.columns(4)

            is_drift = bool(drift_eval_res.get("dataset_drift", False))
            drift_pct = float(drift_eval_res.get("drift_share", 0.0)) * 100.0
            drift_count = int(drift_eval_res.get("drifted_features_count", 0))
            samples_evaluated = int(drift_eval_res.get("sample_count", 0))

            v2_m = drift_eval_res.get("v2_metrics", {})
            v1_m = drift_eval_res.get("v1_metrics", {})
            v2_rmse_val = v2_m.get("rmse")
            v1_rmse_val = v1_m.get("rmse")

            with d_col1:
                if is_drift or drift_pct >= 30.0:
                    st.metric("Drift Status", "🔴 DRIFT DETECTED", delta=f"{drift_pct:.1f}% shifted", delta_color="inverse")
                else:
                    st.metric("Drift Status", "🟢 STABLE / NO DRIFT", delta=f"{drift_pct:.1f}% shifted", delta_color="normal")

            with d_col2:
                st.metric(
                    "Drifted Production Features",
                    f"{drift_count} / 27",
                    delta=f"{drift_pct:.1f}% of features",
                    delta_color="inverse" if is_drift else "off",
                )

            with d_col3:
                st.metric("Evaluated Samples", f"{samples_evaluated} days", delta=str(drift_eval_res.get("batch_name", "")))

            with d_col4:
                if v2_rmse_val is not None and v1_rmse_val is not None:
                    rmse_diff = float(v2_rmse_val) - float(v1_rmse_val)
                    st.metric(
                        "Production v2 vs v1 RMSE",
                        f"{float(v2_rmse_val):,.1f} cfs",
                        delta=f"{rmse_diff:+,.1f} cfs vs v1",
                        delta_color="inverse" if rmse_diff > 0 else "normal",
                    )
                else:
                    st.metric("Production v2 RMSE", "N/A", delta="Target values absent")

            # Expander for drifted features
            drifted_list = drift_eval_res.get("drifted_features", [])
            drift_by_col = drift_eval_res.get("drift_by_column", {})
            with st.expander("🔍 Detailed Feature Drift Scores & Statistical Tests", expanded=bool(drift_count > 0)):
                if drift_by_col:
                    feature_rows = []
                    for f_name, f_info in drift_by_col.items():
                        feature_rows.append({
                            "Feature Name": f_name,
                            "Drift Detected": "🔴 YES" if f_info.get("drift_detected") else "🟢 NO",
                            "Drift Score / p-value": f_info.get("drift_score"),
                            "Statistical Test": f_info.get("stat_test"),
                        })
                    df_drift_table = pd.DataFrame(feature_rows)
                    st.dataframe(df_drift_table, use_container_width=True)
                elif drifted_list:
                    st.write(f"**Drifted Features:** `{', '.join(drifted_list)}`")
                else:
                    st.info("All 27 production feature distributions align with the reference training baseline.")

        # 5c. Interactive Visuals: Evidently AI HTML Report & Historical Trendline
        st.markdown("##### C. Evidently AI Report & Longitudinal Drift Trends")
        show_evidently = st.checkbox("📊 Display Interactive Evidently AI Visual Report", value=False, key="phase3_toggle_html_report")
        if show_evidently:
            if REPORT_HTML_PATH.exists():
                try:
                    html_content = REPORT_HTML_PATH.read_text(encoding="utf-8")
                    components.html(html_content, height=750, scrolling=True)
                except Exception as exc:
                    st.warning(f"Could not load interactive HTML report: {exc}")
            else:
                st.info("Evidently HTML report has not been generated yet. Click 'Run Drift Check' to generate it.")

        # Historical Trendline
        if DRIFT_HISTORY_PATH.exists():
            try:
                df_history = pd.read_csv(DRIFT_HISTORY_PATH)
                if not df_history.empty and "timestamp_utc" in df_history.columns and "drift_share" in df_history.columns:
                    st.markdown("**Longitudinal Drift Share History (%)**")
                    df_history["drift_share_pct"] = df_history["drift_share"].astype(float) * 100.0
                    fig_drift = px.line(
                        df_history,
                        x="timestamp_utc",
                        y="drift_share_pct",
                        markers=True,
                        hover_data=["batch_name", "drifted_features_count", "v2_rmse"],
                        labels={"timestamp_utc": "Evaluation Timestamp (UTC)", "drift_share_pct": "Drift Share (%)"},
                        title="Historical Drift Share Across Evaluated Batches",
                    )
                    fig_drift.add_hline(
                        y=30.0,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="30% Alert Threshold",
                        annotation_position="top right",
                    )
                    fig_drift.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_drift, use_container_width=True)
            except Exception as exc:
                st.caption(f"Historical drift chart unavailable: {exc}")

        # 5d. Production Model Registry Provenance View
        st.markdown("##### D. Production Model Registry & Provenance")
        if REGISTRY_PATH.exists():
            try:
                registry_data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                models_dict = registry_data.get("models", {})
                models_list = registry_data.get("registered_models", [])
                if not models_list and models_dict:
                    models_list = list(models_dict.values())
                reg_rows = []
                for m in models_list:
                    m_metrics = m.get("test_metrics") or m.get("metrics", {}).get("test", {})
                    commit_val = m.get("git_commit") or registry_data.get("git_commit", "4b0a83e")
                    reg_rows.append({
                        "Version": m.get("model_version"),
                        "Model Name": m.get("model_name"),
                        "Status": m.get("status"),
                        "Features": m.get("feature_count"),
                        "Test RMSE (cfs)": f"{m_metrics.get('rmse', 0.0):,.2f}",
                        "Test MAE (cfs)": f"{m_metrics.get('mae', 0.0):,.2f}",
                        "Test R²": f"{m_metrics.get('r2', 0.0):.4f}",
                        "Commit": commit_val,
                        "SHA-256 (Prefix)": str(m.get("sha256", ""))[:12] + "...",
                    })
                st.dataframe(pd.DataFrame(reg_rows), use_container_width=True)

                st.info(
                    "🔒 **Why Cryptographic Model Versioning Matters:** "
                    f"{registry_data.get('versioning_rationale', 'Ensures reproducibility, traceability, and zero silent artifact drift.')}"
                )
            except Exception as exc:
                st.warning(f"Could not load Model Registry: {exc}")

        # 5e. Governance & Guardrails Panel
        st.markdown("##### E. Governance, Retraining Guardrails & Audit Trail")
        gov_col1, gov_col2 = st.columns(2)
        with gov_col1:
            st.markdown(
                """
                **1. Human-in-the-Loop Retraining Policy:**
                - Drift alarms trigger engineering reviews and hydrologist inspection.
                - Automated blind retraining is strictly prohibited to prevent fitting to corrupted sensor telemetry or extreme non-stationary climate events.

                **2. Data Drift vs. Concept Drift:**
                - *Data Drift:* Statistical shift in input distributions (e.g. torrential rainfall in Coorg).
                - *Concept Drift:* Structural breakdown in the physical input-to-inflow relationship. A model can experience data drift while maintaining high accuracy if physics hold.
                """
            )
        with gov_col2:
            st.markdown(
                """
                **3. KRS Dam Physical Integrity Disclaimer:**
                - Residual imbalances or statistical forecast errors flag *water-balance anomalies* or *measurement noise*.
                - Under no circumstances do predictive or water-balance residuals independently prove physical dam structure failure or leakage.

                **4. Cryptographic Provenance Integrity:**
                - All production models are audited against their SHA-256 signatures prior to serving inference.
                """
            )

        # Audit Log Viewer
        if AUDIT_LOG_PATH.exists():
            with st.expander("📜 View Production Audit Trail (reports/audit_log.jsonl)", expanded=False):
                try:
                    audit_lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
                    if audit_lines:
                        recent_audits = [json.loads(line) for line in audit_lines[-10:]]
                        recent_audits.reverse()
                        audit_table_rows = []
                        for entry in recent_audits:
                            audit_table_rows.append({
                                "Timestamp (UTC)": entry.get("timestamp_utc"),
                                "Action": entry.get("action"),
                                "Batch": entry.get("batch_name"),
                                "Samples": entry.get("sample_count"),
                                "Dataset Drift": "🔴 YES" if entry.get("dataset_drift") else "🟢 NO",
                                "Drift Share": f"{float(entry.get('drift_share', 0.0))*100:.1f}%",
                                "SHA256 Verified": "✅ TRUE" if entry.get("governance", {}).get("model_integrity_verified") else "❌ MISMATCH",
                            })
                        st.dataframe(pd.DataFrame(audit_table_rows), use_container_width=True)
                    else:
                        st.caption("Audit log is currently empty.")
                except Exception as exc:
                    st.caption(f"Error reading audit log: {exc}")

    # -------------------------------------------------------------
    # TAB 7: Water Conservation Assistant (Layer B)
    # -------------------------------------------------------------
    with tabs[6]:
        st.subheader("🛡️ Water Conservation Decision-Support Assistant")
        st.caption("Academic prototype decision-support rules. Not a live dam-control or official allocation system.")

        # 1. Freshness & Observation Banner
        cond_assessment = assess_reservoir_condition(df)
        st.info(
            f"📅 **Observation Anchor:** `{cond_assessment.observation_date}` "
            f"({cond_assessment.data_age_days} days elapsed &middot; **Status: {cond_assessment.data_freshness}**). "
            "All recommendations reflect historical records; this system does NOT ingest live telemetry."
        )
        if (
            cond_assessment.storage_measurement_date
            and cond_assessment.storage_measurement_date != cond_assessment.observation_date
        ):
            st.warning(
                f"⚠️ **Note on Measurement Date:** Observation record anchor is `{cond_assessment.observation_date}`, "
                f"but the latest valid storage measurement was recorded on `{cond_assessment.storage_measurement_date}`."
            )

        # 2. Reservoir Condition Assessment
        st.markdown("#### 1. Reservoir Condition Assessment")
        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        c_col1.metric("Provisional Condition", cond_assessment.condition)
        c_col2.metric("Live Storage (TMC)", f"{cond_assessment.storage_value_tmc:.2f}" if cond_assessment.storage_value_tmc is not None else "N/A")
        c_col3.metric("Storage Trajectory", cond_assessment.storage_trend)
        c_col4.metric("Inflow Trajectory", cond_assessment.inflow_trend)

        with st.expander("Condition Evidence & Limitations", expanded=False):
            st.json(cond_assessment.evidence)
            for lim in cond_assessment.limitations:
                st.caption(f"&bull; {lim}")

        st.markdown("---")

        # 3. Shortage Risk Alerts
        st.markdown("#### 2. Shortage Risk Alerts")
        forecast_inflow = None
        target_dt = None
        if forecaster and forecast_res and not forecast_res.get("is_stale", True):
            forecast_inflow = forecast_res.get("forecast_inflow_cusecs")
            target_dt = forecast_res.get("forecast_target_date")

        risk_assessment = assess_water_shortage_risk(
            cond_assessment,
            inflow_forecast_cfs=forecast_inflow,
            forecast_target_date=target_dt,
        )

        risk_color = {
            "HIGH": "red",
            "MEDIUM": "orange",
            "LOW": "green",
            "HISTORICAL_ONLY": "blue",
            "INSUFFICIENT_DATA": "gray",
        }.get(risk_assessment.risk_level, "gray")

        st.markdown(f"**Assessed Potential Risk Level:** :{risk_color}[**{risk_assessment.risk_level}**]")
        if risk_assessment.risk_reasons:
            for r in risk_assessment.risk_reasons:
                st.write(f"- {r}")
        st.caption(f"**Recommended Review Action:** {risk_assessment.suggested_review_action}")

        st.markdown("---")

        # 4. Abnormal Conditions & Water Balance Review
        st.markdown("#### 3. Flow Anomalies & Water-Balance Diagnostics")
        flow_anomalies = detect_abnormal_flow_patterns(df)
        if flow_anomalies:
            st.warning(f"Found {len(flow_anomalies)} statistical flow flag(s) in recent window for review.")
            anom_data = [
                {
                    "Metric": a.metric,
                    "Date": a.date,
                    "Observed (cusecs)": a.observed_value,
                    "Historical Median (cusecs)": a.baseline_median,
                    "Type": a.flag_type,
                    "Details": a.reason,
                }
                for a in flow_anomalies
            ]
            safe_dataframe(pd.DataFrame(anom_data), use_container_width=True)
        else:
            st.success("No statistical flow anomalies detected in the trailing observation window.")

        st.info("ℹ️ **Notice:** Statistical deviations and water-balance discrepancies indicate simplified accounting residuals or unmodeled tributary flow; they DO NOT confirm physical leakage.")

        # Water-balance interval diagnostic for recommendations
        wb_status = None
        wb_disc = None
        wb_calc = None
        if len(df) >= 2:
            row_prev = df.iloc[-2]
            row_curr = df.iloc[-1]
            wb_calc = compute_water_balance_interval(
                start_date=row_prev["calendar_date"],
                end_date=row_curr["calendar_date"],
                start_storage_tmc=row_prev.get("live_above_cill_tmc"),
                end_storage_tmc=row_curr.get("live_above_cill_tmc"),
                inflow_cusecs=row_curr.get("inflow_cusecs"),
                river_outflow_cusecs=row_curr.get("outflow_cusecs"),
                canal_withdrawal_cusecs=row_curr.get("withdrawal_cusecs"),
                evaporation_cusecs=row_curr.get("evaporation_cusecs"),
                storage_basis="live_above_cill_tmc",
                expected_days=1,
                evaporation_verified=False,
            )
            wb_status = wb_calc.status
            if wb_calc.status == "COMPLETE" and wb_calc.balance_discrepancy_tmc is not None:
                wb_disc = wb_calc.balance_discrepancy_tmc
            else:
                wb_disc = None

        st.markdown("---")

        # 5. Explainable Advisory Recommendations
        st.markdown("#### 4. Explainable Conservation Recommendations")
        recs = generate_conservation_recommendations(
            condition=cond_assessment,
            risk=risk_assessment,
            anomalies=flow_anomalies,
            water_balance_status=wb_status,
            water_balance_discrepancy_tmc=wb_disc,
        )

        for rec in recs:
            prio_badge = {"HIGH": "🔴 HIGH", "MEDIUM": "🟠 MEDIUM", "LOW": "🟢 LOW"}.get(rec.priority, rec.priority)
            with st.container():
                st.markdown(f"**{prio_badge} &middot; {rec.title}**")
                st.write(f"**Trigger:** {rec.trigger}")
                st.write(f"**Explanation:** {rec.explanation}")
                st.write(f"**Suggested Action:** {rec.suggested_action}")
                with st.expander("Evidence & Limitations"):
                    st.json(rec.evidence)
                    for l in rec.limitations:
                        st.caption(f"- {l}")
                st.markdown("")

        st.markdown("---")

        # 6. Conservation Scenario Comparisons (5%, 10%, 15%, 20%)
        st.markdown("#### 5. Hypothetical Withdrawal Rationing Scenarios")
        st.write(
            "Compare hypothetical water savings under 5%, 10%, 15%, "
            "and 20% canal withdrawal reductions."
        )

        sim_scenarios = []

        # Validate storage availability and date alignment
        latest_cal_date = safe_val(latest_row, "calendar_date")
        if cond_assessment.storage_value_tmc is None:
            st.warning(
                "Live storage is unavailable. Scenarios cannot be calculated "
                "without a valid storage measurement."
            )

        # Ensure storage and flow readings belong to the same date
        elif (
            cond_assessment.storage_measurement_date is None
            or latest_cal_date is None
            or pd.Timestamp(cond_assessment.storage_measurement_date).date()
            != pd.Timestamp(latest_cal_date).date()
        ):
            st.warning(
                "Scenario calculation skipped: the latest valid storage "
                "measurement and latest flow observation have different dates. "
                "Using them together would produce an inconsistent simulation."
            )

        else:
            # Validate actual observed flow values.
            required_flow_columns = [
                "inflow_cusecs",
                "outflow_cusecs",
                "withdrawal_cusecs",
            ]

            missing_columns = [
                col for col in required_flow_columns
                if col not in df.columns
            ]

            if missing_columns:
                st.warning(
                    "Scenario calculation skipped. Missing flow columns: "
                    + ", ".join(missing_columns)
                )

            else:
                flow_values = {
                    col: safe_float(safe_val(latest_row, col), default=np.nan)
                    for col in required_flow_columns
                }

                flows_valid = all(
                    pd.notna(value)
                    and np.isfinite(value)
                    and value >= 0
                    for value in flow_values.values()
                )

                if not flows_valid:
                    st.warning(
                        "Scenario calculation skipped because one or more "
                        "observed flow values are missing, non-finite, "
                        "or negative. No assumed values will be substituted."
                    )

                else:
                    sc_inflow = float(flow_values["inflow_cusecs"])
                    sc_outflow = float(flow_values["outflow_cusecs"])
                    sc_with = float(flow_values["withdrawal_cusecs"])
                    sc_storage = float(cond_assessment.storage_value_tmc)

                    try:
                        sim_scenarios = compare_conservation_scenarios(
                            current_storage_tmc=sc_storage,
                            assumed_inflow_cusecs=sc_inflow,
                            planned_outflow_cusecs=sc_outflow,
                            baseline_withdrawal_cusecs=sc_with,
                            reductions=[5.0, 10.0, 15.0, 20.0],
                            simulation_days=7,
                            evaporation_cusecs=0.0,
                            storage_basis=cond_assessment.storage_basis,
                        )

                        sc_table = []

                        for scenario in sim_scenarios:
                            daily_saved = cusec_day_to_tmc(
                                scenario.baseline_withdrawal_cusecs
                                - scenario.conservation_withdrawal_cusecs
                            )

                            sc_table.append({
                                "Scenario": scenario.scenario_name,
                                "Canal Withdrawal (cusecs)": round(
                                    scenario.conservation_withdrawal_cusecs, 1
                                ),
                                "Daily Saved (TMC/day)": round(
                                    daily_saved, 5
                                ),
                                "7-Day Conserved (TMC)": round(
                                    scenario.water_saved_tmc, 5
                                ),
                                "Raw Projected Storage (TMC)": round(
                                    scenario.raw_projected_scenario_tmc, 3
                                ),
                                "Bounds Flag": (
                                    "OUT_OF_BOUNDS"
                                    if scenario.scenario_exceeds_bounds
                                    else "NORMAL"
                                ),
                            })

                        safe_dataframe(
                            pd.DataFrame(sc_table),
                            use_container_width=True,
                        )

                        st.caption(
                            f"Observed flow date: "
                            f"{latest_date_str}. Simulation horizon: 7 days. "
                            f"Storage basis: {cond_assessment.storage_basis}. "
                            "Evaporation is excluded because its measurement "
                            "convention is unverified; this does NOT mean "
                            "actual evaporation is zero. Results are hypothetical "
                            "and are not operational recommendations."
                        )

                    except (ValueError, TypeError, KeyError) as exc:
                        st.error(
                            f"Scenario simulation could not be completed: {exc}"
                        )

        # ---------------------------------------------------------
        # 7. AI Executive Conservation Briefing
        # ---------------------------------------------------------
        st.markdown("---")
        st.markdown("#### 6. 🤖 Explainable AI Executive Conservation Briefing")
        st.markdown(
            "Natural language synthesis of deterministic reservoir condition, "
            "shortage risk, statistical anomalies, and hypothetical rationing scenarios."
        )

        gemini_ready = is_gemini_configured()
        if gemini_ready:
            st.success(
                "🟢 **Google Gemini Connected** (`gemini-2.5-flash` active). "
                "Briefing synthesized with full guardrails & disclaimers."
            )
        else:
            st.info(
                "ℹ️ **Deterministic Briefing Engine Active** · To connect Google Gemini, "
                "add your `GEMINI_API_KEY` to the `.env` file in the project root."
            )

        diag_res_val = None
        if wb_calc is not None:
            diag_res_val = getattr(
                wb_calc,
                "diagnostic_discrepancy_excluding_evap_tmc",
                getattr(wb_calc, "diagnostic_residual_excluding_evap_tmc", None),
            )

        ai_res = generate_ai_conservation_briefing(
            condition=cond_assessment,
            risk=risk_assessment,
            recommendations=recs,
            anomalies=flow_anomalies,
            water_balance_status=wb_status,
            water_balance_discrepancy_tmc=wb_disc,
            diagnostic_residual_tmc=diag_res_val,
            scenario_results=sim_scenarios if sim_scenarios else None,
            forecast_inflow_cusecs=forecast_inflow,
            forecast_target_date=target_dt,
        )

        with st.container():
            source_badge = "Google Gemini (gemini-3.5-flash-lite)" if ai_res.get("source") == "gemini" else "Deterministic Synthesis Engine"
            st.markdown(f"**Briefing Engine:** `{source_badge}` &middot; Status: `{ai_res.get('status', 'complete')}`")
            st.markdown(ai_res.get("briefing_markdown", ai_res.get("briefing", "")))

    # -------------------------------------------------------------
    # TAB 8: Catchment Rainfall & Enhanced Models
    # -------------------------------------------------------------
    with tabs[7]:
        st.subheader("Catchment Rainfall Telemetry & Enhanced Inflow Forecasting")
        st.markdown(
            "Upstream watershed precipitation measured across **10 representative catchment stations** "
            "(Kodagu, Hassan, and Mandya districts) and its predictive impact on KRS Dam reservoir inflow."
        )

        rain_df = load_rainfall_data()
        rain_metrics = load_rainfall_metrics()

        valid_rain = rain_df.dropna(subset=["Rainfall_MM"]) if not rain_df.empty and "Rainfall_MM" in rain_df.columns else pd.DataFrame()
        if valid_rain.empty or not RAINFALL_DATA_PATH.exists():
            st.warning("⚠️ Catchment rainfall dataset not found or unreadable at `data/processed/krs_daily_rainfall.csv`.")
        else:
            # 1. Catchment Status & Precipitation Metrics
            latest_rain_row = valid_rain.iloc[-1]
            latest_rain_date = pd.to_datetime(safe_val(latest_rain_row, "Monitoring Date"))
            latest_rain_mm = safe_float(safe_val(latest_rain_row, "Rainfall_MM"), default=0.0)
            stations_rep = safe_float(safe_val(latest_rain_row, "Stations_Reporting"), default=10.0)

            # Trailing 7-day cumulative sum
            rain_recent = rain_df.tail(7)
            sum_7d = float(pd.to_numeric(rain_recent["Rainfall_MM"], errors="coerce").fillna(0.0).sum())

            # Monsoon cumulative total (Jun-Sep for latest year)
            latest_year = latest_rain_date.year
            df_year = rain_df[pd.to_datetime(rain_df["Monitoring Date"]).dt.year == latest_year]
            monsoon_sum = float(pd.to_numeric(df_year[pd.to_datetime(df_year["Monitoring Date"]).dt.month.isin([6, 7, 8, 9])]["Rainfall_MM"], errors="coerce").fillna(0.0).sum())

            c_rn1, c_rn2, c_rn3, c_rn4 = st.columns(4)
            c_rn1.metric(
                label=f"Latest Daily Rainfall ({latest_rain_date.strftime('%Y-%m-%d')})",
                value=f"{latest_rain_mm:.2f} mm",
                help="Basin-average daily precipitation across catchment reporting stations"
            )
            c_rn2.metric(
                label="Catchment Stations Active",
                value=f"{int(stations_rep)} / 10 stations",
                help="Standardized upstream reporting stations in Cauvery catchment"
            )
            c_rn3.metric(
                label="Trailing 7-Day Cumulative",
                value=f"{sum_7d:.2f} mm",
                help="Cumulative precipitation over the 7-day antecedent window"
            )
            c_rn4.metric(
                label=f"{latest_year} Monsoon Total (Jun–Sep)",
                value=f"{monsoon_sum:.1f} mm",
                help="Cumulative monsoon seasonal rainfall across the catchment"
            )

            st.markdown("---")

            # 2. Interactive Charts
            st.markdown("#### 1. Catchment Precipitation Visualizer")

            years = sorted(pd.to_datetime(rain_df["Monitoring Date"]).dt.year.unique())
            default_start = max(years[0], years[-5])

            c_yr1, c_yr2 = st.columns([2, 1])
            with c_yr1:
                year_range = st.select_slider(
                    "Select Observation Year Range:",
                    options=years,
                    value=(default_start, years[-1]),
                    key="tab8_rainfall_years_slider",
                )
            with c_yr2:
                chart_view = st.radio(
                    "Display Mode:",
                    ["Daily Precipitation", "Monthly Aggregation", "Rainfall vs Inflow Dynamics"],
                    horizontal=True,
                    key="tab8_rainfall_view_radio",
                )

            # Filter data
            mask_years = pd.to_datetime(rain_df["Monitoring Date"]).dt.year.between(year_range[0], year_range[1])
            filtered_rain = rain_df.loc[mask_years].copy()
            filtered_rain["Monitoring Date"] = pd.to_datetime(filtered_rain["Monitoring Date"])
            filtered_rain["Rainfall_MM"] = pd.to_numeric(filtered_rain["Rainfall_MM"], errors="coerce").fillna(0.0)

            all_observed = pd.to_numeric(rain_df["Rainfall_MM"], errors="coerce").dropna()
            p10 = float(all_observed.quantile(0.10))
            p90 = float(all_observed.quantile(0.90))

            if chart_view == "Daily Precipitation":
                fig_rain = px.bar(
                    filtered_rain,
                    x="Monitoring Date",
                    y="Rainfall_MM",
                    labels={"Monitoring Date": "Date", "Rainfall_MM": "Daily Rainfall (mm)"},
                    title=f"Daily Catchment Precipitation (Years {year_range[0]}–{year_range[1]})",
                    color_discrete_sequence=["#0284c7"],
                )
                fig_rain.add_hline(y=p10, line_dash="dot", line_color="#eab308", annotation_text=f"10th Percentile ({p10:.1f} mm)")
                fig_rain.add_hline(y=p90, line_dash="dash", line_color="#ef4444", annotation_text=f"90th Percentile ({p90:.1f} mm)")
                fig_rain.update_layout(height=420, margin=dict(l=40, r=40, t=50, b=40))
                st.plotly_chart(fig_rain, use_container_width=True)

            elif chart_view == "Monthly Aggregation":
                filtered_rain["year_month"] = filtered_rain["Monitoring Date"].dt.to_period("M").dt.to_timestamp()
                monthly_agg = filtered_rain.groupby("year_month")["Rainfall_MM"].sum().reset_index()
                fig_month = px.bar(
                    monthly_agg,
                    x="year_month",
                    y="Rainfall_MM",
                    labels={"year_month": "Month", "Rainfall_MM": "Total Monthly Rainfall (mm)"},
                    title=f"Monthly Total Catchment Precipitation ({year_range[0]}–{year_range[1]})",
                    color_discrete_sequence=["#0d9488"],
                )
                fig_month.update_layout(height=420, margin=dict(l=40, r=40, t=50, b=40))
                st.plotly_chart(fig_month, use_container_width=True)

            else:
                # Rainfall vs Inflow Dynamics
                merged_plot = df.merge(filtered_rain, left_on="calendar_date", right_on="Monitoring Date", how="inner")
                if merged_plot.empty:
                    st.info("No overlapping dates between dam records and selected rainfall range.")
                else:
                    fig_dual = go.Figure()
                    fig_dual.add_trace(go.Scatter(
                        x=merged_plot["calendar_date"],
                        y=merged_plot["inflow_cusecs"],
                        name="KRS Reservoir Inflow (cusecs)",
                        yaxis="y1",
                        line=dict(color="#2563eb", width=2),
                    ))
                    fig_dual.add_trace(go.Bar(
                        x=merged_plot["calendar_date"],
                        y=merged_plot["Rainfall_MM"],
                        name="Catchment Rainfall (mm)",
                        yaxis="y2",
                        marker_color="rgba(2, 132, 199, 0.4)",
                    ))
                    fig_dual.update_layout(
                        title=f"Catchment Rainfall & Reservoir Inflow Overlay ({year_range[0]}–{year_range[1]})",
                        xaxis=dict(title="Date"),
                        yaxis=dict(title="Reservoir Inflow Rate (cusecs)", side="left"),
                        yaxis2=dict(title="Catchment Daily Rainfall (mm)", side="right", overlaying="y", showgrid=False),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        height=440,
                        margin=dict(l=40, r=40, t=50, b=40),
                    )
                    st.plotly_chart(fig_dual, use_container_width=True)
                    st.caption("🔍 **Hydrological Lag Observation:** Upstream rainfall surges in Kodagu/Western Ghats translate into reservoir inflow spikes with an empirical lag of 24–48 hours.")

            st.markdown("---")

            # 3. Model Benchmark Lab
            st.markdown("#### 2. Rainfall-Enhanced Model Benchmark Lab")
            st.markdown(
                "Evaluation of all seven candidate architectures trained with 27 features (19 dam features + 8 catchment rainfall signals) "
                "across chronological validation and held-out test splits."
            )

            if rain_metrics.empty or not RAINFALL_METRICS_PATH.exists():
                st.info("Rainfall model metrics report not available at `reports/rainfall_enhanced_model_metrics.csv`.")
            else:
                c_mb1, c_mb2, c_mb3 = st.columns([1, 1, 2])
                with c_mb1:
                    metric_to_plot = st.selectbox(
                        "Evaluation Metric:",
                        ["RMSE (cusecs)", "MAE (cusecs)", "R² Score"],
                        key="tab8_metric_select",
                    )
                with c_mb2:
                    split_choice = st.radio(
                        "Split Partition:",
                        ["test", "validation"],
                        format_func=str.title,
                        horizontal=True,
                        key="tab8_split_radio",
                    )
                with c_mb3:
                    include_types = st.multiselect(
                        "Model Class Filter:",
                        ["learned", "rule-based"],
                        default=["learned", "rule-based"],
                        format_func=str.title,
                        key="tab8_types_filter",
                    )

                metric_key = "rmse" if "RMSE" in metric_to_plot else ("mae" if "MAE" in metric_to_plot else "r2")
                lower_is_better = metric_key in ("rmse", "mae")

                sub_metrics = rain_metrics[
                    (rain_metrics["split"].str.lower() == split_choice.lower()) &
                    (rain_metrics["model_type"].isin(include_types))
                ].copy()

                if not sub_metrics.empty:
                    sub_metrics = sub_metrics.sort_values(metric_key, ascending=lower_is_better)
                    fig_models = px.bar(
                        sub_metrics,
                        x="model_name",
                        y=metric_key,
                        color="model_type",
                        color_discrete_map={"learned": "#10b981", "rule-based": "#6366f1"},
                        labels={"model_name": "Model Candidate", metric_key: metric_to_plot},
                        title=f"{metric_to_plot} Across Candidate Models ({split_choice.title()} Split)",
                        text_auto=".2f",
                    )
                    fig_models.update_layout(height=380, margin=dict(l=40, r=40, t=50, b=40))
                    st.plotly_chart(fig_models, use_container_width=True)

                    # Formatted metrics table
                    display_cols = ["model_name", "model_type", "algorithm", "mae", "rmse", "r2", "feature_count"]
                    avail_cols = [c for c in display_cols if c in sub_metrics.columns]
                    tbl = sub_metrics[avail_cols].copy()
                    tbl["mae"] = tbl["mae"].apply(lambda v: f"{v:,.2f}")
                    tbl["rmse"] = tbl["rmse"].apply(lambda v: f"{v:,.2f}")
                    tbl["r2"] = tbl["r2"].apply(lambda v: f"{v:.4f}")
                    tbl.columns = [c.replace("_", " ").title() for c in avail_cols]
                    safe_dataframe(tbl, use_container_width=True, hide_index=True)
                else:
                    st.info("No candidate models match the selected filter criteria.")

            st.caption(
                "📌 **Architecture Note:** All models utilize strictly backward-looking features up to day $t-1$. "
                "This deployment integrates the pre-trained weights without online retraining."
            )

    # -------------------------------------------------------------
    # TAB 9: Model Drift & Monitoring Governance (Phase 3)
    # -------------------------------------------------------------
    with tabs[8]:
        st.subheader("🔬 Phase 3: Model Drift, Versioning & Monitoring Governance")
        st.caption(
            "Complete 3-pillar Evidently AI monitoring (Input Data Drift, Output Prediction Drift, and Concept Drift), "
            "v1 vs. v2 model provenance, and human-in-the-loop governance."
        )

        # a) Interactive Drift & Degradation Experiment Simulator
        st.markdown("#### 1. Interactive Drift & Degradation Experiment Simulator")
        t9_col1, t9_col2, t9_col3 = st.columns([2, 1.5, 1.5])

        with t9_col1:
            t9_batch_choice = st.radio(
                "Select Monitoring Batch:",
                options=[
                    "Historical Replay (2025) — Normal Flow",
                    "Synthetic / Controlled Drift Test — Induced Drift",
                ],
                key="tab9_sim_batch_choice",
                help="Historical Replay tests actual held-out 2019–2026 observations. Synthetic Drift applies controlled catchment rainfall, inflow, and storage shifts.",
            )

        with t9_col2:
            t9_window_choice = st.selectbox(
                "Rolling Evaluation Window:",
                options=["All Held-Out Days", "Last 90 Days", "Last 30 Days"],
                key="tab9_sim_window_choice",
                help="Window slice compared against the 1990–2019 Reference Baseline.",
            )

        with t9_col3:
            st.write("")
            st.write("")
            t9_run_clicked = st.button(
                "🚀 Run Full Evidently Drift & Governance Check",
                type="primary",
                key="tab9_run_drift_btn",
                use_container_width=True,
            )

        t9_batch_type = "synthetic" if "Synthetic" in t9_batch_choice else "replay"
        t9_window_map = {"All Held-Out Days": None, "Last 90 Days": 90, "Last 30 Days": 30}
        t9_window_size = t9_window_map.get(t9_window_choice)

        t9_selection_key = f"{t9_batch_choice}::{t9_window_choice}"
        t9_prev_key = st.session_state.get("tab9_sim_selection_key")

        if t9_run_clicked or t9_prev_key != t9_selection_key or "tab9_latest_drift" not in st.session_state:
            should_persist = bool(t9_run_clicked or t9_prev_key is not None or not REPORT_HTML_PATH.exists())
            with st.spinner("Running 3-pillar Evidently AI diagnostics (Input, Output & Concept Drift)..."):
                try:
                    t9_res = run_drift_and_prediction_check(
                        batch_type=t9_batch_type,
                        window_size=t9_window_size,
                        save_report=should_persist,
                    )
                    st.session_state["tab9_latest_drift"] = t9_res
                    st.session_state["tab9_sim_selection_key"] = t9_selection_key
                except Exception as exc:
                    st.error(f"Error executing 3-pillar drift monitor: {exc}")
                    t9_res = None
        else:
            t9_res = st.session_state.get("tab9_latest_drift")

        if t9_res:
            # b) 3-Pillar Drift Status Cards
            st.markdown("---")
            st.markdown("#### 2. 3-Pillar Drift Diagnostics (Input vs. Output vs. Concept Drift)")

            in_drift = bool(t9_res.get("input_drift_detected", False))
            in_cnt = int(t9_res.get("drifted_feature_count", 0))
            in_total = int(t9_res.get("total_features", 27))
            out_drift = bool(t9_res.get("output_drift_detected", False))
            out_score = float(t9_res.get("output_drift_score", 0.0))
            con_drift = bool(t9_res.get("concept_drift_detected", False))

            baseline_rmse = float(t9_res.get("baseline_rmse", 5934.02))
            curr_rmse = t9_res.get("current_rmse")
            curr_mae = t9_res.get("current_mae")
            curr_r2 = t9_res.get("current_r2")
            v1_rmse = t9_res.get("v1_rmse")
            sha_ok = bool(t9_res.get("sha256_verified", False))
            gov_action = str(t9_res.get("governance_action", "NOMINAL_MONITORING_LOGGED"))

            p_col1, p_col2, p_col3 = st.columns(3)

            with p_col1:
                st.metric(
                    "Pillar 1: Input Data Drift",
                    f"🔴 DRIFT ({in_cnt}/{in_total})" if in_drift else f"🟢 STABLE ({in_cnt}/{in_total})",
                    delta=f"{float(t9_res.get('drift_share', 0.0))*100:.1f}% features shifted",
                    delta_color="inverse" if in_drift else "normal",
                )
                drifted_feats = t9_res.get("drifted_features", [])
                if drifted_feats:
                    badges = " ".join([f"`{f}`" for f in drifted_feats[:8]])
                    extra = f" (+{len(drifted_feats)-8} more)" if len(drifted_feats) > 8 else ""
                    st.caption(f"**Drifted Features:** {badges}{extra}")
                else:
                    st.caption("All 27 input features match the 1990–2019 training distribution.")

            with p_col2:
                st.metric(
                    "Pillar 2: Output (Prediction) Drift",
                    "🔴 DRIFT DETECTED" if out_drift else "🟢 STABLE",
                    delta=f"Wasserstein={out_score:.4f} (y_pred)",
                    delta_color="inverse" if out_drift else "normal",
                )
                v2_m_summary = t9_res.get("v2_metrics", {})
                st.caption(
                    f"Mean predicted inflow: **{v2_m_summary.get('mean_pred', 0):,.0f} cfs** "
                    f"(Peak: {v2_m_summary.get('max_pred', 0):,.0f} cfs)"
                )

            with p_col3:
                rmse_display = f"{float(curr_rmse):,.2f} cfs" if curr_rmse is not None else "N/A"
                rmse_delta = (
                    f"{float(curr_rmse) - baseline_rmse:+,.1f} vs {baseline_rmse:,.0f} baseline"
                    if curr_rmse is not None
                    else "Target unavailable"
                )
                st.metric(
                    "Pillar 3: Concept Drift & Degradation",
                    "🔴 DEGRADED" if con_drift else "🟢 STABLE",
                    delta=f"{rmse_display} ({rmse_delta})",
                    delta_color="inverse" if con_drift else "normal",
                )
                v1_str = f"{float(v1_rmse):,.2f} cfs" if v1_rmse is not None else "N/A"
                r2_str = f"{float(curr_r2):.4f}" if curr_r2 is not None else "N/A"
                mae_str = f"{float(curr_mae):,.2f} cfs" if curr_mae is not None else "N/A"
                st.caption(f"v2 R²: **{r2_str}** &middot; MAE: **{mae_str}** &middot; v1 Batch RMSE: **{v1_str}**")

            # Governance status banner
            if gov_action == "ALERT_LOGGED_HUMAN_REVIEW_REQUIRED":
                st.warning(
                    f"⚠️ **Governance Action:** `{gov_action}` &middot; SHA-256 Verified: `{sha_ok}` &middot; "
                    f"Evaluated `{t9_res.get('sample_count', 0)}` days from **{t9_res.get('batch_name')}**."
                )
            else:
                st.success(
                    f"✅ **Governance Action:** `{gov_action}` &middot; SHA-256 Verified: `{sha_ok}` &middot; "
                    f"Evaluated `{t9_res.get('sample_count', 0)}` days from **{t9_res.get('batch_name')}**."
                )

            # Expandable 27-feature score breakdown
            drift_by_col = t9_res.get("drift_by_column", {})
            with st.expander("🔍 Feature-Level Wasserstein Drift Scores (All 27 Features)", expanded=False):
                if drift_by_col:
                    rows = [
                        {
                            "Feature Name": f_name,
                            "Drift Detected": "🔴 YES" if f_info.get("drift_detected") else "🟢 NO",
                            "Wasserstein Score": f_info.get("drift_score"),
                            "Statistical Test": f_info.get("stat_test"),
                        }
                        for f_name, f_info in drift_by_col.items()
                    ]
                    safe_dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # c) Side-by-Side Visuals & Embedded Evidently Report
            st.markdown("---")
            st.markdown("#### 3. Prediction Distribution Shift & Embedded Evidently AI Report")
            viz_subtab1, viz_subtab2 = st.tabs([
                "📈 Reference vs. Current Prediction Overlay",
                "📊 Live Evidently AI Report (Input + Output + Regression)",
            ])

            with viz_subtab1:
                ref_preds = t9_res.get("ref_preds", [])
                curr_preds = t9_res.get("curr_preds", [])
                curr_y_true = t9_res.get("curr_y_true", [])
                curr_dates = t9_res.get("curr_dates", [])

                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    if ref_preds and curr_preds:
                        fig_dist = go.Figure()
                        fig_dist.add_trace(go.Histogram(
                            x=ref_preds,
                            name="Reference Baseline y_pred (1990–2019)",
                            histnorm="probability density",
                            opacity=0.55,
                            marker_color="#2563eb",
                            nbinsx=45,
                        ))
                        fig_dist.add_trace(go.Histogram(
                            x=curr_preds,
                            name=f"Current Batch y_pred ({t9_res.get('batch_name')})",
                            histnorm="probability density",
                            opacity=0.60,
                            marker_color="#ef4444" if out_drift else "#10b981",
                            nbinsx=45,
                        ))
                        fig_dist.update_layout(
                            barmode="overlay",
                            title="Output Prediction Distribution (y_pred): Reference vs. Current",
                            xaxis_title="Predicted Next-Day Inflow (cusecs)",
                            yaxis_title="Probability Density",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            height=380,
                            margin=dict(l=30, r=20, t=60, b=40),
                        )
                        st.plotly_chart(fig_dist, use_container_width=True)

                with v_col2:
                    if curr_dates and curr_preds:
                        df_plot = pd.DataFrame({
                            "Date": curr_dates,
                            "Actual y_true (cusecs)": curr_y_true,
                            "Predicted y_pred (cusecs)": curr_preds,
                        }).tail(180)
                        fig_ts = go.Figure()
                        fig_ts.add_trace(go.Scatter(
                            x=df_plot["Date"],
                            y=df_plot["Actual y_true (cusecs)"],
                            name="Actual Next-Day Inflow (y_true)",
                            mode="lines",
                            line=dict(color="#1e293b", width=1.8),
                        ))
                        fig_ts.add_trace(go.Scatter(
                            x=df_plot["Date"],
                            y=df_plot["Predicted y_pred (cusecs)"],
                            name="v2 Predicted Inflow (y_pred)",
                            mode="lines",
                            line=dict(color="#ef4444" if con_drift else "#0ea5e9", width=1.8, dash="dot"),
                        ))
                        fig_ts.update_layout(
                            title="Actual (y_true) vs. Predicted (y_pred) — Recent Window",
                            xaxis_title="Date",
                            yaxis_title="Inflow (cusecs)",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            height=380,
                            margin=dict(l=30, r=20, t=60, b=40),
                        )
                        st.plotly_chart(fig_ts, use_container_width=True)

            with viz_subtab2:
                if REPORT_HTML_PATH.exists():
                    try:
                        html_content = REPORT_HTML_PATH.read_text(encoding="utf-8")
                        components.html(html_content, height=850, scrolling=True)
                    except Exception as exc:
                        st.warning(f"Could not render Evidently HTML report: {exc}")
                else:
                    st.info("Click 'Run Full Evidently Drift & Governance Check' to generate `reports/latest_drift_report.html`.")

        # d) Model Versioning & Comparison (v1 vs v2)
        st.markdown("---")
        st.markdown("#### 4. Model Versioning, Provenance & Rollback Comparison (v1 vs. v2)")
        if REGISTRY_PATH.exists():
            try:
                reg_data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                models_list = reg_data.get("registered_models") or list(reg_data.get("models", {}).values())
                reg_rows = []
                for m in models_list:
                    m_metrics = m.get("test_metrics") or m.get("metrics", {}).get("test", {})
                    reg_rows.append({
                        "Version": m.get("model_version"),
                        "Model Name": m.get("model_name"),
                        "Status": m.get("status"),
                        "Features": m.get("feature_count"),
                        "Test RMSE (cfs)": f"{m_metrics.get('rmse', 0.0):,.2f}",
                        "Test MAE (cfs)": f"{m_metrics.get('mae', 0.0):,.2f}",
                        "Test R²": f"{m_metrics.get('r2', 0.0):.4f}",
                        "Commit": m.get("git_commit") or reg_data.get("git_commit", "N/A"),
                        "SHA-256 (Full Prefix)": str(m.get("sha256", ""))[:16] + "...",
                        "Artifact Path": m.get("artifact_path"),
                    })
                safe_dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)
                st.info(
                    "🔄 **Safe Rollback & Auditability:** Maintaining **v1** (`19` dam-only features, Staging fallback) alongside "
                    "**v2** (`27` dam + catchment rainfall features, Production) guarantees instant rollback to `v1` if upstream "
                    "rainfall stations experience telemetry outages, while SHA-256 hashes ensure cryptographic artifact provenance."
                )
            except Exception as exc:
                st.warning(f"Could not read `models/model_registry.json`: {exc}")

        # e) Logging, Retraining Trigger & Governance / Model Card
        st.markdown("---")
        st.markdown("#### 5. Governance, Model Card & Audit Logs")
        mc_col1, mc_col2 = st.columns(2)
        with mc_col1:
            st.markdown(
                """
                **📋 Production Model Card (`KRS_Dam_Inflow_Rainfall_Enhanced v2`):**
                - **Intended Use:** Academic / operational decision-support for 1-day-ahead inflow forecasting at Krishna Raja Sagara (KRS) Dam.
                - **Training Span:** 1990–2022 (`12,035` days), Validation 2023–2024 (`731` days), Test 2025 (`365` days, RMSE `5,934.02` cfs, $R^2 = 0.7238$).
                - **Known Limitations:** Relies on cutoff-safe $t-1$ upstream catchment rainfall coverage; forecast uncertainty widens during extreme monsoon cloudbursts.
                - **KRS Dam Domain Guardrail:** *Predictive errors, water-balance residuals, or sensor anomalies flag telemetry/hydrological shifts and NEVER independently prove physical dam leakage or structural failure.*
                """
            )
        with mc_col2:
            st.markdown(
                """
                **🛡️ Human-in-the-Loop Retraining Trigger Policy:**
                - **Automatic Alerting:** Any Input Drift (`>=35%` features), Output Prediction Drift, or Concept Drift (`RMSE > 1.25x` baseline) automatically records `ALERT_LOGGED_HUMAN_REVIEW_REQUIRED`.
                - **No Blind Auto-Retraining:** Automated model retraining in production is strictly prohibited without hydrologist & MLOps inspection to avoid fitting transient gauge errors or uncalibrated extremes.
                - **Cryptographic Gate:** SHA-256 integrity is verified before every monitoring inference batch.
                """
            )

        with st.expander("📄 View Standardized Skops Model Card (HTML)", expanded=False):
            model_card_path = str(PROJECT_ROOT / "reports" / "model_card_v2.html")
            if os.path.exists(model_card_path):
                try:
                    with open(model_card_path, "r", encoding="utf-8") as mc_file:
                        model_card_html = mc_file.read()
                    components.html(model_card_html, height=650, scrolling=True)
                    st.download_button(
                        "⬇️ Download model_card_v2.html",
                        data=model_card_html,
                        file_name="model_card_v2.html",
                        mime="text/html",
                        key="tab9_dl_model_card_html",
                    )
                except Exception as exc:
                    st.warning(f"Could not load standardized Skops Model Card HTML: {exc}")
            else:
                st.info(
                    "Standardized Model Card (`reports/model_card_v2.html`) not found. "
                    "Run `python src/generate_model_card.py` to generate it."
                )

        log_col1, log_col2 = st.columns(2)
        with log_col1:
            st.markdown("**📈 Drift History (`reports/drift_history.csv`)**")
            if DRIFT_HISTORY_PATH.exists():
                try:
                    hist_text = DRIFT_HISTORY_PATH.read_text(encoding="utf-8")
                    df_hist_view = pd.read_csv(DRIFT_HISTORY_PATH)
                    safe_dataframe(df_hist_view.tail(15).iloc[::-1], use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download drift_history.csv",
                        data=hist_text,
                        file_name="drift_history.csv",
                        mime="text/csv",
                        key="tab9_dl_history_csv",
                    )
                except Exception as exc:
                    st.caption(f"Could not read drift history: {exc}")

        with log_col2:
            st.markdown("**📜 Governance Audit Trail (`reports/audit_log.jsonl`)**")
            if AUDIT_LOG_PATH.exists():
                try:
                    audit_text = AUDIT_LOG_PATH.read_text(encoding="utf-8")
                    lines = [line for line in audit_text.strip().splitlines() if line.strip()]
                    parsed = [json.loads(line) for line in lines[-15:]]
                    parsed.reverse()
                    audit_df = pd.DataFrame([
                        {
                            "Timestamp (UTC)": item.get("timestamp_utc"),
                            "Batch": item.get("batch_name"),
                            "Input Drift": item.get("input_drift_detected", item.get("dataset_drift")),
                            "Output Drift": item.get("output_drift_detected", False),
                            "Concept Drift": item.get("concept_drift_detected", False),
                            "v2 RMSE": item.get("current_rmse", item.get("v2_metrics", {}).get("rmse")),
                            "SHA-256 OK": item.get("sha256_verified", item.get("governance", {}).get("model_integrity_verified")),
                            "Governance Action": item.get("governance_action", "LOGGED"),
                        }
                        for item in parsed
                    ])
                    safe_dataframe(audit_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download audit_log.jsonl",
                        data=audit_text,
                        file_name="audit_log.jsonl",
                        mime="application/json",
                        key="tab9_dl_audit_jsonl",
                    )
                except Exception as exc:
                    st.caption(f"Could not read audit log: {exc}")

if __name__ == "__main__":
    main()
