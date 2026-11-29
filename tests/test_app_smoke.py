"""Smoke tests for application imports and UI helper functions."""

from pathlib import Path
import pytest


def test_app_imports_cleanly():
    """Verify that src.app and its components import without error."""
    import src.app as app
    assert hasattr(app, "main")
    assert hasattr(app, "load_processed_data")
    assert hasattr(app, "load_forecaster")


def test_processed_dataset_contract():
    """Verify that processed dataset exists and matches expected minimum schema."""
    import pandas as pd
    processed_path = Path("data/processed/krs_dam_processed.csv")
    if not processed_path.exists():
        pytest.skip("Processed dataset not generated yet.")

    df = pd.read_csv(processed_path, nrows=5)
    expected_cols = [
        "calendar_date",
        "inflow_cusecs",
        "outflow_cusecs",
        "withdrawal_cusecs",
        "gross_capacity_tmc",
        "inflow_vol_tmc",
        "net_flow_tmc",
        "target_inflow_next_day_cusecs",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Expected column {col} in processed data"


def test_streamlit_app_renders_without_exceptions():
    """Verify that src.app runs through AppTest without raising any runtime exceptions."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("src/app.py")
    at.run(timeout=30)
    assert len(at.exception) == 0, f"AppTest raised exceptions: {[e.value for e in at.exception]}"


def test_forecaster_predict_and_patch():
    """Verify that InflowForecaster loads and predicts cleanly with patch_sklearn_estimator."""
    import pandas as pd
    from src.models.predict import InflowForecaster, patch_sklearn_estimator

    f = InflowForecaster()
    assert f.pipeline is not None
    patch_sklearn_estimator(f.pipeline)
    df = pd.read_csv("data/processed/krs_dam_processed.csv")
    preds, lowers, uppers = f.predict_with_interval(df.iloc[[-1]])
    assert len(preds) == 1
    assert float(preds[0]) >= 0


def test_inflow_forecast_tab_radio_toggle_both_models():
    """Verify that both Baseline (v1) and Enhanced (v2) models render in Inflow Forecast tab without exceptions."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("src/app.py")
    at.run(timeout=30)
    assert len(at.exception) == 0

    for r in at.radio:
        if getattr(r, "key", "") == "inflow_model_architecture_choice":
            r.set_value("🌧️ Enhanced: Dam + Catchment Rainfall Model (v2)").run(timeout=30)
            assert len(at.exception) == 0, f"Enhanced model raised exceptions: {[e.value for e in at.exception]}"
            r.set_value("🏛️ Baseline: Dam-Only Model (v1)").run(timeout=30)
            assert len(at.exception) == 0, f"Baseline model raised exceptions: {[e.value for e in at.exception]}"

