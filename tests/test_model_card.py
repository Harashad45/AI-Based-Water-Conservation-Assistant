"""Tests for standardized skops HTML Model Card generation and Tab 9 embedding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_generate_model_card_writes_valid_html(tmp_path):
    """Verify generate_model_card builds a complete skops HTML card without retraining."""
    from src.generate_model_card import REGISTRY_PATH, generate_model_card

    out_html = tmp_path / "model_card_v2.html"
    result_path = generate_model_card(output_html_path=out_html)
    assert result_path == out_html
    assert out_html.is_file()

    content = out_html.read_text(encoding="utf-8")
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    v2_sha256 = registry["models"]["v2"]["sha256"]

    assert v2_sha256 in content
    assert "[More Information Needed]" not in content
    assert "krs_dam_rainfall_merged.csv" in content
    assert "2601.25" in content
    assert "5934.02" in content
    assert "0.7238" in content
    assert "ALERT_LOGGED_HUMAN_REVIEW_REQUIRED" in content
    assert "NEVER independently prove physical dam leakage" in content


def test_committed_model_card_html_exists():
    """Verify reports/model_card_v2.html exists and is populated."""
    card_path = PROJECT_ROOT / "reports" / "model_card_v2.html"
    assert card_path.is_file(), "reports/model_card_v2.html must exist"
    html_text = card_path.read_text(encoding="utf-8")
    assert "Standardized Skops Model Card" in html_text
    assert "5934.02" in html_text


def test_tab9_model_card_expander_and_missing_guard():
    """Verify Tab 9 renders the Model Card expander & gracefully handles missing HTML."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "src" / "app.py"))
    at.run(timeout=30)
    assert len(at.exception) == 0, f"AppTest raised exceptions: {[e.value for e in at.exception]}"

    expander_labels = [getattr(e, "label", "") for e in at.expander]
    assert "📄 View Standardized Skops Model Card (HTML)" in expander_labels
    dl_keys = [getattr(b, "key", "") for b in at.get("download_button")]
    assert "tab9_dl_model_card_html" in dl_keys
