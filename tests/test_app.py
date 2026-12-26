"""Application startup tests using Streamlit's headless AppTest."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from tests_helpers import make_run

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_app_starts_with_empty_state(tmp_path, monkeypatch):
    monkeypatch.setenv("FORESTWATCH_OUTPUT_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("FORESTWATCH_MODEL_DIR", str(tmp_path / "nomodels"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("No analysis results found" in i.value for i in at.info)
    assert any("MODEL UNTRAINED" in e.value for e in at.error)


def test_app_renders_synthetic_run_with_loud_warnings(tmp_path, monkeypatch):
    make_run(tmp_path / "outputs" / "synthetic", monkeypatch)
    monkeypatch.setenv("FORESTWATCH_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("FORESTWATCH_MODEL_DIR", str(tmp_path / "nomodels"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    errs = " ".join(e.value for e in at.error)
    assert "NOT REAL SENTINEL-2" in errs and "NOT A GENUINELY TRAINED" in errs
    assert any(m.label == "Candidate polygons" and m.value == "1" for m in at.metric)
