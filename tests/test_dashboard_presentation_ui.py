"""Exercise actual results sections and reject unavailable evidence in the UI."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")
from streamlit.testing.v1 import AppTest

from dashboard.presentation import SECTIONS


def test_all_presentation_sections_render_retained_results():
    app = AppTest.from_string(
        "from dashboard.presentation import render_presentation\nrender_presentation()",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert any("12/11" in x.value for x in app.caption)
    assert app.metric[0].value == "-3.6023 pp"
    for section in SECTIONS:
        app.radio(key="presentation_section").set_value(section).run()
        assert not app.exception, (section, [x.message for x in app.exception])
        assert not app.error, (section, [x.value for x in app.error])
        assert app.radio(key="presentation_section").value == section
    assert any(x.value == "16 / 60" for x in app.metric)
    assert any("30列待成熟" in x.value for x in app.caption)


def test_missing_snapshot_stops_ui_without_neutral_or_demo_metrics(tmp_path):
    app = AppTest.from_string(
        "from pathlib import Path\nfrom dashboard.presentation import render_presentation\n"
        f"render_presentation(root=Path({str(tmp_path)!r}))",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert len(app.error) == 1
    assert "停止顯示績效" in app.error[0].value
    assert len(app.metric) == 0
    assert len(app.radio) == 0
