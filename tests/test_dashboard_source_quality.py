"""The site shows source gaps while preserving all published numeric results."""
import builtins
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from scripts.news_source_quality import TICKERS, retained_previous_session, session_source_quality


def test_presentation_can_validate_a_future_source_without_calendar_or_network_runtime(tmp_path, monkeypatch):
    path = tmp_path / "experiments/results/v2/v211/market/prices.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame([{"Date": day, "ticker": ticker, "Close": 100}
                  for day in ("2026-12-03", "2026-12-04", "2026-12-07")
                  for ticker in [*TICKERS, "^TWII"]]).to_csv(path, index=False)
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"exchange_calendars", "requests", "torch", "transformers", "tensorflow"}:
            pytest.fail("Presentation imported an acquisition/training/calendar runtime: " + name)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    previous = retained_previous_session(tmp_path, "2026-12-07")
    assert previous == "2026-12-04"
    quality = session_source_quality(tmp_path, "2026-12-07",
                                    datetime.fromisoformat("2026-12-07T16:00:00+08:00"), previous_session=previous)
    assert quality["status"] == "waiting" and quality["source_complete"] is False


def test_main_dashboard_actually_renders_the_dated_gap():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    app = AppTest.from_file(str(root / "dashboard/app.py"), default_timeout=30).run()
    assert not app.exception
    warnings = [element.value for element in app.warning]
    assert any("2026-12-04新聞來源不完整" in text and "14篇" in text for text in warnings)
