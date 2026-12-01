"""Delayed maintenance must publish its actual label/price cutoff together."""
from datetime import datetime
import json

import pandas as pd
import pytest

from experiments.v2 import v211_daily as daily, v211_market as market
from experiments.risk_experiment import TICKERS, MARKET
from scripts.common import TZ


@pytest.fixture
def maintenance(tmp_path, monkeypatch):
    prices = tmp_path / "prices.csv"
    rows = [{"Date": day, "ticker": ticker, "Close": 100 + i}
            for i, day in enumerate(pd.bdate_range("2026-11-20", "2026-12-01"))
            for ticker in TICKERS + [MARKET]]
    pd.DataFrame(rows).to_csv(prices, index=False)
    monkeypatch.setattr(market, "PRICES", prices)
    monkeypatch.setattr(daily, "V211", tmp_path)
    original = {"ok": True, "signal_published": True,
                "signal": {"completed_session": "2026-11-30", "created_at": "original-time"},
                "data": {"prices_through": "2026-11-30", "last_day_features_complete": True}}
    path = tmp_path / "status.json"
    path.write_text(json.dumps(original))
    scored = {"matured_signal_days": 8, "pending_predictions": 30,
              "matured_today": ["2026-11-23"], "next_label_end": "2026-12-02"}
    book = {"status": "updated", "first_fill_completed": True}
    seen = []
    monkeypatch.setattr(daily, "score_matured", lambda context: seen.append(context[0].index.max()) or dict(scored))
    monkeypatch.setattr(daily, "update_book", lambda context: dict(book))
    monkeypatch.setattr(daily, "rebalance_state", lambda panel, now: {"rebalance_today": False, "reason": "today_not_in_prices"})
    monkeypatch.setattr(daily, "write_status", lambda value: path.write_text(json.dumps(value)))
    return path, original, seen


def test_midnight_updates_saved_cutoff_and_maturity_without_publishing_signal(maintenance):
    path, original, seen = maintenance
    now = datetime(2026, 12, 2, 1, 31, tzinfo=TZ)
    result = daily.update_recorded_results(now)
    status = json.loads(path.read_text())
    assert result["data"]["prices_through"] == status["data"]["prices_through"] == "2026-12-01"
    assert seen == [pd.Timestamp("2026-12-01")]
    assert status["scorable_signal_days"] == 8 and status["immature_predictions"] == 30
    assert status["review"]["matured_signal_days"] == 8
    assert status["rebalance_today"] is False
    assert status["first_fill_completed"] is True
    assert status["signal"] == original["signal"]
    assert status["signal_published"] is False and status["maintenance_only"] is True
    assert status["last_prediction_data"] == original["data"]
    assert "last_day_features_complete" not in status["data"]
    assert status["data"]["feature_validation_performed"] is False


def test_repeated_maintenance_keeps_original_prediction_provenance(maintenance):
    path, original, _ = maintenance
    now = datetime(2026, 12, 2, 1, 31, tzinfo=TZ)
    daily.update_recorded_results(now)
    first = path.read_bytes()
    daily.update_recorded_results(now)
    assert path.read_bytes() == first
    assert json.loads(first)["last_prediction_data"] == original["data"]


@pytest.mark.parametrize("now", [datetime(2026, 12, 1, 12, tzinfo=TZ),
                                 datetime(2026, 11, 30, 23, tzinfo=TZ)])
def test_uncompleted_or_future_prices_cannot_mature_labels(maintenance, now):
    path, _, seen = maintenance
    before = path.read_bytes()
    with pytest.raises(ValueError, match="latest completed session"):
        daily.update_recorded_results(now)
    assert not seen and path.read_bytes() == before


def test_invalid_status_refuses_before_mutating_maturity_tables(maintenance):
    path, _, seen = maintenance
    path.write_text("not-json")
    with pytest.raises(ValueError):
        daily.update_recorded_results(datetime(2026, 12, 2, 1, tzinfo=TZ))
    assert not seen and path.read_text() == "not-json"


def test_missing_prices_does_not_invent_new_cutoff(maintenance, monkeypatch):
    path, _, seen = maintenance
    before = path.read_bytes()
    monkeypatch.setattr(market, "PRICES", path.parent / "absent.csv")
    assert daily.update_recorded_results(datetime(2026, 12, 2, 1, tzinfo=TZ))["book"]["status"] == "no_prices"
    assert not seen and path.read_bytes() == before
