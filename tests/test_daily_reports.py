import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import daily_reports, journal
from scripts.common import TICKERS

DAY = "2026-11-06"


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(daily_reports, "ROOT", tmp_path)
    monkeypatch.setattr(journal, "ROOT", tmp_path)
    return tmp_path


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def summary(statuses=None):
    statuses = statuses or {model: "waiting" for model in daily_reports.MODELS}
    return {
        "completed_session": DAY, "run_date": DAY,
        "started": "2026-11-06T17:37:00+08:00", "market": {},
        "steps": {model: {"status": value, "exit_code": 0 if value == "success" else 2}
                  for model, value in statuses.items()},
    }


def notebook(root, model, price_hash="same", day=DAY):
    native = root / "outputs" / model / DAY / "native"
    native.mkdir(parents=True)
    protocol = {
        "protocol_version": "lstm-evaluation-v1", "as_of_date": day,
        "price_auto_adjust": False, "initial_capital": 100000.,
        "broker_fee_rate": .001425, "sell_tax_rate": .003, "liquidate_at_end": True,
        "time_step": 10, "test_days": 2, "validation_days": 60,
        "annual_trading_days": 252, "risk_free_rate": 0.,
        "direction_zero_tolerance_pct": 1e-8,
        "test_target_dates_sha256": "same", "price_panel_sha256": price_hash,
        "test_target_dates": ["2026-11-05", DAY], "actual_split_audit": [],
    }
    save_json(native / "evaluation_protocol.json", protocol)
    pd.DataFrame([{
        "ROI_Pct": 1., "Sharpe": .25, "MDD_Pct": -4., "Direction_Accuracy_Pct": 56.,
        "Test_Days": 2, "As_Of_Date": day, "Run_ID": f"{model}-run",
        "Test_Start": "2026-11-05", "Test_End": DAY,
    }]).to_csv(native / "strategy_metrics.csv", index=False)
    nav = {"Date": ["2026-11-04", "2026-11-05", DAY],
           "Market_Index": [100000, 101000, 102000],
           "Portfolio_Net" if model == "444" else "NAV": [100000, 101000, 101000]}
    pd.DataFrame(nav).to_csv(native / "backtest_nav.csv", index=False)
    # Match the actual notebook contracts: 444 exports Market_Index NAV but no
    # market_metrics.csv; the comparison uses that file from 555 only.
    if model == "555":
        pd.DataFrame([{"Sharpe": .5, "MDD_Pct": -2}]).to_csv(native / "market_metrics.csv", index=False)
    pd.DataFrame([{
        "Ticker": ticker, "Price_MAE": 1., "Price_RMSE": 2., "Return_MAE_pp": .5,
        "Return_RMSE_pp": .7, "Direction_Accuracy_Pct": 55.,
    } for ticker in TICKERS]).to_csv(native / "model_metrics.csv", index=False)
    pd.DataFrame([{
        "Ticker": ticker, "Signal_Date": day, "Target_Date": "2026-11-09",
        "Predicted_Return_Pct": 1., "Target_Weight": .2, "Cash_Weight": 0,
    } for ticker in TICKERS]).to_csv(native / "next_day_recommendation.csv", index=False)
    save_json(root / "outputs" / model / DAY / "status.json", {
        "model": model, "status": "success", "completed_session": DAY,
        "daily_native_dir": native.relative_to(root).as_posix(),
        "native_output_dir": "outputs/missing-artifact",
    })
    return native


def test_new_news_waiting_cannot_publish_a_paired_fallback_from_neutral_rows(root, monkeypatch):
    import sys
    from scripts import paired_delivery

    day = "2026-12-07"
    monkeypatch.setattr(sys.modules[__name__], "DAY", day)
    native = notebook(root, "444", day=day)
    recommendation = pd.read_csv(native / "next_day_recommendation.csv")
    recommendation["Target_Date"] = "2026-12-08"
    recommendation.to_csv(native / "next_day_recommendation.csv", index=False)
    (native / "test_predictions.csv").write_text("saved core predictions")
    market = root / "experiments/results/v2/v211/market"
    market.mkdir(parents=True)
    pd.DataFrame([{"Date": day, "ticker": ticker, "Close": 100} for ticker in [*TICKERS, "^TWII"]]).to_csv(market / "prices.csv", index=False)
    pd.DataFrame([{"Date": day, "ticker": ticker, "Daily_Sentiment": 0,
                   "News_Count": 0, "Latest_News_Timestamp": "", "Source_Status": "verified_no_matching_article",
                   "Scoring_Model": "neutral_no_news"} for ticker in TICKERS]).to_csv(market / "sentiment.csv", index=False)
    monkeypatch.setattr(paired_delivery, "build_paired_report",
                        lambda *a, **k: pytest.fail("Unverified news escaped through the paired fallback"))
    run = summary({"444": "success", "555": "waiting", "555_v2": "waiting", "v211": "waiting"})
    run["started"] = "2026-12-07T16:00:00+08:00"
    report = daily_reports.build_reports(run, day)
    assert report["primary_research"] == {"status": "waiting", "reason": "news_pagination_unverified"}
    assert report["research_status"] == "partial"
    assert not (root / "reports/daily" / day / "paired/555_next_day_recommendation.csv").exists()


def test_partial_preserves_previous_results_and_marks_currentness(root):
    save_json(root / "reports/latest/four_systems.json", {
        "as_of_date": "2026-11-05", "status": "complete",
        "models": {model: {"current": True} for model in daily_reports.MODELS},
    })
    previous = root / "reports/latest/555/strategy_metrics.csv"
    previous.parent.mkdir(parents=True)
    previous.write_text("prior result", encoding="utf-8")
    notebook(root, "444")
    run = summary({"444": "success", "555": "waiting", "555_v2": "waiting", "v211": "waiting"})
    report = daily_reports.build_reports(run, DAY)
    assert report["status"] == "partial"
    assert report["models"]["444"]["current"] is True
    assert report["models"]["555"]["current"] is False
    assert report["last_successful_as_of_date"] == "2026-11-05"
    assert previous.read_text() == "prior result"
    assert (root / "reports/latest/444/next_day_recommendation.csv").exists()
    assert (root / f"reports/daily/{DAY}/status.json").exists()
    metadata = json.loads((root / "reports/latest/metadata.json").read_text())
    assert metadata["status"] == "partial"
    assert metadata["model_currentness"]["555"] is False
    assert not (root / f"reports/daily/{DAY}/comparison.md").exists()
    assert (root / f"reports/daily/{DAY}/444.md").exists()
    assert "獨立完成紀錄" in (root / "reports/journals/444.md").read_text()


def test_legacy_two_model_complete_is_not_a_four_system_success(root):
    save_json(root / "reports/latest/metadata.json", {
        "as_of_date": "2026-11-05", "status": "complete",
        "444_source": "outputs/444/runs/old", "555_source": "outputs/555/runs/old",
    })
    report = daily_reports.build_reports(summary(), DAY)
    assert report["last_successful_as_of_date"] is None
    assert report["report_schema"] == daily_reports.REPORT_SCHEMA
    assert "最近四套系統均完成" not in (root / "reports/latest/summary.md").read_text()


def test_partial_four_system_report_retains_verified_prior_success(root):
    save_json(root / "reports/latest/four_systems.json", {
        "report_schema": daily_reports.REPORT_SCHEMA,
        "as_of_date": "2026-11-05", "status": "partial",
        "last_successful_as_of_date": "2026-11-04",
        "models": {model: {"current": False} for model in daily_reports.MODELS},
    })
    report = daily_reports.build_reports(summary(), DAY)
    assert report["last_successful_as_of_date"] == "2026-11-04"


def test_current_notebooks_compare_separately_from_frozen_research(root):
    baseline = notebook(root, "444")
    notebook(root, "555")
    assert not (baseline / "market_metrics.csv").exists()
    v2 = root / "outputs/555_v2" / DAY / "prediction.csv"
    v2.parent.mkdir(parents=True)
    pd.DataFrame([{"Ticker": ticker, "Signal_Date": DAY, "Predicted_Return_Pct": 1.0} for ticker in TICKERS]).to_csv(v2, index=False)
    save_json(v2.with_name("status.json"), {
        "model": "555_v2", "status": "success", "completed_session": DAY,
    })
    signal = root / "experiments/results/v2/v211/daily" / f"{DAY}.csv"
    signal.parent.mkdir(parents=True)
    pd.DataFrame([{"Ticker": ticker, "Signal_Date": DAY, "Predicted_Return_Pct": 1.0} for ticker in TICKERS]).to_csv(signal, index=False)
    save_json(root / "outputs/v211" / DAY / "status.json", {
        "status": "success", "completed_session": DAY, "ledger_mode": "imported_research",
    })
    run = summary({model: "success" for model in daily_reports.MODELS})
    report = daily_reports.build_reports(run, DAY)
    assert report["status"] == "complete"
    assert report["performance_protocols_combined"] is False
    assert report["comparison_status"] == "matched_test_dates_and_price_panel"
    comparison = pd.read_csv(root / "reports/latest/strategy_comparison.csv")
    assert set(comparison.Strategy_ID) == {"444", "555", "^TWII benchmark"}
    assert (root / "reports/journals/444.md").exists()
    assert "../.." in (root / "reports/latest/summary.md").read_text()


def test_555_still_requires_exported_benchmark_metrics(root):
    notebook(root, "444")
    multivariate = notebook(root, "555")
    (multivariate / "market_metrics.csv").unlink()
    run = summary({"444": "success", "555": "success", "555_v2": "waiting", "v211": "waiting"})
    with pytest.raises(ValueError, match="555 reported success without complete outputs"):
        daily_reports.build_reports(run, DAY)


def test_mismatched_price_protocol_raises_instead_of_publishing_complete(root):
    notebook(root, "444")
    notebook(root, "555", price_hash="different")
    run = summary({"444": "success", "555": "success", "555_v2": "waiting", "v211": "waiting"})
    with pytest.raises(ValueError, match="price_panel_sha256"):
        daily_reports.build_reports(run, DAY)
    assert not (root / "reports/latest/metadata.json").exists()


def test_stale_native_files_cannot_be_called_a_current_success(root):
    notebook(root, "444", day="2026-11-05")
    run = summary({"444": "success", "555": "waiting", "555_v2": "waiting", "v211": "waiting"})
    with pytest.raises(ValueError, match="without complete outputs"):
        daily_reports.build_reports(run, DAY)


def test_missing_success_status_is_not_silently_accepted(root):
    run = summary({"444": "success", "555": "waiting", "555_v2": "waiting", "v211": "waiting"})
    with pytest.raises(ValueError, match="missing its current"):
        daily_reports.build_reports(run, DAY)


@pytest.mark.parametrize("created", ["2026-11-05T17:37:00+08:00", "2026-11-06T01:40:00+08:00"])
def test_journal_scores_saved_forecasts_against_shared_live_prices(root, created):
    history = root / "outputs/444/recommendation_history/old.csv"
    history.parent.mkdir(parents=True)
    pd.DataFrame([{
        "Ticker": ticker, "Signal_Date": "2026-11-05", "Target_Date": DAY,
        "Created_At": created, "Predicted_Return_Pct": 2.,
    } for ticker in TICKERS]).to_csv(history, index=False)
    prices = root / "shared_prices.csv"
    pd.DataFrame([{"ticker": ticker, "Date": date, "Close": value}
                  for ticker in TICKERS
                  for date, value in [("2026-11-05", 100.), (DAY, 110.)]]).to_csv(prices, index=False)
    review = journal.past_444(DAY, price_path=prices)
    assert "+10.00%" in review
    assert "+2.00%" in review


def test_journal_does_not_score_later_historical_replays_as_forward_predictions(root):
    history = root / "outputs/444/recommendation_history/replay.csv"
    history.parent.mkdir(parents=True)
    pd.DataFrame([{
        "Ticker": ticker, "Signal_Date": "2026-11-04", "Target_Date": "2026-11-05",
        "Created_At": "2026-11-06T17:37:00+08:00", "Predicted_Return_Pct": 2.,
    } for ticker in TICKERS]).to_csv(history, index=False)
    # No prices are needed: the recommendation was not available on its signal date.
    review = journal.past_444(DAY, price_path=root / "missing.csv")
    assert "暫不評分" in review


def test_delayed_444_555_complete_independently_of_tracker_deferral(root):
    notebook(root, "444")
    notebook(root, "555")
    for model in ("444", "555"):
        path = root / "outputs" / model / DAY / "status.json"
        payload = json.loads(path.read_text())
        payload.update(forecast_timing="future_entry", generated_at="2026-11-07T07:15:00+08:00")
        save_json(path, payload)
    run = summary({"444": "success", "555": "success", "555_v2": "waiting", "v211": "maintenance_only"})
    run.update(run_date="2026-11-07", output_day=DAY, delayed_run=True,
               started="2026-11-07T07:01:00+08:00")
    report = daily_reports.build_reports(run, DAY)
    assert report["research_status"] == "complete"
    assert report["status"] == "partial"
    assert report["models"]["v211"]["maintenance_only"] is True
    assert report["models"]["v211"]["current"] is False
    assert report["as_of_date"] == DAY and report["run_date"] == "2026-11-07"
    assert "2026-11-07T07:01:00+08:00" in (root / f"reports/daily/{DAY}/summary.md").read_text()
    for model in ("444", "555"):
        note = (root / f"reports/daily/{DAY}/{model}.md").read_text()
        assert "延後執行註記" in note and "2026-11-07T07:15:00+08:00" in note
        assert "原預定進場尚未到" in note
    assert len(list((root / "reports/attempts/2026-11-07").glob("*.json"))) == 1


def test_expired_delayed_predictions_are_annotated_as_research_only(root):
    notebook(root, "444")
    notebook(root, "555")
    for model in ("444", "555"):
        path = root / "outputs" / model / DAY / "status.json"
        payload = json.loads(path.read_text())
        payload.update(forecast_timing="expired_entry", generated_at="2026-11-09T14:30:00+08:00")
        save_json(path, payload)
    run = summary({"444": "success", "555": "success", "555_v2": "waiting", "v211": "maintenance_only"})
    run.update(run_date="2026-11-09", output_day=DAY, delayed_run=True,
               started="2026-11-09T14:05:00+08:00")
    daily_reports.build_reports(run, DAY)
    for model in ("444", "555"):
        assert "原預定進場時點已過" in (root / f"reports/daily/{DAY}/{model}.md").read_text()
        assert "不計為可成交的新訊號或前瞻命中" in (root / f"reports/journals/{model}.md").read_text()


def test_failed_peer_retry_does_not_erase_completed_primary_report(root):
    notebook(root, "444")
    notebook(root, "555")
    first = summary({"444": "success", "555": "success", "555_v2": "waiting", "v211": "waiting"})
    daily_reports.build_reports(first, DAY)
    observed = {path: path.read_bytes() for path in [
        root / "reports/latest/four_systems.json", root / f"reports/daily/{DAY}/status.json",
        root / f"reports/daily/{DAY}/444.md", root / "reports/journals/555.md"]}
    retry = summary({"444": "success", "555": "failed", "555_v2": "waiting", "v211": "waiting"})
    retry["started"] = "2026-11-06T21:37:00+08:00"
    report = daily_reports.build_reports(retry, DAY)
    assert report["publication_status"] == "attempt_only"
    assert report["models"]["555"]["current"] is False
    assert all(path.read_bytes() == raw for path, raw in observed.items())
    assert len(list((root / "reports/attempts" / DAY).glob("*.json"))) == 2
