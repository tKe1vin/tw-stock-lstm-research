"""Operational evidence tests: projections, paper receipts and time boundaries."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from dashboard.data import DataIntegrityError
from dashboard.decision_data import TRACKER, TICKERS, load_decision_evidence


def _json(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _csv(root, name, rows):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(out.getvalue(), encoding="utf-8")


def _load_json(root, name):
    return json.loads((root / name).read_text())


def _load_csv(root, name):
    return list(csv.DictReader(io.StringIO((root / name).read_text())))


def _protect(root, name):
    path = root / TRACKER / (name + ".csv")
    raw = path.read_bytes()
    relative = TRACKER + "/ledger_integrity.json"
    obj = _load_json(root, relative) if (root / relative).exists() else {"prefixes": {}, "historical_availability_certified": False}
    obj["prefixes"][name + ".csv"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    _json(root, relative, obj)


@pytest.fixture
def saved(tmp_path):
    root = tmp_path
    day = "2026-12-14"
    report = {"as_of_date": day, "run_date": day, "status": "complete", "research_status": "complete",
              "models": {x: {"current": True, "status": "success", "observed_as_of_date": day} for x in ("444", "555", "555_v2", "v211")},
              "market": {"news_available_at": day + "T20:00:00+08:00"},
              "news": {"source_complete": True, "pagination_complete": True, "source_start": "2026-12-11", "source_end": day}}
    _json(root, "reports/latest/four_systems.json", report)
    pred = [-1, 2, 1, 3, 4]
    weight = [0, .15, .1, .15, .1]
    scores = [.4, .4, 0, .9, 0]
    unified = [{"model_id": "555", "signal_date": day, "data_asof": day, "stock_id": t,
                "predicted_return_pct": p, "target_weight": w, "cash_weight": .5,
                "risk_status": "Risk_Off", "forecast_entry_date": "2026-12-15", "scheduled_rebalance_date": "2026-12-15",
                "generated_at": day + "T22:00:00+08:00", "trade_eligible": True,
                "execution_status": "research_target_only_no_order"} for t, p, w in zip(TICKERS, pred, weight)]
    _csv(root, f"outputs/555/{day}/unified_signal.csv", unified)
    _json(root, f"outputs/555/{day}/status.json", {"status": "success", "completed_session": day, "core_model": "444", "reason": "shared_444_core_dynamic_news_risk_exported"})
    native = [{"Ticker": t, "Predicted_Return_Pct": p, "Target_Weight": w, "Daily_Sentiment": score,
               "Market_Vol_20d": 30, "Risk_Threshold_Pct": 20} for t, p, w, score in zip(TICKERS, pred, weight, scores)]
    _csv(root, f"outputs/555/{day}/native/next_day_recommendation.csv", native)
    registry = {}
    for signal_day, entry, scheduled, eligible, status in [(day, "2026-12-15", "2026-12-18", False, "forecast_only"),
                                                          ("2026-12-10", "2026-12-11", "2026-12-11", True, "eligible_unfilled")]:
        rows = [{"Signal_Date": signal_day, "Data_Through": signal_day, "Ticker": t,
                 "Predicted_Return_Pct": 1, "Target_Weight": .1, "Cash_Weight": .5, "Daily_Sentiment": score,
                 "Risk_Off": True, "Market_Vol_20d": 30, "Model_Sha256": "frozen-model",
                 "Forecast_Entry_Date": entry, "Scheduled_Rebalance_Date": scheduled,
                 "Trade_Eligible": eligible, "Execution_Status": status,
                 "Decision_At": signal_day + "T21:59:00+08:00", "Created_At": signal_day + "T22:00:00+08:00"} for t, score in zip(TICKERS, scores)]
        name = f"{TRACKER}/daily/{signal_day}.csv"
        _csv(root, name, rows)
        registry[signal_day + ".csv"] = {"file_sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
    _json(root, TRACKER + "/signal_registry.json", registry)
    tracker = {"scoring": {"pending_labels": [{"signal": "2026-12-10", "label_end": "2026-12-18"},
                                               {"signal": day, "label_end": "2026-12-22"}],
                           "matured_signal_days": 1, "pending_predictions": 10, "next_label_end": "2026-12-18"},
               "signal": {"reason": "already_written"}, "rebalance": {"signal_carry_forward_allowed": False},
               "review": {"minimum_matured_signal_days": 60, "ready_for_first_review": False}}
    _json(root, TRACKER + "/status.json", tracker)
    nav = [{"Date": "2026-12-11", "NAV_Open": 99900, "Cash_Weight": .5, "Stock_PnL": 0, "Rebalance_Cost": 100, "Liquidation_If_Closed": 200, "Trade": True},
           {"Date": day, "NAV_Open": 100950, "Cash_Weight": 49950 / 100950, "Stock_PnL": 1050, "Rebalance_Cost": 0, "Liquidation_If_Closed": 205, "Trade": False}]
    _csv(root, TRACKER + "/live_nav.csv", nav)
    fill = {"Book": "published", "Signal_Date": "2026-12-10", "Execution_Date": "2026-12-11",
            "Fill_Source": "execution_close", "Cost": 100, "Cash": 49950, "NAV_Open": 99900}
    for t in TICKERS:
        fill.update({"Shares_" + t: 100, "Weight_" + t: .1, "Fill_" + t: 99.9})
    _csv(root, TRACKER + "/live_fills.csv", [fill])
    _csv(root, TRACKER + "/live_book.csv", [{"Name": "rolling_selected_live", "NAV_Open": 100950, "Entry_Cost": 100}])
    _csv(root, TRACKER + "/matured_scores.csv", [{"Signal_Date": "2026-12-04", "Ticker": t, "Predicted": 1, "Actual_5d_Pct": 2} for t in TICKERS])
    _csv(root, TRACKER + "/market/prices.csv", [{"Date": day, "ticker": t, "Close": 102} for t in TICKERS])
    for name in ("live_nav", "live_fills", "matured_scores", "market/prices"):
        _protect(root, name)
    return root


def test_paper_receipt_wins_over_immutable_unfilled_state_and_load_is_read_only(saved):
    before = {p.relative_to(saved): p.read_bytes() for p in saved.rglob("*") if p.is_file()}
    value = load_decision_evidence(saved)
    book = value["paper_book"]
    assert book["trace"]["immutable_signal_execution_status"] == "eligible_unfilled"
    assert book["trace"]["fill_date"] == "2026-12-11"
    assert book["trace"]["prediction_mature"] is False
    assert book["trace"]["label_end_date"] == "2026-12-18"
    assert book["trace"]["since_rebalance_nav_change_twd"] == 1050
    assert book["roi_pct"] == pytest.approx(.95)
    assert book["initial_capital_twd"] == 100000
    assert book["daily_cost_twd"] == 0
    assert sum(x["current_value_twd"] for x in book["holdings"]) + book["cash_twd"] == pytest.approx(book["nav"])
    assert book["benchmark_0050"] is None
    assert before == {p.relative_to(saved): p.read_bytes() for p in saved.rglob("*") if p.is_file()}


def test_projection_and_hypothetical_entry_are_not_paper_fills(saved):
    value = load_decision_evidence(saved)
    proposal = value["models"]["555"]
    frozen = value["models"]["v211"]
    assert proposal["execution"]["trade_eligible"] is None
    assert proposal["execution"]["saved_trade_eligible"] is True
    assert proposal["execution"]["paper_fill_available"] is False
    assert proposal["execution"]["actual_order"] is False
    assert proposal["cash_weight_pct"] == 50
    assert frozen["dates"]["forecast_entry_date"] == "2026-12-15"
    assert frozen["execution"]["scheduled_rebalance_date"] == "2026-12-18"
    assert frozen["execution"]["trade_eligible"] is False
    assert frozen["execution"]["signal_carry_forward_allowed"] is False
    assert frozen["dates"]["label_end_date"] == "2026-12-22"


@pytest.mark.parametrize("change", ["missing_prediction", "duplicate_ticker", "unbalanced_cash", "same_close_fill"])
def test_invalid_five_stock_decision_is_not_silently_repaired(saved, change):
    name = "outputs/555/2026-12-14/unified_signal.csv"
    rows = _load_csv(saved, name)
    if change == "missing_prediction":
        rows[0]["predicted_return_pct"] = ""
    elif change == "duplicate_ticker":
        rows[0]["stock_id"] = rows[1]["stock_id"]
    elif change == "unbalanced_cash":
        for r in rows:
            r["cash_weight"] = .7
    else:
        for r in rows:
            r["forecast_entry_date"] = "2026-12-14"
    _csv(saved, name, rows)
    with pytest.raises(DataIntegrityError):
        load_decision_evidence(saved)


def test_news_available_after_decision_blocks_numbers(saved):
    name = "reports/latest/four_systems.json"
    value = _load_json(saved, name)
    value["market"]["news_available_at"] = "2026-12-15T00:01:00+08:00"
    _json(saved, name, value)
    with pytest.raises(DataIntegrityError, match="晚於"):
        load_decision_evidence(saved)


def test_immutable_signal_tamper_blocks_numbers(saved):
    path = saved / TRACKER / "daily/2026-12-14.csv"
    path.write_bytes(path.read_bytes().replace(b"forecast_only", b"eligible_unfilled"))
    with pytest.raises(DataIntegrityError, match="不可改寫"):
        load_decision_evidence(saved)


def test_paper_receipt_tamper_blocks_numbers(saved):
    path = saved / TRACKER / "live_fills.csv"
    path.write_bytes(path.read_bytes().replace(b"99.9", b"98.8"))
    with pytest.raises(DataIntegrityError, match="雜湊"):
        load_decision_evidence(saved)


def test_pending_prediction_cannot_also_be_matured_even_with_new_valid_hash(saved):
    name = TRACKER + "/matured_scores.csv"
    rows = _load_csv(saved, name)
    for r in rows:
        r["Signal_Date"] = "2026-12-14"
    _csv(saved, name, rows)
    _protect(saved, "matured_scores")
    with pytest.raises(DataIntegrityError, match="成熟"):
        load_decision_evidence(saved)


def test_future_nav_is_not_accepted_even_if_protected(saved):
    name = TRACKER + "/live_nav.csv"
    rows = _load_csv(saved, name)
    rows[-1]["Date"] = "2026-12-15"
    _csv(saved, name, rows)
    _protect(saved, "live_nav")
    with pytest.raises(DataIntegrityError, match="以後"):
        load_decision_evidence(saved)


def test_incomplete_retained_model_does_not_load_previous_value(saved):
    name = "reports/latest/four_systems.json"
    report = _load_json(saved, name)
    report.update(status="partial", research_status="partial")
    report["models"]["555"].update(current=False, reason="waiting_source")
    _json(saved, name, report)
    value = load_decision_evidence(saved)
    assert value["models"]["555"]["available"] is False
    assert value["models"]["555"]["rows"] == []
    assert value["models"]["v211"]["available"] is True
    assert value["paper_book"]["available"] is True


def test_missing_optional_native_inputs_stay_unavailable_not_neutral(saved):
    (saved / "outputs/555/2026-12-14/native/next_day_recommendation.csv").unlink()
    value = load_decision_evidence(saved)
    assert value["models"]["555"]["risk"]["threshold_pct"] is None
    assert all(x["news_score"] is None for x in value["models"]["555"]["rows"])


def test_missing_mark_prices_do_not_fabricate_position_values(saved):
    (saved / TRACKER / "market/prices.csv").unlink()
    value = load_decision_evidence(saved)
    assert value["paper_book"]["available"] is True
    assert all(x["current_value_twd"] is None for x in value["paper_book"]["holdings"])


def test_native_and_unified_config_must_agree(saved):
    name = "outputs/555/2026-12-14/native/next_day_recommendation.csv"
    rows = _load_csv(saved, name)
    rows[1]["Target_Weight"] = .25
    _csv(saved, name, rows)
    with pytest.raises(DataIntegrityError, match="不一致"):
        load_decision_evidence(saved)


def test_missing_daily_state_is_explicitly_unavailable(tmp_path):
    value = load_decision_evidence(tmp_path)
    assert value["available"] is False
    assert value["paper_book"]["available"] is False
    assert value["models"]["555"]["rows"] == []
