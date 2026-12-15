"""Real UI checks keep target proposals, paper receipts and unavailable evidence apart."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")
from streamlit.testing.v1 import AppTest

from dashboard import decision
from dashboard.data import DataIntegrityError
from dashboard.decision_data import load_decision_evidence

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard/app.py"


def _app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def _metrics(app):
    return {x.label: x.value for x in app.metric}


def test_default_decision_view_separates_new_signal_from_last_paper_fill():
    evidence = load_decision_evidence()
    current, book = evidence["models"]["v211"], evidence["paper_book"]
    app = _app()
    assert not app.exception and not app.error
    assert app.radio(key="project_page").value == "每日決策"
    assert app.radio(key="decision_model").value == "V2.11｜五日紙上帳本"
    values = _metrics(app)
    assert values["訊號資料日"] == current["dates"]["data_date"]
    assert values["紙上淨值（元）"] == f"{book['nav']:,.2f}"
    assert values["紙上累積 ROI"] == f"{book['roi_pct']:+,.2f}%"
    assert values["實際帳本現金比例"] == f"{book['cash_fraction'] * 100:,.2f}%"
    assert values["目標現金比例"] == f"{current['cash_weight_pct']:,.2f}%"
    assert values["實際紙上成交日"] == book["trace"]["fill_date"]
    assert values["採用訊號日"] == book["trace"]["signal_date"]
    assert any("同期間可交易 0050" in x.value for x in app.caption)
    assert any("中途持倉估值不代表五日預測已成熟" in x.value for x in app.caption)


def test_555_proposal_does_not_inherit_v211_account_metrics_or_claim_an_order():
    app = _app()
    app.radio(key="decision_model").set_value("555｜每日配置提案").run()
    assert not app.exception and not app.error
    values = _metrics(app)
    assert values["證據層級"] == "研究配置提案"
    assert "紙上淨值（元）" not in values
    assert "紙上累積 ROI" not in values
    assert "本次訊號的帳本交易資格" not in values
    assert any("未提供與此提案對應的發布後延續成交帳戶" in x.value for x in app.caption)
    assert any("本系統沒有券商下單功能" in x.value for x in app.caption)


def test_bad_decision_evidence_stops_before_allocation_and_profit_cards(monkeypatch):
    def reject(**_kwargs):
        raise DataIntegrityError("changed retained signal")

    monkeypatch.setattr(decision, "load_decision_evidence", reject)
    app = _app()
    assert not app.exception
    assert len(app.error) == 1
    assert "暫停顯示配置與帳本數字" in app.error[0].value
    assert not app.metric and not app.dataframe


def test_publication_filming_link_still_selects_frozen_snapshot_once():
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.query_params["view"] = "presentation"
    app.run()
    assert not app.exception
    assert app.radio(key="project_page").value == "成果發表"
    assert any("12/11" in x.value for x in app.caption)
    app.radio(key="project_page").set_value("每日決策").run()
    assert not app.exception
    assert app.radio(key="project_page").value == "每日決策"
