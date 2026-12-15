"""Read saved decisions and paper receipts; never run a strategy or update a book.

The 555 projection and the V2.11 continuing paper book intentionally have
different evidence levels.  ``current`` is relative to the retained report,
not a claim that an independently checked exchange session is up to date.
"""
from __future__ import annotations

import csv
from datetime import date, datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re

from dashboard.data import DataIntegrityError, ROOT, load_daily_status

TRACKER = "experiments/results/v2/v211"
TICKERS = ("2330.TW", "2317.TW", "2603.TW", "2002.TW", "2891.TW")
NAMES = dict(zip(TICKERS, ("台積電", "鴻海", "長榮", "中鋼", "中信金")))


class _Reader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.sources = []
        self._cache = {}

    def raw(self, relative, *, optional=False):
        if relative in self._cache:
            return self._cache[relative]
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise DataIntegrityError("決策來源不可超出專案目錄")
        if not path.is_file():
            if optional:
                return None
            raise DataIntegrityError(f"決策來源未保存：{relative}")
        raw = path.read_bytes()
        source = {"path": str(relative), "sha256": hashlib.sha256(raw).hexdigest()}
        if source not in self.sources:
            self.sources.append(source)
        self._cache[relative] = raw
        return raw

    def obj(self, relative, *, optional=False):
        raw = self.raw(relative, optional=optional)
        if raw is None:
            return None
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise DataIntegrityError(f"決策 JSON 無法讀取：{relative}") from exc
        if not isinstance(value, dict):
            raise DataIntegrityError(f"決策 JSON 必須為物件：{relative}")
        return value

    def rows(self, relative, *, optional=False):
        raw = self.raw(relative, optional=optional)
        if raw is None:
            return None
        try:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            rows = list(reader)
        except (ValueError, UnicodeError, csv.Error) as exc:
            raise DataIntegrityError(f"決策 CSV 無法讀取：{relative}") from exc
        if not reader.fieldnames or any(None in row for row in rows):
            raise DataIntegrityError(f"決策 CSV 欄位不完整：{relative}")
        return rows


def _number(value, *, optional=False):
    if optional and value in (None, "", "不適用"):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise DataIntegrityError("決策數值缺漏或無法讀取") from exc
    if not math.isfinite(number):
        raise DataIntegrityError("決策數值必須為有限值")
    return number


def _bool(value, *, optional=False):
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    if optional and value in (None, ""):
        return None
    raise DataIntegrityError("決策旗標不是明確布林值")


def _day(value, *, optional=False):
    if optional and value in (None, ""):
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        raise DataIntegrityError("決策資料日格式不合法")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise DataIntegrityError("決策資料日不合法") from exc
    return value


def _time(value, *, optional=False):
    if optional and value in (None, ""):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise DataIntegrityError("決策時間無法讀取") from exc
    if stamp.utcoffset() is None:
        raise DataIntegrityError("決策時間缺少時區")
    return value


def _one(rows, key, *, optional=False):
    values = {row.get(key) for row in rows}
    if len(values) != 1:
        raise DataIntegrityError(f"五股決策欄位不一致：{key}")
    value = next(iter(values))
    if not optional and value in (None, ""):
        raise DataIntegrityError(f"五股決策缺少欄位：{key}")
    return value


def _five(rows, key):
    if len(rows) != 5 or {row.get(key) for row in rows} != set(TICKERS):
        raise DataIntegrityError("決策必須保留五個不同標的，不得靜默刪除缺值")


def _allocation(rows, ticker, prediction, weight, sentiment=None):
    _five(rows, ticker)
    result = []
    for code in TICKERS:
        row = next(row for row in rows if row[ticker] == code)
        target = _number(row.get(weight))
        if not 0 <= target <= 1:
            raise DataIntegrityError("股票目標權重超出範圍")
        result.append({"ticker": code, "name": NAMES[code],
                       "predicted_return_pct": _number(row.get(prediction)),
                       "target_weight_pct": target * 100,
                       "news_score": _number(row.get(sentiment), optional=True) if sentiment else None})
    return result


def _check_cash(rows, key, allocations):
    cash = _number(_one(rows, key))
    if not 0 <= cash <= 1 or not math.isclose(cash + sum(x["target_weight_pct"] for x in allocations) / 100, 1, abs_tol=1e-8):
        raise DataIntegrityError("股票目標權重與現金合計不等於 100%")
    return cash * 100


def _signal(reader, day):
    relative = f"{TRACKER}/daily/{_day(day)}.csv"
    raw = reader.raw(relative)
    registry = reader.obj(f"{TRACKER}/signal_registry.json")
    entry = registry.get(day + ".csv")
    if not entry or entry.get("file_sha256") != hashlib.sha256(raw).hexdigest():
        raise DataIntegrityError("V2.11 訊號不符合不可改寫登記雜湊")
    rows = reader.rows(relative)
    _five(rows, "Ticker")
    if _one(rows, "Signal_Date") != day or _one(rows, "Data_Through") != day:
        raise DataIntegrityError("V2.11 訊號日期與保存目錄不一致")
    return rows, relative


def _model_555(reader, day, retained):
    base = f"outputs/555/{day}"
    status = reader.obj(base + "/status.json", optional=True)
    rows = reader.rows(base + "/unified_signal.csv", optional=True)
    if not status or rows is None:
        return {"available": False, "message": "尚未保存此資料日完整 555 配置", "rows": []}
    if status.get("status") != "success" or status.get("completed_session") != day:
        raise DataIntegrityError("555 保存狀態與資料日不一致")
    if _one(rows, "model_id") != "555" or _one(rows, "data_asof") != day or _one(rows, "signal_date") != day:
        raise DataIntegrityError("555 決策模型或資料日不一致")
    native = reader.rows(base + "/native/next_day_recommendation.csv", optional=True)
    by_ticker = {r.get("Ticker"): r for r in native or []}
    allocations = _allocation(rows, "stock_id", "predicted_return_pct", "target_weight")
    if native is not None:
        _five(native, "Ticker")
        for item in allocations:
            rec = by_ticker[item["ticker"]]
            if (not math.isclose(item["predicted_return_pct"], _number(rec.get("Predicted_Return_Pct")), abs_tol=1e-8)
                    or not math.isclose(item["target_weight_pct"], 100 * _number(rec.get("Target_Weight")), abs_tol=1e-8)):
                raise DataIntegrityError("555 統一輸出與原生配置不一致")
            item["news_score"] = _number(rec.get("Daily_Sentiment"), optional=True)
    target = _day(_one(rows, "forecast_entry_date"))
    if target <= day:
        raise DataIntegrityError("收盤後的 555 決策不能在同收盤或之前成交")
    execution = _one(rows, "execution_status")
    if execution != "research_target_only_no_order":
        raise DataIntegrityError("555 配置提案不能冒充延續成交帳本")
    decision = _time(_one(rows, "generated_at"))
    reasons = ["與 444 共用同日已保存預測核心；555 主比較不另外訓練不同預測模型。",
               "表格保留原始預測、新聞情緒與目標權重；個股零分不能單獨證明無新聞。",
               "市場風險旗標、波動與門檻均按保存欄位呈現；不由績效反推理由。"]
    protocol_path = "docs/research_protocol_v2.md"
    if status.get("research_protocol") == "paired-444-core-allocation-v1" and reader.raw(protocol_path, optional=True):
        reasons.append("既有協議：正向預測且情緒分數高於 0.3 才觸發新聞加碼；單股上限 30%，Risk-Off 股票總曝險上限 50%。實際配置以保存結果為準。")
    return {"available": True, "label": "555｜配置提案", "model_id": "555", "data_date": day, "as_of_date": day,
            "dates": {"data_date": day, "decision_at": decision, "forecast_entry_date": target, "label_end_date": None},
            "rows": allocations, "cash_weight_pct": _check_cash(rows, "cash_weight", allocations),
            "risk_status": _one(rows, "risk_status"), "reason": status.get("reason"),
            "market_vol_20d_pct": _number(_one(native, "Market_Vol_20d"), optional=True) if native else None,
            "risk_threshold_pct": _number(_one(native, "Risk_Threshold_Pct"), optional=True) if native else None,
            "core_model": status.get("core_model"), "news_allocation_attribution": "未保存逐筆因果歸因；情緒欄位只證明保留的輸入值",
            "risk": {"market_vol_pct": _number(_one(native, "Market_Vol_20d"), optional=True) if native else None,
                     "threshold_pct": _number(_one(native, "Risk_Threshold_Pct"), optional=True) if native else None},
            "reasons": reasons, "reason_source": protocol_path,
            "freshness": {"current": retained["current"], "observed_as_of_date": retained.get("observed_as_of_date")},
            "execution": {"status": execution, "evidence_level": "研究配置提案，未送出委託",
                          "trade_eligible": None, "saved_trade_eligible": _bool(_one(rows, "trade_eligible")), "actual_order": False,
                          "paper_fill_available": False, "scheduled_rebalance_date": _day(_one(rows, "scheduled_rebalance_date")),
                          "required_signal_date": day,
                          "message": "555 是次一交易日收盤假設的研究配置提案，未送出委託，也未提供對應發布後延續成交帳戶。"},
            "sources": [base + "/status.json", base + "/unified_signal.csv"] + ([base + "/native/next_day_recommendation.csv"] if native else [])}


def _model_v211(reader, day, retained, status):
    rows, source = _signal(reader, day)
    allocations = _allocation(rows, "Ticker", "Predicted_Return_Pct", "Target_Weight", "Daily_Sentiment")
    entry = _day(_one(rows, "Forecast_Entry_Date"))
    if entry <= day:
        raise DataIntegrityError("V2.11 五日預測假設進場必須在訊號日之後")
    pending = {x["signal"]: x.get("label_end") for x in (status.get("scoring") or {}).get("pending_labels", [])}
    end = _day(pending.get(day), optional=True)
    if end is not None and end <= entry:
        raise DataIntegrityError("V2.11 五日標籤結束日必須晚於假設進場日")
    decision = _time(_one(rows, "Decision_At", optional=True), optional=True)
    risk = _bool(_one(rows, "Risk_Off"))
    cash_pct = _check_cash(rows, "Cash_Weight", allocations)
    return {"available": True, "label": "V2.11｜五日紙上追蹤", "model_id": "v211", "data_date": day, "as_of_date": day,
            "dates": {"data_date": day, "decision_at": decision, "generated_at": _time(_one(rows, "Created_At")),
                      "forecast_entry_date": entry, "label_end_date": end},
            "rows": allocations, "cash_weight_pct": cash_pct,
            "risk_status": "Risk_Off" if risk else "Risk_On", "reason": (status.get("signal") or {}).get("reason"),
            "market_vol_20d_pct": _number(_one(rows, "Market_Vol_20d"), optional=True),
            "risk_threshold_pct": None, "model_sha256": _one(rows, "Model_Sha256"),
            "risk": {"market_vol_pct": _number(_one(rows, "Market_Vol_20d"), optional=True), "threshold_pct": None},
            "reasons": ["沿用受保護的凍結五日模型、Scaler 與模型卡；此頁不重訓或替換模型。",
                        "每日保存新預測，紙上帳本依五交易日排程及新鮮訊號決定是否再平衡。",
                        f"保存風險狀態為 {'Risk-Off' if risk else 'Risk-On'}；目標股票曝險 {100-cash_pct:.2f}%，現金 {cash_pct:.2f}%。",
                        "此處保留五日模型的配置與來源，不能套用另一個 555 一日配置的規則解釋。"],
            "freshness": {"current": retained["current"], "observed_as_of_date": retained.get("observed_as_of_date")},
            "execution": {"status": _one(rows, "Execution_Status"), "evidence_level": "已保存預測；成交以紙上帳本收據為準",
                          "trade_eligible": _bool(_one(rows, "Trade_Eligible")), "actual_order": False,
                          "scheduled_rebalance_date": _day(_one(rows, "Scheduled_Rebalance_Date")),
                          "signal_carry_forward_allowed": (status.get("rebalance") or {}).get("signal_carry_forward_allowed"),
                          "required_signal_date": (status.get("rebalance") or {}).get("required_signal_date"),
                          "message": "預測假設進場日與帳本交易資格分開；本訊號的交易資格按保存旗標，不能挪用到下次排程，須取得該排程需要的新鮮訊號。",
                          "note": "Forecast_Entry_Date 是五日標籤假設；不能把此訊號延用到下一再平衡日。"},
            "sources": [source, f"{TRACKER}/signal_registry.json", f"{TRACKER}/status.json"]}


def _protected_rows(reader, name, integrity):
    relative = f"{TRACKER}/{name}.csv"
    raw = reader.raw(relative, optional=True)
    if raw is None:
        return None
    proof = integrity.get("prefixes", {}).get(name + ".csv")
    if not proof or len(raw) < proof["bytes"] or hashlib.sha256(raw[:proof["bytes"]]).hexdigest() != proof["sha256"]:
        raise DataIntegrityError(f"紙上帳本原始證據雜湊不符：{name}")
    return reader.rows(relative)


def _paper_book(reader, day, tracker_status, model):
    integrity = reader.obj(f"{TRACKER}/ledger_integrity.json", optional=True)
    if not integrity:
        return {"available": False, "message": "尚無受保護的紙上帳本", "holdings": []}
    navs = _protected_rows(reader, "live_nav", integrity)
    fills = _protected_rows(reader, "live_fills", integrity)
    mature = _protected_rows(reader, "matured_scores", integrity)
    books = reader.rows(f"{TRACKER}/live_book.csv", optional=True)
    if not navs or not fills or not books:
        return {"available": False, "message": "紙上帳本收據不完整", "holdings": []}
    if any(_day(r.get("Date")) > day for r in navs):
        raise DataIntegrityError("紙上帳本含決策資料日以後的估值")
    nav = max(navs, key=lambda r: r["Date"])
    valuation = _day(nav["Date"])
    published = [r for r in fills if r.get("Book") == "published"]
    if not published or any(_day(r.get("Execution_Date")) > valuation for r in published):
        raise DataIntegrityError("紙上成交日不符合已完成估值資料")
    fill = max(published, key=lambda r: r["Execution_Date"])
    book = next((r for r in books if r.get("Name") == "rolling_selected_live"), None)
    if not book or not math.isclose(_number(book.get("NAV_Open")), _number(nav.get("NAV_Open")), abs_tol=1e-6):
        raise DataIntegrityError("紙上帳本摘要與估值收據不一致")
    nav_value = _number(nav["NAV_Open"])
    cash_fraction = _number(nav["Cash_Weight"])
    cash = nav_value * cash_fraction
    if not 0 <= cash_fraction <= 1 or not math.isclose(cash, _number(fill.get("Cash")), abs_tol=1e-6):
        raise DataIntegrityError("紙上現金與最近成交收據不一致")
    cumulative_cost = sum(_number(r.get("Cost")) for r in published)
    if not math.isclose(cumulative_cost, _number(book.get("Entry_Cost")), abs_tol=1e-6):
        raise DataIntegrityError("紙上累積成本與成交收據不一致")
    # Only derived position values are returned; the raw market panel is never exposed.
    prices = _protected_rows(reader, "market/prices", integrity)
    latest_prices = {r.get("ticker"): _number(r.get("Close")) for r in prices or [] if r.get("Date") == valuation}
    holdings = [{"ticker": t, "name": NAMES[t], "shares": _number(fill.get("Shares_" + t)),
                 "last_fill_weight_pct": _number(fill.get("Weight_" + t)) * 100,
                 "current_value_twd": None, "current_weight_pct": None} for t in TICKERS]
    if set(TICKERS).issubset(latest_prices):
        for item in holdings:
            item["current_value_twd"] = item["shares"] * latest_prices[item["ticker"]]
            item["current_weight_pct"] = item["current_value_twd"] / nav_value * 100
        if not math.isclose(cash + sum(r["current_value_twd"] for r in holdings), nav_value, abs_tol=1e-5):
            raise DataIntegrityError("紙上持股、現金無法重建估值 NAV")
    scoring = tracker_status.get("scoring") or {}
    pending_dates = {x["signal"] for x in scoring.get("pending_labels", [])}
    matured_days = {r.get("Signal_Date") for r in mature or []}
    if matured_days & pending_dates or any(_day(d) > valuation for d in matured_days):
        raise DataIntegrityError("成熟標籤與待成熟狀態矛盾")
    if mature is not None and len(matured_days) != scoring.get("matured_signal_days"):
        raise DataIntegrityError("成熟標籤日數與保存分數表不一致")
    signal_day = _day(fill.get("Signal_Date"))
    trace_rows, trace_source = _signal(reader, signal_day)
    trace_mature = signal_day in matured_days
    trace = {"signal_date": signal_day, "decision_at": _one(trace_rows, "Decision_At", optional=True),
             "published_at": _one(trace_rows, "Created_At"), "fill_date": fill["Execution_Date"],
             "fill_source": fill.get("Fill_Source"), "fill_cost_twd": _number(fill.get("Cost")),
             "fill_nav_twd": _number(fill.get("NAV_Open")), "review_date": valuation,
             "since_rebalance_nav_change_twd": nav_value - _number(fill.get("NAV_Open")),
             "prediction_mature": trace_mature,
             "label_end_date": next((x.get("label_end") for x in scoring.get("pending_labels", []) if x["signal"] == signal_day), None),
             "immutable_signal_execution_status": _one(trace_rows, "Execution_Status"),
             "execution_evidence": "live_fills.csv 的 published 收據；不改寫舊訊號檔的原始狀態",
             "message": "以不可改寫訊號檔與 live_fills 的實際紙上成交收據對接；中途估值變化不是尚未成熟的五日預測結果。",
             "fill_rows": [{"ticker": t, "name": NAMES[t], "execution_date": fill["Execution_Date"],
                            "fill_price_twd": _number(fill.get("Fill_" + t)), "shares": _number(fill.get("Shares_" + t)),
                            "fill_weight_pct": _number(fill.get("Weight_" + t)) * 100} for t in TICKERS],
             "allocations": _allocation(trace_rows, "Ticker", "Predicted_Return_Pct", "Target_Weight", "Daily_Sentiment"),
             "source_signal_path": trace_source, "source_fills_path": f"{TRACKER}/live_fills.csv"}
    review = tracker_status.get("review") or {}
    first_fill = min(published, key=lambda r: r["Execution_Date"])
    first_nav = min(navs, key=lambda r: r["Date"])
    if first_fill["Execution_Date"] != first_nav["Date"] or not math.isclose(_number(first_fill["NAV_Open"]), _number(first_nav["NAV_Open"]), abs_tol=1e-6):
        raise DataIntegrityError("紙上首筆成交與首筆估值不一致，不能推定初始本金")
    initial_capital = _number(first_fill["NAV_Open"]) + _number(first_fill["Cost"])
    if initial_capital <= 0:
        raise DataIntegrityError("紙上初始本金不合法")
    return {"available": True, "evidence_level": "延續紙上模擬帳本；非券商成交", "valuation_date": valuation,
            "nav": nav_value, "nav_twd": nav_value, "cash_fraction": cash_fraction, "cash_twd": cash,
            "initial_capital_twd": initial_capital, "initial_capital_basis": "首筆紙上成交收據 NAV_Open + Cost；並與首筆估值核對",
            "roi_pct": (nav_value / initial_capital - 1) * 100,
            "daily_pnl_twd": _number(nav.get("Stock_PnL")), "rebalance_cost_twd": _number(nav.get("Rebalance_Cost")),
            "daily_cost_twd": _number(nav.get("Rebalance_Cost")),
            "cumulative_cost_twd": cumulative_cost, "estimated_liquidation_cost_twd": _number(nav.get("Liquidation_If_Closed")),
            "traded_on_valuation_date": _bool(nav.get("Trade")), "holdings": holdings,
            "last_rebalance_date": fill["Execution_Date"], "last_rebalance_signal_date": signal_day,
            "next_eligible_date": model.get("execution", {}).get("scheduled_rebalance_date"),
            "maturity": {"matured_signal_days": scoring.get("matured_signal_days"), "matured_stock_rows": len(mature) if mature is not None else None,
                         "pending_predictions": scoring.get("pending_predictions"), "pending_rows": scoring.get("pending_predictions"), "next_label_end": scoring.get("next_label_end"),
                         "minimum_review_signal_days": review.get("minimum_matured_signal_days"), "ready_for_review": review.get("ready_for_first_review"),
                         "note": "相互重疊的五日標籤不是獨立樣本；此頁只讀來源帳本已保存的成熟狀態。"},
            "trace": trace, "benchmark_0050": None,
            "benchmark_note": "此延續帳本尚無同期間可交易 0050 帳本；等權比較不可改稱 0050。",
            "historical_availability_certified": integrity.get("historical_availability_certified"),
            "sources": [f"{TRACKER}/{n}" for n in ("status.json", "live_nav.csv", "live_fills.csv", "live_book.csv", "matured_scores.csv", "ledger_integrity.json")]}


def load_decision_evidence(root=ROOT):
    """Return source-backed current decisions and a continuing paper-book trace.

    Missing whole sources are unavailable; malformed or contradictory evidence
    raises ``DataIntegrityError``.  No old model output is promoted to current.
    """
    reader = _Reader(root)
    daily = load_daily_status(root)
    empty = {"available": False, "rows": [], "message": "此資料日未保存可用決策"}
    if not daily["available"]:
        return {"available": False, "models": {"555": dict(empty), "v211": dict(empty)},
                "paper_book": {"available": False, "holdings": []}, "issues": [daily["message"]], "sources": []}
    report = reader.obj("reports/latest/four_systems.json")
    day = _day(daily["as_of_date"])
    by_model = {x["model"]: x for x in daily["models"]}
    models, issues = {}, []
    tracker_status = reader.obj(f"{TRACKER}/status.json", optional=True)
    for model in ("555", "v211"):
        retained = by_model[model]
        if not retained["current"] or retained.get("maintenance_only"):
            models[model] = {**empty, "message": retained.get("reason") or "模型未對此保存資料日發布完整決策"}
            continue
        if retained.get("observed_as_of_date") != day:
            raise DataIntegrityError("模型 current 標記與保存資料日不一致")
        if model == "555":
            models[model] = _model_555(reader, day, retained)
        elif tracker_status:
            models[model] = _model_v211(reader, day, retained, tracker_status)
        else:
            models[model] = {**empty, "message": "缺少 V2.11 追蹤狀態"}
    book = _paper_book(reader, day, tracker_status or {}, models.get("v211") or {})
    market = report.get("market") or {}
    news = report.get("news") or {}
    available = _time(market.get("news_available_at"), optional=True)
    for model in models.values():
        decision = model.get("dates", {}).get("decision_at")
        if decision and available and datetime.fromisoformat(available) > datetime.fromisoformat(decision):
            raise DataIntegrityError("新聞特徵晚於已保存決策時間，不可當作決策前資訊")
    for name, model in models.items():
        if not model["available"]:
            issues.append(name + "：" + model["message"])
    return {"available": True, "as_of_date": day, "run_date": daily["run_date"], "started": daily.get("started"),
            "freshness": {"currentness_scope": daily["currentness_scope"], "calendar_age_days": daily["calendar_age_days"],
                          "models_current": {k: v["current"] for k, v in by_model.items()}, "note": "本頁只讀保存資料日；不依日曆天數推定交易日缺跑。"},
            "news": {"source_start": news.get("source_start"), "source_end": news.get("source_end"),
                     "available_at": available, "completed_at": news.get("completed_at"),
                     "source_complete": news.get("source_complete"), "pagination_complete": news.get("pagination_complete"),
                     "source_contract": news.get("source_contract"), "historical_pit_certified": news.get("historical_availability_retroactively_certified"),
                     "individual_zero_score_reason": "零分原因需逐篇來源佐證；不可僅由彙整零分認證無新聞。"},
            "models": models, "paper_book": book, "issues": issues, "sources": reader.sources}
