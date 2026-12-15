"""Operational decision view over retained evidence; never runs a model or order."""
from __future__ import annotations

import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.data import DataIntegrityError, ROOT
from dashboard.decision_data import load_decision_evidence

CHOICES = {"V2.11｜五日紙上帳本": "v211", "555｜每日配置提案": "555"}
GITHUB = "https://github.com/tKe1vin/tw-stock-lstm-research/blob/main/"


def _value(value, *, suffix="", signed=False, digits=2):
    if value is None or isinstance(value, bool):
        return "未提供"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "未提供"
    if not math.isfinite(number):
        return "未提供"
    return (f"{number:+,.{digits}f}" if signed else f"{number:,.{digits}f}") + suffix


def _date(value):
    if value in (None, ""):
        return "未提供"
    text = str(value)
    if "T" in text and ":" in text:
        try:
            stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                return stamp.astimezone(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S（台北）")
        except ValueError:
            pass
    return text


def _source(relative, label="查看保存來源"):
    if isinstance(relative, str) and relative and not relative.startswith(("/", "http")):
        st.link_button(label, GITHUB + relative)


def _facts(data):
    with st.expander("來源與保存欄位"):
        st.caption("此頁只讀已保存產物；下列來源對應本次頁面讀取，開啟頁面不會重訓、補發訊號或送出委託。")
        for item in data.get("sources", []):
            if isinstance(item, str):
                _source(item, item)
            elif isinstance(item, dict):
                _source(item.get("path"), item.get("label") or item.get("path") or "來源")
        st.json(data, expanded=False)


def _allocation(model):
    rows = model.get("rows", [])
    st.subheader("1　保存的預測與目標配置")
    if not rows:
        st.info("缺少可核對的完整五股預測或配置，暫停顯示目標權重。")
        return
    table = pd.DataFrame(rows)
    names = {"ticker": "股票代號", "name": "標的", "predicted_return_pct": "預測報酬（%）",
             "target_weight_pct": "目標權重（%）", "news_score": "新聞情緒分數"}
    columns = [x for x in names if x in table]
    view = table[columns].rename(columns=names)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "預測報酬（%）": st.column_config.NumberColumn(format="%+.3f"),
            "目標權重（%）": st.column_config.NumberColumn(format="%.2f"),
            "新聞情緒分數": st.column_config.NumberColumn(format="%+.4f"),
        })
        st.caption("預測為保存模型的原始輸出，並非保證報酬。目標權重與已成交持倉分開列示；缺少新聞不以零分替代。")
        st.download_button("下載這次配置與預測", view.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"decision_{model.get('model_id', 'saved')}_{model.get('as_of_date', 'snapshot')}.csv",
                           mime="text/csv", key="decision_csv")
    with right:
        if "target_weight_pct" in table and table.target_weight_pct.notna().all():
            plot = pd.DataFrame({"資產": table.get("name", table.get("ticker")),
                                 "目標權重（%）": table.target_weight_pct})
            cash = model.get("cash_weight_pct")
            if cash is not None:
                plot.loc[len(plot)] = ["現金", cash]
            chart = alt.Chart(plot).mark_bar(size=23, cornerRadiusEnd=4).encode(
                x=alt.X("目標權重（%）:Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("資產:N", sort=None, title=None),
                color=alt.condition(alt.datum.資產 == "現金", alt.value("#71819a"), alt.value("#247f80")),
                tooltip=["資產:N", alt.Tooltip("目標權重（%）:Q", format=".2f")],
            ).properties(height=245)
            st.altair_chart(chart, use_container_width=True)
            st.caption("保存的目標配置；此圖不表示已經成交。")


def _reason(model, news):
    st.subheader("2　配置依據與資料可用性")
    left, right = st.columns([3, 2], gap="large")
    with left:
        reasons = model.get("reasons") or model.get("reason")
        if isinstance(reasons, str):
            st.write(reasons)
        elif isinstance(reasons, list):
            for item in reasons:
                if isinstance(item, str):
                    st.write("• " + item)
                elif isinstance(item, dict):
                    st.write(item.get("text") or item.get("description") or item)
        else:
            st.caption("目前沒有可獨立核對的逐項歸因，保留未提供。")
        risk = model.get("risk", {})
        vol, threshold = risk.get("market_vol_pct"), risk.get("threshold_pct")
        if vol is not None and threshold is not None:
            st.write(f"保存的市場波動率 **{_value(vol, suffix='%')}**；風險門檻 **{_value(threshold, suffix='%')}**。")
        st.caption("以上解釋限於已保存輸入與既有規則；新聞影響配置不等於已提高淨報酬。")
    with right:
        complete = news.get("source_complete")
        st.write("**新聞來源完整性**　" + ("完整分頁證據已驗證" if complete is True else "未完整確認"))
        st.write("**來源資料日**　" + _date(news.get("source_end") or news.get("as_of_date")))
        st.write("**完成／可用時間**　" + _date(news.get("available_at")))
        st.caption("來源缺漏或決策後才取得的資訊不能補成當時的決策理由；保存分數 0 也不能單獨證明完全沒有新聞。")


def _execution(model, *, is_book):
    execution = model.get("execution", {})
    st.subheader("3　是否可以執行這份配置？")
    st.info(execution.get("message") or execution.get("reason") or
            "這是已保存的配置訊號；成交資格與實際紙上成交收據另行核對。")
    if is_book:
        a, b, c = st.columns(3)
        a.metric("預測假設進場日", _date(model.get("dates", {}).get("forecast_entry_date")))
        b.metric("帳本下次排程", _date(execution.get("scheduled_rebalance_date") or execution.get("next_eligible_date")))
        eligible = execution.get("trade_eligible")
        c.metric("本次訊號的帳本交易資格", "符合" if eligible is True else "未符合" if eligible is False else "未提供")
    else:
        a, b = st.columns(2)
        a.metric("配置提案目標日", _date(model.get("dates", {}).get("forecast_entry_date")))
        b.metric("證據層級", "研究配置提案")
    if execution.get("required_signal_date"):
        if is_book:
            st.write(f"下一帳本排程需使用 **{execution['required_signal_date']}** 的新鮮訊號。")
        else:
            st.caption("本提案採用的保存訊號日：" + str(execution["required_signal_date"]))
    st.caption("配置提案、待執行資格、紙上成交和券商成交分別記錄。本系統沒有券商下單功能。")


def _paper_book(book):
    st.subheader("4　延續紙上帳本：持倉、成本與檢討")
    if not book.get("available"):
        st.info("沒有通過驗證的延續紙上帳本，暫停顯示持倉與損益。")
        return
    st.caption("以下是 V2.11 的既有紙上帳本，依完成行情估值；不代表其他模型的帳戶或券商真實成交。")
    a, b, c, d = st.columns(4)
    a.metric("帳本估值日", _date(book.get("valuation_date")))
    b.metric("紙上淨值（元）", _value(book.get("nav")))
    c.metric("當日持倉估值損益（元）", _value(book.get("daily_pnl_twd"), signed=True))
    d.metric("當日模擬交易成本（元）", _value(book.get("daily_cost_twd")))
    a, b, c, d = st.columns(4)
    d.metric("紙上累積 ROI", _value(book.get("roi_pct"), signed=True, suffix="%"))
    a.metric("實際帳本現金比例", _value(book.get("cash_fraction") * 100 if book.get("cash_fraction") is not None else None, suffix="%"))
    b.metric("累積記錄交易成本（元）", _value(book.get("cumulative_cost_twd")))
    c.metric("上次紙上再平衡日", _date(book.get("last_rebalance_date")))
    if book.get("holdings"):
        holdings = pd.DataFrame(book["holdings"]).rename(columns={
            "ticker": "股票代號", "name": "標的", "shares": "紙上持股數",
            "last_fill_weight_pct": "上次成交目標（%）", "current_value_twd": "本次估值（元）",
            "current_weight_pct": "本次帳本權重（%）",
        })
        st.dataframe(holdings, hide_index=True, width="stretch", column_config={
            "紙上持股數": st.column_config.NumberColumn(format="%.4f"),
            "上次成交目標（%）": st.column_config.NumberColumn(format="%.2f"),
            "本次估值（元）": st.column_config.NumberColumn(format="%.2f"),
            "本次帳本權重（%）": st.column_config.NumberColumn(format="%.2f"),
        })
        st.caption("沿用既有協議的紙上股數近似，可能含小數；尚非可直接送交券商的整股／零股委託單。")
    maturity = book.get("maturity", {})
    if maturity:
        st.write(f"已成熟訊號日：**{_date(maturity.get('matured_signal_days'))} / {_date(maturity.get('minimum_review_signal_days'))}**；"
                 f"待成熟預測列：**{_date(maturity.get('pending_rows'))}**。")
        st.caption("五股列與重疊五日窗口彼此相關，不能把股列當成獨立訊號日。達到人工審視門檻也不自動更換凍結模型。")
    trace = book.get("trace", {})
    if trace:
        st.markdown("#### 上一筆已紙上成交的決策回顧")
        cols = st.columns(3)
        cols[0].metric("採用訊號日", _date(trace.get("signal_date")))
        cols[1].metric("實際紙上成交日", _date(trace.get("fill_date")))
        cols[2].metric("後續檢討估值日", _date(trace.get("review_date") or book.get("valuation_date")))
        st.write(trace.get("message") or "以不可改寫訊號、成交收據與帳本估值串聯，避免把新提案當成過去已成交持倉。")
        if trace.get("fill_rows"):
            with st.expander("查看這筆模擬成交收據"):
                st.dataframe(pd.DataFrame(trace["fill_rows"]), hide_index=True, width="stretch")
        if trace.get("label_end_date"):
            st.caption("該筆預測標籤結束日：" + str(trace["label_end_date"]) + "。中途持倉估值不代表五日預測已成熟。")
    st.caption("同期間可交易 0050 的 V2.11 延續帳本仍未提供；此處不以其他指數替代，也不宣稱已驗證超越 0050。")


def render_decision(*, root: Path = ROOT):
    st.markdown('<div class="eyebrow">DAILY DECISION · ALLOCATION · PAPER REVIEW</div>', unsafe_allow_html=True)
    st.title("投資組合動態決策系統")
    st.write("從可用資訊、目標配置，到成交資格與後續檢討，沿著同一筆保存紀錄追蹤。")
    try:
        data = load_decision_evidence(root=root)
    except (DataIntegrityError, OSError, ValueError, KeyError, TypeError) as exc:
        st.error("保存的決策證據未通過檢查，暫停顯示配置與帳本數字。")
        st.caption(str(exc))
        return
    if not data.get("available"):
        st.info("尚未保存完整的每日決策來源；可由成果發表或研究日誌查看既有結果。")
        return
    selected = st.radio("決策模式", list(CHOICES), horizontal=True, key="decision_model")
    key = CHOICES[selected]
    model = data.get("models", {}).get(key, {})
    if not model.get("available"):
        st.warning("這個模式缺少可核對的本次訊號，保留缺口，不顯示其他模式的舊值。")
        st.caption(model.get("message") or "等待來源或當次訊號完成。")
        if key == "v211":
            _paper_book(data.get("paper_book", {}))
        _facts(data)
        return
    dates = model.get("dates", {})
    a, b, c, d = st.columns(4)
    a.metric("訊號資料日", _date(dates.get("data_date") or model.get("as_of_date") or data.get("as_of_date")))
    b.metric("預測假設進場日", _date(dates.get("forecast_entry_date")))
    c.metric("保存的風險狀態", _date(model.get("risk_status")).replace("Risk_", "Risk-"))
    d.metric("目標現金比例", _value(model.get("cash_weight_pct"), suffix="%"))
    st.caption("真正決策時間：" + _date(dates.get("decision_at")) + "。頁面依最近保存資料顯示；讀取網頁不產生新的預測。")
    if data.get("issues"):
        with st.expander("目前的等待原因與資料缺口"):
            for item in data["issues"]:
                st.write(item)
    if key == "v211":
        st.caption("凍結五交易日任務；預測標籤結束日：" + _date(dates.get("label_end_date")) + "。完成行情之前不計為成熟。")
    _allocation(model)
    _reason(model, data.get("news", {}))
    _execution(model, is_book=key == "v211")
    if key == "v211":
        _paper_book(data.get("paper_book", {}))
    else:
        st.caption("555 原始預測仍有幅度校準限制，不能把大幅預測值當成可實現報酬。")
        st.caption("555 此頁提供保存的研究配置提案，未提供與此提案對應的發布後延續成交帳戶；回測曲線不當成真實成交損益。")
    _facts(data)
