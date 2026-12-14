"""Read-only, dated research results for project presentation and screen capture.

This page presents retained evidence. It never trains a model, retrieves prices,
updates a signal or combines the two repositories' research programs.
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.publication_data import load_publication_snapshot

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    "研究總覽", "模型與方法", "444／555 消融", "V2／V3 比較",
    "V4 新聞增益", "最新紙上追蹤",
)
NAVY, TEAL, AMBER, RED = "#183B56", "#168A8A", "#D69335", "#B24B45"
STOCK_REPO = "https://github.com/tKe1vin/tw-stock-lstm-research"
LAB_REPO = "https://github.com/tKe1vin/tw-us-portfolio-lab"


def _period(start, end, capital, evidence, cost):
    st.caption(f"{start} — {end}　｜　本金 NT${capital:,}　｜　{evidence}")
    st.caption("成本與估值：" + cost)


def _plot(rows, title, key, *, metric=None):
    frame = pd.DataFrame(rows)
    selected = metric or st.radio(
        "比較指標", ["成本後 ROI（%）", "Sharpe", "MDD（%）"],
        horizontal=True, key=key + "_metric",
    )
    minimum, maximum = min(0.0, float(frame[selected].min())), max(0.0, float(frame[selected].max()))
    span = maximum - minimum
    padding = max(span * 0.18, 0.01)
    domain = [minimum - padding if minimum < 0 else 0, maximum + padding if maximum > 0 else 0]
    if minimum == maximum:
        domain = [-padding, padding]
    x = alt.X(selected + ":Q", title=selected, scale=alt.Scale(domain=domain, zero=True, nice=False))
    y = alt.Y("組別:N", sort=frame["組別"].tolist(), title=None)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, size=24)
        .encode(
            x=x,
            y=y,
            color=alt.condition(alt.datum[selected] >= 0, alt.value(TEAL), alt.value(RED)),
            tooltip=[alt.Tooltip("組別:N"), alt.Tooltip(selected + ":Q", format=".6f")],
        )
        .properties(title=title, height=max(205, 48 * len(frame)))
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#8799A6").encode(x="zero:Q")
    labels = alt.Chart(frame).encode(x=x, y=y, text=alt.Text(selected + ":Q", format=".2f"))
    positive_labels = labels.transform_filter(alt.datum[selected] >= 0).mark_text(
        align="left", dx=7, fontSize=14, fontWeight=600, color=NAVY,
    )
    negative_labels = labels.transform_filter(alt.datum[selected] < 0).mark_text(
        align="right", dx=-7, fontSize=14, fontWeight=600, color=NAVY,
    )
    combined = (chart + zero + positive_labels + negative_labels).properties(height=max(205, 48 * len(frame)))
    st.altair_chart(combined.configure_view(stroke=None),
                   use_container_width=True)
    with st.expander("查看精確數值與下載"):
        st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button(
            "下載這組比較 CSV", frame.to_csv(index=False).encode("utf-8-sig"),
            file_name=key + ".csv", mime="text/csv", key=key + "_download",
        )


def _stock_rows(metrics, names):
    by_arm = {row["Arm"]: row for row in metrics}
    return [
        {"組別": label, "成本後 ROI（%）": by_arm[arm]["ROI_Pct"],
         "Sharpe": by_arm[arm]["Sharpe"], "MDD（%）": by_arm[arm]["MDD_Pct"],
         "成本（元）": by_arm[arm]["Total_Transaction_Cost"]}
        for arm, label in names
    ]


def _tracking_rows(metrics, keys):
    return [
        {"組別": label, "成本後 ROI（%）": metrics[key]["roiPct"],
         "Sharpe": metrics[key]["sharpe"], "MDD（%）": metrics[key]["mddPct"],
         "成本（元）": metrics[key]["costTwd"]}
        for key, label in keys
    ]


def _source(repo, ref, path, label="查看保存來源"):
    st.link_button(label, f"{repo}/tree/{ref}/{path}")


def _goto_news():
    st.session_state["project_page"] = "新聞與情緒"


def _overview(snapshot, *, root=ROOT):
    s = snapshot["stock"]
    paired = s["paired_444_555"]
    v2 = s["v212_same_standard"]
    st.subheader("研究回答：新聞值得研究，目前尚未證實穩定正增益")
    st.write("我們把新聞的作用拆成三層：資訊是否量測正確、分數是否改變配置，以及改變後能否提高成本後績效。")
    a, b, c = st.columns(3)
    a.metric("同風控下的新聞 ROI 差", f"{paired['news_increment_with_risk_roi_pp']:+.4f} pp")
    a.caption("444／555共同核心；04/30–12/07，10萬元。")
    b.metric("V2.12 新聞特徵 ROI 差", f"{v2['news_increment_roi_pp']:+.4f} pp")
    b.caption("04/10–11/17；配對平均日差95%區間包含0。")
    c.metric("V4.2 新期新聞增量", "證據不足")
    c.caption("截至12/11只有7筆配對報酬；未提供區間。")
    st.divider()
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### 已完成、可展示的研究成果")
        st.write("共同核心新聞／風控消融、多變量五日特徵對照、0050基準與成本比較，以及保存訊號到紙上帳本的追蹤。")
        st.write("所有圖表使用保存結果，可切換ROI、Sharpe與MDD；不同期間分開比較，保留正、零與負結果。")
        st.markdown("**展示順序**　模型與方法 → 共同核心消融 → V2／V3 → 台美科技與新聞 → 最新紙上追蹤。")
    with right:
        with st.container(border=True):
            st.markdown("### 兩種資料日期，清楚分開")
            st.write("**固定主比較：2026/12/07**\n\nV2.12及V3保留各自封存期間。")
            st.write("**發表追蹤快照：2026/12/11**\n\n12/12讀回，與修訂版報告一致；不冒充今天的新預測。")
    st.info("這裡展示研究結果。紙上追蹤與前瞻期間因果模擬均不是券商實盤；部分歷史高於0050，仍不足以證明穩定超越。")
    st.markdown("### 下載可編輯成果文件")
    files = [
        ("最終成果報告 Word", "final_report_20261212_rev20261214.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("發表簡報 PowerPoint", "slides_20261212_rev20261214.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("A1成果海報 PowerPoint", "poster_A1_20261212_rev20261214.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ]
    for col, (label, name, mime) in zip(st.columns(3), files):
        path = root / "docs" / "presentation" / name
        with col:
            if path.is_file():
                st.download_button(label, path.read_bytes(), file_name=name, mime=mime,
                                   key="publication_file_" + name, width="stretch")
            else:
                st.caption(label + "：此部署尚未包含編輯檔。")


def _methods(snapshot):
    st.subheader("從可用資訊到交易回顧")
    steps = [
        ("01 資料", "完成行情、新聞與市場風險"),
        ("02 時點", "取得、計分與特徵落檔早於決策"),
        ("03 決策", "預測轉為權重、現金及風險狀態"),
        ("04 驗證", "次一合法收盤模擬，成熟後評分"),
    ]
    for col, (title, body) in zip(st.columns(4), steps):
        with col:
            with st.container(border=True):
                st.markdown("### " + title)
                st.write(body)
    st.markdown("### 各模型回答不同問題")
    st.dataframe(pd.DataFrame([
        ["444／主555", "共用價格LSTM；比較新聞與風控配置", "同預測的二乘二消融"],
        ["V2／V2.11", "凍結六特徵LSTM；五日標籤", "保存預測、成熟標籤與紙上帳本"],
        ["V2.12", "價格／五特徵／六特徵LSTM", "同五日任務、共同成本與帳本"],
        ["V3（封存）", "0050核心＋Ridge／HGB衛星", "同家族價格控制與0050"],
        ["V4／V4.1", "台美科技因子／全池低換手", "0050、簡單等權與新聞作用鏈"],
        ["V4.2", "價格集合內有限新聞權重傾斜", "相對±10%，維持原曝險與成本"],
    ], columns=["版本", "方法", "主要對照"]), hide_index=True, width="stretch")
    st.caption("V3、V4不是LSTM。模型複雜度、股票池、曝險與新聞本身的效果分別檢查，不把不同期間ROI混排成同場競賽。")
    st.markdown("**前視偏誤控制**　Scaler只用訓練列；依Label_End隔離；決策只讀當時可用資料；不以已看過的測試報酬重新選模。")
    st.latex(r"y_{t,5}=\left(\frac{P_{t+6}}{P_{t+1}}-1\right)\times100\%")
    st.caption("五日任務以次一交易日收盤假設進場；預測的進場日與紙上帳本真正的再平衡資格不同。")


def _paired(snapshot):
    s = snapshot["stock"]
    p = s["paired_444_555"]
    st.subheader("相同444預測，只改新聞與風控")
    _period(*p["period"], p["capital"], "150估值日 · 已查看歷史探索",
            "次日收盤；分數股；手續費0.1425%、股票賣稅0.3%；期末清算。未含股利、最低費與滑價。")
    names = [
        ("static_equal444", "444固定股數"), ("dynamic_no_news", "動態無新聞／無風控"),
        ("dynamic_news_no_risk", "新聞／無風控"), ("dynamic_no_news_risk", "無新聞／風控"),
        ("dynamic_news_risk555", "完整555"),
    ]
    left, right = st.columns([3, 1], gap="large")
    with left:
        _plot(_stock_rows(p["metrics"], names), "共同核心的成本後比較", "presentation_paired")
    with right:
        st.metric("同風控：新聞−無新聞", f"{p['news_increment_with_risk_roi_pp']:+.4f} pp")
        st.write("完整555未優於較簡單的控制。回撤也受到現金與曝險影響，不能全歸因新聞或風控。")
        st.caption("444固定持股收益來自所持股票路徑，不能直接稱為預測擇時能力。")
    st.caption("444／V2仍缺同期間可交易0050帳本；^TWII不是0050，沒有用指數代理補造ETF淨績效。")
    _source(STOCK_REPO, s["evidence_ref"], p["source"])


def _v2_v3(snapshot):
    s = snapshot["stock"]
    v = s["v212_same_standard"]
    st.subheader("特徵增量與0050延伸，各自在同期間比較")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### V2.12｜新聞特徵增量小，仍不確定")
        _period(*v["period"], v["capital"], "歷史walk-forward折外",
                "五日任務；共同帳本、次日收盤、同費稅與期末清算。")
        names = [("v2_price_lstm", "價格LSTM"), ("v2_no_news_lstm", "五特徵無新聞"),
                 ("v2_news_lstm", "六特徵新聞"), ("v2_matched_equal", "同政策等權")]
        _plot(_stock_rows(v["metrics"], names), "相同任務的輸入比較", "presentation_v2")
        st.metric("新聞−五特徵 ROI", f"{v['news_increment_roi_pp']:+.4f} pp")
        st.write("配對平均日差95%區間 **[−0.00422, +0.00572] pp**，包含0；不是累積ROI的區間。")
        st.caption("3折×每折50測試訊號日；45份擬合不等於45個前瞻樣本。每候選145成熟訊號日，歷史新聞PIT仍有限制。")
    with right:
        st.markdown("### V3｜新聞候選未採用，保留0050")
        _period("2026-04-15", "2026-11-09", 1000000, "141估值日 · 封存歷史探索",
                "整數股、最低費、ETF／股票費稅、滑價及公司行動帳本；期末清算。")
        v3 = s["v3_archived"]["v33_twenty_session"]
        names = [("B0_benchmark", "0050／B0"), ("B1_equal", "簡單等權衛星／B1"),
                 ("ridge_price", "價格Ridge"), ("ridge_news", "新聞Ridge")]
        _plot(_stock_rows(v3["holdout_metrics"], names), "V3.3與同期間0050", "presentation_v3")
        st.write("新聞Ridge ROI **13.0049%**，0050 **15.9048%**；驗證未通過，採用結果仍為B0。")
        st.caption("不因B1留出期較高而事後換模。V3.4固定預測改配置後，新聞ROI為12.4340%，成本較低仍不代表淨收益較高。")
    st.info("兩圖的期間、本金與任務不同，請在各版本內解讀；不是V2與V3之間的ROI排名。")


def _v4(snapshot):
    lab, tracking = snapshot["lab"], snapshot["tracking"]
    st.subheader("科技曝險的收益，與新聞的增益分開檢驗")
    st.caption("台美研究維持在tw-us-portfolio-lab獨立專案。這裡只呈現與報告一致的衍生摘要，未執行或搬移研究模型。")
    first, second = st.tabs(["歷史主比較｜截至12/07", "新期新聞作用鏈｜截至12/11"])
    with first:
        _period("2026-04-10", "2026-12-07", 100000, "171估值點 · 已查看歷史探索",
                "TW／US費稅、換匯、價差及容量衝擊；開放持倉NAV，未強制清算。")
        v4 = lab["v4Historical"]["capitals"]["100000"]
        v41 = lab["v41"]["historicalCapitals"]["100000"]
        equal = lab["v41"]["mainEqualPoolComparison"]
        rows = [
            {"組別": "V4", "成本後 ROI（%）": v4["returnPct"], "Sharpe": v4["sharpe"], "MDD（%）": v4["maxDrawdownPct"]},
            {"組別": "V4.1", "成本後 ROI（%）": v41["returnPct"], "Sharpe": v41["sharpe"], "MDD（%）": v41["maxDrawdownPct"]},
            {"組別": "0050", "成本後 ROI（%）": v41["benchmarkReturnPct"], "Sharpe": v41["benchmarkSharpe"], "MDD（%）": v41["benchmarkMddPct"]},
            {"組別": "全池簡單等權", "成本後 ROI（%）": equal["returnPct"], "Sharpe": equal["sharpe"], "MDD（%）": equal["maxDrawdownPct"]},
        ]
        left, right = st.columns([3, 1], gap="large")
        with left:
            _plot(rows, "同期間與0050、簡單控制組比較", "presentation_v4_history")
        with right:
            st.metric("V4.1歷史淨ROI", f"{v41['returnPct']:.4f}%")
            st.write("高於0050，仍略低於全池簡單等權。歷史差額不能單獨歸因新聞，台美科技與0050的市場／幣別曝險也不同。")
    with second:
        f = tracking["v41Forward"]
        v42 = tracking["v42"]
        scenarios = v42["scenarios"]["100000"]
        a, b, c = st.columns(3)
        a.metric("V4.1新聞−價格 ROI", f"{f['metrics']['incrementalNewsRoiPp']:.4f} pp")
        b.metric("V4.2新聞−價格 ROI", f"{scenarios['newsIncrementRoiPp']:.9f} pp")
        c.metric("V4.2配對報酬", f"{v42['inference']['pairedReturnDays']} 日")
        st.write("V4.1全池低換手規則下，價格與新聞組的權重、模擬成交及NAV相同。V4.2改採有限權重傾斜，新聞已能改變行動，仍沒有正淨增量證據。")
        funnel = v42["funnel100k"]
        labels = [("市場決策", "marketDecisions"), ("可用新聞", "withObservedNews"),
                  ("非零分數", "withNonzeroNews"), ("權重改變", "withWeightChanges"),
                  ("委託改變", "withOrderChanges"), ("模擬成交改變", "withFillChanges")]
        for col, (label, key) in zip(st.columns(6), labels):
            col.metric(label, str(funnel[key]))
        st.caption("上列為出現該狀態的市場決策數，不是文章數、委託筆數或獨立事件樣本。")
        _period(*[v42["period"][x] for x in ("start", "end")], 100000,
                "V4.2前瞻期間因果模擬 · 8估值點／7配對報酬",
                "維持既有費稅、月排程、2.5%調倉帶、容量與相對±10%傾斜限制；未強制清算。")
        _plot(_tracking_rows(scenarios, [("price", "價格控制"), ("news", "有限新聞傾斜"),
                                         ("benchmark0050", "0050")]),
              "V4.2新期配對；短樣本年化Sharpe只作描述", "presentation_v42")
        st.warning("7筆配對報酬不足作最終評估；區間未提供、未自動採用。人工盲標尚未完成，因此不報分類準確率。")
    source_a, source_b = st.columns(2)
    with source_a:
        _source(LAB_REPO, lab["parentEvidenceGitCommit"], "reports/v4_1", "12/07主比較保存來源")
    with source_b:
        _source(LAB_REPO, tracking["labRef"], "reports/news_increment", "12/11獨立新聞增益來源")


def _tracking(snapshot):
    t = snapshot["tracking"]
    v = t["v211"]
    b = v["book"]
    st.subheader("V2.11｜保存訊號、成熟後評分、紙上帳本回顧")
    _period(b["start"], b["end"], b["initialCapitalTwd"], "發表追蹤快照 · 26 NAV日",
            "已記錄成本計入開放持倉NAV；未強制清算、非券商成交。")
    a, c, d, f = st.columns(4)
    a.metric("紙上帳本NAV", f"NT${b['navTwd']:,.2f}")
    c.metric("成本後ROI", f"{b['roiPct']:.4f}%")
    d.metric("成熟訊號日", f"{v['scoring']['matured_signal_days']} / 60")
    f.metric("現金比重", f"{b['cashWeight'] * 100:.0f}%")
    left, right = st.columns([3, 2], gap="large")
    with left:
        rows = _tracking_rows({"model": b, "equal": v["equal"]}, [("model", "凍結模型紙上帳本"), ("equal", "同政策等權")])
        _plot(rows, "同政策控制與已記錄成本", "presentation_v211")
    with right:
        st.markdown("### 預測日期，不等於成交資格")
        sig = v["signal"]
        st.write(f"資料日 **{sig['completed_session']}** → 預測假設進場 **{sig['forecast_entry_date']}**。")
        st.write(f"下一帳本排程 **{sig['scheduled_rebalance_date']}**；這筆新訊號不具當次再平衡資格。")
        st.write("12/11紙上再平衡使用12/10已保存訊號；12/11的新訊號沒有在當日同收盤成交。")
        st.caption(f"成熟80列為相關股票標籤，不是80個獨立市場樣本；仍有{v['scoring']['pending_predictions']}列待成熟。新新聞契約成熟訊號日為0。")
    st.markdown("### 接下來需要的證據")
    for col, (title, body) in zip(st.columns(3), [
        ("完成人工盲標", "先檢查財經語境、事件方向及過時新聞，再評估情緒量測品質。"),
        ("累積新期觀察", "保持凍結規則與來源，等待真正成熟標籤；不靠增加回測次數補樣本。"),
        ("同期間基準帳本", "補足444／V2可交易0050帳本，並校準執行、成本及預測幅度。"),
    ]):
        with col:
            with st.container(border=True):
                st.markdown("#### " + title)
                st.write(body)
    st.button("查看逐篇新聞與取得時間", on_click=_goto_news, key="presentation_open_news")
    with st.expander("本頁來源與版本"):
        st.write(f"資料版次：{snapshot['snapshot_version']}；主比較截止：{snapshot['main_data_cutoff']}；追蹤快照截至：{t['latestDataSession']}。")
        st.write("網站顯示與報告一致的固定發表快照。其他每日研究頁仍依目前部署checkout的保存資料讀取，兩者日期分開。")
        st.write("12/04新聞漏頁保留原紀錄；12/07新取得契約不能追溯補證舊資料，歷史新聞PIT仍是限制。")
        st.json(snapshot["provenance"], expanded=False)
        st.caption("來源版本與保存證據不等於成交證據。V4.1新期是因果模擬，提案／發布讀回收據不算持續成交帳戶。")
    _source(STOCK_REPO, t["stockRef"], "experiments/results/v2/v211", "查看V2.11保存帳本")


def render_presentation(*, root: Path = ROOT):
    """Render one dated results section without altering research state."""
    try:
        snapshot = load_publication_snapshot(root=root)
    except (OSError, ValueError) as exc:
        st.error("成果快照未通過來源核對，已停止顯示績效。請檢查部署是否包含完整展示資料。")
        st.caption(str(exc))
        return
    st.markdown('<div class="eyebrow">FINAL RESEARCH · EVIDENCE BEFORE CLAIMS</div>', unsafe_allow_html=True)
    st.markdown("<h1>結合新聞情緒分析與市場風險指標之<br>多變量 LSTM 投資組合動態決策系統</h1>",
                unsafe_allow_html=True)
    st.caption("指導老師：鄭江宇　｜　組員：張勝傑、陳麒方、湯政鈞")
    st.caption("發表資料版2026/12/12　｜　主比較固定12/07　｜　追蹤快照截至12/11　｜　保存結果・唯讀展示")
    selected = st.radio("展示段落", SECTIONS, horizontal=True, key="presentation_section")
    st.divider()
    renderers = (_overview, _methods, _paired, _v2_v3, _v4, _tracking)
    try:
        if selected == SECTIONS[0]:
            _overview(snapshot, root=root)
        else:
            renderers[SECTIONS.index(selected)](snapshot)
    except (KeyError, TypeError, ValueError) as exc:
        st.error("此段保存資料的欄位無法核對，已停止顯示；沒有以範例值補代績效。")
        st.caption(str(exc))
