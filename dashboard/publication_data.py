"""Read-only, evidence-bound results used by the final-publication page.

This is a fixed display snapshot, not another model or daily trading pipeline.
It contains derived report summaries only, with the report's separate historical
and tracking cutoffs. Loading it never fetches sources, trains, or writes files.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = "dashboard/assets/publication_20261212.json"
ASSET_SHA256 = "e6909bd5d39a313c0ec17125d034ee0e88e4ed9dfe28558a546e90ece69626b4"
SCHEMA = "publication-results-snapshot-v1"
MAIN_CUTOFF = "2026-12-07"
TRACKING_CUTOFF = "2026-12-11"


class PublicationDataError(ValueError):
    """A missing or inconsistent publication snapshot cannot become a result."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PublicationDataError(message)


def _get(value, *keys):
    try:
        for key in keys:
            value = value[key]
    except (KeyError, TypeError, IndexError) as exc:
        raise PublicationDataError("發表快照缺少必要欄位：" + ".".join(map(str, keys))) from exc
    return value


def _number(value, context: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             f"{context} 必須是已提供的數值，不以缺值或文字代替。")
    _require(math.isfinite(value), f"{context} 含非有限值。")
    return float(value)


def _day(value, context: str) -> date:
    _require(isinstance(value, str) and len(value) == 10, f"{context} 日期格式錯誤。")
    try:
        result = date.fromisoformat(value)
    except ValueError as exc:
        raise PublicationDataError(f"{context} 日期格式錯誤。") from exc
    _require(result.isoformat() == value, f"{context} 日期格式錯誤。")
    return result


def _period(value, end: str, context: str):
    if isinstance(value, list) and len(value) == 2:
        start, actual_end = value
    elif isinstance(value, dict):
        start, actual_end = _get(value, "start"), _get(value, "end")
    else:
        raise PublicationDataError(f"{context} 缺少完整期間。")
    _require(_day(start, context) <= _day(actual_end, context), f"{context} 起訖顛倒。")
    _require(actual_end == end, f"{context} 截止日與發表版本不符。")
    return start, actual_end


def _finite_tree(value, context="snapshot"):
    if isinstance(value, float):
        _require(math.isfinite(value), f"{context} 含非有限值。")
    elif isinstance(value, dict):
        for key, part in value.items():
            _finite_tree(part, context + "." + str(key))
    elif isinstance(value, list):
        for index, part in enumerate(value):
            _finite_tree(part, context + "." + str(index))


def _metrics(row, context, *, style="stock"):
    names = ("ROI_Pct", "Sharpe", "MDD_Pct", "Total_Transaction_Cost") if style == "stock" else (
        ("returnPct", "sharpe", "maxDrawdownPct", "costTotalTwd") if style == "historical" else
        ("roiPct", "sharpe", "mddPct", "costTwd"))
    roi, _, mdd, cost = [_number(_get(row, field), context + "." + field) for field in names]
    _require(roi > -100 and -100 <= mdd <= 0 and cost >= 0, f"{context} 的ROI、回撤或成本不合理。")


def _stock_rows(rows, required, context):
    _require(isinstance(rows, list) and bool(rows), f"{context} 沒有保存指標。")
    names = [_get(row, "Arm") for row in rows]
    _require(len(set(names)) == len(names) and set(required).issubset(names),
             f"{context} 比較組缺少或重複。")
    for row in rows:
        _metrics(row, context + "." + row["Arm"])
    return {row["Arm"]: row for row in rows}


def _same(actual, expected, context):
    _require(math.isclose(_number(actual, context), expected, rel_tol=1e-10, abs_tol=1e-9),
             f"{context} 與同源配對的算術不一致。")


def validate_publication_snapshot(payload: dict) -> None:
    """Check evidence semantics after byte integrity, without changing values."""
    _require(isinstance(payload, dict), "發表快照必須是JSON物件。")
    _require(_get(payload, "schema") == SCHEMA, "發表快照版本不支援。")
    _require(_get(payload, "snapshot_version") == "2026-12-12", "發表資料版次不符。")
    _require(_get(payload, "main_data_cutoff") == MAIN_CUTOFF and
             _get(payload, "tracking_data_cutoff") == TRACKING_CUTOFF,
             "固定主比較與最新追蹤截止日不能混用。")
    _require(_get(payload, "display_only") is True, "發表快照必須明確標示為唯讀展示。")
    _finite_tree(payload)
    stock, lab, tracking = (_get(payload, key) for key in ("stock", "lab", "tracking"))
    paired = _get(stock, "paired_444_555")
    _period(_get(paired, "period"), MAIN_CUTOFF, "444／555固定主比較")
    _require(_number(_get(paired, "capital"), "444／555本金") == 100000,
             "444／555本金與發表協議不符。")
    arms = _stock_rows(_get(paired, "metrics"), (
        "static_equal444", "dynamic_no_news", "dynamic_news_no_risk",
        "dynamic_no_news_risk", "dynamic_news_risk555"), "444／555")
    for row in arms.values():
        _require(_get(row, "Last_Valuation_Date") == MAIN_CUTOFF,
                 "444／555指標日期與固定主比較不符。")
    _same(_get(paired, "news_increment_with_risk_roi_pp"),
          arms["dynamic_news_risk555"]["ROI_Pct"] - arms["dynamic_no_news_risk"]["ROI_Pct"],
          "相同風控新聞ROI增量（pp）")
    _require(_get(paired, "benchmark_0050") is None, "缺少0050帳本時不得補成零或指數。")

    v212 = _get(stock, "v212_same_standard")
    _period(_get(v212, "period"), "2026-11-17", "V2.12封存歷史")
    v212_arms = _stock_rows(_get(v212, "metrics"),
                           ("v2_price_lstm", "v2_no_news_lstm", "v2_news_lstm"), "V2.12")
    _same(_get(v212, "news_increment_roi_pp"),
          v212_arms["v2_news_lstm"]["ROI_Pct"] - v212_arms["v2_no_news_lstm"]["ROI_Pct"],
          "V2.12新聞ROI增量（pp）")
    _stock_rows(_get(stock, "v3_archived", "v33_twenty_session", "holdout_metrics"),
                ("B0_benchmark", "ridge_news"), "V3.3封存")
    allocation_rows = _get(stock, "v3_archived", "v34_fixed_prediction_cost_allocation", "holdout_metrics")
    identities = [(_get(row, "Arm"), _get(row, "Allocator")) for row in allocation_rows]
    _require(len(set(identities)) == len(identities) and
             {("ridge_news", "legacy"), ("ridge_news", "incremental")}.issubset(identities),
             "V3.4模型與配置器對照缺少或重複。")
    for row in allocation_rows:
        _metrics(row, "V3.4封存")

    _period(_get(lab, "v4Historical", "period"), MAIN_CUTOFF, "V4固定歷史")
    for version, key in (("v4Historical", "capitals"), ("v41", "historicalCapitals")):
        capitals = _get(lab, version, key)
        _require("100000" in capitals, f"{version} 缺少主本金情境。")
        for capital, row in capitals.items():
            _metrics(row, version + "." + capital, style="historical")
            for name in ("benchmarkReturnPct", "benchmarkSharpe", "benchmarkMddPct", "equalReturnPct"):
                _number(_get(row, name), version + "." + name)
    forward = _get(lab, "v41", "forward", "metrics")
    for name in ("price", "news", "benchmark0050"):
        _metrics(_get(forward, name), "V4.1固定新期." + name, style="tracking")
    _same(_get(forward, "incrementalNewsRoiPp"),
          forward["news"]["roiPct"] - forward["price"]["roiPct"], "V4.1固定新期新聞增量（pp）")

    _require(_get(tracking, "latestDataSession") == TRACKING_CUTOFF, "最新追蹤資料日不符。")
    v211 = _get(tracking, "v211")
    for key in ("book", "equal"):
        row = _get(v211, key)
        _period(row, TRACKING_CUTOFF, "V2.11最新" + key)
        _metrics(row, "V2.11最新" + key, style="tracking")
        _same(row["roiPct"], (row["navTwd"] / row["initialCapitalTwd"] - 1) * 100,
              "V2.11保存NAV與ROI")
    _require(_get(v211, "benchmark0050") is None, "V2.11缺少0050帳本須保留未提供。")
    _require(_get(v211, "review", "ready_for_first_review") is False,
             "未成熟的V2.11觀察不得自動稱為已完成評估。")
    _require(_get(v211, "scoring", "matured_signal_days") <
             _get(v211, "review", "minimum_matured_signal_days"), "V2.11最低成熟度狀態不一致。")
    for version in ("v41Forward", "v42"):
        _period(_get(tracking, version, "period"), TRACKING_CUTOFF, version + "最新新期")
    current_forward = _get(tracking, "v41Forward", "metrics")
    for name in ("price", "news", "benchmark0050"):
        _metrics(_get(current_forward, name), "V4.1最新." + name, style="tracking")
    _same(_get(current_forward, "incrementalNewsRoiPp"),
          current_forward["news"]["roiPct"] - current_forward["price"]["roiPct"],
          "V4.1最新新聞增量（pp）")
    v42 = _get(tracking, "v42")
    for capital, scenario in _get(v42, "scenarios").items():
        for name in ("price", "news", "benchmark0050"):
            _metrics(_get(scenario, name), "V4.2最新." + capital + "." + name, style="tracking")
        _same(_get(scenario, "newsIncrementRoiPp"),
              scenario["news"]["roiPct"] - scenario["price"]["roiPct"], "V4.2最新新聞增量（pp）")
    _require(_get(v42, "inference", "confidenceInterval") is None and
             _get(v42, "inference", "finalEvaluationReady") is False,
             "V4.2短樣本區間與最終評估必須保留未提供。")
    _require(_get(v42, "classificationAccuracy") is None and
             _get(v42, "manualLabelsCompleted") is False,
             "人工真值未完成，不得提供分類準確率。")
    _require(_get(payload, "provenance", "numbers_changed") is False and
             _get(payload, "provenance", "curves_fabricated") is False,
             "發表頁不得修改研究數字或生成虛構曲線。")


def load_publication_snapshot(*, root: Path = ROOT) -> dict:
    """Read a verified, fixed publication snapshot; no live-source fallback."""
    base = Path(root).resolve()
    path = (base / ASSET).resolve()
    _require(path.is_relative_to(base) and path.is_file(), "缺少發表成果快照；不以範例或零值替代。")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise PublicationDataError("無法讀取發表成果快照。") from exc
    _require(hashlib.sha256(raw).hexdigest() == ASSET_SHA256,
             "發表快照雜湊不符，停止顯示；請核對檔案與資料版次。")
    try:
        payload = json.loads(raw)
    except (UnicodeError, ValueError) as exc:
        raise PublicationDataError("發表成果快照JSON無法解析。") from exc
    validate_publication_snapshot(payload)
    return payload
