"""Additive source-quality disclosures; never rewrite a published signal.

This deliberately does not fetch, rescore, infer or repair a canonical source.
It records the separately observed evidence for an already-published date.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path("reports/source_quality")
SCHEMA = "news-source-quality-disclosure-v1"
EVIDENCE_SCHEMA = "news-pagination-disclosure-evidence-v1"
TZ = ZoneInfo("Asia/Taipei")
TICKERS = {"2330.TW", "2317.TW", "2603.TW", "2002.TW", "2891.TW"}


class SourceQualityError(ValueError):
    """A source disclosure is incomplete or differs from its retained evidence."""


def _timestamp(value):
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise SourceQualityError("Source-quality evidence has an invalid timestamp") from exc
    if result.tzinfo is None:
        raise SourceQualityError("Source-quality timestamps must include a timezone")
    return result


def _day(value):
    try:
        result = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise SourceQualityError("Source-quality data date must be an ISO date") from exc
    if result.isoformat() != value:
        raise SourceQualityError("Source-quality data date must be an ISO date")
    return result


def _read(path):
    if path.is_symlink():
        raise SourceQualityError("Source-quality evidence cannot be a symlink")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise SourceQualityError(f"Cannot read source-quality evidence: {path.name}") from exc
    if not isinstance(value, dict):
        raise SourceQualityError("Source-quality evidence must be a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def build_disclosure(evidence, evidence_sha256):
    """Derive a dated warning from retained page metadata, without changing input.

    This is an incident disclosure, not a general provider-pagination validator.
    In particular, an incident on one day cannot certify or condemn another day.
    """
    try:
        if evidence.get("schema") != EVIDENCE_SCHEMA:
            raise SourceQualityError("Unknown source-quality evidence schema")
        day = _day(evidence["data_date"])
        if evidence.get("read_only") is not True or evidence.get("canonical_data_mutated") is not False:
            raise SourceQualityError("The retained audit must identify its read-only scope")
        if evidence.get("article_fulltext_requested") is not False:
            raise SourceQualityError("The disclosure must contain metadata-only audit evidence")
        decision = _timestamp(evidence["earliest_published_decision_at"])
        disclosed = _timestamp(evidence["disclosure_recorded_at"])
        pages = evidence["pages"]
        if len(pages) != 2 or [p["page"] for p in pages] != [1, 2]:
            raise SourceQualityError("Expected the two actually observed pagination pages")
        first, second = pages
        meta1, meta2 = first["items_metadata"], second["items_metadata"]
        total, per_page = meta1["total"], meta1["per_page"]
        if (not isinstance(total, int) or not isinstance(per_page, int) or per_page <= 0
                or not first["returned_count"] == per_page < first["query"]["limit"]
                or meta1["last_page"] != 2 or meta1["current_page"] != 1
                or meta2["current_page"] != 2 or meta2["last_page"] != 2
                or meta2["total"] != total or meta2["per_page"] != per_page
                or not meta1["next_page_url"] or meta2["next_page_url"] is not None
                or first["returned_count"] + second["returned_count"] != total):
            raise SourceQualityError("Page metadata does not establish the recorded false completion")
        observations = []
        for page in pages:
            started, observed = _timestamp(page["started_at"]), _timestamp(page["observed_at"])
            if page["status"] != 200 or started > observed or observed > disclosed:
                raise SourceQualityError("Invalid audit response or observation order")
            if page["query"]["page"] != page["page"]:
                raise SourceQualityError("Observed page differs from its fixed query")
            observations.append(observed)
        if min(observations) <= decision:
            raise SourceQualityError("This incident must distinguish the later audit from the published decision")
        if decision.astimezone(TZ).date() != day:
            raise SourceQualityError("Published decision does not belong to the disclosed data date")
        cutoff = datetime.combine(day, time(13, 30), TZ)
        omitted = evidence["omitted_articles"]
        if len(omitted) != second["returned_count"] or not omitted:
            raise SourceQualityError("Missing-page article count differs from the retained metadata")
        ids = [str(article["news_id"]) for article in omitted]
        if len(set(ids)) != len(ids) or not all(identity.isdigit() for identity in ids):
            raise SourceQualityError("Missing-page article identities are invalid")
        published = [_timestamp(article["publish_at"]).astimezone(TZ) for article in omitted]
        if any(when.date() != day or when > cutoff for when in published):
            raise SourceQualityError("A later/future-session article cannot be attributed to this signal date")
        tickers = evidence["recorded_tickers"]
        if {row["ticker"] for row in tickers} != TICKERS or len(tickers) != len(TICKERS):
            raise SourceQualityError("The disclosure must identify all five retained ticker rows")
        by_ticker = {}
        for row in tickers:
            count = row["news_count"]
            if not isinstance(count, (int, float)) or count < 0 or count != int(count):
                raise SourceQualityError("Invalid retained article count")
            by_ticker[row["ticker"]] = {
                "saved_news_count": int(count),
                "saved_sentiment": row["saved_sentiment"],
                "saved_source_status": row["saved_source_status"],
                "coverage_interpretation": "observed_sample_only" if count else "absence_not_certified",
            }
        if not isinstance(evidence_sha256, str) or len(evidence_sha256) != 64:
            raise SourceQualityError("Missing retained evidence digest")
    except (KeyError, TypeError, IndexError) as exc:
        raise SourceQualityError("Source-quality disclosure evidence is incomplete") from exc
    return {
        "schema": SCHEMA,
        "data_date": day.isoformat(),
        "scope": "published_signal_source_disclosure",
        "status": "incomplete",
        "source_complete": False,
        "disclosed_at": evidence["disclosure_recorded_at"],
        "audit_observed_at": max(observations).isoformat(),
        "earliest_published_decision_at": evidence["earliest_published_decision_at"],
        "published_source_commit": evidence["source_commit"],
        "published_run_url": evidence["published_run_url"],
        "evidence_path": str(REPORTS / day.isoformat() / "metadata_evidence.json"),
        "evidence_sha256": evidence_sha256,
        "reason": "provider_per_page_smaller_than_requested_limit_false_completion",
        "requested_limit": first["query"]["limit"],
        "provider_per_page": per_page,
        "observed_total": total,
        "omitted_article_count": len(omitted),
        "omitted_publication_range": [min(published).isoformat(), max(published).isoformat()],
        "recorded_article_timing_checks_pass": evidence["recorded_article_timing_checks_pass"],
        "timing_evidence_sha256": evidence["timing_audit_sha256"],
        "by_ticker": by_ticker,
        "historical_pagination_without_page_evidence": "unverified",
        "historical_availability_certified": False,
        "canonical_data_modified_by_disclosure": False,
        "published_fills_use_previous_signal": evidence["published_fills_use_previous_signal"],
        "current_signal_has_no_fill": evidence["current_signal_has_no_fill"],
        "action": "preserve_published_values_and_disclose_source_completeness_gap",
        "retroactive_signal_or_score_repair": False,
    }


def summary_markdown(disclosure):
    """The correction is separate from immutable published daily reports."""
    day = disclosure["data_date"]
    rows = "\n".join(
        f"| {ticker} | {row['saved_news_count']} | {row['saved_sentiment']} | "
        f"{'僅已取得樣本，非完整來源' if row['saved_news_count'] else '無新聞尚未獲完整來源認證'} |"
        for ticker, row in disclosure["by_ticker"].items()
    )
    return (
        f"# {day} 已發布訊號：新聞來源完整性更正揭露\n\n"
        f"揭露時間：{disclosure['disclosed_at']}。獨立讀取時間：{disclosure['audit_observed_at']}。\n\n"
        "**來源不完整：不能宣稱當日新聞已完整掃描。** 原程式請求每頁50篇，供應商實際每頁30篇；"
        f"讀回共{disclosure['observed_total']}篇、兩頁，另{disclosure['omitted_article_count']}篇位於第二頁。"
        "該14篇均於當日13:30前發布，卻於原決策之後才由獨立稽核觀察；不能倒填取得時間、情緒或改寫已發訊號。\n\n"
        f"原最早決策：{disclosure['earliest_published_decision_at']}。已保存文章的取得／評分時點檢查通過，"
        "只證明實際記錄的樣本當時可用，不能證明沒有漏篇或新聞不存在。\n\n"
        "| 股票 | 原保存匹配篇數 | 原保存情緒 | 完整性解讀 |\n"
        "| --- | ---: | ---: | --- |\n" + rows + "\n\n"
        "所有已發布預測、情緒、來源快取、日報、模擬成交、凍結權重、模型卡及原來源綁定保持原值。"
        "當日模擬成交依12/3既有訊號；12/4新訊號沒有在同一收盤成交。"
        "沒有頁碼證據的舊期僅列為未驗證，不能據此推論每個舊日都漏頁。\n\n"
        f"[實際發布workflow]({disclosure['published_run_url']}) · "
        "[精簡側錄證據](metadata_evidence.json) · [可讀機器狀態](status.json)\n\n"
        f"來源 main：`{disclosure['published_source_commit']}`；精簡證據SHA-256：`{disclosure['evidence_sha256']}`。"
        "雜湊證明側錄檔完整性，並非供應商的歷史完整性保證。\n"
    )


def write_disclosure(root=ROOT, day="2026-12-04"):
    """Create only the two additive disclosure files; existing bytes must agree."""
    root = Path(root).resolve()
    target = root / REPORTS / _day(day).isoformat()
    if not target.resolve().is_relative_to(root):
        raise SourceQualityError("Disclosure path leaves the repository")
    evidence, digest = _read(target / "metadata_evidence.json")
    if evidence.get("data_date") != day:
        raise SourceQualityError("Evidence data date does not match its disclosure directory")
    disclosure = build_disclosure(evidence, digest)
    files = {
        "status.json": json.dumps(disclosure, ensure_ascii=False, indent=2) + "\n",
        "summary.md": summary_markdown(disclosure),
    }
    # Preflight both before writing either; a changed known incident must never be
    # silently 'repaired' or leave a half-updated disclosure pair.
    for name, text in files.items():
        path = target / name
        if path.is_symlink() or (path.exists() and path.read_text(encoding="utf-8") != text):
            raise SourceQualityError(f"Refusing to overwrite retained disclosure: {name}")
    for name, text in files.items():
        path = target / name
        if not path.exists():
            with path.open("x", encoding="utf-8") as handle:
                handle.write(text)
    return disclosure


def read_disclosure(root=ROOT, day="2026-12-04"):
    """Read-only validation used by the dashboard, including the evidence hash."""
    root = Path(root).resolve()
    folder = root / REPORTS / _day(day).isoformat()
    if not folder.resolve().is_relative_to(root):
        raise SourceQualityError("Disclosure path leaves the repository")
    status_path = folder / "status.json"
    if not status_path.exists():
        if (folder / "metadata_evidence.json").exists():
            raise SourceQualityError("Retained incident evidence is missing its disclosure")
        return None
    status, _ = _read(status_path)
    evidence, digest = _read(folder / "metadata_evidence.json")
    if evidence.get("data_date") != day or status != build_disclosure(evidence, digest):
        raise SourceQualityError("Retained source-quality disclosure differs from its evidence")
    summary = folder / "summary.md"
    if summary.is_symlink() or not summary.is_file() or summary.read_text(encoding="utf-8") != summary_markdown(status):
        raise SourceQualityError("Retained source-quality summary differs from its evidence")
    return status


def retained_previous_session(root, day):
    """Read-only UI calendar evidence from complete retained price cross-sections.

    Trading/acquisition callers continue to use the actual XTAI calendar. The
    presentation environment deliberately does not install its runtime.
    """
    import csv
    import math

    day = _day(str(day))
    path = Path(root) / "experiments/results/v2/v211/market/prices.csv"
    if path.is_symlink():
        raise SourceQualityError("Retained market calendar cannot be a symlink")
    observed = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = _day(row["Date"])
            if key >= day:
                continue
            cross = observed.setdefault(key, {})
            ticker = row["ticker"]
            close = float(row["Close"])
            if ticker in cross or not math.isfinite(close) or close <= 0:
                raise SourceQualityError("Invalid retained market calendar cross-section")
            cross[ticker] = close
    previous = max(observed, default=None)
    if previous is None or set(observed[previous]) != TICKERS | {"^TWII"}:
        raise SourceQualityError("No complete preceding retained market session")
    return previous.isoformat()


def session_source_quality(root, day, now=None, *, coverage_path=None, previous_session=None, feature_rows=None):
    """Read the incident overlay or the new acquisition proof; never fetch.

    Legacy completion markers remain unverified. From the explicit v2 source
    start onward, complete means that the saved page receipts pass validation.
    """
    root = Path(root)
    day = _day(str(day))
    disclosed = read_disclosure(root, day.isoformat())
    if disclosed is not None:
        return disclosed
    from scripts.news_pagination_contract import FIRST_SIGNAL_SESSION, validate_session_acquisition

    if day.isoformat() < FIRST_SIGNAL_SESSION:
        return {"data_date": day.isoformat(), "status": "unverified", "source_complete": None,
                "reason": "legacy_pagination_not_recertified"}
    calendar_scope = "actual_xtai_calendar" if previous_session is None else "retained_price_cross_sections"
    if previous_session is None:
        from datetime import timedelta
        from scripts.common import sessions

        previous = sessions(day - timedelta(days=90), day - timedelta(days=1))
        if not len(previous):
            raise SourceQualityError("No preceding XTAI session for acquisition evidence")
        previous_session = str(previous[-1].date())
    path = coverage_path or root / "experiments/results/v2/v211/market/news_scan_coverage.json"
    coverage = _read(Path(path))[0] if Path(path).exists() else {}
    if feature_rows is None:
        import csv
        sentiment = Path(path).parent / "sentiment.csv"
        if sentiment.is_symlink():
            raise SourceQualityError("Sentiment feature evidence cannot be a symlink")
        feature_rows = []
        if sentiment.exists():
            with sentiment.open(encoding="utf-8-sig", newline="") as stream:
                feature_rows = [row for row in csv.DictReader(stream) if row.get("Date") == day.isoformat()]
    proof = validate_session_acquisition(day.isoformat(), coverage, now or datetime.now(TZ),
                                         previous_session=previous_session, feature_rows=feature_rows)
    return {"data_date": day.isoformat(), "status": "complete" if proof["valid"] else "waiting",
            "source_complete": bool(proof["valid"]), "reason": proof.get("reason"),
            "calendar_validation_scope": calendar_scope,
            "acquisition_proof": proof}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-date", default="2026-12-04")
    parser.add_argument("--write", action="store_true", help="Create missing additive disclosure files only")
    args = parser.parse_args(argv)
    try:
        disclosure = (write_disclosure if args.write else read_disclosure)(args.root, args.data_date)
        if disclosure is None:
            raise SourceQualityError("No retained source-quality disclosure exists for this date")
    except SourceQualityError as exc:
        print(str(exc))
        return 1
    print(json.dumps({key: disclosure[key] for key in (
        "data_date", "status", "source_complete", "audit_observed_at", "omitted_article_count",
        "canonical_data_modified_by_disclosure")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
