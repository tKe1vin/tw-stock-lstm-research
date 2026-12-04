"""Read-only acquisition evidence checks using only the standard library.

The caller supplies the previous actual XTAI session. This module neither
downloads nor invents a trading calendar, and does not import a model runtime.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import parse_qs, urljoin, urlsplit
from zoneinfo import ZoneInfo

SOURCE_CONTRACT = "cnyes_tw_stock_pagination_v2"
FIRST_SIGNAL_SESSION = "2026-12-07"
SCORER_REVISION = "7c257c5cde3225d0789acfa8d67eb043289b0295"
MAX_PAGES = 40
API = "https://api.cnyes.com/media/api/v1/newslist/category/tw_stock"
TZ = ZoneInfo("Asia/Taipei")
ROOT = Path(__file__).resolve().parents[1]
TICKERS = {"2330.TW", "2317.TW", "2603.TW", "2002.TW", "2891.TW"}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def acquisition_contract():
    source = ROOT / "scripts/news_acquisition_v2.py"
    return {"source_contract": SOURCE_CONTRACT, "version": 2,
            "first_signal_session": FIRST_SIGNAL_SESSION,
            "acquisition_source": "scripts/news_acquisition_v2.py",
            "acquisition_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pagination_contract_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "frozen_inference_binding_changed": False,
            "scoring_source": "scripts/news_update.py",
            "model_id": "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
            "scorer_revision": SCORER_REVISION,
            "scoring_config": {"text_scope": "api_title_summary", "max_characters": 1600,
                               "max_tokens": 256, "formula": "P(positive)-P(negative)",
                               "round_decimals": 4}}


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"invalid pagination {name}")
    if isinstance(value, str) and not value.isdecimal():
        raise ValueError(f"invalid pagination {name}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"invalid pagination {name}")
    return result


def validate_next(value, expected_page, query):
    if not isinstance(value, str) or not value:
        raise ValueError("missing next_page_url before final page")
    target, allowed = urlsplit(urljoin(API, value)), urlsplit(API)
    if (target.scheme, target.netloc, target.path) != (allowed.scheme, allowed.netloc, allowed.path):
        raise ValueError("unreviewed pagination origin or path")
    if target.fragment:
        raise ValueError("pagination URL contains a fragment")
    params = parse_qs(target.query, keep_blank_values=True)
    if set(params) - set(query) or params.get("page") != [str(expected_page)]:
        raise ValueError("pagination changes the fixed query or next page")
    for key, values in params.items():
        if values != [str(expected_page if key == "page" else query[key])]:
            raise ValueError("pagination URL changes the fixed query")


def _day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _time(value):
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError("observation and decision times must be timezone-aware")
    return parsed


def feature_rows_sha256(rows):
    """Hash the five semantic rows; exact float hex avoids JSON float spelling.

    When checking a saved CSV, use round-trip float parsing. The hash is not a
    license to rewrite its existing bytes or re-score its source cache.
    """
    records = []
    for row in rows:
        score = float(row["Daily_Sentiment"])
        if not math.isfinite(score) or not -1 <= score <= 1:
            raise ValueError("nonfinite or out-of-range derived sentiment")
        latest = row.get("Latest_News_Timestamp")
        if latest is None or latest == "" or isinstance(latest, float) and math.isnan(latest):
            latest = None
        else:
            latest = str(latest)
        count_value = float(row["News_Count"])
        if (isinstance(row["News_Count"], bool) or not math.isfinite(count_value)
                or not count_value.is_integer() or count_value < 0):
            raise ValueError("invalid derived News_Count")
        count = int(count_value)
        records.append({"Date": _day(row["Date"]).isoformat(), "ticker": str(row["ticker"]),
                        "Daily_Sentiment": score.hex(), "News_Count": count,
                        "Latest_News_Timestamp": latest,
                        "Source_Status": str(row["Source_Status"]), "Scoring_Model": str(row["Scoring_Model"])})
    if (len(records) != 5 or {row["ticker"] for row in records} != TICKERS
            or len({row["Date"] for row in records}) != 1):
        raise ValueError("derived feature hash requires five unique stocks on one date")
    return json_hash(sorted(records, key=lambda row: row["ticker"]))


def validate_session_acquisition(day, coverage, decision_time, *, previous_session=None,
                                 require_materialization=True, feature_rows=None):
    """Validate the complete saved pages, source hashes and actual availability.

    Hashes certify consistency of locally observed evidence, not a provider
    promise of immutable historical data. A lone completion flag cannot pass.
    """
    try:
        day, decision = _day(day), _time(decision_time)
        if day.isoformat() < FIRST_SIGNAL_SESSION:
            return {"valid": False, "reason": "legacy_not_recertified", "source_contract": None}
        if previous_session is None:
            raise ValueError("previous actual XTAI session is required")
        if day > decision.astimezone(TZ).date():
            raise ValueError("signal session is later than the decision date")
        previous = _day(previous_session)
        if not previous < day:
            raise ValueError("previous XTAI session must precede the signal day")
        session = coverage.get("signal_sessions", {}).get(day.isoformat(), {})
        if (session.get("source_contract") != SOURCE_CONTRACT or session.get("source_contract_version") != 2
                or session.get("pagination_complete") is not True):
            raise ValueError("session lacks the new acquisition contract")
        scan_id = session.get("acquisition_scan_id")
        scan = coverage.get("acquisition_v2_scans", {}).get(scan_id, {})
        if scan.get("contract") != acquisition_contract():
            raise ValueError("acquisition code/scorer contract mismatch")
        days = scan.get("calendar_days")
        if not isinstance(days, dict) or json_hash(days) != scan_id:
            raise ValueError("scan evidence hash mismatch")
        available, completed = _time(session.get("available_at")), _time(session.get("completed_at"))
        if available != completed or available > decision:
            raise ValueError("scan is unavailable at the decision time")
        derived_hash = session.get("derived_feature_rows_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", str(derived_hash)):
            raise ValueError("scan lacks its expected derived feature hash")
        if feature_rows is not None and feature_rows_sha256(feature_rows) != derived_hash:
            raise ValueError("saved features do not match the original derived feature hash")
        start, end = _day(session.get("source_start")), _day(session.get("source_end"))
        if start != previous or end != day or start > end or (end - start).days > 366:
            raise ValueError("scan does not cover the previous-session news interval")
        expected_days = {(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)}
        if set(days) != expected_days:
            raise ValueError("source calendar-day coverage is incomplete")
        for key, evidence in days.items():
            if (evidence.get("source_contract") != SOURCE_CONTRACT or evidence.get("calendar_day") != key
                    or evidence.get("endpoint") != API or evidence.get("pagination_complete") is not True
                    or evidence.get("timestamp_kind") != "observed_completion"):
                raise ValueError("invalid source calendar-day contract")
            d = _day(key)
            first = datetime(d.year, d.month, d.day, tzinfo=TZ)
            fixed = {"limit": 50, "startAt": int(first.timestamp()),
                     "endAt": int((first + timedelta(days=1) - timedelta(seconds=1)).timestamp())}
            if evidence.get("fixed_query") != fixed:
                raise ValueError("source scan query changed")
            pages = evidence.get("pages")
            if not isinstance(pages, list) or not 1 <= len(pages) <= MAX_PAGES:
                raise ValueError("missing or excessive scan pages")
            metadata, ids, final_fetch = None, set(), None
            for number, page in enumerate(pages, 1):
                current = integer(page.get("current_page"), "current_page", 1)
                last = integer(page.get("last_page"), "last_page", 1)
                per_page = integer(page.get("per_page"), "per_page", 1)
                total = integer(page.get("total"), "total")
                if current != number or last != len(pages) or last != max(1, (total + per_page - 1) // per_page):
                    raise ValueError("missing or inconsistent saved page metadata")
                if metadata is not None and (last, per_page, total) != metadata:
                    raise ValueError("saved page totals changed")
                metadata = (last, per_page, total)
                query = {**fixed, "page": number}
                if page.get("query") != query:
                    raise ValueError("saved page query changed")
                if number < last:
                    validate_next(page.get("next_page_url"), number + 1, query)
                elif page.get("next_page_url") is not None:
                    raise ValueError("saved final page advertises another page")
                page_ids = page.get("article_ids")
                count = min(per_page, max(0, total - (number - 1) * per_page))
                if (not isinstance(page_ids, list) or len(page_ids) != count
                        or page.get("returned_count") != count
                        or any(not isinstance(value, str) or not value for value in page_ids)
                        or len(set(page_ids)) != count or ids.intersection(page_ids)
                        or page.get("article_ids_sha256") != json_hash(page_ids)):
                    raise ValueError("saved unique article count/hash mismatch")
                ids.update(page_ids)
                if not re.fullmatch(r"[0-9a-f]{64}", str(page.get("page_payload_sha256", ""))):
                    raise ValueError("missing observed page payload hash")
                fetched = _time(page.get("fetched_at"))
                if (fetched > available or fetched.astimezone(TZ).date() < d
                        or (final_fetch is not None and fetched < final_fetch)):
                    raise ValueError("invalid page observation times")
                final_fetch = fetched
            if (_time(evidence.get("completed_at")) != final_fetch
                    or evidence.get("articles") != len(ids) or len(ids) != metadata[2]):
                raise ValueError("saved day completion does not match complete pages")
        effective_available = available
        if require_materialization:
            materialized = coverage.get("acquisition_v2_feature_materializations", {}).get(day.isoformat(), {})
            if (materialized.get("acquisition_scan_id") != scan_id
                    or materialized.get("derived_feature_rows_sha256") != derived_hash
                    or materialized.get("timestamp_kind") != "observed_completion"):
                raise ValueError("derived features lack their matching materialization evidence")
            materialized_at = _time(materialized.get("materialized_at"))
            if materialized_at < available or materialized_at > decision:
                raise ValueError("features were not materialized at the decision time")
            effective_available = max(available, materialized_at)
        return {"valid": True, "reason": "validated_complete_pagination",
                "source_contract": SOURCE_CONTRACT, "acquisition_scan_id": scan_id,
                "source_available_at": session["available_at"],
                "available_at": effective_available.isoformat(),
                "derived_feature_rows_sha256": derived_hash}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError) as exc:
        return {"valid": False, "reason": str(exc), "source_contract": SOURCE_CONTRACT}
