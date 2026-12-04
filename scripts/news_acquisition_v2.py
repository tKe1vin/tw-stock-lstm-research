"""Versioned, metadata-verified CNYES acquisition for new unpublished sessions.

This is an acquisition contract, not a replacement frozen inference binding.
The legacy scorer, publication-to-session mapping and feature mean are reused
unchanged. Existing sentiment sessions and cache rows are never rewritten.
"""
from __future__ import annotations

import html
import math
import time
from datetime import datetime, timedelta
from urllib.parse import urlsplit

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from experiments.v2 import v211_market as market
from scripts import news_update as legacy
from scripts.common import TZ

from scripts.news_pagination_contract import (
    FIRST_SIGNAL_SESSION, MAX_PAGES, SCORER_REVISION, SOURCE_CONTRACT,
    acquisition_contract, feature_rows_sha256, integer as _integer, validate_next as _validate_next,
    validate_session_acquisition as _validate_saved_acquisition,
)


def fetch_day_v2(day, session=None, *, clock=None, evidence=None):
    """Fetch a whole fixed calendar day, or raise without certifying coverage.

    ``evidence`` is filled only after all provider pages and totals validate.
    ``next_page_url`` is validated, never followed; every request is constructed
    from the same allowlisted endpoint and fixed start/end timestamps.
    """
    d = pd.Timestamp(day).date()
    start = datetime(d.year, d.month, d.day, tzinfo=TZ)
    end = start + timedelta(days=1) - timedelta(seconds=1)
    fixed = {"limit": 50, "startAt": int(start.timestamp()), "endAt": int(end.timestamp())}
    owned_session = session is None
    http = session or requests.Session()
    if owned_session:
        retries = Retry(total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                        allowed_methods=["GET"])
        http.mount("https://", HTTPAdapter(max_retries=retries))
    articles, pages, seen_ids = [], [], set()
    expected_metadata = None
    try:
        for page in range(1, MAX_PAGES + 1):
            query = {**fixed, "page": page}
            res = http.get(legacy.API, params=query,
                           headers={"User-Agent": "Mozilla/5.0 (compatible; university research project)"},
                           timeout=(10, 40), allow_redirects=False)
            if 300 <= getattr(res, "status_code", 200) < 400:
                raise ValueError("unreviewed news redirect")
            origin, allowed = urlsplit(getattr(res, "url", legacy.API)), urlsplit(legacy.API)
            if (origin.scheme, origin.netloc, origin.path) != (allowed.scheme, allowed.netloc, allowed.path):
                raise ValueError("unreviewed news response origin or path")
            res.raise_for_status()
            payload = res.json()
            fetched_at = legacy.observation_time(clock)
            if pd.Timestamp(fetched_at).date() < d:
                raise ValueError("cannot certify a future calendar-day scan")
            if isinstance(payload, dict) and payload.get("statusCode", 200) != 200:
                raise ValueError("news provider reports a failed response")
            obj = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(obj, dict) or not isinstance(obj.get("data"), list):
                raise ValueError("news response requires items.data and pagination metadata")
            data = obj["data"]
            current = _integer(obj.get("current_page"), "current_page", 1)
            last = _integer(obj.get("last_page"), "last_page", 1)
            per_page = _integer(obj.get("per_page"), "per_page", 1)
            total = _integer(obj.get("total"), "total")
            if current != page or last != max(1, math.ceil(total / per_page)):
                raise ValueError("inconsistent current/last page metadata")
            metadata = (last, per_page, total)
            if expected_metadata is not None and metadata != expected_metadata:
                raise ValueError("pagination metadata changed during the scan")
            expected_metadata = metadata
            if last > MAX_PAGES:
                raise RuntimeError("news scan exceeds the reviewed page cap")
            expected_count = min(per_page, max(0, total - (page - 1) * per_page))
            if len(data) != expected_count:
                raise ValueError("page length does not match provider total/per_page")
            if page < last:
                _validate_next(obj.get("next_page_url"), page + 1, query)
            elif obj.get("next_page_url") is not None:
                raise ValueError("final page still advertises a next page")
            page_ids = []
            for item in data:
                if not isinstance(item, dict):
                    raise ValueError("news article is not an object")
                stamp, article_id = item.get("publishAt"), item.get("newsId", item.get("id"))
                if stamp is None or article_id is None or str(article_id) == "":
                    raise ValueError("news lacks publication time or article ID")
                article_id = str(article_id)
                if article_id in seen_ids:
                    raise ValueError("duplicate article ID across news pages")
                published = datetime.fromtimestamp(_integer(stamp, "publishAt"), TZ)
                if published.date() != d or pd.Timestamp(published) > pd.Timestamp(fetched_at):
                    raise ValueError("article is outside the fixed day or observed in the future")
                seen_ids.add(article_id)
                page_ids.append(article_id)
                revision = next((item[key] for key in ("updatedAt", "updateAt", "modifiedAt", "revision")
                                 if item.get(key) is not None), None)
                raw_hash = legacy._json_hash(item)
                articles.append({"news_id": article_id, "publish_time": published.isoformat(),
                                 "title": str(item.get("title") or ""),
                                 "summary": html.unescape(str(item.get("summary") or "")),
                                 "first_seen_at": fetched_at, "fetched_at": fetched_at,
                                 "raw_payload_sha256": raw_hash,
                                 "source_revision": str(revision) if revision is not None else "sha256:" + raw_hash,
                                 "source_revision_kind": "provider_revision" if revision is not None else "observed_payload_hash"})
            pages.append({"current_page": current, "last_page": last, "per_page": per_page,
                          "total": total, "returned_count": len(data), "fetched_at": fetched_at,
                          "next_page_url": obj.get("next_page_url"), "query": query,
                          "page_payload_sha256": legacy._json_hash(payload),
                          "article_ids": page_ids,
                          "article_ids_sha256": legacy._json_hash(page_ids)})
            if page == last:
                if len(seen_ids) != total:
                    raise ValueError("scan does not contain the advertised unique total")
                if evidence is not None:
                    evidence.update({"source_contract": SOURCE_CONTRACT, "calendar_day": str(d),
                                     "endpoint": legacy.API, "fixed_query": fixed,
                                     "articles": len(articles), "pages": pages,
                                     "completed_at": fetched_at, "timestamp_kind": "observed_completion",
                                     "pagination_complete": True})
                return articles
            time.sleep(.15)
    finally:
        if owned_session:
            http.close()
    raise RuntimeError("news scan did not reach its validated final page")


def validate_session_acquisition(day, coverage, decision_time, *, require_materialization=True,
                                 feature_rows=None):
    """Use the actual XTAI previous session with the read-only proof validator."""
    day = pd.Timestamp(day).normalize()
    previous = market.sessions(day - pd.Timedelta(days=90), day - pd.Timedelta(days=1))
    return _validate_saved_acquisition(
        day, coverage, decision_time,
        previous_session=previous[-1] if len(previous) else None,
        require_materialization=require_materialization, feature_rows=feature_rows,
    )


def _session_rows(frame, day):
    return frame.loc[pd.to_datetime(frame.Date).dt.normalize().eq(pd.Timestamp(day).normalize())]


def _validate_cached_scores(part, available_at):
    if len(part) and (not bool((part.provenance_status == "observed_at_recorded_time").all())
                      or not bool((part.scoring_provenance_status == "resolved_checkpoint_recorded").all())
                      or not bool((part.model_revision == SCORER_REVISION).all())
                      or not bool((part.tokenizer_revision == SCORER_REVISION).all())
                      or any(pd.isna(value) or value.tzinfo is None or value > pd.Timestamp(available_at)
                             for value in (pd.Timestamp(value) for value in part.available_at))):
        raise RuntimeError("new session contains unverified, changed-checkpoint or unavailable cached scores; refusing recertification")


def _finish_materialization(day, built, coverage, report, *, clock=None, recovered=False):
    """Finish only a current, unpublished, receipt-bound materialization.

    This handles a kill after the source receipt, or after the feature append
    but before its completion marker. It never rewrites a score or feature row.
    """
    day = pd.Timestamp(day).normalize()
    key = str(day.date())
    if day in market.locked_signal_dates():
        raise RuntimeError("refusing materialization recovery for a published signal")
    session = coverage.get("signal_sessions", {}).get(key, {})
    wanted = session.get("derived_feature_rows_sha256")
    if feature_rows_sha256(built.to_dict("records")) != wanted:
        raise RuntimeError("cached rows cannot reproduce the original derived feature hash")
    current = pd.read_csv(market.SENTIMENT, float_precision="round_trip")
    actual = _session_rows(current, day)
    if len(actual) and (not market.sentiment_day_ready(current, day)
                        or feature_rows_sha256(actual.to_dict("records")) != wanted):
        raise RuntimeError("saved feature rows are partial or differ from their receipt; refusing replacement")
    markers = coverage.setdefault("acquisition_v2_feature_materializations", {})
    if key in markers:
        # An existing marker is immutable; neither a bad clock nor another hash
        # can be repaired by replacing it with today's observation.
        verified = validate_session_acquisition(day, coverage, legacy.observation_time(clock),
                                                feature_rows=actual.to_dict("records"))
        if not len(actual) or not verified["valid"]:
            raise RuntimeError("existing materialization evidence is inconsistent; refusing replacement")
        return
    latest = market._read_json(market.SCAN_COVERAGE)
    if latest.get("signal_sessions", {}).get(key) != session:
        raise RuntimeError("source receipt changed during materialization")
    if day in market.locked_signal_dates():
        raise RuntimeError("signal became published during materialization")
    appended = not len(actual)
    if appended:
        market._append_csv(market.SENTIMENT, built)
    actual = _session_rows(pd.read_csv(market.SENTIMENT, float_precision="round_trip"), day)
    if feature_rows_sha256(actual.to_dict("records")) != wanted:
        raise RuntimeError("materialized rows differ from their receipt")
    materialized_at = legacy.observation_time(clock)
    markers[key] = {"acquisition_scan_id": session["acquisition_scan_id"],
                    "derived_feature_rows_sha256": wanted, "materialized_at": materialized_at,
                    "timestamp_kind": "observed_completion", "recovered": bool(recovered)}
    validation = validate_session_acquisition(day, coverage, materialized_at,
                                               feature_rows=actual.to_dict("records"))
    if not validation["valid"]:
        raise RuntimeError("feature completion failed validation: " + validation["reason"])
    market._write_json(market.SCAN_COVERAGE, coverage)
    market._append_audit({"record_type": "sentiment_feature_materialization", "signal_session": key,
                          **markers[key], "source_available_at": session["available_at"]})
    report.update(news_feature_materialized_at=materialized_at,
                  news_feature_materialization_recovered=bool(recovered),
                  appended_sentiment_dates=[key] if appended else [])


def _recover_materialization(day, coverage, report, *, clock=None):
    key = str(pd.Timestamp(day).date())
    observed = legacy.observation_time(clock)
    validation = validate_session_acquisition(day, coverage, observed, require_materialization=False)
    if not validation["valid"]:
        raise RuntimeError("cannot recover unverified source receipt: " + validation["reason"])
    cache = legacy.load_news_cache(market.CACHE)
    if len(cache):
        # Initial feature construction uses this same deterministic order.
        # Reusing CSV append order can change a floating mean's last bit.
        cache = cache.drop_duplicates(["news_id", "ticker"]).sort_values(["Date", "ticker", "news_id"])
    part = cache.loc[cache.Date.astype(str).eq(key)] if len(cache) else cache
    _validate_cached_scores(part, coverage["signal_sessions"][key]["available_at"])
    built = market.rows_for_sessions(cache, [pd.Timestamp(day)])
    _finish_materialization(day, built, coverage, report, clock=clock, recovered=True)
    report.update(sentiment_ready=True, sentiment_through=key,
                  sentiment_sha256=market.sha256(market.SENTIMENT),
                  news_acquisition_contract=SOURCE_CONTRACT)


def inspect_market_v2(now=None):
    """Retain frozen market checks and additionally require new-page evidence."""
    now = now or datetime.now(TZ)
    report = market.inspect_market(now)
    day = pd.Timestamp(report["completed_session"])
    report["news_acquisition_implementation"] = acquisition_contract()
    if day < pd.Timestamp(FIRST_SIGNAL_SESSION):
        report.update(news_acquisition_contract="preserved_existing_source_not_recertified",
                      source_completeness="legacy_not_recertified")
        return report
    if report.get("gate") == "integrity_error":
        report.update(source_completeness="unverified", news_pagination_complete=False)
        return report
    frame = pd.read_csv(market.SENTIMENT, float_precision="round_trip")
    validation = validate_session_acquisition(day, market._read_json(market.SCAN_COVERAGE), now,
                                              feature_rows=_session_rows(frame, day).to_dict("records"))
    report["news_acquisition_validation"] = validation
    report["news_acquisition_contract"] = SOURCE_CONTRACT
    if validation["valid"]:
        report.update(source_completeness="validated_complete_pagination", news_pagination_complete=True,
                      news_available_at=validation["available_at"])
    else:
        report.update(sentiment_ready=False, ready_to_predict=False, news_pagination_complete=False,
                      source_completeness="unverified", gate="news_pagination_unverified")
        report["error"] = " | ".join(filter(None, (report.get("error"), validation["reason"])))
    return report


def extend_sentiment_v2(as_of, now, report, *, clock=None):
    """Append new session means; never recertify or alter saved old sessions."""
    manifest = market._read_json(market.MANIFEST)
    existing = pd.read_csv(market.SENTIMENT)
    existing["Date"] = pd.to_datetime(existing["Date"]).dt.normalize()
    as_of = pd.Timestamp(as_of).normalize()
    seed_end = pd.Timestamp(manifest["sentiment_seed_through"]).normalize()
    locked = market.locked_signal_dates()
    existing_dates = set(existing.Date)
    missing = []
    for day in market.sessions(seed_end + pd.Timedelta(days=1), as_of):
        day = pd.Timestamp(day).normalize()
        if day in existing_dates or day in locked:
            if not market.sentiment_day_ready(existing, day):
                raise RuntimeError(f"{day.date()} has saved/locked incomplete sentiment; refusing replacement")
            continue
        if day < pd.Timestamp(FIRST_SIGNAL_SESSION):
            raise RuntimeError(f"{day.date()} precedes acquisition v2 activation; refusing historical backfill")
        if day < as_of:
            raise RuntimeError(f"{day.date()} was never observed before the newer completed session; refusing historical news backfill")
        missing.append(day)
    report.update(sentiment_through=str(existing.Date.max().date()),
                  sentiment_sha256=market.sha256(market.SENTIMENT), appended_sentiment_dates=[])
    saved_coverage = market._read_json(market.SCAN_COVERAGE)
    saved_session = saved_coverage.get("signal_sessions", {}).get(str(as_of.date()), {})
    if (as_of >= pd.Timestamp(FIRST_SIGNAL_SESSION)
            and saved_session.get("source_contract") == SOURCE_CONTRACT
            and (missing or str(as_of.date()) not in saved_coverage.get("acquisition_v2_feature_materializations", {}))):
        _recover_materialization(as_of, saved_coverage, report, clock=clock)
        return
    if not missing:
        report["sentiment_ready"] = market.sentiment_day_ready(existing, as_of)
        if not report["sentiment_ready"]:
            raise RuntimeError(f"{as_of.date()} sentiment is unavailable")
        saved = market._read_json(market.SCAN_COVERAGE).get("signal_sessions", {}).get(str(as_of.date()), {})
        report["news_acquisition_contract"] = (SOURCE_CONTRACT if saved.get("source_contract") == SOURCE_CONTRACT
                                                else "preserved_existing_source_not_recertified")
        return
    previous = market.sessions(missing[0] - pd.Timedelta(days=90), missing[0] - pd.Timedelta(days=1))
    if not len(previous):
        raise RuntimeError("no previous XTAI session for the source interval")
    start = pd.Timestamp(previous[-1]).normalize()
    scanned, coverage = [], {}
    for date in pd.date_range(start, as_of, freq="D"):
        day_evidence = {}
        entries = fetch_day_v2(date, clock=clock, evidence=day_evidence)
        if not day_evidence.get("pagination_complete") or day_evidence.get("source_contract") != SOURCE_CONTRACT:
            raise RuntimeError("news day lacks complete acquisition v2 pagination evidence")
        fetched_at = legacy.observation_time(clock)
        scanned.extend({**entry, **legacy.article_provenance(entry, fetched_at)} for entry in entries)
        coverage[str(date.date())] = day_evidence
        print(f"[ACQUISITION_V2][NEWS] {date.date()}: {len(entries)} articles, complete pagination", flush=True)
    old = legacy.load_news_cache(market.CACHE)
    already = set(zip(old.news_id.astype(str), old.ticker.astype(str))) if len(old) else set()
    new, observations = [], []
    eligible = set(missing)
    skipped_previous, deferred_future = 0, 0
    for article in scanned:
        signal = legacy.to_signal_date(article["publish_time"])
        if signal not in eligible:
            if signal <= as_of:
                skipped_previous += 1
            else:
                deferred_future += 1
            continue
        content = article["title"] + " " + article["summary"]
        for ticker in market.TICKERS:
            key = (article["news_id"], ticker)
            if not legacy.matches(content, ticker) or key in already:
                continue
            evidence = {field: article.get(field) for field in legacy.PROVENANCE_FIELDS
                        if field not in ("available_at", "cache_row_hash", "provenance_status")}
            observations.append({"record_type": "article_observation", "news_id": article["news_id"],
                                 "ticker": ticker, "Date": str(signal.date()),
                                 "publish_time": article["publish_time"], **evidence})
            new.append({"news_id": article["news_id"], "ticker": ticker,
                        "publish_time": article["publish_time"], "Date": str(signal.date()),
                        "text": content, **evidence})
            already.add(key)
    if new:
        scorer = legacy.SentimentScorer(revision=SCORER_REVISION)
        scoring = legacy.scorer_provenance(scorer)
        if (scoring.get("scoring_provenance_status") != "resolved_checkpoint_recorded"
                or scoring.get("model_revision") != SCORER_REVISION):
            raise RuntimeError("acquisition v2 requires the unchanged recorded scorer checkpoint")
        scores = {}
        for row in new:
            if row["news_id"] not in scores:
                scores[row["news_id"]] = scorer.score(row["text"][:1600])
            row.update(Daily_Sentiment=scores[row["news_id"]], Model_ID=legacy.MODEL_ID, **scoring)
            del row["text"]
            row["available_at"] = legacy.observation_time(clock)
            row["cache_row_hash"] = legacy.cache_row_hash(row)
            row["provenance_status"] = "observed_at_recorded_time"
            observations.append({"record_type": "scored_cache_row", **row})
        new_frame = pd.DataFrame(new)
        old = pd.concat([old, new_frame], ignore_index=True) if len(old) else new_frame.copy()
    if len(old):
        old = old.drop_duplicates(["news_id", "ticker"]).sort_values(["Date", "ticker", "news_id"])
    built = market.rows_for_sessions(old, missing)
    if any(not market.sentiment_day_ready(built, day) for day in missing):
        raise RuntimeError("new sentiment is incomplete; refusing append")
    # Recheck just before writes: a published/saved date must not be changed.
    current = pd.read_csv(market.SENTIMENT)
    current_dates = set(pd.to_datetime(current.Date).dt.normalize())
    if eligible & (current_dates | market.locked_signal_dates()):
        raise RuntimeError("new sentiment session became saved/locked during acquisition")
    scan_state = market._read_json(market.SCAN_COVERAGE)
    completed_at = legacy.observation_time(clock)
    provenance_file = legacy.provenance_path(market.CACHE)
    scan_id = legacy._json_hash(coverage)
    prior_scans = scan_state.setdefault("acquisition_v2_scans", {})
    prior_scans.setdefault(scan_id, {"contract": acquisition_contract(), "calendar_days": coverage,
                                   "skipped_previous_session_articles": skipped_previous,
                                   "deferred_future_session_articles": deferred_future})
    saved_sessions = scan_state.setdefault("signal_sessions", {})
    for day in missing:
        key = str(day.date())
        if key in saved_sessions:
            raise RuntimeError("session already has source evidence; refusing to replace it")
        part = old[old.Date.astype(str) == key] if len(old) else old
        verified = not len(part) or bool((part.provenance_status == "observed_at_recorded_time").all())
        scored = not len(part) or bool((part.scoring_provenance_status == "resolved_checkpoint_recorded").all())
        _validate_cached_scores(part, completed_at)
        timely = pd.Timestamp(completed_at).date() <= day.date()
        saved_sessions[key] = {"source_contract": SOURCE_CONTRACT, "source_contract_version": 2,
                               "acquisition_scan_id": scan_id, "pagination_complete": True,
                               "source_start": str(start.date()), "source_end": str(as_of.date()),
                               "completed_at": completed_at, "available_at": completed_at,
                               "timestamp_kind": "observed_completion",
                               "provenance_status": "observed_at_recorded_time" if verified and timely else "retrospective_unverified",
                               "scoring_provenance_status": ("resolved_checkpoint_recorded" if len(part) and scored
                                                             else "not_applicable_no_articles" if not len(part)
                                                             else "checkpoint_unverified_legacy_or_custom_scorer"),
                               "news_provenance_path": str(provenance_file),
                               "derived_feature_rows_sha256": feature_rows_sha256(_session_rows(built, day).to_dict("records")),
                               "unverified_article_rows": int((part.provenance_status != "observed_at_recorded_time").sum()) if len(part) else 0}
    validation = validate_session_acquisition(as_of, scan_state, completed_at, require_materialization=False)
    if not validation["valid"]:
        raise RuntimeError("new scan failed saved-evidence validation: " + validation["reason"])
    market.assert_v211(provenance_file)
    legacy.append_provenance(market.CACHE, observations)
    if new:
        legacy.append_news_cache(market.CACHE, new_frame)
    market._write_json(market.SCAN_COVERAGE, scan_state)
    _finish_materialization(as_of, built, scan_state, report, clock=clock)
    evidence = saved_sessions[str(as_of.date())]
    report.update(sentiment_ready=True, sentiment_through=str(as_of.date()),
                  sentiment_sha256=market.sha256(market.SENTIMENT),
                  appended_sentiment_dates=[str(day.date()) for day in missing],
                  sentiment_fetched_at=completed_at, news_acquisition_contract=SOURCE_CONTRACT,
                  news_acquisition_scan_id=scan_id, news_pagination_complete=True,
                  news_provenance_status=evidence["provenance_status"],
                  news_scoring_provenance_status=evidence["scoring_provenance_status"],
                  news_provenance_path=str(provenance_file), new_articles=len(new),
                  skipped_previous_session_articles=skipped_previous,
                  deferred_future_session_articles=deferred_future,
                  news_source_start=str(start.date()), news_source_end=str(as_of.date()))


def update_market_v2(now=None, *, clock=None):
    """Keep the frozen market guards/price updater, use new acquisition only."""
    now = now or datetime.now(TZ)
    report = market._market_report(now)
    report["news_acquisition_implementation"] = acquisition_contract()
    completed = pd.Timestamp(report["completed_session"])
    try:
        manifest = market.seed_market()
        market.assert_history_intact(manifest)
        fetch_errors = {}
        for name, extend in (("price", market.extend_prices), ("sentiment", extend_sentiment_v2)):
            try:
                extend(completed, now, report, clock=clock)
            except Exception as exc:
                fetch_errors[name] = f"{type(exc).__name__}: {exc}"
        completed_at = legacy.observation_time(clock)
        saved = inspect_market_v2(pd.Timestamp(completed_at).to_pydatetime())
        appended = {key: report.get(key, []) for key in ("appended_price_dates", "appended_sentiment_dates")}
        report.update(saved)
        report.update(appended)
        report.update(run_started_at=now.astimezone(TZ).isoformat(), completed_at=completed_at)
        for name, error in fetch_errors.items():
            report[f"{name}_fetch_error"] = error
        if fetch_errors:
            errors = [f"{name}: {error}" for name, error in fetch_errors.items()]
            if saved.get("error"):
                errors.append(saved["error"])
            report["error"] = " | ".join(errors)
            report["used_existing_current_data"] = bool(saved["ready_to_predict"])
        if report["ready_to_predict"]:
            verified_new_source = (report.get("news_acquisition_contract") == SOURCE_CONTRACT
                                   and report.get("news_acquisition_validation", {}).get("valid") is True)
            # A prior worker can stop after writing all rows/markers but before
            # _remember. No new append is needed on recovery, yet the first
            # observed complete market still needs an actual ready timestamp.
            if not report.get("fetched_at") and (any(appended.values()) or verified_new_source):
                report.update(fetched_at=completed_at, fetched_at_kind="observed_completion")
            market._remember(completed, report)
    except Exception as exc:
        report.update(prices_ready=False, sentiment_ready=False, ready_to_predict=False,
                      gate="integrity_error", error=f"{type(exc).__name__}: {exc}")
    market._append_audit(report)
    return report
