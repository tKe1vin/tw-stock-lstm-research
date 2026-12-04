"""Pagination proofs and append-only news acquisition for unpublished sessions."""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import requests

from scripts import news_acquisition_v2 as news
from scripts import news_pagination_contract as contract
from scripts import news_update as legacy
from experiments.v2 import v211_market as market

NOW = datetime.fromisoformat("2026-12-07T17:37:00+08:00")


class Response:
    status_code = 200
    url = legacy.API

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class Http:
    def __init__(self, payloads):
        self.payloads = iter(payloads)
        self.queries = []

    def get(self, endpoint, **kwargs):
        assert endpoint == legacy.API and kwargs["allow_redirects"] is False
        self.queries.append(kwargs["params"])
        value = next(self.payloads)
        if isinstance(value, Exception):
            raise value
        return Response(value)


def article(article_id, day="2026-12-07", hour=10, title="台積電"):
    return {"newsId": str(article_id), "publishAt": int(datetime.fromisoformat(
        f"{day}T{hour:02}:00:00+08:00").timestamp()), "title": title, "summary": "公司營運消息"}


def page(items, *, current=1, total=None, per_page=30, last=None, next_url=None):
    total = len(items) if total is None else total
    last = max(1, (total + per_page - 1) // per_page) if last is None else last
    if next_url is None and current < last:
        next_url = f"/media/api/v1/newslist/category/tw_stock?page={current + 1}"
    return {"statusCode": 200, "items": {"data": items, "current_page": current,
            "last_page": last, "total": total, "per_page": per_page, "next_page_url": next_url}}


def payload44():
    return [page([article(i) for i in range(30)], total=44),
            page([article(i) for i in range(30, 44)], current=2, total=44)]


def fetch(payloads, day="2026-12-07", evidence=None):
    http = Http(payloads)
    return news.fetch_day_v2(day, http, clock=lambda: NOW, evidence=evidence), http


def test_provider_per_page_thirty_requires_second_page_despite_requested_fifty():
    evidence = {}
    rows, http = fetch(payload44(), evidence=evidence)
    assert len(rows) == 44 and len({row["news_id"] for row in rows}) == 44
    assert [q["page"] for q in http.queries] == [1, 2]
    assert all(q["limit"] == 50 for q in http.queries)
    assert http.queries[0]["startAt"] == http.queries[1]["startAt"]
    assert evidence["pagination_complete"] and [p["returned_count"] for p in evidence["pages"]] == [30, 14]
    assert evidence["pages"][1]["article_ids"] == [str(i) for i in range(30, 44)]


@pytest.mark.parametrize("mutation", [
    "page2_failure", "page2_duplicate", "changed_total", "repeated_page", "missing_metadata",
    "page_cap", "wrong_origin", "wrong_next_page", "changed_query", "final_next", "incomplete_page",
])
def test_invalid_pagination_never_certifies_partial_scan(mutation):
    values = payload44()
    if mutation == "page2_failure":
        values[1] = requests.Timeout("page2 unavailable")
    elif mutation == "page2_duplicate":
        values[1]["items"]["data"][0] = article(0)
    elif mutation == "changed_total":
        values[1]["items"]["total"] = 45
    elif mutation == "repeated_page":
        values[1]["items"]["current_page"] = 1
    elif mutation == "missing_metadata":
        del values[0]["items"]["per_page"]
    elif mutation == "page_cap":
        values[0]["items"].update(total=1230, last_page=41)
    elif mutation == "wrong_origin":
        values[0]["items"]["next_page_url"] = "https://other.example/tw_stock?page=2"
    elif mutation == "wrong_next_page":
        values[0]["items"]["next_page_url"] = "/media/api/v1/newslist/category/tw_stock?page=1"
    elif mutation == "changed_query":
        values[0]["items"]["next_page_url"] += "&startAt=1"
    elif mutation == "final_next":
        values[1]["items"]["next_page_url"] = "/media/api/v1/newslist/category/tw_stock?page=3"
    else:
        values[1]["items"]["data"].pop()
    evidence = {}
    with pytest.raises((ValueError, RuntimeError, requests.RequestException)):
        fetch(values, evidence=evidence)
    assert evidence == {}


def test_zero_news_needs_explicit_complete_metadata_and_future_empty_scan_is_rejected():
    evidence = {}
    rows, _ = fetch([page([])], evidence=evidence)
    assert rows == [] and evidence["articles"] == 0 and evidence["pagination_complete"]
    with pytest.raises(ValueError, match="future calendar"):
        fetch([page([])], day="2026-12-08", evidence={})


@pytest.mark.parametrize("item", [article("future", hour=18), article("wrong_day", day="2026-12-04")])
def test_article_dates_must_be_in_query_day_and_available_at_observation(item):
    with pytest.raises(ValueError, match="outside.*day|future"):
        fetch([page([item])], evidence={})


def valid_coverage():
    days = {}
    for d in pd.date_range("2026-12-04", "2026-12-07"):
        key, evidence = str(d.date()), {}
        fetch(payload44() if key == "2026-12-07" else [page([])], day=key, evidence=evidence)
        days[key] = evidence
    digest = contract.json_hash(days)
    feature_hash = contract.feature_rows_sha256([{
        "Date": "2026-12-07", "ticker": ticker, "Daily_Sentiment": 0., "News_Count": 0,
        "Latest_News_Timestamp": "", "Source_Status": "verified_no_matching_article", "Scoring_Model": "neutral_no_news",
    } for ticker in market.TICKERS])
    return {"signal_sessions": {"2026-12-07": {
        "source_contract": news.SOURCE_CONTRACT, "source_contract_version": 2,
        "acquisition_scan_id": digest, "pagination_complete": True,
        "source_start": "2026-12-04", "source_end": "2026-12-07",
        "completed_at": NOW.isoformat(), "available_at": NOW.isoformat(),
        "derived_feature_rows_sha256": feature_hash,
    }}, "acquisition_v2_scans": {digest: {"contract": news.acquisition_contract(), "calendar_days": days}},
        "acquisition_v2_feature_materializations": {"2026-12-07": {
            "acquisition_scan_id": digest, "derived_feature_rows_sha256": feature_hash,
            "materialized_at": NOW.isoformat(), "timestamp_kind": "observed_completion"}}}


def validate(coverage, decision=NOW):
    return contract.validate_session_acquisition("2026-12-07", coverage, decision,
                                                  previous_session="2026-12-04")


def test_saved_proof_requires_pages_hashes_contract_and_actual_availability():
    complete = valid_coverage()
    assert validate(complete)["valid"]
    assert not validate(complete, datetime.fromisoformat("2026-12-07T17:36:59+08:00"))["valid"]
    for mutation in ("missing_page", "bad_hash", "wrong_source", "future_interval", "duplicate_ids"):
        changed = deepcopy(complete)
        session = changed["signal_sessions"]["2026-12-07"]
        scan = changed["acquisition_v2_scans"][session["acquisition_scan_id"]]
        if mutation == "missing_page":
            scan["calendar_days"]["2026-12-07"]["pages"] = []
        elif mutation == "bad_hash":
            session["acquisition_scan_id"] = "0" * 64
        elif mutation == "wrong_source":
            scan["contract"]["acquisition_source_sha256"] = "0" * 64
        elif mutation == "duplicate_ids":
            page2 = scan["calendar_days"]["2026-12-07"]["pages"][1]
            page2["article_ids"][0] = "0"
            page2["article_ids_sha256"] = contract.json_hash(page2["article_ids"])
        else:
            session["source_end"] = "2026-12-08"
        if mutation in ("missing_page", "duplicate_ids"):
            previous_digest = session["acquisition_scan_id"]
            session["acquisition_scan_id"] = contract.json_hash(scan["calendar_days"])
            changed["acquisition_v2_scans"][session["acquisition_scan_id"]] = changed["acquisition_v2_scans"].pop(previous_digest)
        assert not validate(changed)["valid"], mutation
    assert not contract.validate_session_acquisition("2026-12-07", complete, NOW)["valid"]
    assert contract.validate_session_acquisition("2026-12-04", {}, NOW)["reason"] == "legacy_not_recertified"


def test_rehashed_false_future_calendar_evidence_is_still_rejected():
    coverage = valid_coverage()
    session = coverage["signal_sessions"]["2026-12-07"]
    scan = coverage["acquisition_v2_scans"].pop(session["acquisition_scan_id"])
    evidence = scan["calendar_days"]["2026-12-07"]
    evidence["completed_at"] = "2026-12-06T17:37:00+08:00"
    evidence["pages"][0]["fetched_at"] = evidence["completed_at"]
    digest = contract.json_hash(scan["calendar_days"])
    session["acquisition_scan_id"] = digest
    coverage["acquisition_v2_scans"][digest] = scan
    assert not validate(coverage)["valid"]


def test_saved_validator_imports_no_network_data_or_model_runtime():
    code = "import sys; import scripts.news_pagination_contract; assert not any(n in sys.modules for n in ['requests','pandas','tensorflow','torch','transformers'])"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1])


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    paths = {key: tmp_path / name for key, name in {
        "SENTIMENT": "sentiment.csv", "CACHE": "news_cache.csv", "MANIFEST": "manifest.json",
        "SCAN_COVERAGE": "news_scan_coverage.json", "LIVE": "daily", "AUDIT": "fetch_audit.jsonl",
        "STATE": "state.json"}.items()}
    for key, value in paths.items():
        monkeypatch.setattr(market, key, value)
    monkeypatch.setattr(market, "assert_v211", lambda path: Path(path))
    pd.DataFrame([{"Date": "2026-12-04", "ticker": ticker, "Daily_Sentiment": 0.,
                   "News_Count": 0, "Latest_News_Timestamp": "", "Source_Status": "verified_no_matching_article",
                   "Scoring_Model": "neutral_no_news"} for ticker in market.TICKERS]).to_csv(market.SENTIMENT, index=False)
    # Actual legacy seeds contain empty counts; reading the complete CSV makes
    # News_Count float64 even for newly appended integer-valued session rows.
    seed = pd.read_csv(market.SENTIMENT)
    extra = seed.iloc[[0]].copy()
    extra.Date = "2026-12-03"
    extra.News_Count = float("nan")
    pd.concat([extra, seed], ignore_index=True).to_csv(market.SENTIMENT, index=False)
    market.MANIFEST.write_text(json.dumps({"sentiment_seed_through": "2026-12-04"}))
    market.SCAN_COVERAGE.write_text(json.dumps({"calendar_days": {"2026-12-04": {"articles": 30}},
        "signal_sessions": {"2026-12-04": {"legacy_marker": True}}}))
    market.LIVE.mkdir()
    pd.DataFrame([{"Signal_Date": "2026-12-04"}]).to_csv(market.LIVE / "2026-12-04.csv", index=False)
    return paths


def add_prior_cache():
    entry = {"news_id": "old7", "publish_time": "2026-12-04T14:00:00+08:00",
             "title": "台積電", "summary": "既有已觀測內容"}
    observed = "2026-12-04T16:27:00+08:00"
    row = {"record_type": "scored_cache_row", "news_id": "old7", "ticker": "2330.TW",
           "publish_time": entry["publish_time"], "Date": "2026-12-07", "Daily_Sentiment": .4,
           "Model_ID": legacy.MODEL_ID, **legacy.article_provenance(entry, observed),
           "available_at": observed, "provenance_status": "observed_at_recorded_time",
           "model_revision": news.SCORER_REVISION, "tokenizer_revision": news.SCORER_REVISION,
           "runtime_versions": {"torch": "recorded", "transformers": "recorded"},
           "scoring_config": dict(legacy.SCORING_CONFIG), "scoring_provenance_status": "resolved_checkpoint_recorded"}
    row["cache_row_hash"] = legacy.cache_row_hash(row)
    legacy.append_provenance(market.CACHE, [row])
    legacy.append_news_cache(market.CACHE, pd.DataFrame([row]))


def test_new_session_uses_complete_weekend_scan_and_preserves_old_scores_and_signals(ledger, monkeypatch):
    add_prior_cache()
    originals = {p: p.read_bytes() for p in (market.SENTIMENT, market.CACHE,
                  legacy.provenance_path(market.CACHE), market.LIVE / "2026-12-04.csv")}
    old_coverage = json.loads(market.SCAN_COVERAGE.read_text())
    actual_fetcher = news.fetch_day_v2
    calls = []

    def scan(day, *, clock, evidence):
        stamp = str(pd.Timestamp(day).date())
        calls.append(stamp)
        items = ([article("old4", stamp, 10), article("old7", stamp, 14)] if stamp == "2026-12-04"
                 else [article("new7", stamp, 11)] if stamp == "2026-12-07" else [])
        return actual_fetcher(day, Http([page(items)]), clock=clock, evidence=evidence)

    class Scorer:
        def __init__(self, *, revision):
            assert revision == news.SCORER_REVISION

        def provenance(self):
            return {"model_revision": news.SCORER_REVISION, "tokenizer_revision": news.SCORER_REVISION,
                    "runtime_versions": {"torch": "test", "transformers": "test"},
                    "scoring_config": dict(legacy.SCORING_CONFIG)}

        def score(self, text):
            assert "台積電" in text
            return .8

    monkeypatch.setattr(news, "fetch_day_v2", scan)
    monkeypatch.setattr(legacy, "SentimentScorer", Scorer)
    report = {}
    news.extend_sentiment_v2("2026-12-07", NOW, report, clock=lambda: NOW)
    assert calls == ["2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"]
    assert report["new_articles"] == 1 and report["skipped_previous_session_articles"] == 1
    for path, original in originals.items():
        assert path.read_bytes().startswith(original), path
    cache = legacy.load_news_cache(market.CACHE)
    assert set(cache.news_id) == {"old7", "new7"} and cache.loc[cache.news_id.eq("old7"), "Daily_Sentiment"].iloc[0] == .4
    assert cache.loc[cache.news_id.eq("old7"), "available_at"].iloc[0] == "2026-12-04T16:27:00+08:00"
    sentiment = pd.read_csv(market.SENTIMENT)
    new = sentiment.loc[sentiment.Date.eq("2026-12-07") & sentiment.ticker.eq("2330.TW")].iloc[0]
    assert new.News_Count == 2 and new.Daily_Sentiment == pytest.approx(.6)
    coverage = json.loads(market.SCAN_COVERAGE.read_text())
    assert coverage["calendar_days"] == old_coverage["calendar_days"]
    assert coverage["signal_sessions"]["2026-12-04"] == old_coverage["signal_sessions"]["2026-12-04"]
    assert validate(coverage)["valid"]
    before_repeat = {p: p.read_bytes() for p in (*originals, market.SCAN_COVERAGE)}
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("already saved session was fetched again"))
    news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    assert all(p.read_bytes() == body for p, body in before_repeat.items())


def test_failed_page_or_calendar_day_does_not_append_partial_cache_or_neutral_features(ledger, monkeypatch):
    originals = {p: p.read_bytes() for p in (market.SENTIMENT, market.SCAN_COVERAGE)}

    actual_fetcher = news.fetch_day_v2

    def unavailable(day, **kwargs):
        if str(pd.Timestamp(day).date()) == "2026-12-06":
            raise requests.Timeout("upstream unavailable")
        return actual_fetcher(day, Http([page([])]), **kwargs)

    monkeypatch.setattr(news, "fetch_day_v2", unavailable)
    with pytest.raises(requests.Timeout, match="upstream unavailable"):
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    assert all(p.read_bytes() == body for p, body in originals.items())
    assert not market.CACHE.exists()


def test_new_complete_scan_cannot_wash_unverified_preexisting_future_cache_scores(ledger, monkeypatch):
    row = {"news_id": "unverified7", "ticker": "2330.TW", "publish_time": "2026-12-04T14:00:00+08:00",
           "Date": "2026-12-07", "Daily_Sentiment": .3, "Model_ID": legacy.MODEL_ID}
    legacy.append_news_cache(market.CACHE, pd.DataFrame([row]))
    originals = {p: p.read_bytes() for p in (market.CACHE, market.SENTIMENT, market.SCAN_COVERAGE)}
    actual_fetcher = news.fetch_day_v2

    def scan(day, **kwargs):
        return actual_fetcher(day, Http([page([])]), **kwargs)

    monkeypatch.setattr(news, "fetch_day_v2", scan)
    with pytest.raises(RuntimeError, match="unverified.*cached scores"):
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    assert all(p.read_bytes() == body for p, body in originals.items())
    assert not legacy.provenance_path(market.CACHE).exists()


def test_already_published_legacy_session_is_retained_without_rescan_or_zero_fill(ledger, monkeypatch):
    original = {path: path.read_bytes() for path in (market.SENTIMENT, market.SCAN_COVERAGE,
                                                    market.LIVE / "2026-12-04.csv")}
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("legacy session was fetched again"))
    report = {}
    news.extend_sentiment_v2("2026-12-04", NOW, report, clock=lambda: NOW)
    assert report["news_acquisition_contract"] == "preserved_existing_source_not_recertified"
    assert all(path.read_bytes() == body for path, body in original.items())


def test_no_historical_missing_feature_backfill_after_advancing_to_newer_session(ledger, monkeypatch):
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("historical gap must not trigger fetching"))
    with pytest.raises(RuntimeError, match="historical news backfill"):
        news.extend_sentiment_v2("2026-12-08", NOW, {}, clock=lambda: NOW)


def test_pre_activation_missing_date_is_never_repaired_by_new_acquisition(ledger, monkeypatch):
    market.MANIFEST.write_text(json.dumps({"sentiment_seed_through": "2026-12-03"}))
    frame = pd.read_csv(market.SENTIMENT)
    frame.Date = "2026-12-03"
    frame.to_csv(market.SENTIMENT, index=False)
    (market.LIVE / "2026-12-04.csv").unlink()
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("activation cannot repair old gaps"))
    with pytest.raises(RuntimeError, match="precedes acquisition v2 activation"):
        news.extend_sentiment_v2("2026-12-04", NOW, {}, clock=lambda: NOW)


def test_saved_rows_without_pagination_proof_are_not_ready_and_integrity_errors_keep_priority(ledger, monkeypatch):
    base = {"completed_session": "2026-12-07", "gate": "ready", "error": None,
            "prices_ready": True, "sentiment_ready": True, "ready_to_predict": True}
    monkeypatch.setattr(market, "inspect_market", lambda now: dict(base))
    report = news.inspect_market_v2(NOW)
    assert not report["ready_to_predict"] and report["gate"] == "news_pagination_unverified"
    base.update(gate="integrity_error", ready_to_predict=False, error="immutable seed mismatch")
    assert news.inspect_market_v2(NOW)["gate"] == "integrity_error"
    base.update(completed_session="2026-12-04", gate="ready", ready_to_predict=True)
    report = news.inspect_market_v2(NOW)
    assert report["ready_to_predict"] and report["source_completeness"] == "legacy_not_recertified"


def install_zero_scan(monkeypatch):
    original_fetcher = news.fetch_day_v2

    def scan(day, **kwargs):
        return original_fetcher(day, Http([page([])]), **kwargs)

    monkeypatch.setattr(news, "fetch_day_v2", scan)


@pytest.mark.parametrize("interruption", ["before_feature_append", "before_marker_write"])
def test_interrupted_new_session_materialization_recovers_same_features_without_rescan_or_retiming_source(
        ledger, monkeypatch, interruption):
    install_zero_scan(monkeypatch)
    original_append, original_write = market._append_csv, market._write_json
    before = market.SENTIMENT.read_bytes()
    calls = []

    def fail_append(path, frame):
        raise RuntimeError("simulated interruption before feature append")

    def fail_marker(path, value):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption before marker write")
        return original_write(path, value)

    if interruption == "before_feature_append":
        monkeypatch.setattr(market, "_append_csv", fail_append)
    else:
        monkeypatch.setattr(market, "_write_json", fail_marker)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    partial = json.loads(market.SCAN_COVERAGE.read_text())
    source_receipt = deepcopy(partial["signal_sessions"]["2026-12-07"])
    assert not validate(partial)["valid"]
    assert contract.validate_session_acquisition("2026-12-07", partial, NOW,
                previous_session="2026-12-04", require_materialization=False)["valid"]
    after_interruption_features = market.SENTIMENT.read_bytes()
    if interruption == "before_feature_append":
        assert after_interruption_features == before
    else:
        assert market.sentiment_day_ready(pd.read_csv(market.SENTIMENT), "2026-12-07")
    monkeypatch.setattr(market, "_append_csv", original_append)
    monkeypatch.setattr(market, "_write_json", original_write)
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("recovery cannot rescan"))
    monkeypatch.setattr(legacy, "SentimentScorer", lambda *a, **k: pytest.fail("recovery cannot rescore"))
    recovered_at = NOW + timedelta(minutes=5)
    report = {}
    news.extend_sentiment_v2("2026-12-07", recovered_at, report, clock=lambda: recovered_at)
    complete = json.loads(market.SCAN_COVERAGE.read_text())
    assert complete["signal_sessions"]["2026-12-07"] == source_receipt
    marker = complete["acquisition_v2_feature_materializations"]["2026-12-07"]
    assert marker["materialized_at"] == recovered_at.isoformat() and marker["recovered"]
    assert not validate(complete, NOW + timedelta(minutes=1))["valid"]
    verified = validate(complete, recovered_at)
    assert verified["valid"] and verified["source_available_at"] == NOW.isoformat()
    assert verified["available_at"] == recovered_at.isoformat()
    assert report["news_feature_materialization_recovered"]
    assert market.SENTIMENT.read_bytes().startswith(before)
    if interruption == "before_marker_write":
        assert market.SENTIMENT.read_bytes() == after_interruption_features
    protected = {p: p.read_bytes() for p in (market.SENTIMENT, market.SCAN_COVERAGE, market.AUDIT)}
    news.extend_sentiment_v2("2026-12-07", recovered_at, {}, clock=lambda: recovered_at)
    assert all(p.read_bytes() == body for p, body in protected.items())
    assert not market.CACHE.exists() and not legacy.provenance_path(market.CACHE).exists()


@pytest.mark.parametrize("fault", ["published", "partial_features", "derived_hash", "later_session"])
def test_materialization_recovery_refuses_published_partial_mismatched_or_older_sessions(ledger, monkeypatch, fault):
    install_zero_scan(monkeypatch)
    original_append = market._append_csv
    monkeypatch.setattr(market, "_append_csv", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("interrupted")))
    with pytest.raises(RuntimeError, match="interrupted"):
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    monkeypatch.setattr(market, "_append_csv", original_append)
    if fault == "published":
        pd.DataFrame([{"Signal_Date": "2026-12-07"}]).to_csv(market.LIVE / "2026-12-07.csv", index=False)
    elif fault == "partial_features":
        original_append(market.SENTIMENT, market.rows_for_sessions(None, [pd.Timestamp("2026-12-07")]).iloc[:1])
    elif fault == "derived_hash":
        coverage = json.loads(market.SCAN_COVERAGE.read_text())
        coverage["signal_sessions"]["2026-12-07"]["derived_feature_rows_sha256"] = "0" * 64
        market.SCAN_COVERAGE.write_text(json.dumps(coverage))
    protected = {p: p.read_bytes() for p in (market.SENTIMENT, market.SCAN_COVERAGE)}
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("invalid recovery cannot rescan"))
    with pytest.raises(RuntimeError):
        news.extend_sentiment_v2("2026-12-08" if fault == "later_session" else "2026-12-07", NOW, {}, clock=lambda: NOW)
    assert all(p.read_bytes() == body for p, body in protected.items())


def test_recovery_reuses_recorded_scored_cache_in_original_mean_order_without_rescoring(ledger, monkeypatch):
    add_prior_cache()
    original_fetcher, original_append = news.fetch_day_v2, market._append_csv
    scores = {"A": .9999, "B": .0001, "C": .1111, "D": -.9999}

    def scan(day, **kwargs):
        key = str(pd.Timestamp(day).date())
        items = ([article("old7", key, 14)] if key == "2026-12-04"
                 else [article(label, key, 11, title="台積電 " + label) for label in reversed(scores)]
                 if key == "2026-12-07" else [])
        return original_fetcher(day, Http([page(items)]), **kwargs)

    class Scorer:
        def __init__(self, *, revision):
            assert revision == news.SCORER_REVISION

        def provenance(self):
            return {"model_revision": news.SCORER_REVISION, "tokenizer_revision": news.SCORER_REVISION,
                    "runtime_versions": {"torch": "test", "transformers": "test"},
                    "scoring_config": dict(legacy.SCORING_CONFIG)}

        def score(self, text):
            return next(score for label, score in scores.items() if "台積電 " + label in text)

    monkeypatch.setattr(news, "fetch_day_v2", scan)
    monkeypatch.setattr(legacy, "SentimentScorer", Scorer)
    monkeypatch.setattr(market, "_append_csv", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("interrupted")))
    with pytest.raises(RuntimeError, match="interrupted"):
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    retained = {path: path.read_bytes() for path in (market.CACHE, legacy.provenance_path(market.CACHE))}
    source_receipt = json.loads(market.SCAN_COVERAGE.read_text())["signal_sessions"]["2026-12-07"]
    monkeypatch.setattr(market, "_append_csv", original_append)
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("recovery cannot fetch"))
    monkeypatch.setattr(legacy, "SentimentScorer", lambda *a, **k: pytest.fail("recovery cannot rescore"))
    recovered_at = NOW + timedelta(minutes=5)
    news.extend_sentiment_v2("2026-12-07", recovered_at, {}, clock=lambda: recovered_at)
    assert all(path.read_bytes() == body for path, body in retained.items())
    frame = pd.read_csv(market.SENTIMENT, float_precision="round_trip")
    rows = frame.loc[frame.Date.eq("2026-12-07")].to_dict("records")
    assert contract.feature_rows_sha256(rows) == source_receipt["derived_feature_rows_sha256"]
    coverage = json.loads(market.SCAN_COVERAGE.read_text())
    assert coverage["signal_sessions"]["2026-12-07"] == source_receipt
    assert validate(coverage, recovered_at)["valid"]


@pytest.mark.parametrize("interruption", ["before_marker_write", "marker_complete_before_remember"])
def test_market_restart_records_first_ready_clock_even_without_any_price_or_feature_append(
        ledger, monkeypatch, interruption):
    install_zero_scan(monkeypatch)
    original_write = market._write_json
    if interruption == "before_marker_write":
        writes = []

        def fail_marker(path, value):
            writes.append(1)
            if len(writes) == 2:
                raise RuntimeError("interrupted before marker")
            return original_write(path, value)

        monkeypatch.setattr(market, "_write_json", fail_marker)
        with pytest.raises(RuntimeError, match="interrupted"):
            news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
        monkeypatch.setattr(market, "_write_json", original_write)
    else:
        news.extend_sentiment_v2("2026-12-07", NOW, {}, clock=lambda: NOW)
    assert not market.STATE.exists()
    original_features = market.SENTIMENT.read_bytes()
    monkeypatch.setattr(news, "fetch_day_v2", lambda *a, **k: pytest.fail("restart cannot rescan"))
    monkeypatch.setattr(market, "seed_market", lambda: {})
    monkeypatch.setattr(market, "assert_history_intact", lambda manifest: None)
    monkeypatch.setattr(market, "current_completed_session", lambda now=None: pd.Timestamp("2026-12-07"))

    def complete_prices(day, now, report, **kwargs):
        report.update(prices_ready=True, appended_price_dates=[])

    def inspect(now):
        state = market._read_json(market.STATE).get("sessions", {}).get("2026-12-07", {})
        ready = market.sentiment_day_ready(pd.read_csv(market.SENTIMENT), "2026-12-07")
        return {"completed_session": "2026-12-07", "prices_ready": True, "sentiment_ready": ready,
                "ready_to_predict": ready, "gate": "ready" if ready else "sentiment_waiting",
                "error": None, "fetched_at": state.get("ready_at"),
                "fetched_at_kind": state.get("fetched_at_kind", "unverified_legacy_record"),
                "price_sha256": "p" * 64, "sentiment_sha256": market.sha256(market.SENTIMENT)}

    monkeypatch.setattr(market, "extend_prices", complete_prices)
    monkeypatch.setattr(market, "inspect_market", inspect)
    restarted_at = NOW + timedelta(minutes=5)
    report = news.update_market_v2(restarted_at, clock=lambda: restarted_at)
    assert report["ready_to_predict"] and report["gate"] == "ready"
    assert report["appended_price_dates"] == report["appended_sentiment_dates"] == []
    assert report["fetched_at"] == restarted_at.isoformat()
    assert report["fetched_at_kind"] == "observed_completion"
    first_state = market.STATE.read_bytes()
    state = json.loads(first_state)["sessions"]["2026-12-07"]
    assert state["ready_at"] == restarted_at.isoformat() and state["ready_at"] is not None
    later = restarted_at + timedelta(minutes=1)
    again = news.update_market_v2(later, clock=lambda: later)
    assert again["ready_to_predict"] and again["fetched_at"] == restarted_at.isoformat()
    assert market.STATE.read_bytes() == first_state and market.SENTIMENT.read_bytes() == original_features
