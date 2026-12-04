"""Incident disclosures remain separate from immutable trading/source evidence."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from scripts import news_source_quality as quality


@pytest.fixture
def incident(tmp_path):
    folder = tmp_path / quality.REPORTS / "2026-12-04"
    folder.mkdir(parents=True)
    shutil.copyfile(quality.ROOT / quality.REPORTS / "2026-12-04/metadata_evidence.json",
                    folder / "metadata_evidence.json")
    return tmp_path, folder


def test_disclosure_preserves_published_signal_scores_and_report(incident):
    root, folder = incident
    originals = {}
    for name in ("signals/2026-12-04.csv", "market/news_cache.csv", "reports/daily/2026-12-04/summary.md"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"published original: never rewrite\r\n")
        originals[path] = path.read_bytes()
    result = quality.write_disclosure(root)
    assert result["status"] == "incomplete" and result["omitted_article_count"] == 14
    assert result["source_complete"] is False and result["retroactive_signal_or_score_repair"] is False
    assert result["by_ticker"]["2603.TW"]["coverage_interpretation"] == "absence_not_certified"
    assert result["by_ticker"]["2330.TW"]["coverage_interpretation"] == "observed_sample_only"
    assert quality.read_disclosure(root) == result
    before = {path: path.read_bytes() for path in folder.iterdir()}
    assert quality.write_disclosure(root) == result
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert all(path.read_bytes() == raw for path, raw in originals.items())


@pytest.mark.parametrize("target", ["metadata_evidence.json", "status.json", "summary.md"])
def test_corrupt_disclosure_cannot_be_silently_accepted_or_overwritten(incident, target):
    root, folder = incident
    quality.write_disclosure(root)
    path = folder / target
    if target.endswith(".json"):
        value = json.loads(path.read_text())
        value["source_complete"] = True
        path.write_text(json.dumps(value))
    else:
        path.write_text("There was no news gap")
    with pytest.raises(quality.SourceQualityError):
        quality.read_disclosure(root)
    with pytest.raises(quality.SourceQualityError):
        quality.write_disclosure(root)


def test_incident_cannot_recertify_another_session_or_backdate_observation(incident):
    root, folder = incident
    quality.write_disclosure(root)
    assert quality.read_disclosure(root, "2026-12-03") is None
    assert quality.session_source_quality(root, "2026-12-03")["source_complete"] is None
    evidence = json.loads((folder / "metadata_evidence.json").read_text())
    evidence["pages"][1]["observed_at"] = "2026-12-04T16:26:00+08:00"
    with pytest.raises(quality.SourceQualityError):
        quality.build_disclosure(evidence, "0" * 64)
    evidence = json.loads((folder / "metadata_evidence.json").read_text())
    evidence["omitted_articles"][0]["publish_at"] = "2026-12-04T14:00:00+08:00"
    with pytest.raises(quality.SourceQualityError):
        quality.build_disclosure(evidence, "0" * 64)


def test_new_session_cannot_treat_complete_neutral_rows_as_full_pagination(tmp_path, monkeypatch):
    from scripts import run_model
    monkeypatch.setattr(run_model, "ROOT", tmp_path)
    path = tmp_path / "sentiment.csv"
    pd.DataFrame([{"Date": "2026-12-07", "ticker": ticker, "Daily_Sentiment": 0,
                   "News_Count": 0, "Latest_News_Timestamp": "", "Source_Status": "verified_no_matching_article",
                   "Scoring_Model": "neutral_no_news"} for ticker in quality.TICKERS]).to_csv(path, index=False)
    ready, reason = run_model._sentiment_file_ready(path, pd.Timestamp("2026-12-07"),
                                                   datetime.fromisoformat("2026-12-07T16:00:00+08:00"))
    assert ready is False and reason.startswith("news_pagination_unverified")
    assert not (tmp_path / "experiments").exists()


def test_known_incomplete_source_is_visible_to_health_without_changing_data(incident, monkeypatch):
    from scripts import project_health
    root, _ = incident
    quality.write_disclosure(root)
    folder = root / project_health.MARKET
    folder.mkdir(parents=True)
    pd.DataFrame([{"Date": "2026-12-04", "ticker": ticker, "Close": 100}
                  for ticker in [*quality.TICKERS, "^TWII"]]).to_csv(folder / "prices.csv", index=False)
    pd.DataFrame([{"Date": "2026-12-04", "ticker": ticker, "Daily_Sentiment": 0,
                   "News_Count": 0, "Latest_News_Timestamp": "", "Source_Status": "verified_no_matching_article",
                   "Scoring_Model": "neutral_no_news"} for ticker in quality.TICKERS]).to_csv(folder / "sentiment.csv", index=False)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    report = project_health.market_clock(root, datetime.fromisoformat("2026-12-04T23:30:00+08:00"))
    assert report["waiting"] is True and report["news_source_quality"]["status"] == "incomplete"
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()} == before


def test_disclosure_paths_have_a_narrow_persistence_allowlist():
    from scripts.persist_daily_state import allowed_path
    assert allowed_path("reports/source_quality/2026-12-04/status.json")
    assert allowed_path("reports/source_quality/2026-12-04/metadata_evidence.json")
    assert not allowed_path("reports/source_quality/2026-12-04/raw_provider_response.json")
    assert not allowed_path("reports/source_quality/2026-12-04/credentials.env")


@pytest.mark.parametrize("model", ["555", "555_v2"])
def test_cached_success_without_new_pagination_cannot_be_reused(model, tmp_path, monkeypatch):
    from scripts import run_all_daily

    monkeypatch.setattr(run_all_daily, "ROOT", tmp_path)
    folder = tmp_path / "outputs" / model / "2026-12-07"
    folder.mkdir(parents=True)
    status = folder / "status.json"
    status.write_text(json.dumps({"status": "success", "completed_session": "2026-12-07"}))
    before = status.read_bytes()
    assert run_all_daily._completed_model(model, "2026-12-07", "2026-12-07") is None
    assert status.read_bytes() == before
