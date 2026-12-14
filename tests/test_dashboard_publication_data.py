"""Publication facts remain separate from live operations and never fill gaps."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

from dashboard import publication_data as data


@pytest.fixture
def display_root(tmp_path):
    target = tmp_path / data.ASSET
    target.parent.mkdir(parents=True)
    shutil.copyfile(data.ROOT / data.ASSET, target)
    return tmp_path


def replace_snapshot(root, monkeypatch, mutate):
    path = root / data.ASSET
    payload = json.loads(path.read_bytes())
    mutate(payload)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(raw)
    # Semantic checks must still reject bad data after an explicitly reviewed
    # asset-hash maintenance, not only detect accidental file corruption.
    monkeypatch.setattr(data, "ASSET_SHA256", hashlib.sha256(raw).hexdigest())


def test_report_snapshot_keeps_periods_units_and_evidence_levels_separate():
    value = data.load_publication_snapshot()
    assert value["snapshot_version"] == "2026-12-12"
    assert value["main_data_cutoff"] == "2026-12-07"
    assert value["tracking_data_cutoff"] == "2026-12-11"
    paired = value["stock"]["paired_444_555"]
    assert paired["period"] == ["2026-04-30", "2026-12-07"]
    arms = {row["Arm"]: row for row in paired["metrics"]}
    assert arms["dynamic_news_risk555"]["ROI_Pct"] == pytest.approx(-3.3605869308457215)
    assert paired["news_increment_with_risk_roi_pp"] == pytest.approx(-3.602311394566027)
    assert paired["benchmark_0050"] is None
    assert value["stock"]["v212_same_standard"]["period"] == ["2026-04-10", "2026-11-17"]
    tracking = value["tracking"]
    assert tracking["v211"]["scoring"]["matured_signal_days"] == 16
    assert tracking["v211"]["review"]["ready_for_first_review"] is False
    assert tracking["v41Forward"]["metrics"]["incrementalNewsRoiPp"] == 0
    assert tracking["v42"]["inference"]["pairedReturnDays"] == 7
    assert tracking["v42"]["inference"]["confidenceInterval"] is None
    assert tracking["v42"]["classificationAccuracy"] is None
    assert value["display_only"] is True


def test_loader_does_not_write_or_require_private_research_inputs(display_root):
    sentinels = ["models/frozen.npz", "reports/daily/2026-12-11/signal.csv",
                 "experiments/results/v2/v211/live_nav.csv"]
    for name in sentinels:
        path = display_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained-evidence-do-not-modify\n")
    before = {p.relative_to(display_root).as_posix(): p.read_bytes()
              for p in display_root.rglob("*") if p.is_file()}
    result = data.load_publication_snapshot(root=display_root)
    after = {p.relative_to(display_root).as_posix(): p.read_bytes()
             for p in display_root.rglob("*") if p.is_file()}
    assert before == after
    assert result["provenance"]["numbers_changed"] is False
    assert not (display_root / "inputs").exists()
    assert "/workspace/" not in json.dumps(result)
    assert "/home/runner/" not in json.dumps(result)


def test_missing_snapshot_is_not_a_zero_or_demo_result(tmp_path):
    with pytest.raises(data.PublicationDataError, match="缺少發表成果快照"):
        data.load_publication_snapshot(root=tmp_path)


def test_changed_asset_fails_integrity_before_display(display_root):
    path = display_root / data.ASSET
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(data.PublicationDataError, match="雜湊不符"):
        data.load_publication_snapshot(root=display_root)


@pytest.mark.parametrize("kind", ["missing_metric", "nonfinite", "date_mix", "fake_benchmark",
                                  "fake_interval", "fake_accuracy", "incorrect_increment"])
def test_semantic_limits_survive_an_explicit_asset_rehash(display_root, monkeypatch, kind):
    def change(value):
        if kind == "missing_metric":
            del value["stock"]["paired_444_555"]["metrics"][0]["Sharpe"]
        elif kind == "nonfinite":
            value["tracking"]["v211"]["book"]["roiPct"] = float("nan")
        elif kind == "date_mix":
            value["stock"]["paired_444_555"]["period"][1] = "2026-12-11"
        elif kind == "fake_benchmark":
            value["tracking"]["v211"]["benchmark0050"] = 0
        elif kind == "fake_interval":
            value["tracking"]["v42"]["inference"]["confidenceInterval"] = [0, 0]
        elif kind == "fake_accuracy":
            value["tracking"]["v42"]["classificationAccuracy"] = .9
        else:
            value["stock"]["paired_444_555"]["news_increment_with_risk_roi_pp"] = 3.6
    replace_snapshot(display_root, monkeypatch, change)
    with pytest.raises(data.PublicationDataError):
        data.load_publication_snapshot(root=display_root)


def test_symlink_cannot_redirect_the_snapshot_to_an_outside_cache(display_root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "private.json"
    outside.write_bytes((display_root / data.ASSET).read_bytes())
    target = display_root / data.ASSET
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(data.PublicationDataError, match="缺少發表成果快照"):
        data.load_publication_snapshot(root=display_root)
