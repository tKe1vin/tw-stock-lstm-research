"""Actions compaction must preserve every research byte not proved published."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from scripts.prepare_daily_artifacts import ArtifactPreparationError, OUTPUT, fallback_paths, prepare


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


@pytest.fixture
def repository(tmp_path):
    root, remote = tmp_path / "repository", tmp_path / "remote.git"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Artifact test")
    git(root, "config", "user.email", "artifact-test@example.invalid")
    git(root, "init", "--bare", str(remote))
    git(root, "remote", "add", "origin", str(remote))
    write(root, ".gitignore", "logs/\n*.keras\n*.joblib\ndata/snapshots/\n")
    write(root, "outputs/444/2026-11-27/native/test_predictions.csv", "Ticker,Prediction\n2330.TW,1\n")
    write(root, "reports/daily/2026-11-27/comparison.md", "Published financial summary\n")
    write(root, "reports/attempts/2026-11-28/20261128T090000000000+0800_0123456789abcdef.json", '{"status":"complete"}\n')
    git(root, "add", ".")
    git(root, "commit", "-m", "Published research")
    git(root, "push", "-u", "origin", "main")
    return root


def manifest(root):
    return json.loads((root / OUTPUT / "diagnostics/artifact-manifest.json").read_text())


def source_bytes(root):
    output = root / OUTPUT
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()
            and ".git" not in path.relative_to(root).parts
            and output not in path.parents and path != output}


def test_unique_learned_weights_scalers_and_training_evidence_are_retained(repository):
    root = repository
    payloads = {
        "outputs/444/2026-11-27/models/2330_TW_backtest.keras": b"unique learned model bytes",
        "outputs/444/2026-11-27/models/2330_TW_backtest_scaler.joblib": b"unique fitted scaler",
        "outputs/444/2026-11-27/training_history_2330_TW.csv": b"Epoch,loss\n1,0.2\n",
        "outputs/444/2026-11-27/run_config.json": b'{"sequence_length":10}',
        "outputs/444/2026-11-27/split_audit.csv": b"train_end,test_start\n100,120\n",
    }
    for name, data in payloads.items():
        write(root, name, data)
    write(root, "logs/pipeline.log", "Actual run diagnostics\n")
    before = source_bytes(root)
    result = prepare(root)
    assert result["research_files"] == len(payloads)
    assert manifest(root)["retention"] == {"diagnostics_days": 7, "unique_research_days": 90}
    for name, data in payloads.items():
        assert (root / OUTPUT / "research" / name).read_bytes() == data
    assert (root / OUTPUT / "diagnostics/logs/pipeline.log").read_text() == "Actual run diagnostics\n"
    assert source_bytes(root) == before


def test_cached_retry_omits_exact_published_history_and_does_not_recollect_staging(repository):
    root = repository
    write(root, "logs/pipeline.log", "Reused the completed session\n")
    first = prepare(root)
    assert first["research_files"] == 0
    records = manifest(root)["files"]
    financial = next(row for row in records if row["path"].endswith("test_predictions.csv"))
    assert financial["disposition"] == "published"
    assert financial["publication"]["kind"] == "published_git_blob"
    assert manifest(root)["published"]["commit"] == git(root, "rev-parse", "origin/main").stdout.decode().strip()
    second = prepare(root)
    assert second["research_files"] == 0
    assert manifest(root)["files"] == records
    assert not list((root / OUTPUT / "research").rglob("*.csv"))


def test_blocked_publication_preserves_new_tracker_evidence_without_raw_market_caches(repository):
    root = repository
    base = "experiments/results/v2/v211"
    added = {f"{base}/matured_scores.csv": b"new mature label evidence",
             f"{base}/daily/2026-12-01.csv": b"new original published-time signal",
             f"{base}/live_nav.csv": b"new portfolio valuation",
             f"{base}/ledger_integrity.json": b"source binding"}
    for name, data in added.items():
        write(root, name, data)
    write(root, f"{base}/market/prices.csv", b"must not add a raw cache to recovery scope")
    result = prepare(root)
    assert result["research_files"] == len(added)
    for name, data in added.items():
        assert (root / OUTPUT / "research" / name).read_bytes() == data
    assert not (root / OUTPUT / "research" / base / "market/prices.csv").exists()


def test_local_commit_after_a_failed_push_cannot_omit_unpublished_results(repository):
    root = repository
    published = git(root, "rev-parse", "origin/main").stdout.decode().strip()
    name = "outputs/444/2026-11-27/native/test_predictions.csv"
    write(root, name, "Ticker,Prediction\n2330.TW,2\n")
    git(root, "add", name)
    git(root, "commit", "-m", "Local persistence whose push did not succeed")
    assert git(root, "rev-parse", "HEAD").stdout.decode().strip() != published
    result = prepare(root)
    assert result["research_files"] == 1
    assert result["published_commit"] == published
    assert (root / OUTPUT / "research" / name).read_bytes() == (root / name).read_bytes()


def test_unavailable_remote_preserves_owned_results_instead_of_trusting_local_head(repository):
    root = repository
    git(root, "remote", "set-url", "origin", str(root.parent / "missing-remote.git"))
    result = prepare(root)
    assert result["published_commit"] is None
    assert result["research_files"] == 3
    assert not manifest(root)["published"]["verified"]
    assert (root / OUTPUT / "research/reports/daily/2026-11-27/comparison.md").is_file()


def test_snapshots_omit_only_exact_other_published_blobs_or_verified_lossless_inputs(repository):
    root = repository
    prices = b"Date,ticker,Close\n2026-11-27,2330.TW,2180\n"
    sentiment = b"Date,ticker,Score\n2026-11-27,2330.TW,0.3\n"
    write(root, "research/v211/market/prices.csv", prices)
    digest = hashlib.sha256(sentiment).hexdigest()
    archive = f"data/research_snapshots/{digest}.gz"
    write(root, archive, gzip.compress(sentiment, mtime=0))
    git(root, "add", ".")
    git(root, "commit", "-m", "Publish canonical inputs and verified lossless source")
    git(root, "push", "origin", "main")
    write(root, "data/snapshots/2026-11-27/prices.csv", prices)
    write(root, "data/snapshots/2026-11-27/sentiment.csv", sentiment)
    result = prepare(root)
    assert result["research_files"] == 0
    records = {r["path"]: r for r in manifest(root)["files"]}
    assert records["data/snapshots/2026-11-27/prices.csv"]["publication"]["kind"] == "published_git_blob"
    assert records["data/snapshots/2026-11-27/sentiment.csv"]["publication"]["path"] == archive
    assert records["data/snapshots/2026-11-27/sentiment.csv"]["publication"]["kind"] == "published_lossless_snapshot"


def test_unpublished_or_corrupt_lossless_archive_does_not_permit_omission(repository):
    root = repository
    payload = b"previously unavailable input bytes"
    digest = hashlib.sha256(payload).hexdigest()
    name = "data/snapshots/2026-11-27/sentiment.csv"
    write(root, name, payload)
    write(root, f"data/research_snapshots/{digest}.gz", gzip.compress(payload, mtime=0))
    git(root, "add", ".")
    git(root, "commit", "-m", "Only local source archive")
    assert prepare(root)["research_files"] == 1
    assert (root / OUTPUT / "research" / name).read_bytes() == payload
    write(root, f"data/research_snapshots/{digest}.gz", b"corrupt gzip")
    git(root, "add", ".")
    git(root, "commit", "-m", "Invalid compressed source")
    git(root, "push", "origin", "main")
    assert prepare(root)["research_files"] == 1


def test_owned_symlink_is_rejected_without_following_or_rewriting_sources(repository):
    root = repository
    secret = write(root.parent, "outside-secret", "must not upload")
    path = root / "outputs/444/leak.json"
    path.symlink_to(secret)
    with pytest.raises(ArtifactPreparationError, match="Symlink"):
        prepare(root)
    assert path.is_symlink()
    assert secret.read_text() == "must not upload"
    assert not (root / OUTPUT).exists()


def test_environment_and_private_key_files_are_never_uploaded(repository):
    root = repository
    write(root, "logs/.env", "PRIVATE_TOKEN=do-not-upload")
    write(root, "outputs/444/private.key", "do-not-upload")
    write(root, "logs/credentials.json", '{"secret":"do-not-upload"}')
    result = prepare(root)
    assert result["research_files"] == 0
    assert not any(".env" in row["path"] or "private.key" in row["path"]
                   or "credentials.json" in row["path"] for row in manifest(root)["files"])
    fallback = fallback_paths(root)["fallback_paths"]
    assert ".env" not in fallback and "private.key" not in fallback and "credentials.json" not in fallback


def test_staging_cannot_replace_an_unowned_folder_or_escape_ignored_logs(repository):
    root = repository
    occupied = write(root, "logs/existing/keep.txt", "keep this log")
    with pytest.raises(ArtifactPreparationError, match="unowned"):
        prepare(root, output=occupied.parent)
    assert occupied.read_text() == "keep this log"
    with pytest.raises(ArtifactPreparationError, match="ignored logs"):
        prepare(root, output=root / "outputs")


def test_symlinked_source_ancestor_blocks_both_compaction_and_fallback(repository):
    root = repository
    outside = root.parent / "outside-reports"
    secret = write(outside, "daily/private.csv", "outside private bytes")
    # The owned prefix reports/daily itself is not a symlink; its parent is.
    reports = root / "reports"
    reports.rename(root / "original-reports")
    reports.symlink_to(outside, target_is_directory=True)
    for operation in (prepare, fallback_paths):
        with pytest.raises(ArtifactPreparationError, match="Symlink"):
            operation(root)
    assert secret.read_text() == "outside private bytes"
    assert not (root / OUTPUT).exists()


def test_copy_failure_keeps_unique_sources_available_to_a_noncopying_fallback(repository, monkeypatch):
    root = repository
    name = "outputs/444/2026-11-27/models/2330_TW_forecast.keras"
    weights = write(root, name, b"unique model that must survive a staging error")
    before = source_bytes(root)
    real_write = Path.write_bytes
    def no_research_copy(path, data):
        if any(part.startswith(".daily-artifact-build-") for part in path.parts):
            raise OSError("simulated runner staging storage failure")
        return real_write(path, data)
    monkeypatch.setattr(Path, "write_bytes", no_research_copy)
    with pytest.raises(OSError, match="staging storage failure"):
        prepare(root)
    result = fallback_paths(root)
    assert name in result["fallback_paths"].splitlines()
    assert result["fallback_files"] == 4
    assert source_bytes(root) == before
    assert weights.read_bytes() == b"unique model that must survive a staging error"
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize("name", ["logs/@(outside|normal).txt", "logs/{outside,normal}.txt", "logs/line\nbreak.txt"])
def test_fallback_source_paths_cannot_inject_globs_or_multiline_action_outputs(repository, name):
    root = repository
    write(root, name, "must never turn into a glob or action-output syntax")
    for operation in (prepare, fallback_paths):
        with pytest.raises(ArtifactPreparationError, match="literal single-line"):
            operation(root)
