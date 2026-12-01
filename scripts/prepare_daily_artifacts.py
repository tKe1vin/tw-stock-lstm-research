"""Stage compact Actions evidence without discarding unpublished research.

Only bytes independently found in the published origin/main tree (or a verified
lossless research snapshot in that tree) may be omitted. A local persistence
commit is deliberately insufficient: its push may have failed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("logs/artifact-staging")  # logs/ is ignored; never collect this subtree.
OWNED = ("outputs", "reports/daily", "reports/attempts", "reports/latest",
         "data/snapshots") + tuple(
    f"{book}/{name}"
    for book in ("experiments/results/v2/v211", "research/v211/independent_ledger")
    for name in ("status.json", "daily", "signal_registry.json", "signal_audit.json",
                 "matured_scores.csv", "live_fills.csv", "live_nav.csv", "equal_nav.csv",
                 "live_book.csv", "ledger_integrity.json", "ledger_source_audit.jsonl", "LEDGER_ORIGIN.json")
)  # Preserve unpublished derived ledger evidence; do not collect market/raw caches.
MARKER = ".daily-artifact-staging.json"
SCHEMA = "daily-artifact-staging-v1"
MAX_ARCHIVE_INPUT_BYTES = 64 * 1024 * 1024


class ArtifactPreparationError(ValueError):
    """Unsafe evidence or staging paths must not be uploaded."""


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)


def _published_tree(root):
    """Return actual remote main provenance, or decline every omission."""
    try:
        result = _git(root, "ls-remote", "--heads", "origin", "refs/heads/main")
        rows = result.stdout.decode("ascii").strip().splitlines()
        if result.returncode or len(rows) != 1:
            raise ValueError("origin/main unavailable")
        commit, ref = rows[0].split()
        if ref != "refs/heads/main" or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
            raise ValueError("invalid origin/main identity")
        if _git(root, "cat-file", "-e", commit + "^{commit}").returncode:
            fetched = _git(root, "fetch", "--no-tags", "--quiet", "origin", "main")
            if fetched.returncode or _git(root, "cat-file", "-e", commit + "^{commit}").returncode:
                raise ValueError("published commit unavailable locally")
        tree = _git(root, "ls-tree", "-r", "-z", commit)
        if tree.returncode:
            raise ValueError("published tree unavailable")
        blobs = {}
        for entry in tree.stdout.split(b"\0"):
            if not entry:
                continue
            header, path = entry.split(b"\t", 1)
            mode, kind, oid = header.decode("ascii").split()
            if kind == "blob" and mode in ("100644", "100755"):
                blobs.setdefault(oid, []).append(path.decode("utf-8"))
        return {"remote": "origin", "branch": "main", "commit": commit,
                "verified": True}, blobs
    except (OSError, ValueError, UnicodeError, subprocess.TimeoutExpired):
        # Network trouble must not turn a local-only persistence commit into
        # proof of publication or cause unique results to disappear.
        return {"remote": "origin", "branch": "main", "commit": None,
                "verified": False, "note": "Remote publication unconfirmed; owned results retained."}, {}


class PublishedBytes:
    def __init__(self, root):
        self.root = root
        self.publication, self.blobs = _published_tree(root)
        self.algorithm = "sha256" if any(len(oid) == 64 for oid in self.blobs) else "sha1"
        self.archive_cache = None

    def _blob(self, oid):
        try:
            result = _git(self.root, "cat-file", "blob", oid)
            return result.stdout if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    def duplicate(self, data, digest):
        oid = hashlib.new(self.algorithm, b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if oid in self.blobs and self._blob(oid) == data:
            return {"kind": "published_git_blob", "path": self.blobs[oid][0], "blob": oid}
        if self.archive_cache is None:
            self.archive_cache = {}
            for archive_oid, paths in self.blobs.items():
                for path in paths:
                    match = re.fullmatch(r"data/research_snapshots/([0-9a-f]{64})\.gz", path)
                    if match:
                        self.archive_cache.setdefault(match[1], []).append((archive_oid, path))
        for archive_oid, path in self.archive_cache.get(digest, []):
            compressed = self._blob(archive_oid)
            if compressed is None:
                continue
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as source:
                    original = source.read(MAX_ARCHIVE_INPUT_BYTES + 1)
                if len(original) <= MAX_ARCHIVE_INPUT_BYTES and original == data:
                    return {"kind": "published_lossless_snapshot", "path": path, "blob": archive_oid}
            except (OSError, EOFError):
                pass  # An unverifiable archive never permits an omission.
        return None


def _unsafe_or_hidden(relative):
    return (any(part.startswith(".") for part in relative.parts)
            or relative.name.lower() in {"credentials.json", "credentials", "id_rsa", "id_ed25519"}
            or relative.suffix.lower() in {".pem", ".key"})


def _files(root, prefix, output):
    path = root / prefix
    for candidate in [path, *path.parents]:
        if candidate == root:
            break
        if candidate.is_symlink():
            raise ArtifactPreparationError(f"Symlink in owned artifact path: {prefix}")
    if not path.exists():
        return
    candidates = [path] if path.is_file() else sorted(path.rglob("*"))
    for candidate in candidates:
        relative = candidate.relative_to(root)
        if candidate == output or output in candidate.parents:
            continue
        if candidate.is_symlink():
            raise ArtifactPreparationError(f"Symlink in owned artifact path: {relative.as_posix()}")
        if any(parent.is_symlink() for parent in candidate.parents if parent != root and root in parent.parents):
            raise ArtifactPreparationError(f"Symlink in owned artifact ancestors: {relative.as_posix()}")
        if _unsafe_or_hidden(relative):
            continue
        if candidate.is_file():
            if any(character in relative.as_posix() for character in ("\n", "\r", "*", "?", "[", "]", "{", "}", "(", ")")):
                raise ArtifactPreparationError("Artifact source paths must be literal single-line paths")
            yield candidate


def _output_path(root, output):
    output = Path(output) if output is not None else root / OUTPUT
    if not output.is_absolute():
        output = root / output
    # Never replace a source directory or follow a staging symlink.
    try:
        relative_output = output.relative_to(root)
    except ValueError as error:
        raise ArtifactPreparationError("Staging must remain inside the repository's ignored logs directory") from error
    if len(relative_output.parts) < 2 or relative_output.parts[0] != "logs" or ".." in relative_output.parts:
        raise ArtifactPreparationError("Staging must remain inside the repository's ignored logs directory")
    for ancestor in [output, *output.parents]:
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise ArtifactPreparationError("Staging cannot follow a symlink")
    return output


def fallback_paths(root=ROOT, output=None):
    """Validate explicit original sources for direct upload after a staging fault.

    This deliberately does no source reading, staging, copying or network work.
    The safe original files can be uploaded without doubling runner disk usage.
    An unsafe source still fails closed rather than falling back to broad globs.
    """
    root = Path(root).resolve()
    output = _output_path(root, output)
    files = [path for prefix in ("logs", *OWNED) for path in _files(root, prefix, output)]
    return {"fallback_files": len(files),
            "fallback_paths": "\n".join(sorted({path.relative_to(root).as_posix() for path in files}))}


def prepare(root=ROOT, output=None):
    root = Path(root).resolve()
    output = _output_path(root, output)
    if output.exists():
        marker = output / MARKER
        if (not output.is_dir() or marker.is_symlink() or not marker.is_file()
                or marker.read_text(encoding="utf-8") != SCHEMA):
            raise ArtifactPreparationError("Refusing to replace an unowned staging directory")
    sources = [(path, "diagnostics") for path in _files(root, "logs", output)]
    sources += [(path, "research") for prefix in OWNED for path in _files(root, prefix, output)]
    published = PublishedBytes(root)
    records, research_files, research_bytes, diagnostics_files = [], 0, 0, 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".daily-artifact-build-", dir=output.parent))
    try:
        for name in ("diagnostics", "research"):
            (temporary / name).mkdir()
        latest_attempts = [path for path, _ in sources
                           if path.relative_to(root).parts[:2] == ("reports", "attempts") and path.suffix == ".json"]
        latest_attempt = max(latest_attempts, default=None)
        for path, category in sources:
            relative = path.relative_to(root)
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            record = {"path": relative.as_posix(), "bytes": len(data), "sha256": digest}
            duplicate = published.duplicate(data, digest) if category == "research" else None
            if duplicate is not None:
                record.update(disposition="published", publication=duplicate)
            else:
                target = temporary / category / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                record["disposition"] = category
                if category == "research":
                    research_files += 1
                    research_bytes += len(data)
                else:
                    diagnostics_files += 1
            # Keep the latest permanent attempt as small, convenient context
            # even when its complete research record is already in Git.
            if path == latest_attempt:
                target = temporary / "diagnostics" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                diagnostics_files += 1
                record["also_in_diagnostics"] = True
            records.append(record)
        manifest = {"schema": SCHEMA, "preparedAt": datetime.now(timezone.utc).isoformat(),
                    "published": published.publication, "files": records,
                    "research_files": research_files, "research_bytes": research_bytes,
                    "diagnostics_payload_files": diagnostics_files,
                    "retention": {"diagnostics_days": 7, "unique_research_days": 90},
                    "note": "No existing Actions artifact, source file, frozen model or signal was deleted or rewritten."}
        (temporary / "diagnostics" / "artifact-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (temporary / MARKER).write_text(SCHEMA, encoding="utf-8")
        if output.exists():
            shutil.rmtree(output)
        temporary.replace(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"diagnostics_path": (output / "diagnostics").relative_to(root).as_posix(),
            "research_path": (output / "research").relative_to(root).as_posix(),
            "research_files": research_files, "research_bytes": research_bytes,
            "published_commit": published.publication["commit"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fallback", action="store_true", help="Validate explicit original source paths for direct fallback upload")
    args = parser.parse_args(argv)
    result = fallback_paths(output=args.output) if args.fallback else prepare(output=args.output)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            if args.fallback:
                delimiter = "ARTIFACT_PATHS_" + uuid.uuid4().hex
                stream.write(f"fallback_files={result['fallback_files']}\n")
                stream.write(f"fallback_paths<<{delimiter}\n{result['fallback_paths']}\n{delimiter}\n")
            else:
                for key in ("diagnostics_path", "research_path", "research_files"):
                    stream.write(f"{key}={result[key]}\n")
    print(json.dumps({key: value for key, value in result.items() if key != "fallback_paths"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
