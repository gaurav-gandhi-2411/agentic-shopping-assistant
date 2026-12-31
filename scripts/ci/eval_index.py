"""The search index CI evaluates against: pinned in the repository, kept in the Actions cache.

    python scripts/ci/eval_index.py inputs [--base REV]  digest of the eval inputs, and whether any changed
    python scripts/ci/eval_index.py pin                  cache key and bytes still missing under data/processed
    python scripts/ci/eval_index.py probe                exit 1 unless the bucket answers and holds the pinned files
    python scripts/ci/eval_index.py download             fetch the missing files (billed), verified against the pin
    python scripts/ci/eval_index.py check                exit 1 unless every file matches the pin

``evals/index_pin.json`` names every file with its bucket generation, size and sha256. A new served index
reaches CI only when that file is changed, so a run never downloads something nobody asked for, and an eval
result always belongs to a known index. Why this exists: docs/ops/ci-index-cost.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PIN = ROOT / "evals" / "index_pin.json"
DATA = ROOT / "data" / "processed"

# Paths no eval step and no index test reads. Everything else counts, so a new folder is an input until listed.
_NOT_INPUTS = ("docs/", "reports/", "frontend/", "ops/", ".github/")
_STILL_INPUTS = (".github/workflows/ci.yml",)


def is_input(path: str) -> bool:
    """Whether a change of ``path`` can change what the eval job reports."""
    if path in _STILL_INPUTS:
        return True
    return not (path.startswith(_NOT_INPUTS) or path.endswith(".md"))


def _git(repo: Path, *args: str) -> list[str]:
    cmd = ["git", "-c", "core.quotepath=off", *args, "-z"]
    out = subprocess.run(cmd, cwd=repo, capture_output=True, check=True).stdout  # noqa: S603
    return [p for p in out.decode("utf-8").split("\0") if p]


def inputs_digest(repo: Path = ROOT) -> str:
    """One digest over the content of every eval input at HEAD."""
    rows = [r for r in _git(repo, "ls-tree", "-r", "HEAD") if is_input(r.split("\t", 1)[1])]
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def changed_inputs(repo: Path, base: str) -> list[str]:
    """The eval inputs that differ between ``base`` and HEAD (a rename counts as a removal and an addition)."""
    return [p for p in _git(repo, "diff", "--name-only", "--no-renames", base, "HEAD") if is_input(p)]


def load_pin(path: Path = PIN) -> dict[str, Any]:
    pin: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return pin


def cache_key(pin: dict[str, Any]) -> str:
    """The build id, plus a digest of the pinned files so that two indexes never share a key."""
    files = json.dumps([[f["path"], f["sha256"]] for f in pin["files"]])
    return f"search-index-{pin['build_id']}-{hashlib.sha256(files.encode()).hexdigest()[:16]}"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def missing(pin: dict[str, Any], data: Path) -> list[dict[str, Any]]:
    """The pinned files that are absent from ``data`` or differ from the pin."""

    def bad(f: dict[str, Any]) -> bool:
        p = data / f["path"]
        return not p.is_file() or p.stat().st_size != f["size"] or _sha256(p) != f["sha256"]

    with ThreadPoolExecutor(4) as pool:
        return [f for f, b in zip(pin["files"], pool.map(bad, pin["files"]), strict=True) if b]


def _bucket(pin: dict[str, Any]) -> Any:
    # lazy: a cache hit needs neither the package nor credentials
    from google.cloud import storage

    return storage.Client().bucket(pin["bucket"])


def probe(pin: dict[str, Any], bucket: Any = None) -> list[str]:
    """Keys the bucket no longer holds as pinned, from metadata only. Raises when the bucket does not answer."""
    bucket = bucket or _bucket(pin)
    return [
        f["key"]
        for f in pin["files"]
        if (blob := bucket.get_blob(f["key"], generation=int(f["generation"]))) is None or blob.size != f["size"]
    ]


def download(pin: dict[str, Any], data: Path, bucket: Any = None) -> int:
    """Fetch the missing files at their pinned generation; returns the bytes downloaded."""
    files = missing(pin, data)
    if files:
        bucket = bucket or _bucket(pin)
    for f in files:
        target = data / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        bucket.blob(f["key"], generation=int(f["generation"])).download_to_filename(str(part))
        if part.stat().st_size != f["size"] or _sha256(part) != f["sha256"]:
            part.unlink()
            raise SystemExit(f"{f['key']} does not match evals/index_pin.json")
        part.replace(target)
        print(f"downloaded {f['key']}: {f['size']:,} bytes")
    return sum(f["size"] for f in files)


def _output(**values: object) -> None:
    lines = "".join(f"{k}={v}\n" for k, v in values.items())
    print(lines, end="")
    if target := os.environ.get("GITHUB_OUTPUT"):
        with Path(target).open("a", encoding="utf-8") as f:
            f.write(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("what", choices=("inputs", "pin", "probe", "download", "check"))
    ap.add_argument("--base", default="", help="compare the inputs with this revision (pull requests)")
    a = ap.parse_args(argv)
    if a.what == "inputs":
        changed = changed_inputs(ROOT, a.base) if a.base else ["(not compared)"]
        print(f"eval inputs changed: {len(changed)}", *changed[:20], sep="\n  ")
        _output(digest=inputs_digest(), changed="true" if changed else "false")
        return 0
    pin = load_pin()
    if a.what == "probe":
        for key in (gone := probe(pin)):
            print(f"::error::{key} in the bucket is not the file in evals/index_pin.json: update the pin")
        return 1 if gone else 0
    if a.what == "download":
        download(pin, DATA)
        return 0
    left = missing(pin, DATA)
    if a.what == "pin":
        _output(key=cache_key(pin), need_bytes=sum(f["size"] for f in left))
        return 0
    for f in left:
        print(f"::error::data/processed/{f['path']} is missing or differs from evals/index_pin.json")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
