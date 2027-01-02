"""Index data leaves the catalogue refresh only encrypted (scripts/ci/seal.py). Hermetic."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import eval_index as ei  # noqa: E402
import seal as s  # noqa: E402

TOKEN = {"HF_TOKEN": "${{ secrets.HF_TOKEN }}"}

# Every path a workflow may upload. An artifact of a public repository can be downloaded by anyone with an account, so
# a new path fails here until someone has checked that it holds no index data.
_UPLOADS = {
    "catalogue-refresh-seed": {"seed/sealed", "seed/seed_source.json"},
    "catalogue-refresh-fetch": {"fetch.json", "fetch-state.json.gz", "raw"},
    # evidence-issue.json: an issue title and a body naming stores and the run link (src/refresh/sitemap_alert.py); no
    # article id or product link. The same text becomes a public issue, like issue.json of the state artifact.
    "catalogue-refresh-evidence": {"sealed/evidence", "evidence-issue.json", "raw/*__sitemap.json.gz"},
    "catalogue-refresh-state": {
        "sealed/state", "out/report.json", "out/report.md", "out/time.txt", "out/drop_reconcile.json",
        "out/drop_reconcile.md", "dead_link_sample.json", "dead_links.json", "dead_link_sample_carried.json",
        "dead_links_carried.json", "sealed/evidence", "fetch.json", "fetch-state.json.gz", "issue.json",
    },
    "catalogue-refresh-build": {"sealed/build"},
    "catalogue-refresh-summary": {"refresh-summary.json"},
    "onnx-sha256": {"onnx-sha256.txt"},
}  # fmt: skip


@pytest.fixture
def build(tmp_path: Path) -> Path:
    for name, body in (("unified/a.faiss", b"vectors"), ("clip/unified/a.faiss", b"vectors"), ("crawl.json", b"{}")):
        p = tmp_path / "build" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
    return tmp_path / "build"


def _tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_folder_and_a_file_come_back_as_they_were(build: Path, tmp_path: Path) -> None:
    assert s.seal(build, tmp_path / "x", "t") == 3
    assert not any(b"vectors" in b for b in _tree(tmp_path / "x").values())
    assert s.unseal(tmp_path / "x", tmp_path / "back", "t") == 3
    assert _tree(tmp_path / "back") == _tree(build)
    assert s.seal(build / "crawl.json", tmp_path / "y", "t") == 1
    assert list(_tree(tmp_path / "y")) == ["crawl.json.enc"]


@pytest.mark.parametrize("damage", ["token", "flip", "cut", "swap"])
def test_what_cannot_be_opened_stops_the_run(build: Path, tmp_path: Path, damage: str) -> None:
    s.seal(build, tmp_path / "x", "t")
    one, other = tmp_path / "x/clip/unified/a.faiss.enc", tmp_path / "x/crawl.json.enc"
    good = one.read_bytes()
    one.write_bytes({"flip": good[:-1] + bytes([good[-1] ^ 1]), "cut": good[:5], "swap": other.read_bytes()}.get(damage, good))
    with pytest.raises(SystemExit, match="cannot be opened"):
        s.unseal(tmp_path / "x", tmp_path / "back", "other" if damage == "token" else "t")


def test_nothing_to_do_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    for call in (s.seal, s.unseal):
        with pytest.raises(SystemExit, match="::error::no"):
            call(tmp_path / "empty", tmp_path / "out", "t")
    with pytest.raises(SystemExit, match="nothing to encrypt"):
        s.seal(tmp_path / "absent.npz", tmp_path / "out", "t")


def test_no_token_no_artifact(monkeypatch: pytest.MonkeyPatch, build: Path, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN is missing"):
        s.main(["seal", str(build), str(tmp_path / "x")])
    assert not (tmp_path / "x").exists()


def test_cache_and_artifact_do_not_share_a_key(build: Path, tmp_path: Path) -> None:
    s.seal(build / "crawl.json", tmp_path / "x", "t")
    blob = (tmp_path / "x/crawl.json.enc").read_bytes()
    assert s.AESGCM(ei._derive("t", "artifact")).decrypt(blob[:12], blob[12:], b"crawl.json") == b"{}"
    with pytest.raises(s.InvalidTag):
        s.AESGCM(ei._derive("t", "encryption")).decrypt(blob[:12], blob[12:], b"crawl.json")


# --- the workflows --------------------------------------------------------------------------------------


def _workflow(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))
    return data


def test_every_uploaded_path_is_on_the_list() -> None:
    found: dict[str, set[str]] = {}
    for path in (ROOT / ".github/workflows").glob("*.y*ml"):
        for job in _workflow(path.name)["jobs"].values():
            for step in job.get("steps", []):
                if "upload-artifact" in step.get("uses", ""):
                    w = step["with"]
                    found.setdefault(w["name"], set()).update(line.strip() for line in w["path"].splitlines())
    egress = {k: found.pop(k) for k in list(found) if k.startswith("bucket-egress")}
    assert not egress  # records of bucket downloads: none is made any more
    assert found == _UPLOADS


def _names(job: dict[str, Any]) -> list[str]:
    return [st.get("name") or f"{st['uses'].split('@')[0]} {st.get('with', {}).get('name', '')}".strip() for st in job["steps"]]


@pytest.mark.parametrize(
    ("job", "step", "command", "before", "after"),
    [
        ("seed", "Encrypt the seed", "seal seed/index-state.npz seed/sealed",
         "Seed the previous state from the newest build, else the served legacy layout (read-only)",
         "actions/upload-artifact catalogue-refresh-seed"),
        ("build", "Use the seed as the previous state", "open seed/sealed prev", "Seed artifact (master only)",
         "Warn when there is no previous state"),
        ("build", "Encrypt the evidence", "seal drop-evidence.json sealed/evidence",
         "Evidence for large drops (link samples of triggered stores)", "Upload the evidence (artifact)"),
        ("build", "Encrypt the evidence", "seal dead_links_evidence.json sealed/evidence",
         "Evidence for large drops (link samples of triggered stores)", "Upload the evidence (artifact)"),
        ("build", "Encrypt the state", "seal out/index-state.npz sealed/state", "Incremental build",
         "Upload state and report (artifacts only)"),
        ("build", "Encrypt the build directory", "seal build sealed/build",
         "Export the state to the served build layout (no manifest yet)", "Upload the build directory (artifact)"),
        ("publish", "Open the build directory", "open sealed/build build", "actions/download-artifact catalogue-refresh-build",
         "Validate (all gates) and publish only when publish=true"),
    ],
)  # fmt: skip
def test_index_data_is_sealed_before_an_upload_and_opened_after_a_download(
    job: str, step: str, command: str, before: str, after: str
) -> None:
    spec = _workflow("catalogue-refresh.yml")["jobs"][job]
    names = _names(spec)
    assert names.index(before) < names.index(step) < names.index(after)
    one = spec["steps"][names.index(step)]
    assert f"python scripts/ci/seal.py {command}" in one["run"] and one["env"] == TOKEN
    assert "continue-on-error" not in one and "|| " not in one["run"].split("seal.py")[1]


def test_a_state_of_a_failed_run_is_sealed_too_and_only_an_absent_one_is_skipped() -> None:
    steps = {st.get("name"): st for st in _workflow("catalogue-refresh.yml")["jobs"]["build"]["steps"]}
    assert steps["Upload state and report (artifacts only)"]["if"] == "always()"
    assert steps["Encrypt the state"]["if"] == "always() && inputs.evidence_only != true"  # those build no state
    assert steps["Encrypt the state"]["run"].startswith('if [ ! -f out/index-state.npz ]; then')


@pytest.mark.parametrize(
    ("files", "code"),
    [
        (["sealed/state/index-state.npz.enc", "out/report.json"], 0),
        (["fetch.json"], 0),  # that build died: its raw pages are built now
        (["out/index-state.npz", "out/report.json"], 1),  # from before the encryption
        (["out/report.json"], 1),  # the encryption failed
    ],
)
def test_an_earlier_state_that_is_not_sealed_stops_the_run(tmp_path: Path, files: list[str], code: int) -> None:
    bash = shutil.which("bash")
    if not bash or "system32" in bash.lower():
        pytest.skip("no POSIX shell")
    steps = _workflow("catalogue-refresh.yml")["jobs"]["build"]["steps"]
    run = next(st for st in steps if st.get("name") == "Previous state")["run"]
    guard = run[run.index("if [ -n \"$(find prev_dl -name index-state.npz ") : run.index("found=$(find")]
    for name in files:
        (tmp_path / "prev_dl" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "prev_dl" / name).write_bytes(b"x")
    (tmp_path / "step.sh").write_text(guard, encoding="utf-8", newline="\n")
    done = subprocess.run([bash, "-e", "step.sh"], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert done.returncode == code and ("cannot be continued" in done.stdout) == bool(code)


_EVIDENCE = {
    "drop-evidence.json": b'{"samples": {"tjori": {"article_id": "tjori-1", "url": "https://tjori.example/p/1"}}}',
    "dead_links_evidence.json": b'{"checked": [{"article_id": "tjori-1", "status": 404}]}',
}


def _bash_step(name: str, start: str | None = None) -> str:
    """The run text of a build step (from the line that starts with `start`), calling seal.py of this checkout."""
    run: str = next(st for st in _workflow("catalogue-refresh.yml")["jobs"]["build"]["steps"] if st.get("name") == name)["run"]
    if start:
        run = run[run.index(start) :]
    here = f'"{Path(sys.executable).as_posix()}" "{(ROOT / "scripts/ci/seal.py").as_posix()}"'
    return 'export PATH="/usr/bin:$PATH"\nid=7\n' + run.replace("python scripts/ci/seal.py", here)


def _sh(script: str, cwd: Path, token: str | None) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if not bash or "system32" in bash.lower():
        pytest.skip("no POSIX shell")
    (cwd / "step.sh").write_text(script, encoding="utf-8", newline="\n")
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"} | ({"HF_TOKEN": token} if token else {})
    return subprocess.run([bash, "-e", "step.sh"], cwd=cwd, env=env, capture_output=True, text=True, check=False)


@pytest.fixture
def sealed_evidence(tmp_path: Path) -> Path:
    """What the step "Encrypt the evidence" leaves for the upload, sealed with the token "right"."""
    run = tmp_path / "run1"
    run.mkdir()
    for name, body in _EVIDENCE.items():
        (run / name).write_bytes(body)
    done = _sh(_bash_step("Encrypt the evidence"), run, "right")
    assert done.returncode == 0, done.stdout + done.stderr
    out = run / "sealed/evidence"
    assert sorted(_tree(out)) == ["dead_links_evidence.json.enc", "drop-evidence.json.enc"]
    assert not any(b"tjori" in b for b in _tree(out).values())  # no article id or link in the clear
    return out


@pytest.mark.parametrize("with_sitemaps", [True, False])  # the reader must not depend on where the artifact root is
def test_the_right_key_restores_the_evidence_and_a_wrong_one_stops_the_run(
    sealed_evidence: Path, tmp_path: Path, with_sitemaps: bool
) -> None:
    reader = _bash_step("Evidence of the earlier runs", start="sealed=$(find")
    for token, code in (("right", 0), ("wrong", 1), (None, 1)):
        run = tmp_path / f"run2-{token}"
        dest = run / "prev_evidence" / ("sealed/evidence" if with_sitemaps else "")
        shutil.copytree(sealed_evidence, dest)
        if with_sitemaps:
            (run / "prev_evidence/raw").mkdir()
            (run / "prev_evidence/raw/tjori__sitemap.json.gz").write_bytes(b"gz")
        done = _sh(reader, run, token)
        assert done.returncode == code, done.stdout + done.stderr
        got = {n: (run / "prev_evidence" / n).read_bytes() for n in _EVIDENCE if (run / "prev_evidence" / n).exists()}
        assert got == (_EVIDENCE if code == 0 else {})  # a wrong key writes nothing in the clear
        if token == "wrong":
            assert "cannot be opened" in done.stderr


def test_a_missing_evidence_file_stops_the_encryption(tmp_path: Path) -> None:
    (tmp_path / "drop-evidence.json").write_bytes(_EVIDENCE["drop-evidence.json"])
    assert _sh(_bash_step("Encrypt the evidence"), tmp_path, "right").returncode != 0


@pytest.mark.parametrize(
    ("files", "code", "says"),
    [
        ({"drop-evidence.json": b"{}", "raw/a__sitemap.json.gz": b"gz"}, 0, "before the evidence was encrypted"),
        # no evidence at all is lost evidence, not a wrong key: it starts again for every store (#207), see below
        ({"raw/a__sitemap.json.gz": b"gz"}, 0, "has no drop evidence: collected again for every store"),
        ({"a/drop-evidence.json.enc": b"x", "b/drop-evidence.json.enc": b"x"}, 1, "more than one drop evidence"),
    ],
)
def test_an_unencrypted_older_artifact_is_read_and_a_broken_one_stops(
    tmp_path: Path, files: dict[str, bytes], code: int, says: str
) -> None:
    for name, body in files.items():
        (tmp_path / "prev_evidence" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "prev_evidence" / name).write_bytes(body)
    done = _sh(_bash_step("Evidence of the earlier runs", start="sealed=$(find"), tmp_path, "right")
    assert done.returncode == code and says in done.stdout, done.stdout + done.stderr


def test_an_artifact_without_evidence_restarts_every_store_with_an_empty_file(tmp_path: Path) -> None:
    (tmp_path / "prev_evidence/raw").mkdir(parents=True)
    (tmp_path / "prev_evidence/raw/a__sitemap.json.gz").write_bytes(b"gz")
    done = _sh(_bash_step("Evidence of the earlier runs", start="sealed=$(find"), tmp_path, "right")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "prev_evidence/drop-evidence.json").read_bytes() == b""  # drop_evidence.py: restart all


def test_the_evidence_is_opened_with_the_token_before_any_store_is_contacted() -> None:
    build = _workflow("catalogue-refresh.yml")["jobs"]["build"]
    names = _names(build)
    step = build["steps"][names.index("Evidence of the earlier runs")]
    assert step["env"] == TOKEN and "continue-on-error" not in step
    (opener,) = [line for line in step["run"].splitlines() if "seal.py open" in line]
    assert "||" not in opener and "&&" not in opener  # a file that does not open stops right there
    assert names.index("HF_TOKEN must be set (index artifacts are encrypted)") < names.index("Evidence of the earlier runs")
    assert names.index("Evidence of the earlier runs") < names.index("Fetch (polite - resumable crawl, sitemap-driven fetching)")


def test_an_earlier_run_is_continued_from_its_sealed_state() -> None:
    build = _workflow("catalogue-refresh.yml")["jobs"]["build"]
    prev = next(st for st in build["steps"] if st.get("name") == "Previous state")
    assert prev["env"] == TOKEN and "-name index-state.npz.enc" in prev["run"]
    assert 'python scripts/ci/seal.py open "$(dirname "$found")" prev' in prev["run"]
    assert prev["run"].index("did not upload it encrypted") < prev["run"].index("its raw pages are restored")
    early = _names(build).index("HF_TOKEN must be set (index artifacts are encrypted)")
    assert early < _names(build).index("Install dependencies")  # not after hours of crawling
    assert "HF_TOKEN" not in json.dumps(build["env"])  # single steps get it, not the crawl and the build
