"""No GitHub runner may download from Cloud Storage (docs/ops/ci-index-cost.md).

Every byte a runner reads from the bucket is billed. This guard reads all workflows, and ALL code in the folders a
workflow can run from (not only the scripts it finds called, so an indirect call is covered too). Three files that
only the deployed service uses are exempt; for them it proves the switch that activates them is never set on a runner.

What a text scan cannot see: a name put together at run time. Two other layers cover that: ``GcsBuildStore`` has no
download call, and the job that runs the tests has no Google identity at all.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ops"))

import refresh_store as rs  # noqa: E402

CODE_DIRS = ("scripts", "src", "api", "eval", "evals")
# Loads the index inside Cloud Run, next to the bucket, and only when INDEX_STORE_URI is set.
SERVING = {"src/retrieval/index_store.py", "src/retrieval/index_reload.py", "api/index_runtime.py"}
# Started by a person, never by a workflow (checked below).
BY_HAND = {"scripts/deploy_demo.sh", "scripts/deploy_unified.sh", "scripts/ops/setup_deploy_iam.sh"}
# May hold a storage client: it lists, uploads and dates objects. Downloads are refused in it like anywhere else.
STORAGE_CLIENT = {"scripts/ops/refresh_store.py"}

_TEXT = re.compile(
    r"gs://|gsutil|gcsfuse|rclone|gcsfs|storage\.(?:googleapis|cloud\.google)\.com|googleapis\.com/(?:download/)?storage"
    r"|google\.cloud\.storage|google\.cloud import storage|INDEX_STORE_URI(?==)|gcloud\b[^\n;|&]*\sstorage\s"
)
_SWITCH = "INDEX_STORE_URI"  # makes the serving code load the bucket
_STORAGE_VERBS = {"cp", "mv", "cat", "rsync", "objects", "buckets", "ls"}
_GCLOUD = re.compile(r"\bgcloud(?:\.cmd)?((?:\s+--?[\w-]+(?:=\S+)?)*)\s+([a-z][\w-]*)")
_GCLOUD_OK = {"run", "auth"}
_ACTIONS_OK = {"google-github-actions/auth", "google-github-actions/setup-gcloud"}
_DOWNLOAD = re.compile(r"^(?:download_(?:to_|as_|blob_|many|chunks)\w*|transfer_manager|BlobReader|media_link|GcsFileSystem|GCSFileSystem)$")


def _shell(text: str) -> str:
    """Without comment lines and with continued lines joined."""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    return re.sub(r"\\\s*\n\s*", " ", "\n".join(lines))


def text_problems(text: str) -> list[str]:
    return [m.group(0) for m in _TEXT.finditer(text)]


def command_problems(text: str) -> list[str]:
    """For workflows and shell scripts: also every ``gcloud`` group that no deploy needs."""
    found = text_problems(text) + ([_SWITCH] if _SWITCH in text else [])
    return found + [f"gcloud {m.group(2)}" for m in _GCLOUD.finditer(text) if m.group(2) not in _GCLOUD_OK]


def _strings(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [s for k, v in node.items() for s in (str(k), *_strings(v))]
    if isinstance(node, list):
        return [s for v in node for s in _strings(v)]
    return [str(node)]


def _inputs(node: Any) -> list[Any]:
    """Every ``with:`` block."""
    if isinstance(node, dict):
        return [v for k, v in node.items() if k == "with"] + [i for v in node.values() for i in _inputs(v)]
    return [i for v in node for i in _inputs(v)] if isinstance(node, list) else []


def workflow_problems(text: str) -> list[str]:
    values = _strings(yaml.safe_load(text))
    found = [p for v in values for p in command_problems(_shell(v))]
    uses = [v.split("@")[0] for v in values if v.startswith("google-github-actions/")]
    found += [u for u in uses if u not in _ACTIONS_OK]
    # any other action that is handed the bucket
    given = [s for v in _inputs(yaml.safe_load(text)) for s in _strings(v)]
    return found + [f"action input {s}" for s in given if "asa-demo-indices" in s or "env.BUCKET" in s]


def python_problems(source: str, may_hold_client: bool = False) -> list[str]:
    tree = ast.parse(source)
    docs = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and n.body
        and isinstance(n.body[0], ast.Expr)
    }
    found: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute | ast.Name):
            name = n.attr if isinstance(n, ast.Attribute) else n.id
            found += [name] if _DOWNLOAD.match(name) else []
            found += ["the store's raw bucket"] if name == "_bkt" and not may_hold_client else []
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            found += text_problems(n.value) + ([n.value] if _DOWNLOAD.match(n.value) else [])
        elif isinstance(n, ast.Import | ast.ImportFrom):
            names = [f"{getattr(n, 'module', None) or ''}.{a.name}".strip(".") for a in n.names]
            client = [x for x in names if x.startswith(("google.cloud.storage", "gcsfs"))]
            found += [] if may_hold_client else client
        elif isinstance(n, ast.List | ast.Tuple):
            words = [e.value if isinstance(e, ast.Constant) else None for e in n.elts]
            found += [f"storage {b}" for a, b in zip(words, words[1:], strict=False) if a == "storage" and b in _STORAGE_VERBS]
        # reading the switch is fine, setting it is not
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and ast.unparse(n.slice) == repr(_SWITCH):
            found.append(f"sets {_SWITCH}")
        elif isinstance(n, ast.Dict) and any(isinstance(k, ast.Constant) and k.value == _SWITCH for k in n.keys):
            found.append(f"sets {_SWITCH}")
        elif isinstance(n, ast.Call) and ast.unparse(n.func).endswith(("setdefault", "putenv", "setenv", "dict", "environ.update")):
            named = [a.value for a in n.args if isinstance(a, ast.Constant)] + [k.arg for k in n.keywords]
            found += [f"sets {_SWITCH}"] if _SWITCH in named else []
    return found


def problems(root: Path) -> dict[str, list[str]]:
    """file -> why it could download from Cloud Storage, for everything a runner may execute."""
    out: dict[str, list[str]] = {}
    for p in sorted((root / ".github").rglob("*.y*ml")):
        out[p.relative_to(root).as_posix()] = workflow_problems(p.read_text(encoding="utf-8"))
    for folder in CODE_DIRS:
        for p in sorted((root / folder).rglob("*")):
            name = p.relative_to(root).as_posix()
            if name in SERVING | BY_HAND or "node_modules" in p.parts:
                continue
            if p.suffix == ".py":
                out[name] = python_problems(p.read_text(encoding="utf-8"), name in STORAGE_CLIENT)
            elif p.suffix in {".sh", ".ps1", ".js", ".mjs"}:
                out[name] = command_problems(_shell(p.read_text(encoding="utf-8")))
    for p in [*root.glob("Dockerfile*"), *root.glob("*.sh")]:
        out[p.name] = command_problems(_shell(p.read_text(encoding="utf-8")))
    return {k: v for k, v in out.items() if v}


def test_nothing_a_runner_executes_can_download_from_cloud_storage() -> None:
    assert problems(ROOT) == {}


def test_the_scan_sees_the_real_files() -> None:
    """An empty scan would pass too."""
    assert len(list((ROOT / ".github/workflows").glob("*.yml"))) >= 7
    assert sum(len(list((ROOT / d).rglob("*.py"))) for d in CODE_DIRS) > 100
    for name in SERVING | BY_HAND | STORAGE_CLIENT:
        assert (ROOT / name).is_file(), name


def test_the_exempt_files_are_not_used_on_a_runner() -> None:
    workflows = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / ".github").rglob("*.y*ml"))
    scripts = [p for p in (ROOT / "scripts").rglob("*") if p.suffix in {".py", ".sh"}]
    texts = {p.name: _shell(p.read_text(encoding="utf-8")) for p in scripts} | {"workflows": _shell(workflows)}
    for name in BY_HAND:
        short = Path(name).name
        for where, text in texts.items():
            if where != short:  # an error message may tell a person to run it
                assert not [ln for ln in text.splitlines() if short in ln and "echo" not in ln and "print" not in ln], where
    assert "INDEX_STORE_URI" not in _shell(workflows)


def test_a_job_with_a_google_identity_never_runs_the_tests_or_the_service() -> None:
    """The serving code is imported by tests: it must not meet credentials there."""
    with_identity = set()
    for p in (ROOT / ".github/workflows").glob("*.yml"):
        for name, job in yaml.safe_load(p.read_text(encoding="utf-8"))["jobs"].items():
            if any("google-github-actions/auth" in s.get("uses", "") for s in job.get("steps", [])):
                with_identity.add(f"{p.stem}.{name}")
                runs = "\n".join(s.get("run", "") for s in job["steps"])
                assert not re.search(r"\bpytest\b|uvicorn|eval_gate|onnx_equivalence", runs), name
    assert with_identity == {
        "catalogue-refresh.publish", "catalogue-refresh.preflight", "catalogue-refresh.retain",
        "deploy.index-preflight", "deploy.deploy", "deploy.revision-count",
    }  # fmt: skip


def test_the_build_store_refuses_to_download_and_asks_google_nothing() -> None:
    class Untouchable:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"the client was used: {name}")

    store = rs.GcsBuildStore("bkt", client=Untouchable())
    with pytest.raises(rs.StoreError, match="never downloaded"):
        store.read_object("20261215T020000Z", "dense.faiss", 10**9)
    with pytest.raises(rs.StoreError, match="never downloaded"):
        store.read_key("unified/unified/dense.faiss", 10**9)
    tree = ast.parse((ROOT / "scripts/ops/refresh_store.py").read_text(encoding="utf-8"))
    gcs = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GcsBuildStore")
    used = {n.attr for n in ast.walk(gcs) if isinstance(n, ast.Attribute)}
    assert not used & {"open", "read_bytes"} and not any(_DOWNLOAD.match(a) for a in used)


_JOB = "jobs:\n  a:\n    steps:\n"


@pytest.mark.parametrize(
    ("name", "text"),
    [
        (".github/workflows/a.yml", _JOB + "      - run: gsutil cp x y\n"),
        (".github/workflows/a.yml", _JOB + "      - run: gcloud storage cp a b\n"),
        (".github/workflows/a.yml", _JOB + "      - run: |\n          gcloud \\\n            storage cp a b\n"),
        (".github/workflows/a.yml", _JOB + "      - run: gcloud --project=p alpha storage cp a b\n"),
        (".github/workflows/a.yml", _JOB + "      - run: echo\n        env: {U: 'gs://b/x'}\n"),
        (".github/workflows/a.yml", "env: {INDEX_STORE_URI: x}\n" + _JOB + "      - run: echo\n"),
        (".github/workflows/a.yml", _JOB + "      - run: curl https://storage.googleapis.com/b/x\n"),
        (".github/workflows/a.yml", _JOB + "      - run: python -c 'from google.cloud import storage'\n"),
        (".github/workflows/a.yml", _JOB + "      - uses: google-github-actions/get-secretmanager-secrets@v3\n"),
        (".github/actions/x/action.yml", "runs:\n  steps:\n    - run: gsutil ls\n"),
        ("scripts/a.py", "from google.cloud import storage\n"),
        ("scripts/a.py", "import google.cloud.storage as s\n"),
        ("scripts/a.py", "import importlib\nimportlib.import_module('google.cloud.storage')\n"),
        ("scripts/a.py", "def f(b):\n    b.download_to_filename('x')\n"),
        ("scripts/a.py", "def f(b):\n    getattr(b, 'download_as_bytes')()\n"),
        ("scripts/a.py", "import subprocess\nsubprocess.run(['gcloud', 'storage', 'cp', 'a', 'b'])\n"),
        ("scripts/a.py", "import pandas as pd\npd.read_parquet('gs://b/x')\n"),
        ("scripts/a.py", "import os\nos.environ['INDEX_STORE_URI'] = 'x'\n"),
        ("scripts/a.py", "env = {'INDEX_STORE_URI': u}\n"),
        ("scripts/a.py", "env = dict(os.environ, INDEX_STORE_URI=u)\n"),
        ("scripts/a.py", "os.environ.setdefault('INDEX_STORE_URI', u)\n"),
        ("scripts/a.py", "subprocess.run([gcloud, 'storage', 'cp', a, b])\n"),
        ("scripts/a.py", "os.system('gcloud --quiet storage cp a b')\n"),
        ("scripts/a.sh", "INDEX_STORE_URI=x python a.py\n"),
        ("scripts/a.sh", "gcloud artifacts files download x\n"),
        ("scripts/a.py", "from pyarrow.fs import GcsFileSystem\nGcsFileSystem().open_input_stream('b/x')\n"),
        ("scripts/a.py", "rs.GcsBuildStore(b)._bkt().blob('x').open('rb')\n"),
        ("scripts/a.py", "os.environ.update(INDEX_STORE_URI=u)\n"),
        (".github/workflows/a.yml", _JOB + "      - uses: some/download@v1\n        with: {bucket: '${{ env.BUCKET }}'}\n"),
        ("Dockerfile", "RUN gsutil cp a b\n"),
        ("scripts/a.sh", "gcloud storage rsync a b\n"),
        ("src/deep/er/a.py", "import gcsfs\n"),
        ("scripts/ops/refresh_store.py", "from google.cloud import storage\ndef f(b):\n    b.download_as_bytes()\n"),
    ],
)
def test_the_guard_finds_a_planted_download(tmp_path: Path, name: str, text: str) -> None:
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    assert list(problems(tmp_path)) == [name]


def test_the_guard_accepts_what_deploys_need(tmp_path: Path) -> None:
    wf = tmp_path / ".github/workflows/a.yml"
    wf.parent.mkdir(parents=True)
    wf.write_text(
        _JOB + "      - uses: google-github-actions/auth@v3\n      - run: |\n          # gs:// in a comment\n"
        "          gcloud run deploy x\n          gcloud auth configure-docker y --quiet\n",
        encoding="utf-8",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/a.py").write_text('"""Reads gs://b/x."""\nu = os.environ.get("INDEX_STORE_URI")\n', encoding="utf-8")
    assert problems(tmp_path) == {}
