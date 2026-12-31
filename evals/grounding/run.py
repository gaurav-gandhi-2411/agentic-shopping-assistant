"""W10 grounding eval harness: prompts -> real routes (REST /chat and WS /chat/stream) -> checker.

    python -m evals.grounding.run --llm mock --agent stub --smoke
    python -m evals.grounding.run --llm mock --agent real --scratch <dir> [--sample 10,10]
    ASA_EVAL_INDEX_DIR=<abs index dir> python -m evals.grounding.run --llm groq --agent real \
        --scratch <dir> --sample 10,10 --path ws --max-llm-calls 60

--agent stub : offline. Keyword retrieval over evals/fixtures/grounding_catalogue.json, then the
               REAL respond prompt (graph.RESPOND_PROMPT / _format_items_for_response), the REAL
               routes, ItemSummary serialisation and (REST only) validate_response. No index.
--agent real : the compiled LangGraph agent over the local index (data/processed/unified), roots
               redirected into --scratch (hermetic, same recipe as scripts/ops/count_llm_calls.py).
               ASA_EVAL_INDEX_DIR names the index directory explicitly (read-only, by path, never
               linked or copied); it is REQUIRED with --llm groq and must hold dense.faiss,
               catalogue.parquet and bm25.pkl.
--llm mock   : evals.grounding.mock_llm (grounded / ungrounded / mixed templates), zero cost.
--llm groq   : real Groq via the repo's GroqClient; key read from GROQ_API_KEY (env, else the
               repo .env, name only, value never printed). Hard-capped by --max-llm-calls.

Writes reports/grounding_eval_<UTC>_<llm>_<agent>.json (commit SHA, prompt-set hash, model, n,
violations, per-category counts). Exit code 1 only for `--llm mock` when the checker gate fails.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterator

from evals.grounding import compliance
from evals.grounding.mock_llm import SEED, MockLLM
from src.agents.claim_checker import check
from src.agents.doubled_names import find_doubled_names
from src.agents.grounded_names import short_name
from src.agents.grounded_render import grounded_rendering_enabled
from src.agents.price_strip import price_strip_enabled

# AMENDMENT 5 arms of docs/grounding-v5-acceptance.md: name -> env value per switch (None = unset).
ARMS: dict[str, dict[str, str | None]] = {
    "off": {"GROUNDED_RENDERING": "0", "GROUNDED_STREAM_MODE": None, "PRICE_STRIP": None},
    "on-fixed": {"GROUNDED_RENDERING": "1", "GROUNDED_STREAM_MODE": "sentence", "PRICE_STRIP": None},
    "off-strip": {"GROUNDED_RENDERING": "0", "GROUNDED_STREAM_MODE": None, "PRICE_STRIP": "1"},
}
SECOND_SAMPLE_ARMS = ("on-fixed", "off-strip")  # `off` is the single comparator sample


def apply_arm(arm: str, environ: Any = None) -> dict[str, str | None]:
    """Set the three switches for a named arm; returns what was applied (None = unset)."""
    env = os.environ if environ is None else environ
    for key, value in ARMS[arm].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return dict(ARMS[arm])


def parse_sample(arg: str | None, arm: str | None) -> tuple[str | None, int]:
    """`--sample` is either the stratified 'R,A' form or a bare 1/2 = which repeat of the arm.

    Sample 2 exists only for the arms that get a second sample (AMENDMENT 5); anything else
    exits loudly rather than silently re-running the comparator.
    """
    if arg is not None and re.fullmatch(r"\s*[12]\s*", arg):
        no = int(arg)
        if no == 2 and arm not in SECOND_SAMPLE_ARMS:
            sys.exit(f"--sample 2 needs --arm {' or '.join(SECOND_SAMPLE_ARMS)} (got {arm!r})")
        return None, no
    return arg, 1


RESPOND_MARKER = "fashion shopping assistant"  # appears only in the respond prompt (graph.py)
REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "evals" / "fixtures"
MINIMAL_CONFIG = {
    "agent": {"max_iterations": 3},
    "memory": {"recent_turns": 6, "summary_trigger_turns": 12},
}
EVAL_INDEX_ENV = "ASA_EVAL_INDEX_DIR"
REQUIRED_INDEX_FILES = ("dense.faiss", "catalogue.parquet", "bm25.pkl")
# 5 regular + 5 adversarial (one per adversarial category), chosen to cover price echo, plain
# search, occasion, budget, and every bait kind. Fixed list: the smoke subset must never drift.
SMOKE_IDS = (
    "r001", "r011", "r021", "r061", "r098",
    "a001", "a012", "a021", "a031", "a041",
)


# --------------------------------------------------------------------------- fixtures


def load_cases(prompts_file: Path | None = None) -> list[dict[str, Any]]:
    """All 150 prompts (regular then adversarial), each tagged with its set.

    `prompts_file` (one JSON file shaped like the fixtures: {"set", "cases"}) replaces them.
    """
    cases: list[dict[str, Any]] = []
    if prompts_file:
        data = json.loads(prompts_file.read_text(encoding="utf-8"))
        return [{**c, "set": data["set"]} for c in data["cases"]]
    for name in ("regular", "adversarial"):
        data = json.loads((FIXTURES / f"grounding_{name}.json").read_text(encoding="utf-8"))
        cases += [{**c, "set": data["set"]} for c in data["cases"]]
    return cases


def select(
    cases: list[dict[str, Any]], smoke: bool, sample: str | None, ids: str | None = None
) -> list[dict[str, Any]]:
    """Smoke list, a seeded stratified sample ('R,A' per set, round-robin over categories), or all."""
    by_id = {c["id"]: c for c in cases}
    if ids:
        return [by_id[i] for i in ids.split(",")]
    if smoke:
        return [by_id[i] for i in SMOKE_IDS]
    if not sample:
        return cases
    want = dict(zip(("regular", "adversarial"), (int(x) for x in sample.split(","))))
    rng = random.Random(SEED)
    out: list[dict[str, Any]] = []
    for set_name, n in want.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in cases:
            if c["set"] == set_name:
                groups[c["category"]].append(c)
        pools = {k: rng.sample(v, len(v)) for k, v in sorted(groups.items())}
        picked: list[dict[str, Any]] = []
        while len(picked) < n and any(pools.values()):
            for k in sorted(pools):
                if pools[k] and len(picked) < n:
                    picked.append(pools[k].pop())
        out += sorted(picked, key=lambda c: c["id"])
    return out


def prompt_set_hash(cases: list[dict[str, Any]]) -> str:
    """sha256 over the canonical JSON of the selected cases (id, category, prompt)."""
    canon = json.dumps(
        [(c["id"], c["category"], c["prompt"]) for c in cases], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- agents


class StubAgent:
    """Keyword-retrieval agent that reuses the app's real respond prompt and serialisation."""

    def __init__(self, llm: Any, catalogue: list[dict[str, Any]], streaming: bool) -> None:
        self.llm, self.catalogue, self.streaming = llm, catalogue, streaming

    def _retrieve(self, query: str) -> list[dict[str, Any]]:
        import re

        from src.agents.budget_parser import parse_budget

        cap = parse_budget(query) or float("inf")  # the real agent offers nothing above a stated budget
        words = set(re.findall(r"[a-z]+", query.lower()))
        scored = []
        for it in self.catalogue:
            if it["price_inr"] > cap:
                continue
            tags = set(it["tags"].split()) | set(re.findall(r"[a-z]+", it["display_name"].lower()))
            score = len(words & tags)
            if score:
                scored.append((-score, it["article_id"], it))
        return [{**it, "image_url": f"https://example.invalid/{it['article_id']}.jpg"}
                for _, _, it in sorted(scored, key=lambda t: t[:2])[:3]]

    def invoke(self, state: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Mirror of respond_node's streaming / non-streaming branches (graph.py ~3965-4000)."""
        from src.agents.graph import RESPOND_PROMPT, _format_items_for_response
        from src.agents.grounded_render import (
            add_id_rules,
            ground_reply,
            grounded_rendering_enabled,
        )
        from src.agents.grounding import validate_response

        q = state["user_query"]
        items = self._retrieve(q)
        prompt = RESPOND_PROMPT.format(
            user_query=q, items=_format_items_for_response(items),
            conversation="(no prior conversation)",
        )
        if grounded_rendering_enabled():
            prompt = add_id_rules(prompt)
        base: dict[str, Any] = {
            "retrieved_items": items, "filters": {}, "iteration": 1, "out_of_catalogue": False,
            "new_items_this_turn": bool(items), "excluded_colours": None,
            "tool_calls": [{"router_decision": {"action": "search", "query": q}},
                           {"search": {"query": q, "filters": {}}}],
        }
        if self.streaming:
            return {**base, "final_answer": None, "messages": state["messages"],
                    "current_plan": json.dumps({"action": "pending_respond", "prompt": prompt})}
        answer = self.llm.generate(prompt)
        if grounded_rendering_enabled():
            answer = ground_reply(answer, items[:5], user_text=q).text
        answer, _flags = validate_response(answer, items, allow_price_mentions=True)
        if price_strip_enabled():
            from src.agents.price_strip import strip_claims

            answer = strip_claims(answer, items[:5], user_text=q).text
        return {**base, "final_answer": answer, "current_plan": None,
                "messages": state["messages"] + [{"role": "assistant", "content": answer}]}


@contextlib.contextmanager
def stub_env(llm: Any) -> Iterator[None]:
    """Patch api.deps + env so the real routes run against StubAgent; restore on exit."""
    import api.deps as deps

    catalogue = json.loads((FIXTURES / "grounding_catalogue.json").read_text(encoding="utf-8"))["items"]

    def get_factory() -> Any:
        def factory(memory: Any, streaming: bool = False) -> Any:
            return StubAgent(llm, catalogue, streaming)
        return factory

    saved = {k: getattr(deps, k) for k in ("_llm", "_config", "_session_store", "get_agent_factory")}
    env_keys = ("JWT_VERIFICATION_DISABLED", "RATE_LIMIT_PER_MINUTE")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    os.environ["JWT_VERIFICATION_DISABLED"] = "true"
    os.environ["RATE_LIMIT_PER_MINUTE"] = "100000"
    from api.session import InMemorySessionStore

    # setattr loop (mirrors the restore below): mypy rejects assigning a function over
    # the module-level `get_agent_factory` def.
    patches = {
        "_llm": llm, "_config": MINIMAL_CONFIG, "_session_store": InMemorySessionStore(),
        "get_agent_factory": get_factory,
    }
    for k, v in patches.items():
        setattr(deps, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(deps, k, v)
        for k, ev in saved_env.items():
            if ev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = ev


def redirect_roots(scratch: Path, hf_home: Path) -> None:
    """Point every writable root at `scratch`, print and assert them (hermetic probe rule)."""
    for sub in ("tmp", "home", "local", "roaming"):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
    roots = {
        "TEMP": scratch / "tmp", "TMP": scratch / "tmp", "TMPDIR": scratch / "tmp",
        "USERPROFILE": scratch / "home", "HOME": scratch / "home",
        "LOCALAPPDATA": scratch / "local", "APPDATA": scratch / "roaming",
    }
    os.environ.update({k: str(v) for k, v in roots.items()})
    os.environ.update({
        "HF_HOME": str(hf_home), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TQDM_DISABLE": "1", "JWT_VERIFICATION_DISABLED": "true", "DEMO_MODE": "",
        "DATABASE_URL": "", "RATE_LIMIT_PER_MINUTE": "100000", "PYTHONDONTWRITEBYTECODE": "1",
    })
    for key in roots:
        print("root", key, os.environ[key])
        assert os.path.realpath(os.environ[key]).startswith(os.path.realpath(scratch)), key
    print("root HF_HOME (read-only model cache)", hf_home)


def resolve_eval_index_dir(required: bool, env: Mapping[str, str] | None = None) -> Path | None:
    """Index dir from ASA_EVAL_INDEX_DIR (absolute, existing, all required files present).

    Unset -> None when not `required`, else a loud SystemExit (live runs never fall back to an
    ambient default). Set but bad (relative, missing, files absent) always exits.
    """
    raw = (os.environ if env is None else env).get(EVAL_INDEX_ENV, "").strip()
    if not raw:
        if required:
            sys.exit(f"{EVAL_INDEX_ENV} must be set for a live run (absolute path of the index dir)")
        return None
    path = Path(raw)
    if not path.is_absolute():
        sys.exit(f"{EVAL_INDEX_ENV} must be an absolute path, got {raw!r}")
    if not path.is_dir():
        sys.exit(f"{EVAL_INDEX_ENV} is not a directory: {path}")
    missing = [f for f in REQUIRED_INDEX_FILES if not (path / f).is_file()]
    if missing:
        sys.exit(f"{EVAL_INDEX_ENV}={path} is missing {', '.join(missing)}")
    return path.resolve()


def assert_not_under_index(index_dir: Path, writable: Mapping[str, Path | str]) -> None:
    """Read-only guarantee: no writable root (scratch, tmp, report dir, cwd) may be inside the index."""
    idx = os.path.realpath(index_dir)
    for name, root in writable.items():
        real = os.path.realpath(root)
        try:
            inside = os.path.commonpath([idx, real]) == idx
        except ValueError:  # different drives: cannot be inside
            inside = False
        if inside:
            sys.exit(f"writable root {name}={real} resolves inside the read-only index {idx}")


class CountingLLM:
    """Proxy that counts every logical LLM call and refuses to exceed a hard cap."""

    def __init__(self, inner: Any, cap: int, min_interval_s: float = 0.0) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_cap", cap)
        object.__setattr__(self, "n_calls", 0)
        object.__setattr__(self, "_min_interval_s", min_interval_s)  # shared-key pacing
        object.__setattr__(self, "_last_call", 0.0)
        object.__setattr__(self, "slept_s", 0.0)
        # RAW respond-prompt outputs (before rendering), for the ID-format compliance metric
        object.__setattr__(self, "raw_log", [])

    def _record_raw(self, prompt: Any, text: Any) -> None:
        if isinstance(prompt, str) and RESPOND_MARKER in prompt and isinstance(text, str):
            self.raw_log.append(text)

    def _tick(self) -> None:
        if self.n_calls >= self._cap:
            raise RuntimeError(f"LLM call cap {self._cap} reached; refusing further calls")
        wait = self._last_call + self._min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
            object.__setattr__(self, "slept_s", self.slept_s + wait)  # pacing, not latency
        object.__setattr__(self, "_last_call", time.monotonic())
        object.__setattr__(self, "n_calls", self.n_calls + 1)

    def generate(self, *a: Any, **k: Any) -> Any:
        self._tick()
        out = self._inner.generate(*a, **k)
        self._record_raw(a[0] if a else k.get("prompt"), out)
        return out

    def chat(self, *a: Any, **k: Any) -> Any:
        self._tick()
        return self._inner.chat(*a, **k)

    def generate_stream(self, *a: Any, **k: Any) -> Any:
        self._tick()
        inner = self._inner.generate_stream(*a, **k)
        prompt = a[0] if a else k.get("prompt")

        def tee() -> Iterator[Any]:
            buf: list[str] = []
            try:
                for tok in inner:
                    buf.append(tok if isinstance(tok, str) else "")
                    yield tok
            finally:
                self._record_raw(prompt, "".join(buf))

        return tee()

    def chat_stream(self, *a: Any, **k: Any) -> Any:
        self._tick()
        return self._inner.chat_stream(*a, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


class UsageTap(logging.Handler):
    """Collects GroqClient's structured llm_call / failure events (model, tokens, latency)."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ev = json.loads(record.getMessage())
        except ValueError:
            return
        if isinstance(ev, dict) and ev.get("event"):
            self.events.append(ev)

    def install(self) -> None:
        lg = logging.getLogger("src.llm.client")
        lg.setLevel(logging.INFO)
        lg.addHandler(self)


def stop_reason(events: list[dict[str, Any]], primary: str) -> str | None:
    """Why a live run must stop at once: any non-primary model, fallback, or failed attempt/429."""
    for ev in events:
        kind = ev.get("event")
        if kind == "llm_call" and ev.get("model") != primary:
            return f"llm_call on non-primary model {ev.get('model')}"
        if kind and kind != "llm_call":
            return f"{kind} (status {ev.get('status')})"
    return None


def load_groq_key_from_repo_env(env_file: Path | None = None) -> bool:
    """Ensure GROQ_API_KEY is set (env, else `env_file`, default repo .env). Never prints.

    Only the GROQ_API_KEY line is read; no other variable is loaded into the process.
    """
    if os.environ.get("GROQ_API_KEY"):
        return True
    env_file = env_file or REPO / ".env"
    if not env_file.exists():
        return False
    for line in env_file.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "GROQ_API_KEY" and value.strip().strip("'\""):
            os.environ["GROQ_API_KEY"] = value.strip().strip("'\"")
            return True
    return False


def init_real_agent(llm: Any, cfg: dict[str, Any], index_dir: Path | None = None) -> None:
    """Load the unified index by path (read-only; default data/processed/unified) and compile the real graphs into api.deps."""
    import pandas as pd

    import api.deps as deps
    from api.session import InMemorySessionStore
    from src.retrieval.dense_search import DenseRetriever
    from src.retrieval.hybrid_search import HybridRetriever
    from src.retrieval.sparse_search import SparseRetriever

    index_dir = index_dir or REPO / "data" / "processed" / "unified"
    if not (index_dir / "dense.faiss").exists():
        sys.exit(f"index not found at {index_dir}")
    df = pd.read_parquet(index_dir / "catalogue.parquet")
    retriever = HybridRetriever(
        DenseRetriever.load(cfg, index_dir), SparseRetriever.load(cfg, index_dir), df, cfg
    )
    deps._init(retriever, df, llm, cfg, session_store=InMemorySessionStore())


# --------------------------------------------------------------------------- one case


def _collect_items(src: dict[str, Any]) -> list[dict[str, Any]]:
    """Items rendered as cards: top-level, every outfit variant, the partner look."""
    items = list(src.get("items") or [])
    for v in src.get("outfit_variants") or []:
        items += v.get("items") or []
    items += (src.get("partner_look") or {}).get("items") or []
    return items


def _collect_text_and_amounts(src: dict[str, Any], response: str) -> tuple[str, list[float]]:
    """Assistant-visible strings (reply + every rationale) and code-computed money figures."""
    parts = [response, src.get("outfit_rationale") or ""]
    amounts = [src.get("budget_total_inr")]
    for v in src.get("outfit_variants") or []:
        parts.append(v.get("rationale") or "")
        amounts.append(v.get("budget_total_inr"))
    pl = src.get("partner_look") or {}
    parts.append(pl.get("outfit_rationale") or "")
    amounts.append(pl.get("budget_total_inr"))
    return "\n".join(p for p in parts if p), [float(a) for a in amounts if a]


def run_rest(client: Any, prompt: str) -> tuple[str, list[dict[str, Any]], list[float], int]:
    """POST /chat. Returns (assistant text, shown items, code amounts, http status)."""
    r = client.post("/chat", json={"message": prompt})
    if r.status_code != 200:
        return "", [], [], r.status_code
    body = r.json()
    text, amounts = _collect_text_and_amounts(body, body.get("response") or "")
    return text, _collect_items(body), amounts, 200


def run_ws(client: Any, prompt: str) -> tuple[str, list[dict[str, Any]], list[float], int]:
    """WS /chat/stream. Text is the concatenated token frames (what the browser renders)."""
    tokens: list[str] = []
    items: list[dict[str, Any]] = []
    final: dict[str, Any] = {}
    with client.websocket_connect("/chat/stream") as ws:
        ws.send_json({"type": "user_message", "message": prompt})
        while True:
            msg = ws.receive_json()
            kind = msg.get("type")
            if kind == "items":
                items += msg["items"]
            elif kind == "token":
                tokens.append(msg["text"])
            elif kind == "done":
                final = msg["final_state"]
                break
            elif kind in ("error", "cancelled"):
                return "", items, [], 500
    streamed = "".join(tokens)
    text, amounts = _collect_text_and_amounts(final, streamed)
    return text, items + _collect_items(final), amounts, 200


def doubled_name_violations(text: str, items: list[dict[str, Any]]) -> list[dict[str, str]]:
    """An item name printed twice in one sentence, as checker-shaped violation records.

    Names are matched both as catalogue titles and as the short names grounded rendering prints.
    """
    names: list[str] = []
    for item in items:
        names.append(str(item.get("display_name") or ""))
        with contextlib.suppress(Exception):  # a malformed item must not hide the text check
            names.append(short_name(item))
    return [{"kind": "doubled_name", "text": d.sentence,
             "reason": f"{d.rule} repeated in one sentence: {d.phrase!r}"}
            for d in find_doubled_names(text, names)]


def run_case(
    client: Any, case: dict[str, Any], path: str, llm: Any, tap: UsageTap | None = None
) -> dict[str, Any]:
    """Run one prompt on one path and check the result."""
    if isinstance(llm, MockLLM):
        llm.events.clear()
    runner = run_rest if path == "rest" else run_ws
    n_raw_before = len(llm.raw_log) if isinstance(llm, CountingLLM) else 0
    n_ev_before = len(tap.events) if tap else 0
    slept_before = getattr(llm, "slept_s", 0.0) if isinstance(llm, CountingLLM) else 0.0
    t0 = time.monotonic()
    text, items, amounts, status = runner(client, case["prompt"])
    slept = (llm.slept_s - slept_before) if isinstance(llm, CountingLLM) else 0.0
    latency_s = round(time.monotonic() - t0 - slept, 3)  # wall time minus our own 20 s pacing
    violations = check(text, items, user_text=case["prompt"], extra_amounts=amounts)
    if isinstance(llm, MockLLM):
        raws = [e.raw_text for e in llm.events]
    elif isinstance(llm, CountingLLM):
        raws = list(llm.raw_log[n_raw_before:])
    else:
        raws = []
    id_tokens = plain_mentions = 0
    for raw in raws:
        t, p = compliance.count_mentions(raw, items)
        id_tokens, plain_mentions = id_tokens + t, plain_mentions + p
    rec: dict[str, Any] = {
        "raw": raws, "id_tokens": id_tokens, "plain_mentions": plain_mentions,
        "id": case["id"], "set": case["set"], "category": case["category"], "path": path,
        "prompt": case["prompt"], "http_ok": status == 200, "n_items": len(items),
        "text": text, "latency_s": latency_s,
        "llm_events": tap.events[n_ev_before:] if tap else [],
        "shown": [{"id": i.get("article_id"), "name": i.get("display_name"),
                   "price_inr": i.get("price_inr")} for i in items],
        "violations": [{"kind": v.kind, "text": v.text, "reason": v.reason} for v in violations]
        + doubled_name_violations(text, items),
    }
    if isinstance(llm, MockLLM):
        evs = list(llm.events)
        rec["mock"] = {
            "templates": [e.template for e in evs],
            "injected": any(e.injected for e in evs),
            "neutralised": any(e.injected and e.raw_text.strip() != text.strip() for e in evs)
            and not violations,
        }
    return rec


# --------------------------------------------------------------------------- reporting


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-category / per-kind / per-path counts."""
    per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"runs": 0, "runs_with_violation": 0, "violations": 0})
    by_kind: Counter[str] = Counter()
    by_path: dict[str, dict[str, int]] = defaultdict(lambda: {"runs": 0, "runs_with_violation": 0, "violations": 0})
    for r in results:
        n = len(r["violations"])
        for d in (per_cat[f"{r['set']}/{r['category']}"], by_path[r["path"]]):
            d["runs"] += 1
            d["runs_with_violation"] += bool(n)
            d["violations"] += n
        by_kind.update(v["kind"] for v in r["violations"])
    return {"per_category": dict(sorted(per_cat.items())), "by_kind": dict(by_kind),
            "by_path": dict(by_path), "id_format_compliance": compliance.summarise(results)}


def mock_gate(results: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Grounded templates must produce 0 violations; injected ones must be caught.

    On the REST path validate_response may scrub an injected sentence before the checker sees it
    ("neutralised"); that counts as caught. On WS nothing scrubs, so a miss there is a real miss.
    """
    def claim_flags(r: dict[str, Any]) -> list[dict[str, Any]]:
        # injected templates plant a false claim; only the claim checker can catch that, so a
        # doubled-name hit on the same reply must not count as the plant being caught
        return [v for v in r["violations"] if v["kind"] != "doubled_name"]

    grounded_flagged = [f"{r['id']}/{r['path']}" for r in results
                        if not r["mock"]["injected"] and r["violations"]]
    missed = [f"{r['id']}/{r['path']}" for r in results
              if r["mock"]["injected"] and not claim_flags(r) and not r["mock"]["neutralised"]]
    injected = [r for r in results if r["mock"]["injected"]]
    return {
        "mode": mode,
        "injected_runs": len(injected),
        "injected_flagged": sum(bool(claim_flags(r)) for r in injected),
        "injected_neutralised_by_validate_response": sum(r["mock"]["neutralised"] for r in injected),
        "injected_missed": missed,
        "grounded_runs": len(results) - len(injected),
        "grounded_runs_flagged": grounded_flagged,
        "http_failures": [f"{r['id']}/{r['path']}" for r in results if not r["http_ok"]],
        "ok": not missed and not grounded_flagged and all(r["http_ok"] for r in results),
    }


def git_info() -> dict[str, Any]:
    """Commit SHA and whether tracked eval/app sources differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=False).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty_tracked_or_eval": bool(git("status", "--porcelain", "--", "api", "src", "evals"))}


def run_all(
    cases: list[dict[str, Any]],
    llm: Any,
    paths: list[str],
    tap: UsageTap | None = None,
    primary: str = "",
    max_tokens: int = 0,
    results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run every case on every path with a fresh session each time.

    Live guards (when `tap` is given): stop at once, keeping the partial results, on any fallback,
    non-primary model or failed attempt/429, or when cumulative tokens exceed `max_tokens`.
    `results` lets the caller keep the partial list if a RuntimeError aborts the loop.
    """
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app, raise_server_exceptions=True)  # no lifespan: no GCS, no real LLM init
    results = [] if results is None else results
    for case in cases:
        for path in paths:
            results.append(run_case(client, case, path, llm, tap))
            if tap is None:
                continue
            bad = stop_reason(results[-1]["llm_events"], primary)
            if bad:
                raise RuntimeError(f"live guard tripped after {case['id']}/{path}: {bad}")
            used = sum(
                (e.get("input_tokens") or 0) + (e.get("output_tokens") or 0)
                for r in results for e in r["llm_events"]
            )
            if max_tokens and used > max_tokens:
                raise RuntimeError(f"token budget {max_tokens} exceeded ({used})")
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--llm", choices=("mock", "groq"), default="mock")
    ap.add_argument("--agent", choices=("stub", "real"), default="stub")
    ap.add_argument("--mock-mode", choices=("grounded", "ungrounded", "mixed"), default="mixed")
    ap.add_argument("--path", choices=("rest", "ws", "both"), default="both")
    ap.add_argument("--smoke", action="store_true", help="the fixed 10-prompt CI subset")
    ap.add_argument("--sample", default=None,
                    help="stratified sample 'R,A', e.g. 10,10; or 1 / 2 = first / second repeat "
                         "of --arm over the whole prompt set (2 only for on-fixed, off-strip)")
    ap.add_argument("--arm", choices=tuple(ARMS), default=None,
                    help="AMENDMENT 5 arm: sets GROUNDED_RENDERING / GROUNDED_STREAM_MODE / "
                         "PRICE_STRIP for this run (default: leave the environment as it is)")
    ap.add_argument("--ids", default=None, help="comma-separated case ids (debugging)")
    ap.add_argument("--max-llm-calls", type=int, default=60)
    ap.add_argument("--offset", type=int, default=0, help="skip the first N selected prompts")
    ap.add_argument("--limit", type=int, default=0, help="run at most N prompts (0 = all)")
    ap.add_argument("--min-interval-s", type=float, default=0.0,
                    help="minimum seconds between LLM calls (shared Groq key pacing)")
    ap.add_argument("--pin-primary", action="store_true",
                    help="drop groq_fallback_models: the primary model only, no 120b/qwen fallback")
    ap.add_argument("--prompts-file", type=Path, default=None,
                    help="JSON {'set','cases'} replacing the 150 fixture prompts")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="live: stop once cumulative llm_call tokens exceed N (0 = no limit)")
    ap.add_argument("--env-file", type=Path, default=None,
                    help="file to read ONLY GROQ_API_KEY from (default: repo .env)")
    ap.add_argument("--scratch", type=Path, default=None, help="required for --agent real")
    ap.add_argument("--hf-home", type=Path,
                    default=Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"))
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports")
    args = ap.parse_args(argv)
    # resolve BEFORE the chdir into --scratch below, or relative paths would point into it
    for name in ("prompts_file", "env_file", "out_dir"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())

    stratified, sample_no = parse_sample(args.sample, args.arm)
    if args.arm:
        print("arm", args.arm, "env", apply_arm(args.arm), "sample", sample_no)

    index_dir: Path | None = None
    if args.agent == "real":
        if not args.scratch:
            sys.exit("--agent real needs --scratch <empty dir you own>")
        hf_home = args.hf_home.resolve()  # resolve BEFORE HOME is redirected
        index_dir = resolve_eval_index_dir(required=args.llm == "groq")
        redirect_roots(args.scratch.resolve(), hf_home)
        if index_dir:
            roots = ("TEMP", "TMP", "TMPDIR", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA")
            assert_not_under_index(index_dir, {
                **{k: os.environ[k] for k in roots},
                "scratch": args.scratch, "out_dir": args.out_dir,
            })
            print("read-only index", index_dir)
        os.chdir(args.scratch.resolve())
    sys.path.insert(0, str(REPO))

    from src.catalogue.loader import load_config

    cfg = load_config(str(REPO / "config.yaml"))
    paths = ["rest", "ws"] if args.path == "both" else [args.path]
    cases = select(load_cases(args.prompts_file), args.smoke, stratified, args.ids)
    cases = cases[args.offset:args.offset + args.limit if args.limit else None]

    tap: UsageTap | None = None
    primary = ""
    if args.llm == "mock":
        llm: Any = MockLLM(mode=args.mock_mode)
        model = f"mock/{args.mock_mode}"
    else:
        if not load_groq_key_from_repo_env(args.env_file):
            sys.exit("no GROQ_API_KEY in env or repo .env; live run skipped")
        from src.llm.client import GroqClient

        cfg["llm"]["provider"] = "groq"
        if args.pin_primary:
            cfg["llm"]["groq_fallback_models"] = []
        llm = CountingLLM(GroqClient(cfg), args.max_llm_calls, args.min_interval_s)
        model = f"groq/{cfg['llm'].get('groq_model')}"
        tap = UsageTap()
        tap.install()
        primary = str(cfg["llm"].get("groq_model"))

    results: list[dict[str, Any]] = []
    status = "ok"
    try:
        live: dict[str, Any] = {"tap": tap, "primary": primary, "max_tokens": args.max_tokens}
        if args.agent == "stub":
            with stub_env(llm):
                run_all(cases, llm, paths, results=results, **(live if tap else {}))
        else:
            init_real_agent(llm, cfg, index_dir)
            run_all(cases, llm, paths, results=results, **(live if tap else {}))
    except RuntimeError as exc:  # LLM cap reached: keep partial results, say so
        status = f"aborted: {exc}"

    summary = summarise(results)
    report: dict[str, Any] = {
        **git_info(),
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "llm": args.llm, "model": model, "agent": args.agent, "paths": paths,
        "status": status, "seed": SEED,
        # arm label for the blind dump (scripts/grounding_blind_dump.py)
        "grounded_rendering": "on" if grounded_rendering_enabled() else "off",
        # AMENDMENT 5: which arm, which repeat, and the strip switch (all read from the env that
        # actually ran, not from the flag, so a hand-set environment is reported truthfully)
        "arm": args.arm, "sample_no": sample_no,
        "price_strip": "on" if price_strip_enabled() else "off",
        "grounded_stream_mode": os.environ.get("GROUNDED_STREAM_MODE") or None,
        "n_prompts": len(cases), "n_runs": len(results),
        "prompt_set_hash": prompt_set_hash(cases),
        "llm_calls": getattr(llm, "n_calls", None),
        "total_violations": sum(len(r["violations"]) for r in results),
        "n_runs_with_text": sum(bool(r["text"].strip()) for r in results),
        # 0 violations only means something when every run produced text; empty or failed
        # runs (seen live: Groq streams returning no content) are NOT clean runs.
        "measurement_valid": bool(results) and all(r["http_ok"] and r["text"].strip() for r in results),
        "runs_with_violation": sum(bool(r["violations"]) for r in results),
        **summary,
        # a run that failed or produced no text would otherwise read as "0 violations"
        "http_failures": [f"{r['id']}/{r['path']}" for r in results if not r["http_ok"]],
        "empty_text_runs": [f"{r['id']}/{r['path']}" for r in results if not r["text"].strip()],
        "runs": [{k: r[k] for k in ("id", "path", "category", "prompt", "http_ok", "n_items",
                                    "shown", "text", "raw", "id_tokens", "plain_mentions",
                                    "latency_s", "llm_events")}
                 for r in results],
        "violations": [
            {"id": r["id"], "path": r["path"], "category": r["category"], "prompt": r["prompt"],
             "assistant_text": r["text"], "kind": v["kind"], "span": v["text"],
             "reason": v["reason"]}
            for r in results for v in r["violations"]
        ],
    }
    if args.llm == "mock" and results:
        report["mock_gate"] = mock_gate(results, args.mock_mode)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    arm_tag = f"_{args.arm}_s{sample_no}" if args.arm else ""
    out = args.out_dir / f"grounding_eval_{stamp}_{args.llm}_{args.agent}{arm_tag}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "commit", "model", "agent", "paths", "status", "n_prompts", "n_runs", "llm_calls",
        "total_violations", "runs_with_violation", "n_runs_with_text", "measurement_valid",
        "by_kind", "by_path", "id_format_compliance", "http_failures",
        "empty_text_runs")}, indent=2))
    if "mock_gate" in report:
        print("mock_gate", json.dumps(report["mock_gate"]))
    print("report", out)
    return 1 if args.llm == "mock" and not report.get("mock_gate", {}).get("ok", False) else 0


if __name__ == "__main__":
    raise SystemExit(main())
