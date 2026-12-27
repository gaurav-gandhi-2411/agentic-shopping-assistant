"""Index state file: what the incremental builder carries from one run to the next.

One ``.npz`` file (for a GitHub Release asset on an ``index-state-*`` pre-release tag). Holds, per
kept row: store, article id, content hash, the catalogue row as JSON, the MiniLM text vector and the
CLIP text vector (both of ``search_text``). A JSON header carries the schema version, build time,
vector dims, per-store status and a sha256 checksum over the payload.

Reading refuses an unknown schema version, wrong dims or a checksum mismatch (``StateError``);
callers must treat that as a hard failure, never as an empty state. See
docs/ops/incremental-build-rules.md section 4.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.refresh.delta import HANDLE_RE

# v1 carried image vectors; v2 carries CLIP text vectors instead; v3 stores the row JSON as one
# utf-8 byte blob + offsets (v2's fixed-width unicode array cost 4 bytes x the LONGEST row x rows:
# ~1.2 GB for 105K rows, twice over with the checksum copy). v2 files are still readable.
SCHEMA_VERSION = 3
READABLE_VERSIONS = (2, 3)
# content_hash of every row of a state seeded from the SERVED catalogue (scripts/ops/
# seed_state_from_served.py): the served index has no Shopify hash. The builder reads it to label the
# large-drop rule's "previous known" count as the seeded served count on the first rollout run.
SEED_CONTENT_HASH = "served-seed"
TEXT_DIM = 384  # MiniLM, same as src/retrieval/build_manifest.DENSE_DIM
CLIP_DIM = 512  # CLIP ViT-B/32 text space, same as build_manifest.CLIP_DIM

_COMMON = ("store", "article_id", "content_hash", "text_vec", "clip_vec")
_ARRAYS_V2 = (*_COMMON, "row_json")
_ARRAYS_V3 = (*_COMMON, "row_blob", "row_off")


EMBEDDER_KINDS = ("real", "fake", "seed", "unknown")  # seed = vectors copied from the served index


class StateError(Exception):
    """The state file is unreadable, corrupt or from an incompatible schema."""


@dataclass
class StateRow:
    """One kept index row with its MiniLM (``text_vec``) and CLIP text (``clip_vec``) vectors."""

    store: str
    article_id: str
    content_hash: str
    row: dict
    text_vec: np.ndarray
    clip_vec: np.ndarray
    # Which embedder produced the two vectors: one of EMBEDDER_KINDS. A row that reuses an old
    # row's vectors keeps that row's marker. Files written before the marker existed read as
    # "unknown" (publish_blockers decides what that is worth).
    embedder: str = "unknown"


@dataclass
class IndexState:
    """All rows plus the last known fetch status per store."""

    rows: list[StateRow] = field(default_factory=list)
    store_status: dict[str, str] = field(default_factory=dict)
    built_at: str = ""
    # Per store: fetch cursor + handle -> [id, lastmod] (scripts/ops/delta_fetch.py). Lives in the
    # header only (additive: older files read as {}), so the schema version is unchanged.
    store_meta: dict[str, dict] = field(default_factory=dict)
    # Model ids of the embedder that built the newest rows (header only; informational).
    embedder_model: str = ""

    def by_store(self) -> dict[str, dict[str, StateRow]]:
        """Rows grouped ``store -> article_id -> row``."""
        out: dict[str, dict[str, StateRow]] = {}
        for r in self.rows:
            out.setdefault(r.store, {})[r.article_id] = r
        return out


def _checksum(arrays: dict[str, np.ndarray]) -> str:
    """sha256 over names, dtypes, shapes and bytes of the payload arrays, sorted by name."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.reshape(-1).view(np.uint8).data)  # memoryview: same bytes as tobytes(), no copy
    return h.hexdigest()


def _to_arrays(state: IndexState) -> dict[str, np.ndarray]:
    n = len(state.rows)
    text = np.zeros((n, TEXT_DIM), dtype=np.float32)
    clip = np.zeros((n, CLIP_DIM), dtype=np.float32)
    for i, r in enumerate(state.rows):
        text[i] = r.text_vec
        clip[i] = r.clip_vec
    encoded = [
        json.dumps(r.row, sort_keys=True, ensure_ascii=False).encode("utf-8") for r in state.rows
    ]
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum([len(b) for b in encoded], out=offsets[1:])
    blob = np.frombuffer(b"".join(encoded), dtype=np.uint8)
    return {
        "store": np.array([r.store for r in state.rows], dtype=np.str_),
        "article_id": np.array([r.article_id for r in state.rows], dtype=np.str_),
        "content_hash": np.array([r.content_hash for r in state.rows], dtype=np.str_),
        "row_blob": blob,
        "row_off": offsets,
        "text_vec": text,
        "clip_vec": clip,
        "embedder": np.array([r.embedder for r in state.rows], dtype=np.str_),
    }


def publish_blockers(state: IndexState) -> list[str]:
    """Reasons this state must not feed a publishable build (empty list = fine).

    Fail closed: a row embedded by the fake embedder, or a row with no marker that is not a seed row
    (the served-seed content hash identifies those even in files from before the marker), can never
    reach the served index.
    """
    fake = sum(1 for r in state.rows if r.embedder == "fake")
    unmarked = sum(
        1
        for r in state.rows
        if r.embedder not in EMBEDDER_KINDS[:3] and r.content_hash != SEED_CONTENT_HASH
    )
    out = []
    if fake:
        out.append(f"{fake} row(s) were embedded by the fake embedder")
    if unmarked:
        out.append(f"{unmarked} row(s) have no embedder marker on a non-seed state")
    return out


def write_state(state: IndexState, path: Path) -> str:
    """Write ``state`` to ``path`` atomically (temp file then rename); return the checksum."""
    arrays = _to_arrays(state)
    checksum = _checksum(arrays)
    header = {
        "schema_version": SCHEMA_VERSION,
        "built_at": state.built_at,
        "rows": len(state.rows),
        "dims": {"text": TEXT_DIM, "clip": CLIP_DIM},
        "store_status": state.store_status,
        "store_meta": state.store_meta,
        "embedder_model": state.embedder_model,
        "checksum": checksum,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        payload = {"header": np.array(json.dumps(header, sort_keys=True)), **arrays}
        np.savez_compressed(fh, **payload)  # type: ignore[arg-type]  # numpy stubs: kwargs typed bool
    tmp.replace(path)
    return checksum


def read_state(path: Path) -> IndexState:
    """Read and verify a state file. Raises ``StateError`` on any problem."""
    try:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            version = header.get("schema_version")
            if version not in READABLE_VERSIONS:
                raise StateError(
                    f"unsupported state schema_version {version!r}; "
                    f"this reader handles {READABLE_VERSIONS}"
                )
            arrays = {name: z[name] for name in (_ARRAYS_V3 if version == 3 else _ARRAYS_V2)}
            if "embedder" in z.files:  # absent in files written before the marker existed
                arrays["embedder"] = z["embedder"]
    except (OSError, ValueError, KeyError) as exc:
        raise StateError(f"cannot read state file {path}: {exc}") from exc
    if version == 3:
        blob, off = arrays["row_blob"], arrays["row_off"]

        def row_json(i: int) -> str:
            return bytes(blob[off[i] : off[i + 1]]).decode("utf-8")
    else:

        def row_json(i: int) -> str:
            return str(arrays["row_json"][i])

    dims = header.get("dims") or {}
    if dims.get("text") != TEXT_DIM or dims.get("clip") != CLIP_DIM:
        raise StateError(f"state dims {dims} do not match {TEXT_DIM}/{CLIP_DIM}")
    if _checksum(arrays) != header.get("checksum"):
        raise StateError("state checksum mismatch: file is corrupt or was modified")
    rows = [
        StateRow(
            store=str(arrays["store"][i]),
            article_id=str(arrays["article_id"][i]),
            content_hash=str(arrays["content_hash"][i]),
            row=json.loads(row_json(i)),
            text_vec=arrays["text_vec"][i].copy(),
            clip_vec=arrays["clip_vec"][i].copy(),
            embedder=str(arrays["embedder"][i]) if "embedder" in arrays else "unknown",
        )
        for i in range(len(arrays["article_id"]))
    ]
    return IndexState(
        rows=rows,
        store_status=dict(header.get("store_status") or {}),
        built_at=str(header.get("built_at", "")),
        store_meta=dict(header.get("store_meta") or {}),
        embedder_model=str(header.get("embedder_model", "")),
    )


def read_store_meta(path: Path) -> dict[str, dict]:
    """Only the per-store fetch meta of a state file (header read; no vectors are loaded).

    The checksum covers the payload arrays, which are not read here; the build reads and verifies
    the whole file before anything is written. Raises ``StateError`` when the header is unreadable
    or from another schema.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
    except (OSError, ValueError, KeyError) as exc:
        raise StateError(f"cannot read state file {path}: {exc}") from exc
    if header.get("schema_version") not in READABLE_VERSIONS:
        raise StateError(f"unsupported state schema_version {header.get('schema_version')!r}")
    return dict(header.get("store_meta") or {})


def read_stores_with_rows(path: Path) -> frozenset[str]:
    """Slugs that have at least one row in a state file (no vectors loaded). Raises ``StateError``."""
    read_store_meta(path)  # same header and schema checks
    try:
        with np.load(path, allow_pickle=False) as z:
            return frozenset(str(s) for s in np.unique(z["store"]))
    except (OSError, ValueError, KeyError) as exc:
        raise StateError(f"cannot read state file {path}: {exc}") from exc


def read_rows_light(path: Path) -> list[tuple[str, str, str, dict]]:
    """``(store, article_id, content_hash, row)`` of every row, WITHOUT loading the vectors.

    For samplers and reports that only need the catalogue rows. Skips the payload checksum (it
    covers the vectors); use ``read_state`` wherever integrity matters. Raises ``StateError``.
    """
    try:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
            version = header.get("schema_version")
            if version not in READABLE_VERSIONS:
                raise StateError(f"unsupported state schema_version {version!r}")
            store, aid, chash = z["store"], z["article_id"], z["content_hash"]
            if version == 3:
                blob, off = z["row_blob"], z["row_off"]
                rows = [
                    json.loads(bytes(blob[off[i] : off[i + 1]]).decode("utf-8"))
                    for i in range(len(aid))
                ]
            else:
                rows = [json.loads(str(x)) for x in z["row_json"]]
    except (OSError, ValueError, KeyError) as exc:
        raise StateError(f"cannot read state file {path}: {exc}") from exc
    return [(str(store[i]), str(aid[i]), str(chash[i]), rows[i]) for i in range(len(aid))]


# 2: handles are in canonical form (``delta.canonical_handle``). A version 1 file can hold the same
# product under a percent-encoded handle whose row is gone, and would keep it from coming back, so it
# is refused: start that run without ``prev_run_id``.
FETCH_STATE_VERSION = 2


def write_fetch_state(stores: dict[str, dict], path: Path) -> None:
    """Write the per-store fetch meta (cursors, handle maps) as ``fetch-state.json.gz``.

    Written by ``delta_fetch`` right after the fetch, so crawl progress survives a failed build.
    """
    payload = {"version": FETCH_STATE_VERSION, "stores": stores}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode("utf-8")))
    tmp.replace(path)


def read_fetch_state(path: Path) -> dict[str, dict]:
    """Per-store fetch meta from ``fetch-state.json.gz``. Raises ``StateError`` when unreadable."""
    try:
        payload = json.loads(gzip.decompress(path.read_bytes()))
        version = payload["version"]
        if version != FETCH_STATE_VERSION:
            raise StateError(f"unsupported fetch-state version {version!r}")
        return dict(payload["stores"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StateError(f"cannot read fetch state {path}: {exc}") from exc


def read_any_store_meta(path: Path) -> dict[str, dict]:
    """Store meta from a state ``.npz`` or a ``fetch-state.json.gz`` (chosen by suffix)."""
    return read_fetch_state(path) if path.suffix == ".gz" else read_store_meta(path)


# Crawl positions of a PUBLISHED build: an extra object in the build directory, next to the index
# files. It is deliberately not listed in the manifest (the API refuses a build that lists a file it
# does not know, and never needs this one), so it carries its own checksum and the sha256 of the
# catalogue it belongs to.
CRAWL_STATE_FILE = "crawl_state.json.gz"
CRAWL_STATE_VERSION = 1
MAX_CRAWL_STATE_CHARS = 512 * 1024**2  # decompressed; 38 stores were about 2.4 MB compressed
_CRAWL_KINDS = frozenset({"partial", "complete", "sitemap", "collections"})
_MAX_PAGE = 10_000  # far above the 100 pages any feed serves; a larger number is damage


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_crawl_state(stores: dict[str, dict], catalogue: Path, path: Path) -> None:
    """Write the crawl positions that go with ``catalogue`` (the build's catalogue.parquet)."""
    payload = {
        "version": CRAWL_STATE_VERSION,
        "catalogue_sha256": _file_sha256(catalogue),
        "stores_sha256": hashlib.sha256(_canonical_json(stores)).hexdigest(),
        "stores": stores,
    }
    path.write_bytes(gzip.compress(_canonical_json(payload), mtime=0))


def _is_page(value: object) -> bool:
    return type(value) is int and 1 <= value <= _MAX_PAGE


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_collections(coll: object) -> bool:
    """The collection cursor ``collections_store`` writes (``delta_fetch``)."""
    if not isinstance(coll, dict):
        return False
    names, counts = coll.get("names"), coll.get("counts")
    yields, idx = coll.get("yields"), coll.get("idx")
    return (
        isinstance(names, list)
        and all(isinstance(n, str) and HANDLE_RE.fullmatch(n) for n in names)
        and isinstance(counts, dict)
        and all(_is_count(c) for c in counts.values())
        and isinstance(yields, list)
        and all(_is_count(y) for y in yields)
        and type(idx) is int
        and 0 <= idx <= len(names)
        and _is_count(coll.get("cur_added"))
        and _is_page(coll.get("page"))
        and _is_page(coll.get("disc_page"))
    )


def _valid_position(meta: object) -> bool:
    """Whether ``delta_fetch`` can use this position; anything odd is refused here, because there
    it would crash the fetch of every store or stall one store for good."""
    if not isinstance(meta, dict):
        return False
    kind, handles = meta.get("crawl"), meta.get("handles")
    if not isinstance(kind, str) or kind not in _CRAWL_KINDS or not isinstance(handles, dict):
        return False
    if not _is_page(meta.get("next_page")) or not _is_page(meta.get("page_next", 1)):
        return False
    if meta.get("coll") is not None and not _valid_collections(meta["coll"]):
        return False
    return all(
        isinstance(v, list) and len(v) in (2, 3) and all(isinstance(x, str) for x in v)
        for v in handles.values()
    )


def parse_crawl_state(data: bytes, catalogue_sha256: str) -> tuple[dict[str, dict], list[str]]:
    """The usable crawl positions in ``data``, and the stores whose position is malformed.

    Raises ``StateError`` when the file is unreadable, altered, or belongs to another catalogue: a
    wrong position would skip products or claim them as known. One malformed position costs only its
    own store: refusing the file would make every store start again, every day."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
            text = f.read(MAX_CRAWL_STATE_CHARS + 1)
        if len(text) > MAX_CRAWL_STATE_CHARS:
            raise StateError("crawl positions are too large")
        payload = json.loads(text)
        version, stores = payload["version"], payload["stores"]
        owner, digest = payload["catalogue_sha256"], payload["stores_sha256"]
    except (
        OSError,
        EOFError,
        zlib.error,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
    ) as exc:
        raise StateError(f"crawl positions unreadable: {type(exc).__name__}") from exc
    if version != CRAWL_STATE_VERSION:
        raise StateError(f"unsupported crawl positions version {version!r}")
    if owner != catalogue_sha256:
        raise StateError("crawl positions belong to another catalogue")
    if not isinstance(stores, dict) or (
        hashlib.sha256(_canonical_json(stores)).hexdigest() != digest
    ):
        raise StateError("crawl positions do not match their checksum")
    bad = sorted(s for s, m in stores.items() if not _valid_position(m))
    return {s: m for s, m in stores.items() if s not in bad}, bad
