"""Which products each store listed and had sold out in one catalogue refresh, for taxonomy.py --freshness.

    python evals/r1/study/make_freshness.py --fetch-dir DIR --out freshness.json

DIR holds the ``fetch.json`` and ``raw/`` of a refresh run's artifact. No network. A store without a complete
sitemap is left out: its products count as "not known", never as stale.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "ops")]
import common  # noqa: E402
from incremental_build import load_pages_latest  # noqa: E402

from src.refresh.delta import canonical_handle  # noqa: E402
from src.refresh.incremental import item_view  # noqa: E402


def freshness(fetch_dir: Path) -> dict[str, dict[str, Any]]:
    """{store: {"listed": [handles], "sold_out": [article ids]}}."""
    raw, out = fetch_dir / "raw", {}
    for s in json.loads((fetch_dir / "fetch.json").read_text("utf-8"))["stores"]:
        slug = s["slug"]
        if not s.get("sitemap_complete"):
            continue
        listed = json.loads(gzip.decompress((raw / f"{slug}__sitemap.json.gz").read_bytes()))["handles"]
        items = [item_view(p) for p in load_pages_latest(raw, slug)]
        gone = [i["id"] for i in items if i["availability_known"] and not i["available"]]
        out[slug] = {"listed": [canonical_handle(h) for h in listed], "sold_out": gone}
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    common.work_dir(a.out.parent)
    got = freshness(a.fetch_dir)
    a.out.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    print(len(got), "stores")
    return 0


if __name__ == "__main__":
    sys.exit(main())
