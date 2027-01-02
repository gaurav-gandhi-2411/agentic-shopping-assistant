from __future__ import annotations

from pathlib import Path

import pytest

_INDEX_SENTINEL = Path("data/processed/dense.faiss")
_FIXTURE_MARKER = Path("data/processed/FIXTURE_INDEX")  # written by scripts/ci/fixture_index.py


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Auto-skip requires_index tests when the FAISS index has not been built.

    Keeps `pytest -m "not requires_ollama"` clean on a fresh checkout:
    tests that need pre-built indices skip with a descriptive message instead
    of erroring with a FileNotFoundError or FAISS RuntimeError.
    """
    if item.get_closest_marker("requires_index") and not _INDEX_SENTINEL.exists():
        pytest.skip(
            "requires pre-built retrieval index — "
            "run `python scripts/01_build_retrieval.py` first"
        )
    if item.get_closest_marker("requires_full_index") and _FIXTURE_MARKER.exists():
        pytest.skip("needs the real index (CI: the eval job); this is the small fixture index")


@pytest.fixture
def per_handle_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep delta_fetch's backlog rule (new + changed > pages the sitemap needs) from firing.

    Tiny fixture sitemaps always fit one 250-item page, so any backlog of two or more would switch
    the store to page mode; tests of the per-handle queue need a page size at which pages == handles.
    """
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
    import refresh_feed as rf  # noqa: PLC0415

    monkeypatch.setattr(rf, "FEED_PAGE_SIZE", 1)


@pytest.fixture(autouse=True)
def _reset_demo_fallback_limiter() -> None:
    """Clear the process-global demo fallback limiter + DB-health state between tests."""
    from api.demo.guards import reset_fallback_state

    reset_fallback_state()
