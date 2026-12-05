"""Toy-data checks (hand-computed values) for evals/retrieval/label_agreement.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "evals" / "retrieval" / "label_agreement.py"
_spec = importlib.util.spec_from_file_location("label_agreement", _PATH)
assert _spec is not None and _spec.loader is not None
la = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(la)


def test_alpha_nominal_hand_computed() -> None:
    # units (0,0),(1,1),(0,1): D_o = 1/3, D_e = 18/30 -> alpha = 4/9
    r = np.array([[0, 0], [1, 1], [0, 1]])
    assert la.alpha_from_counts(la.to_counts(r, 2), "nominal") == pytest.approx(4 / 9)


def test_alpha_ordinal_hand_computed() -> None:
    # units (0,0),(2,2),(0,1),(1,2): n_c = (3,2,3); D_o = 25/8, D_e = 600/56 -> alpha = 17/24
    r = np.array([[0, 0], [2, 2], [0, 1], [1, 2]])
    assert la.alpha_from_counts(la.to_counts(r), "ordinal") == pytest.approx(17 / 24)


def test_alpha_perfect_and_undefined() -> None:
    perfect = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    assert la.alpha_from_counts(la.to_counts(perfect), "ordinal") == pytest.approx(1.0)
    constant = np.array([[1, 1, 1], [1, 1, 1]])
    assert np.isnan(la.alpha_from_counts(la.to_counts(constant), "nominal"))


def test_kappa_hand_computed() -> None:
    assert la.cohen_kappa(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), n_cat=2) == pytest.approx(
        0.5
    )
    a, b = np.array([0, 1, 2, 1]), np.array([0, 2, 2, 0])
    assert la.cohen_kappa(a, b, "quadratic") == pytest.approx(2 / 3)


def test_consensus_majority_and_median_tie() -> None:
    lab, ties = la.consensus(np.array([[0, 0, 2], [0, 1, 2], [2, 2, 2], [1, 2, 1]]))
    assert lab.tolist() == [0, 1, 2, 1]
    assert ties.tolist() == [False, True, False, False]


def test_bootstrap_is_deterministic() -> None:
    r = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 1], [0, 1, 0], [2, 2, 2], [1, 0, 1]] * 5)
    s = lambda idx: la.alpha_from_counts(la.to_counts(r[idx]), "ordinal")  # noqa: E731
    assert la.bootstrap_ci(s, len(r), n_boot=200) == la.bootstrap_ci(s, len(r), n_boot=200)


def test_load_labels_rejects_missing_and_invalid(tmp_path: Path) -> None:
    base = {"q01:1": 0, "q01:2": 2}
    for fname in la.JUDGE_FILES.values():
        (tmp_path / fname).write_text(json.dumps(base))
    judges, keys, arr, shas = la.load_labels(tmp_path)
    assert arr.shape == (2, 3) and len(shas) == 3
    (tmp_path / "labels_claude.json").write_text(json.dumps({"q01:1": 0, "q01:2": 3}))
    with pytest.raises(ValueError):
        la.load_labels(tmp_path)
    (tmp_path / "labels_claude.json").write_text(json.dumps({"q01:1": 0}))
    with pytest.raises(ValueError):
        la.load_labels(tmp_path)
