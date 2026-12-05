"""Inter-judge agreement for the stage-2 retrieval labels (aggregate statistics only).

Reads labels_<judge>.json (a flat {"<query_id>:<article_id>": 0|1|2} map per judge) from a run
directory, verifies the three files label exactly the same items with no missing/invalid values,
and reports: Krippendorff's alpha (nominal, ordinal, interval; 3 raters), pairwise Cohen's kappa
(unweighted and quadratic-weighted), 95% percentile bootstrap CIs (resampling items, seed 42),
label distributions, the consensus-label derivation (strict majority, else median) and a table of
alternative definitions used to identify which computation produced an earlier reported figure.

stdlib + numpy only. Deterministic (np.random.default_rng(42)).

    python -I evals/retrieval/label_agreement.py --data-dir <run dir> --out docs/evals/stage2-labelling.json
    python -I evals/retrieval/label_agreement.py --data-dir <run dir> --reference-impl <path>/agreement.py

These are LLM-consensus statistics, not agreement with human ground truth.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

LABELS = (0, 1, 2)
SEED = 42
N_BOOT = 10_000
JUDGE_FILES = {
    "claude": "labels_claude.json",
    "gpt-oss-120b": "labels_gpt-oss-120b.json",
    "qwen3.8-27b": "labels_qwen3.8-27b.json",
}


def delta_matrix(n_c: np.ndarray, metric: str) -> np.ndarray:
    """Krippendorff difference function delta(c, d) over categories 0..k-1.

    nominal : 1 if c != d else 0
    interval: (c - d)^2
    ordinal : (sum_{g=c..d} n_g - (n_c + n_d) / 2)^2, n_g = marginal frequency of category g
              (Krippendorff 2011/2004); depends on the data's marginals.
    """
    k = len(n_c)
    delta = np.zeros((k, k))
    for c in range(k):
        for d in range(k):
            if c == d:
                continue
            if metric == "nominal":
                delta[c, d] = 1.0
            elif metric == "interval":
                delta[c, d] = float((c - d) ** 2)
            elif metric == "ordinal":
                lo, hi = min(c, d), max(c, d)
                g = n_c[lo : hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2.0
                delta[c, d] = g * g
            else:
                raise ValueError(f"unknown metric {metric!r}")
    return delta


def alpha_from_counts(counts: np.ndarray, metric: str) -> float:
    """Krippendorff's alpha from a units x categories matrix of rating counts.

    alpha = 1 - D_o / D_e with the coincidence matrix
        o_cd = sum_u (n_uc * n_ud - [c == d] * n_uc) / (m_u - 1)
    D_o = sum_cd o_cd * delta_cd / n, D_e = sum_cd n_c * n_d * delta_cd / (n * (n - 1)),
    n_c = sum_d o_cd, n = sum_c n_c. Units with m_u < 2 ratings are dropped. NaN if D_e == 0.
    """
    m = counts.sum(axis=1)
    keep = m >= 2
    counts = counts[keep].astype(float)
    m = m[keep].astype(float)
    if counts.shape[0] == 0:
        return float("nan")
    w = 1.0 / (m - 1.0)
    o = (counts * w[:, None]).T @ counts - np.diag((counts * w[:, None]).sum(axis=0))
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    delta = delta_matrix(n_c, metric)
    d_o = float((o * delta).sum()) / n
    d_e = float((np.outer(n_c, n_c) * delta).sum()) / (n * (n - 1.0))
    if d_e == 0.0:
        return float("nan")
    return 1.0 - d_o / d_e


def to_counts(ratings: np.ndarray, n_cat: int = len(LABELS)) -> np.ndarray:
    """(units x raters) int matrix of labels 0..n_cat-1 -> (units x n_cat) count matrix."""
    return np.stack([(ratings == c).sum(axis=1) for c in range(n_cat)], axis=1)


def cohen_kappa(a: np.ndarray, b: np.ndarray, weights: str | None = None, n_cat: int = 3) -> float:
    """Cohen's kappa for two raters; weights None or 'quadratic' (w = (i-j)^2 / (k-1)^2)."""
    obs = np.bincount(a * n_cat + b, minlength=n_cat * n_cat).reshape(n_cat, n_cat).astype(float)
    n = obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / n
    i, j = np.indices((n_cat, n_cat))
    w = (i != j).astype(float) if weights is None else ((i - j) ** 2) / float((n_cat - 1) ** 2)
    denom = float((w * exp).sum())
    if denom == 0.0:
        return float("nan")
    return 1.0 - float((w * obs).sum()) / denom


def bootstrap_ci(
    stat: Any, n_units: int, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    """95% percentile CI of stat(idx) over item resamples; NaN replicates are dropped."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = stat(rng.integers(0, n_units, n_units))
        if not np.isnan(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def consensus(ratings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-item consensus: strict-majority label, else the median (tie flag True).

    With 3 judges a tie is exactly the 0/1/2 three-way split (median 1).
    """
    labels = np.zeros(ratings.shape[0], dtype=int)
    ties = np.zeros(ratings.shape[0], dtype=bool)
    for u, row in enumerate(ratings):
        cnt = np.bincount(row, minlength=len(LABELS))
        if cnt.max() * 2 > len(row):
            labels[u] = int(cnt.argmax())
        else:
            labels[u] = int(np.median(row))
            ties[u] = True
    return labels, ties


def load_labels(data_dir: Path) -> tuple[list[str], list[str], np.ndarray, dict[str, str]]:
    """Load + validate; returns (judges, item keys, items x judges int array, sha256 per file)."""
    maps: dict[str, dict[str, Any]] = {}
    shas: dict[str, str] = {}
    for judge, fname in JUDGE_FILES.items():
        raw = (data_dir / fname).read_bytes()
        shas[fname] = hashlib.sha256(raw).hexdigest()
        maps[judge] = json.loads(raw)
    key_sets = [set(m) for m in maps.values()]
    if any(s != key_sets[0] for s in key_sets):
        raise ValueError("judges do not label identical item sets")
    keys = sorted(key_sets[0])
    for judge, m in maps.items():
        bad = [k for k in keys if m[k] not in LABELS or isinstance(m[k], bool)]
        if bad:
            raise ValueError(f"{judge}: {len(bad)} missing/invalid values, e.g. {bad[:3]}")
    judges = list(JUDGE_FILES)
    arr = np.array([[maps[j][k] for j in judges] for k in keys], dtype=int)
    return judges, keys, arr, shas


def alpha_table(ratings: np.ndarray) -> dict[str, float]:
    """Point estimates of alternative definitions (used to identify earlier reported figures)."""
    out: dict[str, float] = {}
    c3 = to_counts(ratings)
    for metric in ("nominal", "ordinal", "interval"):
        out[f"3 raters, graded 0/1/2, {metric}"] = alpha_from_counts(c3, metric)
    for thr, name in ((1, "relevant = label >= 1"), (2, "relevant = label == 2")):
        b = (ratings >= thr).astype(int)
        out[f"3 raters, binary ({name}), nominal"] = alpha_from_counts(to_counts(b, 2), "nominal")
    return out


def analyse(ratings: np.ndarray, judges: list[str]) -> dict[str, Any]:
    """All reported statistics with 95% bootstrap CIs (items resampled, seed 42)."""
    n = ratings.shape[0]
    res: dict[str, Any] = {"n_items": n, "judges": judges, "n_boot": N_BOOT, "seed": SEED}
    for metric in ("nominal", "ordinal"):

        def stat(idx: np.ndarray, metric: str = metric) -> float:
            return alpha_from_counts(to_counts(ratings[idx]), metric)

        lo, hi = bootstrap_ci(stat, n)
        res[f"alpha_{metric}"] = {
            "value": alpha_from_counts(to_counts(ratings), metric),
            "ci95": [lo, hi],
        }
    pairs = {}
    for (i, ja), (j, jb) in itertools.combinations(enumerate(judges), 2):
        a, b = ratings[:, i], ratings[:, j]
        entry: dict[str, Any] = {
            "n": n,
            "exact_agreement": int((a == b).sum()),
            "confusion": np.bincount(a * 3 + b, minlength=9).reshape(3, 3).tolist(),
        }
        for name, w in (("kappa", None), ("kappa_quadratic", "quadratic")):

            def kstat(idx: np.ndarray, w: str | None = w, i: int = i, j: int = j) -> float:
                return cohen_kappa(ratings[idx, i], ratings[idx, j], w)

            lo, hi = bootstrap_ci(kstat, n)
            entry[name] = {"value": cohen_kappa(a, b, w), "ci95": [lo, hi]}
        for metric in ("nominal", "ordinal"):
            entry[f"alpha_{metric}_2rater"] = alpha_from_counts(
                to_counts(ratings[:, [i, j]]), metric
            )
        pairs[f"{ja} | {jb}"] = entry
    res["pairs"] = pairs
    res["distribution"] = {
        j: np.bincount(ratings[:, k], minlength=3).tolist() for k, j in enumerate(judges)
    }
    lab, ties = consensus(ratings)
    res["consensus"] = {
        "distribution": np.bincount(lab, minlength=3).tolist(),
        "ties_median_resolved": int(ties.sum()),
        "unanimous": int((ratings.min(axis=1) == ratings.max(axis=1)).sum()),
        "strict_majority_not_unanimous": int(
            ((~ties) & (ratings.min(axis=1) != ratings.max(axis=1))).sum()
        ),
    }
    res["alternative_definitions"] = alpha_table(ratings)
    return res


def check_reference(ratings: np.ndarray, ref_path: Path) -> dict[str, Any]:
    """Run an existing implementation (evals/retrieval/agreement.py) and compare to ours."""
    sys.dont_write_bytecode = True  # never write __pycache__ next to the (read-only) source
    spec = importlib.util.spec_from_file_location("ref_agreement", ref_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    units = [[int(v) for v in row] for row in ratings]
    out: dict[str, Any] = {
        "ref_alpha_ordinal": float(mod.krippendorff_alpha_ordinal(units)),
        "our_alpha_ordinal": alpha_from_counts(to_counts(ratings), "ordinal"),
    }
    for i, j in itertools.combinations(range(ratings.shape[1]), 2):
        a, b = ratings[:, i].tolist(), ratings[:, j].tolist()
        out[f"pair{i}{j}"] = {
            "ref": [float(mod.cohen_kappa(a, b)), float(mod.cohen_kappa(a, b, "quadratic"))],
            "ours": [
                cohen_kappa(ratings[:, i], ratings[:, j]),
                cohen_kappa(ratings[:, i], ratings[:, j], "quadratic"),
            ],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--reference-impl", type=Path, default=None)
    args = ap.parse_args()
    judges, keys, ratings, shas = load_labels(args.data_dir)
    res = analyse(ratings, judges)
    res["sha256"] = shas
    res["n_queries"] = len({k.split(":")[0] for k in keys})
    if args.reference_impl:
        res["reference_check"] = check_reference(ratings, args.reference_impl)
    text = json.dumps(res, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
