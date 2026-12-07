"""The incremental builder's RealEmbedder must emit the vectors prod encodes with.

``scripts/ops/incremental_build.RealEmbedder`` loads the SAME encoder modules the service uses
(``dense_search.load_text_encoder`` and ``clip_encoder.get_clip_encoder``, ONNX by default), so this
test pins that by cosine >= 0.9999 on 100 fixed texts against a freshly built prod-path encoder, and
against the vectors STORED in the production index (fixture of tests/test_onnx_parity.py).

Needs the exported models (``python scripts/export_onnx.py``). CI exports them and sets
REQUIRE_ONNX_MODELS=1 so a missing export fails instead of skipping; no torch is imported here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from src.retrieval.onnx_encoders import OnnxCLIPEncoder, OnnxTextEncoder, onnx_model_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

FIXTURE = Path(__file__).parent / "fixtures" / "onnx_parity" / "stored_vectors.npz"
MIN_COS = 0.9999
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CLIP = "clip-ViT-B-32"

_TYPES = ("Kurta", "Saree", "Sneakers", "Denim Jacket", "Silver Jhumka", "Lehenga", "Tote Bag")
_COLOURS = ("Indigo", "Maroon", "Olive", "Ivory", "Mustard", "Teal")
_FABRICS = ("cotton", "silk blend", "linen", "georgette", "leather", "rayon")


def fixed_texts(n: int = 100) -> list[str]:
    """Deterministic product-like strings of varied length (some past CLIP's 77 tokens)."""
    out = []
    for i in range(n):
        t, c, f = _TYPES[i % 7], _COLOURS[i % 6], _FABRICS[(i // 2) % 6]
        text = f"{c} {t} in {f}. Women. Festive and everyday wear, style {i}."
        out.append(text + (" Care: gentle wash, dry in shade." * (2 * (i % 9))))
    return out


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


@pytest.fixture(scope="module")
def embedder():  # noqa: ANN201
    present = (onnx_model_dir(MINILM) / "model.onnx").is_file() and (
        onnx_model_dir(CLIP) / "text.onnx"
    ).is_file()
    if not present:
        if os.environ.get("REQUIRE_ONNX_MODELS") == "1":
            pytest.fail("ONNX models not exported but REQUIRE_ONNX_MODELS=1 (scripts/export_onnx.py)")
        pytest.skip("ONNX models not exported; run python scripts/export_onnx.py")
    import incremental_build as ib

    return ib.RealEmbedder()


def test_builder_text_vectors_equal_the_prod_encoder(embedder) -> None:  # noqa: ANN001
    texts = fixed_texts()
    assert len(texts) == 100
    prod = OnnxTextEncoder(MINILM).encode(texts, normalize_embeddings=True)
    got = embedder.embed_text(texts)
    assert got.dtype == np.float32 and got.shape == (100, 384)
    assert _cos(got, prod).min() >= MIN_COS


def test_builder_clip_vectors_equal_the_prod_encoder(embedder) -> None:  # noqa: ANN001
    texts = fixed_texts()
    prod = OnnxCLIPEncoder(CLIP).encode_texts(texts)
    got = embedder.embed_clip_text(texts)
    assert got.dtype == np.float32 and got.shape == (100, 512)
    assert _cos(got, prod).min() >= MIN_COS


def test_builder_vectors_match_the_stored_production_vectors(embedder) -> None:  # noqa: ANN001
    fx = dict(np.load(FIXTURE, allow_pickle=False))
    t = embedder.embed_text([str(x) for x in fx["texts"]])
    c = embedder.embed_clip_text([str(x) for x in fx["clip_texts"]])
    assert _cos(t, fx["minilm_stored"]).min() >= MIN_COS
    assert _cos(c, fx["clip_stored"]).min() >= MIN_COS


def test_fixed_texts_are_deterministic_and_cover_long_inputs() -> None:
    a, b = fixed_texts(), fixed_texts()
    assert a == b and len(set(a)) == 100
    assert max(len(t.split()) for t in a) > 77  # exercises CLIP truncation
