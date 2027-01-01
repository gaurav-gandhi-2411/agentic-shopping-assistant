"""Encrypt index data before it becomes a workflow artifact, and open it again.

    python scripts/ci/seal.py seal SRC OUT    SRC (a file or a folder) -> OUT/<name>.enc
    python scripts/ci/seal.py open SRC OUT    every .enc file under SRC -> OUT; stops at one that does not open

Anyone with a GitHub account can download the artifacts of a public repository. The key comes from HF_TOKEN, derived
like the key of the index cache (eval_index.py), so an artifact can only be opened with the token that sealed it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from eval_index import _NONCE, _derive, _token

_END = ".enc"


def seal(src: Path, out: Path, token: str) -> int:
    """AES-256-GCM, a fresh nonce per file, each ciphertext bound to its name. Returns the number of files."""
    base = src if src.is_dir() else src.parent
    files = sorted(p for p in src.rglob("*") if p.is_file()) if src.is_dir() else [src]
    if not files or not all(p.is_file() for p in files):
        raise SystemExit(f"::error::nothing to encrypt at {src}")
    box = AESGCM(_derive(token, "artifact"))
    for p in files:
        name = p.relative_to(base).as_posix()
        target = out / (name + _END)
        target.parent.mkdir(parents=True, exist_ok=True)
        nonce = os.urandom(_NONCE)
        target.write_bytes(nonce + box.encrypt(nonce, p.read_bytes(), name.encode()))
    return len(files)


def unseal(src: Path, out: Path, token: str) -> int:
    """The reverse. One file that cannot be opened stops it: half a build must never be used."""
    files = sorted(p for p in src.rglob("*" + _END) if p.is_file())
    if not files:
        raise SystemExit(f"::error::no encrypted file under {src}")
    box = AESGCM(_derive(token, "artifact"))
    for p in files:
        name = p.relative_to(src).as_posix().removesuffix(_END)
        blob = p.read_bytes()
        try:
            plain = box.decrypt(blob[:_NONCE], blob[_NONCE:], name.encode())
        except (InvalidTag, ValueError):
            raise SystemExit(f"::error::{name} cannot be opened: sealed with another HF_TOKEN, or damaged") from None
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(plain)
    return len(files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("what", choices=("seal", "open"))
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    done = (seal if a.what == "seal" else unseal)(a.src, a.out, _token())
    print(f"{a.what}: {done} files from {a.src} to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
