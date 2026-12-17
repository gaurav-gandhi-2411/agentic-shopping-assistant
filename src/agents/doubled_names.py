"""Detect an item name printed twice inside one sentence of a rendered reply.

The live re-check of 2026-12-17 (rev 00122-qil) counted 0 doubled names with a regex that only
looked for a name immediately followed by itself; reading the replies found one anyway:

    "... the Aquamarine Blue Self Textured Cotton Blend Kurta – the Aquamarine Blue Self Textured
    Cotton Blend Kurta at ₹787"

The copies were separated by a dash and an article. Live checks and the CI grounding smoke now use
this detector, so a doubled name never depends on someone reading replies by hand. It counts copies
within a sentence whatever sits between them (a dash, "the", "just", a comma), on text normalised
to lower-case words, so punctuation and dash variants do not hide a repeat.

Two rules, both per sentence:

    name   a known item name (2+ words) occurs twice or more
    run    any run of RUN_WORDS+ words occurs twice, the second copy starting at most MAX_GAP words
           after the first ends, with at least two words that are not stop words; this needs no
           card names (follow-up turns carry none) and catches a partial typed name next to the
           full one

Pure, deterministic, stdlib-only: importable from ops scripts that run without the app installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

RUN_WORDS = 4  # 3-word runs repeat in ordinary prose ("in your budget"); 4+ content runs do not
# Two different items often share a long name tail ("... Checked Slim Fit Formal Shirt at ₹656,
# while the Light Blue Checked Slim Fit Formal Shirt"), so the name-agnostic rule only counts a run
# whose second copy starts within MAX_GAP words of the first one's end: room for a connector
# ("– the", ", just the") or the head of a fuller name ("the Aquamarine Blue").
MAX_GAP = 4
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the and or but with in on of for to at by from this that these those it its is are was "
    "be your you my our their his her just also as so if then than into over under up down out "
    "here there all any each one two".split()
)


@dataclass(frozen=True)
class DoubledName:
    rule: str  # "name" or "run"
    phrase: str  # the repeated words, normalised
    sentence: str  # the sentence as written


def _norm_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _count_non_overlapping(words: list[str], seq: list[str]) -> int:
    n, k, i, count = len(words), len(seq), 0, 0
    while i + k <= n:
        if words[i : i + k] == seq:
            count += 1
            i += k
        else:
            i += 1
    return count


def _trim_stop(seq: list[str]) -> list[str]:
    lo, hi = 0, len(seq)
    while lo < hi and seq[lo] in _STOP:
        lo += 1
    while hi > lo and seq[hi - 1] in _STOP:
        hi -= 1
    return seq[lo:hi]


def _repeated_run(words: list[str]) -> list[str] | None:
    """Longest run of RUN_WORDS+ words repeated within MAX_GAP words of itself, else None."""
    n = len(words)
    for k in range(n // 2, RUN_WORDS - 1, -1):
        for i in range(n - 2 * k + 1):
            seq = words[i : i + k]
            if sum(w not in _STOP for w in seq) < 2:
                continue
            for j in range(i + k, min(i + k + MAX_GAP, n - k) + 1):
                if words[j : j + k] == seq:
                    return _trim_stop(seq)
    return None


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]


def find_doubled_names(text: str, names: Iterable[str] = ()) -> list[DoubledName]:
    """Every sentence of ``text`` that repeats an item name; at most one finding per sentence."""
    name_seqs = []
    for name in names:
        seq = _norm_words(name or "")
        if len(seq) >= 2 and seq not in name_seqs:
            name_seqs.append(seq)
    name_seqs.sort(key=len, reverse=True)  # report the fullest name a sentence repeats
    found: list[DoubledName] = []
    for sent in sentences(text):
        words = _norm_words(sent)
        hit = next((s for s in name_seqs if _count_non_overlapping(words, s) >= 2), None)
        if hit is not None:
            found.append(DoubledName("name", " ".join(hit), sent))
            continue
        run = _repeated_run(words)
        if run is not None:
            found.append(DoubledName("run", " ".join(run), sent))
    return found
