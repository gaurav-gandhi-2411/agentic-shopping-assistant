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

    name   a known item name (2+ words) occurs twice or more; a longer card name owns its words, so
           "Blue Kurta" inside "Blue Kurta Set" is not a second "Blue Kurta"
    run    needs no card names (follow-up turns carry none). A run with 2+ content words repeated
           after only "the"/"a"/"just"-style words ("X – the X"), or a 4+ word run repeated within
           4 words where the first copy starts its phrase (a partial typed name, then the full one)

Known limits: a partial typed name sharing under 4 words with the full name ("the Cotton Blend
Kurta – the Aquamarine ... Cotton Blend Kurta") and, without cards, a repeat more than 4 words
apart are not flagged; non-Latin script is ignored (the catalogue is Latin-script).

Pure, deterministic, stdlib-only: importable from ops scripts that run without the app installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

RUN_WORDS = 4  # a partial typed name must share 4+ words with the fuller name that follows it
# Two different items often share a long name tail ("... Checked Slim Fit Formal Shirt at ₹656,
# while the Light Blue Checked Slim Fit Formal Shirt"), so a run only counts when its second copy
# starts within MAX_GAP words of the first one's end, and when that gap holds content words (the
# head of a fuller name, "the Aquamarine Blue") the first copy must start the phrase (sentence start
# or after a stop word); "Light Blue ... / Dark Blue ..." starts with a modifier and is two items.
MAX_GAP = 4
MAX_RUN = (
    16  # longest run tried; card names are capped near 10 words, and this keeps the scan linear
)
# An echo is the same words again after nothing but these ("X – the X", "X, just the X", "X X"):
# 2+ content words are enough then. A conjunction ("X and the X Set") reads as two items, so "and",
# "or" and "while" are deliberately absent.
_ECHO_GAP = frozenset("the a an this that just".split())
_ECHO_GAP_MAX = 2
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
# "Rs. 787", "No. 5", "e.g. a dupatta" end in a dot that does not end the sentence
_ABBREV = re.compile(r"(?i)\b(?:rs|no|nos|mr|mrs|ms|dr|vs|approx|e\.g|i\.e|etc)\.")
_DOT_GUARD = "\x00"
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


def _repeated_name(words: list[str], name_seqs: list[list[str]]) -> list[str] | None:
    """A card name matched twice, longest names claiming their words first.

    "the Blue Kurta and the Blue Kurta Set" with cards "Blue Kurta" and "Blue Kurta Set" is one
    mention of each, not "Blue Kurta" twice: the longer name owns the words it covers.
    """
    claimed = [False] * len(words)
    counts: dict[int, int] = {}
    for idx, seq in enumerate(name_seqs):  # longest first
        k, i = len(seq), 0
        while i + k <= len(words):
            if words[i : i + k] == seq and not any(claimed[i : i + k]):
                claimed[i : i + k] = [True] * k
                counts[idx] = counts.get(idx, 0) + 1
                i += k
            else:
                i += 1
    hit = min((idx for idx, c in counts.items() if c >= 2), default=None)
    return None if hit is None else name_seqs[hit]


def _trim_stop(seq: list[str]) -> list[str]:
    lo, hi = 0, len(seq)
    while lo < hi and seq[lo] in _STOP:
        lo += 1
    while hi > lo and seq[hi - 1] in _STOP:
        hi -= 1
    return seq[lo:hi]


def _repeated_run(words: list[str]) -> list[str] | None:
    """Longest repeated run that reads as one item named twice, else None.

    echo     2+ content words, the second copy after at most _ECHO_GAP_MAX words of _ECHO_GAP
    partial  RUN_WORDS+ words, second copy within MAX_GAP words, first copy starting the phrase
    """
    n = len(words)
    for k in range(min(n // 2, MAX_RUN), 1, -1):
        for i in range(n - 2 * k + 1):
            seq = words[i : i + k]
            if sum(w not in _STOP for w in seq) < 2:
                continue
            for j in range(i + k, min(i + k + MAX_GAP, n - k) + 1):
                if words[j : j + k] != seq:
                    continue
                gap = words[i + k : j]
                if len(gap) <= _ECHO_GAP_MAX and all(w in _ECHO_GAP for w in gap):
                    return _trim_stop(seq)
                if k >= RUN_WORDS and (i == 0 or words[i - 1] in _STOP):
                    return _trim_stop(seq)
    return None


def sentences(text: str) -> list[str]:
    guarded = _ABBREV.sub(lambda m: m.group(0)[:-1] + _DOT_GUARD, text)
    parts = _SENTENCE_END.split(guarded)
    return [s.replace(_DOT_GUARD, ".").strip() for s in parts if s and s.strip()]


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
        hit = _repeated_name(words, name_seqs)
        if hit is not None:
            found.append(DoubledName("name", " ".join(hit), sent))
            continue
        run = _repeated_run(words)
        if run is not None:
            found.append(DoubledName("run", " ".join(run), sent))
    return found
