"""Deterministic sentence segmentation that keeps character offsets."""
from __future__ import annotations

import re

_ABBREV = {
    "e.g", "i.e", "vs", "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
    "no", "fig", "approx", "inc", "ltd", "co", "corp", "u.s", "u.k",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
# "a.m.", "p.m." and "etc." are deliberately absent: followed by a capitalized
# word (required by _BOUNDARY) they usually end a sentence.
_BOUNDARY = re.compile(r"""[.!?]+["'”’)\]]*\s+(?=["'“‘(\[]?[A-Z0-9])""")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#+)\s+")


def split_sentences(text: str, min_alnum: int = 3) -> list[dict]:
    """Return [{'start','end','text'}] with text == original[start:end].

    Lines are split first (lists, headings), then sentence boundaries inside
    each line; a boundary after a known abbreviation or a single capital letter
    (initials) is not a boundary.  Leading bullet markers are excluded from the
    span.  Fragments with fewer than ``min_alnum`` alphanumerics are dropped.
    """
    out = []
    pos = 0
    for line in text.split("\n"):
        line_start = pos
        pos += len(line) + 1
        m = _BULLET.match(line)
        cursor = m.end() if m else 0
        seg_start = cursor
        for b in _BOUNDARY.finditer(line, cursor):
            head = line[seg_start:b.start() + 1]
            last = re.findall(r"([A-Za-z][A-Za-z.]*)\.?$", head.rstrip(".!?\"'”’)]"))
            tok = last[0].lower().rstrip(".") if last else ""
            if line[b.start()] == "." and (tok in _ABBREV or re.fullmatch(r"[a-z]", tok)):
                continue
            end = b.end()
            _emit(out, text, line_start + seg_start, line_start + end, min_alnum)
            seg_start = end
        _emit(out, text, line_start + seg_start, line_start + len(line), min_alnum)
    return out


def _emit(out, text, s, e, min_alnum):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if sum(ch.isalnum() for ch in text[s:e]) >= min_alnum:
        out.append({"start": s, "end": e, "text": text[s:e]})
