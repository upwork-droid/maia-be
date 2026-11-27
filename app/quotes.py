"""Deterministic check of quoted passages: every quote in an answer must appear in the material the answer model read.

RAG decides what the model is given, not what it writes; this catches a quote that was reworded, merged or invented, with no model
involved. A quote counts as found when its normalised text is in the material, or (translations, small edits) when at least 80% of
its word 4-grams (character 3-grams for Japanese) are. Short quotes (under 4 words / 6 characters) are not checked.
"""
import re
import unicodedata

from .country import LANG

QUOTE = re.compile(r"“([^”]{12,400})”|\"([^\"]{12,400})\"|「([^」]{6,300})」|『([^』]{6,300})』")
CJK = re.compile(LANG["script_regex"])


def _norm(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"['’‘`]", "", t)   # apostrophes and inner single quotes: "don't" == "dont", "'ordinary citizens'" == "ordinary citizens"
    return re.sub(r"\s+", " ", re.sub(r"[^\w぀-ヿ一-鿿 ]+", " ", t)).strip()


def _grams(t, cjk):
    if cjk:
        s = re.sub(r"\s+", "", t)
        return {s[i:i + 3] for i in range(max(0, len(s) - 2))}
    w = t.split()
    return {" ".join(w[i:i + 4]) for i in range(max(0, len(w) - 3))}


CJK_QUOTE = re.compile(r"「([^」]{6,300})」|『([^』]{6,300})』")
OPENS_AFTER = set(" \t\n([{—–-/:;")   # an opening mark follows a space or one of these (or starts the text)
CLOSES_BEFORE = set(" \t\n)]}.,;:!?—–-*")   # a closing mark is followed by one of these (or ends the text)


def quotes_in(answer):
    """The quoted passages, each opening mark paired with the next CLOSING one. Answers mix “…” and "…": pairing marks by kind
    alone took the text BETWEEN two quotes as a quote ("…, and call for mosques to close. One translated comment says,"), a
    false "not found word for word" (27 Nov). A mark is opening when a space (or bracket, dash, colon) is before it and a letter
    after; closing when a letter or punctuation is before it and a space or punctuation (or the end) after."""
    a, out, start = answer or "", [], None
    for i, ch in enumerate(a):
        if ch not in "“”\"":
            continue
        before, after = (a[i - 1] if i else " "), (a[i + 1] if i + 1 < len(a) else " ")
        opening = ch == "“" or (ch == '"' and before in OPENS_AFTER and not after.isspace())
        closing = ch == "”" or (ch == '"' and not before.isspace() and (after in CLOSES_BEFORE or i + 1 == len(a)))
        if start is None and opening:
            start = i + 1
        elif start is not None and closing:
            q = a[start:i]
            if 12 <= len(q) <= 400:
                out.append(q)
            start = None
    return out + [next(g for g in m.groups() if g) for m in CJK_QUOTE.finditer(a)]


def _pieces(q):
    """Editorial marks are normal quoting practice: "[but]" insertions are dropped and "…" cuts split the quote into pieces,
    each of which must still be in the sources."""
    q = re.sub(r"\[[^\]]{0,40}\]", " … ", q)
    return [p for p in re.split(r"…|\.\.\.", q) if p.strip()]


def _found(nq, src, src_cjk):
    cjk = bool(CJK.search(nq)) and len(CJK.findall(nq)) > len(nq) * 0.3
    if (cjk and len(re.sub(r"\s+", "", nq)) < 6) or (not cjk and len(nq.split()) < 4):
        return True   # too short to judge on its own
    if (re.sub(r"\s+", "", nq) in src_cjk) if cjk else (nq in src):
        return True
    g = _grams(nq, cjk)
    return bool(g) and sum(1 for x in g if x in (src_cjk if cjk else src)) / len(g) >= 0.8


def unverified_quotes(answer, material):
    """Quotes in `answer` that cannot be found in `material` (list of the quote texts)."""
    src = _norm(material)
    src_cjk = re.sub(r"\s+", "", src)
    out = []
    for q in quotes_in(answer):
        pieces = [_norm(p) for p in _pieces(q)]
        if len(pieces) > 1:   # "[but]" or "…" inside: every piece must be found
            if not all(_found(p, src, src_cjk) for p in pieces):
                out.append(q.strip())
            continue
        nq = _norm(q)
        cjk = bool(CJK.search(nq)) and len(CJK.findall(nq)) > len(nq) * 0.3
        if (cjk and len(re.sub(r"\s+", "", nq)) < 6) or (not cjk and len(nq.split()) < 4):
            continue   # too short to judge ("thank you", a single name)
        if (re.sub(r"\s+", "", nq) in src_cjk) if cjk else (nq in src):
            continue
        g = _grams(nq, cjk)
        if g:
            have = sum(1 for x in g if x in (src_cjk if cjk else src))
            if have / len(g) >= 0.8:
                continue
        out.append(q.strip())
    return out
