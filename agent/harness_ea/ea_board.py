"""Engine-board structure shared by the type solvers (no vision).

The native minigame classes keep their pieces as scene objects whose names carry an index, e.g. Ep2's wire hubs
`s_e2b1_fishka_07` and their slot shadows `s_e2b1_ten_fishka_07_sglaj`. The developers number a piece after the
slot it belongs in, so "piece k on slot k" is the authored solution of a whole family of boards (swap, drag-to-place,
picture assembly). This module finds such numbered families, offline from the level XML names and live from the
`board` tool (positions + visibility).
"""
import re
import collections

IDX_RE = re.compile(r"^(?P<stem>.*?)(?P<sep>_?)(?P<idx>\d{1,2})(?P<tail>(_[a-z]+)?)$")
SLOT_HINT = re.compile(r"(?i)(^|_)(ten|mesto|slot|sglaj|pole|place|lunk|gnezdo|yach|kletk|cel|target|fin|hole)")


def split(name):
    m = IDX_RE.match(name or "")
    if not m:
        return None
    return m.group("stem") + "#" + (m.group("tail") or ""), int(m.group("idx"))


def families(names, min_size=3):
    """{family key: {index: name}} for numbered object names (shadow/selection copies kept as their own family)."""
    fam = collections.defaultdict(dict)
    for n in names:
        s = split(n)
        if s:
            fam[s[0]][s[1]] = n
    return {k: v for k, v in fam.items() if len(v) >= min_size}


SLOT_WORDS = {"ten", "tenj", "mesto", "slot", "sglaj", "pole", "place", "lunka", "gnezdo", "cell", "target", "fin",
              "finish", "hole", "shad", "shadow", "pusto"}


def tokens(key):
    """Name tokens of a family key without the object-kind prefix, index marker and slot words."""
    stem = key.replace("#", "_")
    stem = re.sub(r"^(t?[fspa]|tm|tpo|po|o)_", "", stem)
    toks = [t for t in re.split(r"_+", stem) if t]
    out = []
    for t in toks:
        t2 = re.sub(r"^(ten|tenj)(?=[a-z])", "", t)  # 'tenkran' = shadow of 'kran'
        if t in SLOT_WORDS:
            continue
        out.append(t2)
    return out


def is_slot(key):
    toks = re.split(r"_+", key.replace("#", "_"))
    return any(t in SLOT_WORDS or re.match(r"^tenj?[a-z]", t) for t in toks)


def pairs(names):
    """Candidate (piece family, slot family) pairs: >=3 shared indices and the same name once the slot words
    (ten_/tenj shadow, mesto place, sglaj, cell, fin, ...) are removed, e.g. s_e2b1_fishka_07 ~ s_e2b1_ten_fishka_07_sglaj."""
    fam = families(names)
    out = []
    keys = list(fam)
    for p in keys:
        if is_slot(p) or re.match(r"^(tm|t|tl|a)_", p) or re.search(r"(^|_)sel(_|ekt|$)", p):
            continue
        for s in keys:
            if s == p or not is_slot(s):
                continue
            shared = set(fam[p]) & set(fam[s])
            if len(shared) >= 3 and tokens(p) == tokens(s):
                out.append((p, s, len(shared)))
    out.sort(key=lambda x: -x[2])
    return out, fam
