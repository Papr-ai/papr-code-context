"""Bounded evidence for decision models. Never serialize arbitrary graph metadata."""

import re

from .decisions import SENSITIVE, SNIPPET


def snippet(text, lines=None, chars=SNIPPET, *, terms=()):
    """Prefer the strongest matching line in the best chunk, not its boilerplate."""
    if lines:
        text = "\n".join(text.split("\n")[max(0, lines[0] - 1):lines[1]])
    if len(text) <= chars or not terms:
        return text[:chars]
    weights = {term: 1 + min(len(term), 12) for term in terms}
    best = offset = 0
    # Evaluate one line at a time without interpreting user text as a regexp.
    for m in re.finditer(r"[^\n]+", text):
        line = m.group().lower()
        matches = [w for w in weights if w in line]
        score = sum(weights[w] for w in matches)
        if score > best:
            best = score
            offset = m.start() + min(line.find(w) for w in matches)
    start = max(0, min(len(text) - chars, offset - chars // 4))
    return text[start:start + chars]


def prepare(pool, texts, spans, terms, *, hosted=False):
    """Keep paths, source and static evidence within the existing snippet consent budget."""
    out = []
    terms = tuple(dict.fromkeys(terms))[:32]
    for hit in pool:
        path = hit["path"]
        if hosted and SENSITIVE.search(texts[path]):
            out.append({**hit, "snippet": ""})
            continue
        definition = hit.get("def")
        lines = (definition.l0, definition.l1) if definition else spans.get(path)
        reasons = []
        if definition:
            reasons.append("defines requested symbol")
        if any(reason.startswith("linked to ") for reason in hit.get("why", ())):
            reasons.append("import link")
        for reason in ("named file", "exact words", "pattern match", "requested test", "requested documentation"):
            if reason in hit.get("why", ()):
                reasons.append(reason)
        prefix = "Evidence: " + "; ".join(reasons[:3]) + "\n" if reasons else ""
        body = snippet(texts[path], lines, SNIPPET - len(prefix), terms=terms)
        out.append({**hit, "snippet": prefix + body})
    return out
