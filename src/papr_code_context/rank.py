"""Hybrid retrieval. Keep local pointers, supplemental suggestions and a bounded decision pool separate."""

import math
import posixpath
import re
from collections import Counter

from .evidence import snippet as snippet
from .graph import SKIP, Graph, fuse, symbols

MAX_POINTERS, MAX_ALSO, FORMULA_HITS, POOL, DEPTH = 3, 2, 10, 20, 100
WEIGHT = {"dense": 1, "anchor": 1, "anchor_dir": 0.5, "bm25": 0.5, "entity": 0.5,
          "load": 0.3, "graph": 0.3, "mention": 0.3, "table": 0.2}
LABEL = {"bm25": "exact words", "anchor": "named in your command", "anchor_dir": "next to the file in your command",
         "load": "loaded by the file in your command", "graph": "defines or calls a searched symbol",
         "table": "queries a table you named", "entity": "page for a name you used", "mention": "named in a related doc"}
RRF_K = 60
STOP = set(
    "the and for with from that this what which where when does how why are was were into onto its use used using "
    "file files code function section data app apps page document documents doc docs update show find search grep "
    "include".split()
)
LOAD = re.compile(
    r"""(?:src|href)\s*=\s*["']([^"'#?]+)|(?:import|export)\s[^'"]*?from\s*["']([^"']+)|require\(\s*["']([^"']+)"""
    r"""|import\(\s*["']([^"']+)|fetch\(\s*["'`]([^"'`?]+)|\.open\(\s*["']GET["']\s*,\s*["']([^"']+)"""
)
TABLE = re.compile(r"""\b(?:FROM|JOIN|INTO|UPDATE|TABLE(?:\s+IF\s+NOT\s+EXISTS)?)\s+[`"']?([A-Za-z_][A-Za-z0-9_]{2,})""")
SQL_LINE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|CREATE\s+TABLE)\b")
ENTITY = re.compile(r"(^|/)entities/(people|companies|apps|projects)/([^/]+)\.md$")
CMD_FILE = re.compile(r"[\w./@()+-]+\.(?:py|ts|tsx|js|jsx|mjs|json|md|html|css|sql|sh|go)\b")
MENTION = re.compile(r"[\w-]+\.(?:py|ts|tsx|js|jsx|mjs|sql|go)\b")
CODE = re.compile(r"\.(?:[cm]?[jt]sx?|py|go)$")


def toks(s):
    words = re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower())
    return [w for w in words if len(w) > 2 and w not in STOP]


class Lexicon:
    """BM25 over path (x3) + text, plus the link indexes the also-check sources use."""

    def __init__(self, files):
        self.text = files
        self.paths = list(files)
        self.by_base = {}
        for p in self.paths:
            self.by_base.setdefault(posixpath.basename(p), []).append(p)
        self.tf = [Counter(toks(p) * 3 + toks(files[p][:30000])) for p in self.paths]
        self.len = [sum(c.values()) or 1 for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        self.df = Counter(w for c in self.tf for w in c)
        self.tables, self.entities = {}, {}
        for p, t in files.items():
            for line in t[:200000].split("\n"):
                if SQL_LINE.search(line):
                    for m in TABLE.finditer(line):
                        self.tables.setdefault(m.group(1).lower(), set()).add(p)
            e = ENTITY.search(p)
            if e:
                self.entities[p] = {w for w in e.group(3).lower().split("-") if w not in {"inc", "the", "and", "ai"}}

    def bm25(self, query, k=20):
        qt = [w for w in dict.fromkeys(toks(query)) if w in self.df]
        n = len(self.paths)
        idf = {w: math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5)) for w in qt}
        scored = []
        for i, c in enumerate(self.tf):
            s = sum(v * c[w] * 2.2 / (c[w] + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg)) for w, v in idf.items() if c[w])
            if s > 0:
                scored.append((s, self.paths[i]))
        return [p for _, p in sorted(scored, key=lambda x: (-x[0], x[1]))[:k]]

    def resolve(self, ref, src):
        r = ref.split("?")[0].strip()
        if not r or re.match(r"^(https?:|//|data:|#)", r):
            return None
        cand = r[1:] if r.startswith("/") else posixpath.normpath(posixpath.join(posixpath.dirname(src), r))
        for c in [cand, *(cand + x for x in (".js", ".ts", ".tsx", ".py", "/index.js", "/index.ts"))]:
            if c in self.text:
                return c
        return next((p for p in self.by_base.get(posixpath.basename(r), [])
                     if posixpath.dirname(p) == posixpath.dirname(src)), None)

    def loads(self, p):
        out = []
        for m in LOAD.finditer(self.text.get(p, "")[:200000]):
            ref = next((g for g in m.groups() if g), None)
            t = self.resolve(ref, p) if ref else None
            if t and t != p and t not in out:
                out.append(t)
        return out

    def anchors(self, command):
        out = []
        for m in CMD_FILE.finditer(command):
            ref = re.sub(r"^\./", "", m.group(0))
            same = self.by_base.get(posixpath.basename(ref), [])
            hit = [p for p in same if p.endswith(ref) or ref.endswith(p)]
            for h in hit or (same if len(same) <= 2 else []):
                if h not in out:
                    out.append(h)
        return out[:8]

    def mentions(self, p, k=6):
        out = []
        for m in MENTION.finditer(self.text.get(p, "")[:100000]):
            h = self.by_base.get(m.group(0), [])
            if 1 <= len(h) <= 2:
                out += [x for x in h if x != p and x not in out]
            if len(out) >= k:
                break
        return out[:k]


def candidates(lex, reached, command, query, syms, defs, *, lexical=None):
    qt = set(toks(f"{query} {' '.join(syms)}"))
    out, seen = [], set(reached)

    def add(ps, source, n=99):
        c = 0
        for p in ps:
            if c >= n:
                break
            if p in seen or p not in lex.text:
                continue
            seen.add(p)
            out.append((p, source))
            c += 1

    add(lex.bm25(query) if lexical is None else lexical, "bm25", 20)
    anchors = lex.anchors(command)
    add(anchors, "anchor", 8)
    for a in anchors:
        add(lex.loads(a), "load", 6)
    dirs = {posixpath.dirname(a) for a in anchors}

    def overlap(p):
        return {w for w in toks(f"{posixpath.basename(p)} {lex.text.get(p, '')[:4000]}") if w in qt}

    near = sorted((p for p in lex.paths if posixpath.dirname(p) in dirs and len(overlap(p)) >= 2),
                  key=lambda p: -len(overlap(p)))
    add(near, "anchor_dir", 8)
    for s in syms:
        d = [x.path for x in defs.get(s, [])[:3]]
        if not d:
            continue
        call = re.compile(r"\b" + re.escape(s) + r"\s*\(")
        callers = [p for p in lex.paths if p not in d and CODE.search(p) and call.search(lex.text.get(p, ""))]
        add(d + callers, "graph", 9)
    for w in sorted(qt):
        t = lex.tables.get(w) or lex.tables.get(re.sub(r"s$", "", w))
        if t:
            add(sorted(t)[:6], "table", 6)
    ents = [p for p, name in lex.entities.items()
            if name and all(w in qt or w in {"ventures", "capital", "labs", "manager"} for w in name)
            and any(w in qt for w in name)]
    add(ents, "entity", 4)
    for p in list(reached)[:10] + [c[0] for c in out[:10]]:
        if re.search(r"\.(md|txt)$", p):
            add(lex.mentions(p), "mention", 3)
    for a in anchors:
        name = posixpath.basename(a)
        add([p for p in lex.paths if p.endswith(".md") and name in lex.text.get(p, "")[:100000]][:3], "mention", 3)
    return out


def fuse_ranked(dense, cands, k=10):
    score, sources = {}, {}

    def bump(p, rank, s):
        score[p] = score.get(p, 0) + WEIGHT[s] / (RRF_K + rank + 1)
        sources.setdefault(p, []).append(s)

    for i, p in enumerate(dense[:20]):
        bump(p, i, "dense")
    rank_in = Counter()
    for p, s in cands:
        bump(p, rank_in[s], s)
        rank_in[s] += 1
    return [(p, list(dict.fromkeys(sources[p]))) for p, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]


TEST = re.compile(r"(^|/)(tests?|testing|__tests__|e2e)/|(^|/)test_|_tests?\.(py|go)$|conftest\.py$|\.(test|spec)\.", re.I)
ASK_TEST = re.compile(r"\b(?:tests?|testing|specs?|pytest|jest|vitest|e2e)\b", re.I)
ASK_DOC = re.compile(r"\b(?:docs?|documentation|readme|markdown|wiki|guide|md)\b", re.I)


def rank(files, hits, *, query, command="", pattern="", request="", grep_hits=(), exclude=(), graph=None, lexicon=None):
    """Rank current texts only. Never admit stale graph paths or already displayed matches."""
    graph = graph or Graph(files)
    lex = lexicon or Lexicon(files)
    message = f"{pattern} {query} {request[:1200]}"
    anchors = lex.anchors(f"{request[:1200]} {query} {command}")
    named = set(anchors)
    tests = ASK_TEST.search(message)
    docs = ASK_DOC.search(message)
    omit = set(exclude)
    matches = tuple(g.removeprefix("./") for g in grep_hits if g)

    def wanted(p):
        if p in omit or p in graph.links.reexports:
            return False
        if any(g == p or g.endswith("/" + p) or p.endswith("/" + g) for g in matches):
            return False
        if not SKIP.search(p):
            return True
        if p in named:
            return True
        return (tests and TEST.search(p)) or (docs and p.lower().endswith(".md"))

    allowed = {p for p in files if wanted(p)}
    dense = {}
    for h in hits:
        p = h["path"]
        if p in allowed:
            dense[p] = max(h["score"], dense.get(p, -math.inf))
    semantic = sorted(dense, key=lambda p: (-dense[p], p))[:DEPTH]
    syms = symbols(f"{message} {command}")
    if re.fullmatch(r"[A-Za-z_$][\w$]{3,}", pattern):
        syms.insert(0, pattern)
    syms = list(dict.fromkeys(syms))[:16]
    defs = {s: [d for d in graph.defs.get(s, ()) if d.path in allowed] for s in syms}
    head = {p: dense[p] for p in semantic[:FORMULA_HITS]}
    local = fuse(head, defs, graph.links, syms, POOL, eligible=allowed.__contains__)
    by = {h["path"]: h for h in local}
    exact = [p for p in lex.bm25(message, len(files)) if p in allowed][:DEPTH]
    # Long requests can swamp a precise search term, so keep a separate lexical channel.
    focused = [p for p in lex.bm25(pattern or query, len(files)) if p in allowed][:DEPTH]
    reached = list(dict.fromkeys([*head, *by]))
    extra = candidates(lex, reached, f"{request[:1200]} {command}", message, syms, defs, lexical=exact)
    secondary = [(p, sources) for p, sources in fuse_ranked([], extra, DEPTH)
                 if p in allowed and (not p.startswith("workspace/") or "entity" in sources)]
    reasons = {p: [LABEL[s] for s in sources] for p, sources in secondary}
    scores = Counter()
    signals = {}

    def credit(paths, weight, label):
        for i, p in enumerate(paths):
            if p not in allowed:
                continue
            scores[p] += weight / (1 + i / 4)
            signals.setdefault(p, []).append(label)

    credit(semantic, 1, "semantic match")
    credit(by, 0.75, "code graph")
    credit(exact, 0.7, "exact words")
    credit(focused, 0.45, "pattern match")
    credit(anchors, 2.5, "named file")
    credit(reasons, 0.25, "related file")
    for p in scores:
        if by.get(p, {}).get("def"):
            scores[p] += 0.65
        if tests and TEST.search(p):
            scores[p] += 0.5
            signals[p].append("requested test")
        if docs and p.lower().endswith(".md"):
            scores[p] += 0.4
            signals[p].append("requested documentation")
    order = sorted(scores, key=lambda p: (-scores[p], p))

    def row(p):
        h = by.get(p, {})
        why = list(dict.fromkeys(h.get("why", []) + reasons.get(p, []) + signals[p]))
        return {"path": p, "def": h.get("def"), "why": why}

    primary = order[:MAX_POINTERS]
    also = [p for p, _ in secondary if p not in primary][:MAX_ALSO]
    # Reserve unique slots for alternative evidence. Then fill every remaining place
    # by combined rank; expose the pool in local score order for stable decision ties.
    reserve = primary + also + anchors[:2] + semantic[:7] + list(by)[:3] + exact[:3] + focused[:3]
    selected = {p: None for p in reserve + order if p in scores}
    keep = set(list(selected)[:POOL])
    return {"pointers": [row(p) for p in primary], "also_check": [row(p) for p in also],
            "pool": [row(p) for p in order if p in keep]}
