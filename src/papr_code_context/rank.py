"""Pointers for one search: papr-embed hits + code graph (v1.1) + "also check" sources (v2) + a decision pass (v2.1).

Same algorithm and weights as Papr Work's codeSearchV2.ts / codeCandidates.ts, measured on Curation Bench
(50 real grep misses + 25 controls). The sources only ADD files papr-embed could not reach; they never remove one.

  pointers   papr-embed's top 10 re-ranked by the graph, top 3 (formula); or a decision model's top 3 of the pool
  also_check up to 2 files from: exact words (BM25), files the command names and what they load, files next to
             them, definitions + callers of searched symbols, SQL table users, doc -> code mentions (weighted RRF)
  pool       up to 20 candidates for the decision model: semantic order, then the formula's picks
"""

import math
import posixpath
import re
from collections import Counter

from .graph import SKIP, Graph, fuse, symbols

MAX_POINTERS, MAX_ALSO, FORMULA_HITS, POOL = 3, 2, 10, 20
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
CMD_FILE = re.compile(r"[\w./@-]+\.(?:py|ts|tsx|js|jsx|mjs|json|md|html|css|sql|sh|go)\b")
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
        return [p for _, p in sorted(scored, key=lambda x: -x[0])[:k]]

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


def candidates(lex, reached, command, query, syms, defs):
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

    add(lex.bm25(f"{query} {' '.join(syms)}"), "bm25", 20)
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
    for w in qt:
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


def rank(files, hits, *, query, command="", pattern="", grep_hits=(), graph=None, lexicon=None):
    """files: {path: text}; hits: [{"path", "score"}] best first (up to 20). Returns pointers, also_check, pool."""
    known = set(files)

    def dense_of(hs):
        m = {}
        for h in hs:
            if h["path"] in known:
                m[h["path"]] = max(m.get(h["path"], -math.inf), h["score"])
        return m

    dense, dense_all = dense_of(hits[:FORMULA_HITS]), dense_of(hits)
    graph = graph or Graph(files)
    src = {p: t for p, t in files.items() if not SKIP.search(p) and not p.startswith("workspace/")}
    lexicon = lexicon or Lexicon(files)
    syms = list(dict.fromkeys(symbols(f"{pattern} {query}") + symbols(command)))
    if re.fullmatch(r"[A-Za-z_$][\w$]{3,}", pattern or ""):
        syms.insert(0, pattern)
    defs = {k: [d for d in v if d.path in src] for k, v in graph.defs.items()}
    v11 = fuse(dense, defs, graph.links, syms, 20) if dense else []
    grep_hits = list(grep_hits)

    def already(p):
        return any(g == p or g.endswith("/" + p) or p.endswith("/" + g) for g in grep_hits)

    pointers = [h for h in v11 if not already(h["path"])][:MAX_POINTERS]
    reached = list(dict.fromkeys([*dense, *(h["path"] for h in v11)]))
    also = [
        {"path": p, "why": [LABEL[s] for s in srcs if s in LABEL], "def": None}
        for p, srcs in fuse_ranked([], candidates(lexicon, reached, command, f"{pattern} {query}", syms, defs), 40)
        if p not in reached and not already(p) and not SKIP.search(p)
        and (not p.startswith("workspace/") or "entity" in srcs)
    ][:MAX_ALSO]
    by = {h["path"]: h for h in v11}
    pool, seen = [], set()

    def add(h):
        if h["path"] in seen or already(h["path"]) or SKIP.search(h["path"]):
            return
        seen.add(h["path"])
        pool.append(h)

    formula = pointers + also
    for p in sorted(dense_all, key=lambda p: -dense_all[p])[: POOL - len(formula)]:
        add(by.get(p) or {"path": p, "why": ["semantic match"], "def": None})
    for h in formula:
        add(h)
    return {"pointers": pointers, "also_check": also, "pool": pool[:POOL]}


def snippet(text, lines=None, chars=900):
    if not lines:
        return text[:chars]
    return "\n".join(text.split("\n")[max(0, lines[0] - 1): lines[1]])[:chars]
