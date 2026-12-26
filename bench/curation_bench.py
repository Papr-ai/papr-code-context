"""Historical writer-query diagnostic only. For the release check run bench/product.py.

  python bench/curation_bench.py <dataDir> <vecDir> <out.json> [--rerank none|jev|papr|nemotron] [--no-tree-sitter]
                                 [--query writer|pattern]

The dataset holds private source and lives in a private bucket; this script only reads it. Vectors are
papr-embed-code-1-0.6b INT8 chunk vectors (desktop chunker) and query vectors from the same model.
Per group (50 grep misses, 25 controls):
  top10    gold in the semantic top 10
  harness  gold in top 10 + 3 pointers + 2 also-check
  top3     gold in the 3 pointers the agent reads first; top1 = first pointer
"""

import argparse
import gzip
import json
import os
import re
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from papr_code_context.decisions import Decisions  # noqa: E402
from papr_code_context.evidence import prepare  # noqa: E402
from papr_code_context.graph import Graph  # noqa: E402
from papr_code_context.rank import DEPTH, Lexicon, rank, toks  # noqa: E402

if __package__:
    from .pattern import grep_pattern
else:
    from pattern import grep_pattern

TEXT = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py", ".go", ".md", ".html", ".css", ".json", ".sql", ".sh")
SKIP = {"node_modules", "dist", "venv", ".venv", "__pycache__", "build", ".versions", ".git", "data"}


def corpus_ok(p, text):
    segs = p.split("/")
    if any(s.startswith(".") or s in SKIP for s in segs):
        return False
    if not segs[-1].endswith(TEXT) or re.search(r"lock|\.min\.", segs[-1]):
        return False
    return len(text.encode()) <= 400_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("vecs")
    ap.add_argument("out")
    ap.add_argument("--rerank", default="none")
    ap.add_argument("--no-tree-sitter", action="store_true")
    ap.add_argument("--query", default="writer")
    ap.add_argument("--port", type=int, default=8000, help="Nemotron server port (127.0.0.1)")
    ap.add_argument("--layout", default=None, help="Nemotron attention layout: accuracy or throughput")
    ap.add_argument("--timeout", type=float, default=1.5, help="decision budget in seconds (product: 1.5)")
    ap.add_argument("--allow-remote", action="store_true")
    a = ap.parse_args()
    if a.rerank in ("papr", "jev") and not a.allow_remote:
        ap.error("Remote decisions require --allow-remote on an approved corpus")
    os.umask(0o077)
    S = json.load(open(os.path.join(a.data, "set.json")))
    snaps = json.load(open(os.path.join(a.data, "snapshots.json")))
    Q = json.load(open(os.path.join(a.data, "queries.json")))
    blobs = {}
    with gzip.open(os.path.join(a.data, "blobs.jsonl.gz"), "rt") as f:
        for line in f:
            b = json.loads(line)
            blobs[b["blob"]] = b["text"]
    keys = json.load(open(os.path.join(a.vecs, "chunks.json")))
    V = np.load(os.path.join(a.vecs, "chunks.npy"), mmap_mode="r")  # f16, ~90 MB, read lazily
    qbase = "queries" if a.query == "writer" else "queries_pattern"
    qids = json.load(open(os.path.join(a.vecs, qbase + ".json")))
    QV = np.load(os.path.join(a.vecs, qbase + ".npy")).astype(np.float32)
    rows_of = {}
    for i, (b, *_rest) in enumerate(keys):
        rows_of.setdefault(b, []).append(i)
    ranker = None
    if a.rerank != "none":
        if a.rerank == "nemotron":
            ranker = Decisions(provider="nemotron", consent=True, port=a.port, layout=a.layout, timeout=a.timeout)
        else:
            key = {"jev": os.environ.get("TYPESAFE_API_KEY"), "papr": os.environ.get("PAPR_API_KEY")}.get(a.rerank)
            ranker = Decisions(provider=a.rerank, consent=True, key=key, timeout=a.timeout)
    out, ms, fallbacks, t0 = [], [], 0, time.time()
    for g in ("miss", "ctrl"):
        for r in S[g]:
            files = snaps[r["iid"]]["files"]
            q = QV[qids.index(r["iid"])]
            best = {}
            for _, b in files:
                if b in best or b not in rows_of:
                    continue
                rs = rows_of[b]
                s = np.asarray(V[rs], dtype=np.float32) @ q
                j = int(np.argmax(s))
                best[b] = (float(s[j]), rs[j])
            hits = sorted(
                ({"path": p, "score": best[b][0], "lines": (keys[best[b][1]][2], keys[best[b][1]][3])}
                 for p, b in files if b in best),
                key=lambda h: (-h["score"], h["path"]),
            )[:DEPTH]
            corpus = {p: blobs.get(b, "") for p, b in files if corpus_ok(p, blobs.get(b, ""))}
            pattern = grep_pattern(r["cmd"])
            qq = Q[r["iid"]]
            query = " ".join(qq["queries"] + qq["symbols"]) if a.query == "writer" else pattern
            if hits:
                res = rank(corpus, hits, query=query, command=r["cmd"], pattern=pattern,
                           request=r.get("user_request") or "", graph=Graph(corpus, use_tree_sitter=not a.no_tree_sitter), lexicon=Lexicon(corpus))
            else:
                res = {"pointers": [], "also_check": [], "pool": []}
            pointers = res["pointers"]
            if ranker and len(res["pool"]) >= 2:
                lines = {h["path"]: h["lines"] for h in hits}
                cands = prepare(res["pool"], corpus, lines, toks(query), hosted=a.rerank != "nemotron")
                t = time.time()
                ordered, status = ranker.order(query if query == pattern else f"{query} | {pattern}", cands,
                                               request=r.get("user_request") or "", command=r["cmd"])
                ms.append((time.time() - t) * 1000)
                if status == "local:fallback":
                    fallbacks += 1
                else:
                    pointers = ordered[:3]
            gold = set(r["gold_in_corpus"])
            top10 = [h["path"] for h in hits[:10]]
            ptr = [h["path"] for h in pointers]
            also = [h["path"] for h in res["also_check"]]
            has = lambda ps: any(p in gold for p in ps)  # noqa: E731
            out.append({"group": g, "iid": r["iid"], "top10": has(top10), "harness": has(top10 + ptr + also),
                        "shown": has(top10[:8] + ptr + also), "top3": has(ptr),
                        "top1": bool(ptr) and ptr[0] in gold, "pointers": ptr, "also": also})
    summary = {g: {"n": sum(o["group"] == g for o in out),
                   **{k: sum(o["group"] == g and o[k] for o in out)
                      for k in ("top10", "harness", "shown", "top3", "top1")}} for g in ("miss", "ctrl")}
    jev = None
    if ms:
        s = sorted(ms)
        jev = {"calls": len(s), "fallbacks": fallbacks, "p50": round(statistics.median(s)),
               "p90": round(s[int(len(s) * 0.9)])}
    meta = {"mode": "historical-" + a.query, "summary": summary, "rerank": a.rerank, "layout": a.layout, "timeout": a.timeout, "tree_sitter": not a.no_tree_sitter, "decision": jev,
            "seconds": round(time.time() - t0)}
    json.dump({**meta, "rows": out}, open(a.out, "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
