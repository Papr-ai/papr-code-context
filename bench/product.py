"""Replay historical searches as repo-wide Grep events against an installed wheel.

The v1 corpus only records shell text and snapshots, not native hook events. Never run
shell text. Single-root snapshots and multi-root composites are reported separately.
Only document vectors are cached: v1 keys these by blob, so an aliased file can have
another path in its embedding header. This is not a substitute for a fresh-worktree smoke.
"""

import argparse
import gzip
import hashlib
import json
import os
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from papr_code_context import index
from papr_code_context.decisions import Decisions
from papr_code_context.hook import handle
from papr_code_context.models import HASHES, WEIGHT, Local, verify_small

if __package__:
    from .pattern import grep_pattern
else:
    from pattern import grep_pattern


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Snapshot(index.Index):
    """Only replace embedding the snapshot's document chunks, not the production query path."""

    def _chunk_vectors(self, name, text, found):
        records = self.chunks_by_blob.get(self.blobs[name])
        if not records:
            raise ValueError("Missing document vectors; rebuild the cache")
        for lo, hi, i in records:
            yield lo, hi, self.vectors[i]

    def search(self, *args, **kwargs):
        # Observe the actual pre-decision pool without changing ranking or the public API.
        original = index.rank

        def observe(files, hits, **options):
            result = original(files, hits, **options)
            self.top10 = [h["path"] for h in hits[:10]]
            self.pool = [h["path"] for h in result["pool"]]
            self.local = [h["path"] for h in result["pointers"]]
            return result

        with patch.object(index, "rank", observe):
            self.output = super().search(*args, **kwargs)
        return self.output


def load_vectors(folder):
    meta = read(folder / "meta.json")
    if meta["weights_sha256"] != HASHES[WEIGHT]:
        raise ValueError("Unexpected document model")
    keys = read(folder / "chunks.json")
    vectors = np.load(folder / "chunks.npy", mmap_mode="r", allow_pickle=False)
    if vectors.shape != (len(keys), Local.dim) or len(keys) != meta["chunks"]:
        raise ValueError("Incomplete document cache")
    ids = defaultdict(list)
    for i, (blob, ordinal, lo, hi) in enumerate(keys):
        if ordinal != len(ids[blob]) or not 1 <= lo <= hi:
            raise ValueError("Invalid chunk order or span")
        ids[blob].append((lo, hi, i))
    return ids, vectors


def restore(tmp, snapshot, texts, model, cache):
    # Use a disposable, owner-only Git worktree. Never materialize .git files, hooks,
    # symlinks or input-provided absolute paths. Nothing in the snapshot is executed.
    root = tmp / "tree"
    root.mkdir(mode=0o700)
    index.git(root, "init", "-q", "--template=")
    names = {}
    for name, blob in snapshot:
        if not index.allowed(name):
            continue
        path = root / name
        if not path.is_relative_to(root) or ".." in path.parts:
            raise ValueError("Unsafe fixture path")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(texts[blob].encode())
        if not index.source(root, name):
            path.unlink()
            continue
        names[name] = blob
    index.git(root, "-c", "core.hooksPath=/dev/null", "add", "-f", "--", ".")
    db = Snapshot(root, model, cache=tmp / "private")
    db.chunks_by_blob, db.vectors = cache
    db.blobs = names
    if db.refresh(consent=True)["indexed"] != len(names):
        raise ValueError("Snapshot file count changed")
    return db


class Timed:
    def __init__(self, provider):
        self.delegate = provider
        self.provider = provider.provider
        self.ms = []
        self.fallbacks = 0
        self.pools = hashlib.sha256()

    def order(self, *args, **kwargs):
        self.pools.update(json.dumps([h["path"] for h in args[1]]).encode())
        t = time.monotonic()
        ordered, status = self.delegate.order(*args, **kwargs)
        self.ms.append((time.monotonic() - t) * 1000)
        self.fallbacks += int(status == "local:fallback")
        return ordered, status


def replay(db, record, ranker, session):
    pattern = grep_pattern(record["cmd"])
    event = {"hook_event_name": "PostToolUse", "tool_name": "Grep", "cwd": str(db.root),
             "session_id": session, "tool_input": {"pattern": pattern},
             "tool_response": {"content": record.get("grep_output") or "", "numFiles": 0}}
    db.output = {"files": [], "also_check": []}
    db.pool, db.local, db.top10 = [], [], []
    t = time.monotonic()
    response = handle(event, db, request=(record.get("user_request") or "")[:1200], ranker=ranker)
    elapsed = round((time.monotonic() - t) * 1000)
    primary = [h["path"] for h in db.output["files"]]
    also = [h["path"] for h in db.output["also_check"]]
    if (len(primary) > 3 or len(also) > 2 or len(set(primary + also)) != len(primary + also)
            or not set(primary) <= set(db.pool) or len(db.pool) > 20 or len(set(db.pool)) != len(db.pool)
            or bool(response) != bool(primary + also)):
        raise ValueError("Invalid hook output")
    # Labels are consulted only after the hook returns. Never count grep hits or extras as primary.
    gold = set(record["gold_in_corpus"])

    def hit(paths):
        return bool(gold.intersection(paths))

    return {"single": len(record["roots"]) == 1, "ms": elapsed, "top3": hit(primary),
            "top1": hit(primary[:1]), "pool20": hit(db.pool), "pool_size": len(db.pool),
            "local3": hit(db.local), "top10": hit(db.top10), "harness": hit(db.top10 + primary + also),
            "over_budget": elapsed >= 6000}


def latency(values):
    if not values:
        return {}
    return {"p50_ms": round(statistics.median(values)), "p90_ms": round(sorted(values)[int(len(values) * .9)])}


def summarize(rows):
    result = {}
    for group in ("miss", "ctrl"):
        items = [r for r in rows if r["group"] == group]
        result[group] = {"n": len(items), **{m: sum(r[m] for r in items)
                         for m in ("top3", "top1", "pool20", "local3", "harness", "top10")}}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "vecs", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--model-dir", type=Path, default=os.environ.get("PAPR_MODEL_DIR"))
    ap.add_argument("--rerank", choices=["none", "nemotron", "papr", "jev"], default="none")
    ap.add_argument("--allow-remote", action="store_true", help="Approve query, request, paths and source snippets")
    a = ap.parse_args()
    if not a.model_dir:
        ap.error("Supply the pinned snapshot via --model-dir or PAPR_MODEL_DIR")
    ranker = None
    if a.rerank in ("papr", "jev"):
        if not a.allow_remote:
            ap.error("Remote decisions require --allow-remote on an approved corpus")
        key = os.environ["PAPR_API_KEY" if a.rerank == "papr" else "TYPESAFE_API_KEY"]
        ranker = Timed(Decisions(provider=a.rerank, consent=True, key=key))
    elif a.rerank == "nemotron":
        ranker = Timed(Decisions(provider="nemotron", consent=True))
    os.umask(0o077)
    verify_small(a.model_dir)
    model = Local(a.model_dir)
    cache = load_vectors(a.vecs)
    cases = read(a.data / "set.json")
    snapshots = read(a.data / "snapshots.json")
    texts = {}
    with gzip.open(a.data / "blobs.jsonl.gz", "rt") as source:
        for line in source:
            item = json.loads(line)
            texts[item["blob"]] = item["text"]
    all_ids = [r["iid"] for g in ("miss", "ctrl") for r in cases[g]]
    if len(set(all_ids)) != len(all_ids) or (len(cases["miss"]), len(cases["ctrl"])) != (50, 25):
        raise ValueError("Expected 50 misses and 25 controls, all unique")
    groups = defaultdict(list)
    for g in ("miss", "ctrl"):
        for i, r in enumerate(cases[g]):
            files = tuple(sorted(map(tuple, snapshots[r["iid"]]["files"])))
            groups[files].append((g, i, r))
    rows = []
    for files, batch in groups.items():
        with tempfile.TemporaryDirectory() as tmp:
            db = restore(Path(tmp).resolve(), files, texts, model, cache)
            for g, i, r in batch:
                result = replay(db, r, ranker, f"replay-{g}-{i}")
                rows.append({"group": g, "number": i + 1, **result})
        print(f"Replayed {len(rows)} rows", flush=True)
    meta = {"mode": "hook-v1", "rerank": a.rerank, "summary": summarize(rows),
            "single": summarize([r for r in rows if r["single"]]),
            "multi": summarize([r for r in rows if not r["single"]]),
            "hook": latency([r["ms"] for r in rows]),
            "decision": {"calls": len(ranker.ms), "fallbacks": ranker.fallbacks,
                         **latency(ranker.ms)} if ranker else None}
    with a.out.open("x") as out:
        json.dump({**meta, "rows": rows, "order_digest": ranker.pools.hexdigest() if ranker else None}, out)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
