"""Fail closed on unknown arms, incomplete runs, mismatched modes or below-target scores."""

import argparse
import json
from pathlib import Path

FLOOR_TOP3 = 41
LAUNCH_TOP3 = 47
LAUNCH_POOL = 49
# Without a decision model the hook's 20-file shortlist is ordered by the local graph alone, so the keyless arm's
# floor counts that shortlist. Arms that call a decision model still pick the first three and are gated on them.
SHORTLIST_ARMS = {"graph"}
PROVIDERS = {"graph": {"none"}, "graph_nemotron": {"nemotron"}, "graph_jev": {"papr", "jev"}}
COUNTS = {"miss": 50, "ctrl": 25}


def validate(result, arm, product):
    if arm not in PROVIDERS or result.get("rerank") not in PROVIDERS[arm]:
        raise ValueError("Unknown or mismatched arm")
    if result.get("mode") != ("hook-v1" if product else "historical-writer"):
        raise ValueError("Unexpected input mode")
    rows = result["rows"]
    if len(rows) != 75:
        raise ValueError("Incomplete replay")
    for group, n in COUNTS.items():
        subset = [r for r in rows if r["group"] == group]
        summary = result["summary"][group]
        if len(subset) != n or summary["n"] != n:
            raise ValueError("Unexpected group size")
        if product:
            if {r["number"] for r in subset} != set(range(1, n + 1)):
                raise ValueError("Duplicate or missing rows")
            if any(not 0 <= r["pool_size"] <= 20 or r["top3"] and not r["pool20"] for r in subset):
                raise ValueError("Invalid candidate pool")
        for metric in ("top3", "top1", "harness", "top10") + (("pool20", "local3") if product else ()):
            if any(type(r[metric]) is not bool for r in subset) or summary[metric] != sum(r[metric] for r in subset):
                raise ValueError("Incomplete or inconsistent metric")
    if arm != "graph":
        decision = result.get("decision") or {}
        if not decision.get("calls") or decision.get("fallbacks") != 0:
            raise ValueError("Decision run missing or used fallback")
        if product and decision["calls"] != sum(r["pool_size"] > 1 for r in rows):
            raise ValueError("Incomplete decision run")


def check(result, arm, baselines, *, product=False, launch=False):
    validate(result, arm, product)
    if launch and not product:
        raise ValueError("Launch requires hook inputs")
    got = result["summary"]
    expected = baselines["product"] if product else baselines[arm]
    print("| group | metric | baseline | now | |\n|---|---|---|---|---|")
    ok = True
    for group, metrics in expected.items():
        for m, want in metrics.items():
            now = got[group][m]
            # Preserve historical tolerance. No tolerance on paired hook controls.
            good = now >= want - (0 if product else 1)
            ok &= good
            print(f"| {group} | {m} | {want} | {now} | {'ok' if good else 'REGRESSION'} |")
    if launch:
        metric, floor, where = "top3", LAUNCH_TOP3, "the 3 pointers"
    elif product and arm in SHORTLIST_ARMS:
        metric, floor, where = "pool20", FLOOR_TOP3, "the 20-file shortlist (no decision model)"
    else:
        metric, floor, where = "top3", FLOOR_TOP3, "the 3 pointers"
    if got["miss"][metric] < floor:
        print(f"\nBelow the floor: {got['miss'][metric]} < {floor} of 50 misses in {where}.")
        ok = False
    else:
        print(f"\nFloor: {got['miss'][metric]} ≥ {floor} of 50 misses in {where}.")
    if launch and got["miss"]["pool20"] < LAUNCH_POOL:
        print(f"\nCandidate coverage: {got['miss']['pool20']} < {LAUNCH_POOL} of 50.")
        ok = False
    if product:
        print(f"\nHook handler p50 / p90: {result['hook']['p50_ms']} / {result['hook']['p90_ms']} ms.")
        over = sum(r["ms"] >= 6000 for r in result["rows"])
        if over:
            print(f"\n{over} handler calls reached the 6 s hook budget (process startup not included).")
            if launch:
                ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--arm", choices=PROVIDERS, required=True)
    ap.add_argument("--baseline", type=Path, default=Path(__file__).with_name("baseline.json"))
    ap.add_argument("--product", action="store_true")
    ap.add_argument("--launch", action="store_true", help="Check launch metrics, not independent validation or approval")
    a = ap.parse_args()
    try:
        ok = check(json.loads(a.result.read_text()), a.arm, json.loads(a.baseline.read_text()),
                   product=a.product, launch=a.launch)
    except (ValueError, KeyError, TypeError, OSError):
        print("Invalid or incomplete replay. Verify mode, arm, row counts and decision fallbacks.")
        ok = False
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
