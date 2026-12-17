"""Fail when a Curation Bench arm drops more than 1 row below baseline.json, or the decision arm falls under the floor.

  python bench/gate.py <result.json> --arm graph|graph_jev [--baseline bench/baseline.json]
Prints a markdown table (summary only: per-row results name private files and never leave the bucket).
"""

import argparse
import json
import os
import sys

FLOOR_TOP3 = 41  # needed file in the 3 pointers, of 50 grep misses, with the decision pass
TOLERANCE = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--baseline", default=os.path.join(os.path.dirname(__file__), "baseline.json"))
    a = ap.parse_args()
    got = json.load(open(a.result))["summary"]
    allb = json.load(open(a.baseline))
    base = allb.get(a.arm, {})
    ok = True
    print("| group | metric | baseline | now | |\n|---|---|---|---|---|")
    for group, metrics in base.items():
        for m, want in metrics.items():
            now = got[group][m]
            good = now >= want - TOLERANCE
            ok &= good
            print(f"| {group} | {m} | {want} | {now} | {'ok' if good else 'REGRESSION'} |")
    if a.arm in allb.get("floor_arms", []) and got["miss"]["top3"] < FLOOR_TOP3:
        ok = False
        print(f"\nBelow the floor: {got['miss']['top3']} < {FLOOR_TOP3} of 50 misses in the 3 pointers.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
