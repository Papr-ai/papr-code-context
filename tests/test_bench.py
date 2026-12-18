import pytest

from bench.pattern import grep_pattern


@pytest.mark.parametrize("text, expected", [
    ("grep -m1 'abc def' . | tail -2", "abc def"),
    ("cd here && grep -A1 -B2 'term'", "term"),
    ("grep -iE 'aa|bb'", "aa|bb"),
    ("grep -n -A 1 'total' target.py", "total"),
    ("grep -o -E 'some.*thing'", "some.*thing"),
    ("/usr/bin/grep -r --include '*.md' -- -x .", "-x"),
    ("grep -n -e '-x' .", "-x"),
    ("grep --regexp='x' file", "x"),
    ("grep -n 42 file", "42"),
    ("grep -n -f foo file", ""),
    ("grep -c '' file", ""),
    ("grep -A2 'unterminated", ""),
    ("grep -n '$(echo hello)' .", "$(echo hello)"),
    ("notgrep -n foo .", ""),
])
def test_shell_patterns(text, expected):
    assert grep_pattern(text) == expected


def replay_result(hits=47, pool=49, controls=13, provider="none"):
    from bench.product import summarize

    rows = []
    for g, n in (("miss", 50), ("ctrl", 25)):
        for i in range(n):
            ok = i < (hits if g == "miss" else controls)
            rows.append({"group": g, "number": i+1, "top3": ok, "top1": ok, "harness": ok,
                         "top10": ok, "ms": 200, "pool_size": 20, "local3": ok,
                         "pool20": i < pool if g == "miss" else True})
    return {"rows": rows, "mode": "hook-v1", "rerank": provider, "summary": summarize(rows),
            "hook": {"p50_ms": 200, "p90_ms": 200}, "decision": {"calls": 75, "fallbacks": 0}}


def scores(data, arm="graph", launch=False):
    import json
    from pathlib import Path

    from bench.gate import check

    base = json.loads((Path(__file__).parents[1] / "bench" / "baseline.json").read_text())
    return check(data, arm, base, product=True, launch=launch)


@pytest.mark.parametrize("provider,arm", [("none", "graph"), ("papr", "graph_jev"), ("nemotron", "graph_nemotron")])
def test_gate_boundaries(provider, arm):
    if arm == "graph":
        # Keyless: the floor counts the 20-file shortlist, not the first three.
        assert not scores(replay_result(hits=33, pool=40, provider=provider), arm)
        assert scores(replay_result(hits=33, pool=41, provider=provider), arm)
    else:
        assert not scores(replay_result(hits=40, provider=provider), arm)
        assert scores(replay_result(hits=41, provider=provider), arm)
    assert not scores(replay_result(hits=46, provider=provider), arm, launch=True)
    assert not scores(replay_result(pool=48, provider=provider), arm, launch=True)
    assert not scores(replay_result(controls=7, provider=provider), arm, launch=True)
    assert scores(replay_result(provider=provider), arm, launch=True)


def test_gate_fails_closed():
    for field, value in [("mode", "historical-writer"), ("rerank", "nemotron"), ("rows", [])]:
        with pytest.raises(ValueError):
            scores({**replay_result(), field: value})
    data = replay_result(provider="papr")
    data["decision"]["fallbacks"] = 1
    with pytest.raises(ValueError):
        scores(data, "graph_jev")
    data = replay_result()
    data["rows"][0]["ms"] = 6000
    assert not scores(data, launch=True)
    data["summary"]["miss"]["top3"] = 50
    with pytest.raises(ValueError):
        scores(data)
