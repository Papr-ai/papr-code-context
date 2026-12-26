"""Product invariants, independent of private rows and model downloads."""

import os

import pytest

from papr_code_context.decisions import QUESTION, Decisions
from papr_code_context.evidence import prepare
from papr_code_context.graph import Definition, Graph
from papr_code_context.hook import handle
from papr_code_context.index import allowed, embedding_query, source
from papr_code_context.rank import rank


def paths(rows):
    return [r["path"] for r in rows]


def hits(files):
    return [{"path": p, "score": 1 / (i + 1)} for i, p in enumerate(files)]


@pytest.mark.parametrize("name", ["docs/manual.md", "app/(landing)/page.tsx", "(a)/(b)/index.tsx"])
def test_paths(name):
    assert allowed(name)


@pytest.mark.parametrize("name", ["(dist)/page.tsx", "(secrets)/page.tsx", "(.cache)/a.md", "docs/../a.md",
                                  "docs/auth_tokens.md", "a/(a)/.hidden.md", "x/$(expr)/a.ts", "a()b.md",
                                  "docs/file.md\n", "foo/secret.md", "dist/a.md", "(a/b)/code.ts", "/a.md"])
def test_blocked_paths(name):
    assert not allowed(name)


def test_md_links_and_contents(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("tracked")
    (tmp_path / "copy.md").symlink_to(md)
    (tmp_path / "(group)").symlink_to(tmp_path, target_is_directory=True)
    assert source(tmp_path, "copy.md") is None
    assert source(tmp_path, "(group)/notes.md") is None
    for data in [b"\x00", b"x" * 262145, b"-----BEGIN " + b"PRIVATE KEY-----"]:
        md.write_bytes(data)
        assert source(tmp_path, "notes.md") is None
    md.write_text("ok")
    os.link(md, tmp_path / "other.md")
    assert source(tmp_path, "notes.md") is None


def test_request_intent_and_backfill():
    files = {**{f"tests/test_{i}.py": "def test_charge(): pass" for i in range(12)},
             **{f"lib/f{i}.py": "# charge" for i in range(42)}, "docs/guide.md": "# billing"}
    dense = hits(files)
    graph = Graph(files)
    result = rank(files, dense, query="charge", graph=graph, grep_hits=["./lib/f0.py"], exclude={"lib/f1.py"})
    pool = paths(result["pool"])
    assert len(pool) == len(set(pool)) == 20
    assert all(p.startswith("lib/") for p in pool)
    assert not {"lib/f0.py", "lib/f1.py"}.intersection(pool)
    assert set(paths(result["pointers"] + result["also_check"])) <= set(pool)
    for ref in ["tests/test_7.py", "docs/guide.md", "lib/f40.py"]:
        out = rank(files, dense, query="charge", request=f"edit {ref}", graph=graph)
        assert ref in paths(out["pointers"])
    assert paths(rank(files, dense, query="test charge", graph=graph)["pointers"])[0].startswith("tests/")


def test_stale_imports_cannot_surface():
    files = {"src/a.ts": "import {charge} from './b'", "src/b.ts": "export function charge() {}"}
    graph = Graph(files)
    del files["src/b.ts"]
    out = rank(files, hits(files), graph=graph, query="charge", pattern="charge")
    assert all("src/b.ts" not in paths(group) for group in out.values())


def test_short_pattern_and_no_request(tmp_path):
    class Probe:
        root = tmp_path.resolve()
        calls = []

        def search(self, query, **kw):
            self.calls.append((query, kw["request"]))
            return {"files": []}

    probe = Probe()
    e = {"cwd": str(tmp_path), "session_id": "x", "hook_event_name": "PostToolUse", "tool_name": "Grep",
         "tool_input": {"pattern": "ab"}, "tool_response": {"numFiles": 0}}
    assert not handle(e, probe, request="    ")
    assert not handle(e, probe, request="secret msg", use_request=False)
    assert not probe.calls
    handle(e, probe, request="edit invoice")
    assert probe.calls == [("edit invoice", "edit invoice")]
    assert embedding_query(*probe.calls[0]) == "edit invoice"
    handle({**e, "tool_input": {"pattern": "invoice"}}, probe, request="secret msg", use_request=False)
    assert probe.calls[-1] == ("invoice", "")


def test_bounded_untrusted_evidence():
    d = Definition("a.py", 2, 4, "needle")
    p = [{"path": d.path, "def": d, "why": ["linked to unrelated.py", "arbitrary text"]}]
    text = "not in definition\n" + "x" * 1800 + "\nneedle\n" + "x" * 900
    rows = prepare(p, {d.path: text}, {d.path: (1, 1)}, ["needle"])
    evidence = rows[0]["snippet"]
    assert "needle" in evidence and "import link" in evidence and len(evidence) <= 900
    assert "unrelated.py" not in evidence and "arbitrary text" not in evidence
    assert "untrusted" in QUESTION and "not a test" not in QUESTION
    d = Decisions(provider="nemotron", consent=True, snippets=False)
    assert d.payload("query", rows)["state"]["candidates"] == {"c0": "a.py"}


@pytest.mark.parametrize("provider", ["jev", "papr"])
def test_remote_credentials_never_sent(provider, monkeypatch):
    called = []
    d = Decisions(provider=provider, consent=True, key="mock")

    async def capture(payload):
        called.append(payload["state"])
        return {"c0": {"noul": 0.8}, "c1": {"noul": 0.2}}

    monkeypatch.setattr(d, "_scores", capture)
    secret = "bearer " + "a" * 36
    pool = [{"path": "candidate.md", "snippet": secret}, {"path": "other.py", "snippet": "foo"}]
    for args in [dict(query=secret), dict(query="q", command=secret), dict(query="q", request=secret)]:
        assert d.scores(hits=pool, **args) is None
    assert not called
    assert d.scores("q", pool) == [0.8, 0.2]
    assert called[0]["candidates"] == {"c0": "candidate.md", "c1": "other.py\nfoo"}
    texts = {"candidate.md": "foo\n" + secret, "other.py": "foo"}
    prepared = prepare(pool, texts, {"candidate.md": (1, 1)}, ["foo"], hosted=True)
    assert prepared[0]["snippet"] == "" and prepared[1]["snippet"] == "foo"
