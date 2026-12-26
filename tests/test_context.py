import asyncio
import subprocess

import pytest

from papr_code_context import Decisions, Index
from papr_code_context.hook import handle, missed
from papr_code_context.index import chunks


class Encoder:
    identity = "test"
    dim = 2

    def ids(self, text):
        return text.split()

    def embed(self, text, *, query=False):
        return [1, 0] if "invoice" in text else [0, 1]


@pytest.fixture
def ctx(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True)

    git("init", "-q")
    (root / "bill.py").write_text("invoice = 1")
    (root / "time.ts").write_text("const day=1")
    (root / "ignore.py").write_text("invoice")
    git("add", ".")
    (root / "secrets.py").write_text("invoice")
    (root / "link.py").symlink_to(root / "bill.py")
    (root / "x.py").write_text("invoice")
    (root / ".gitignore").write_text("ignore.py\nx.py\n")
    git("add", ".")
    (root / "new.py").write_text("invoice")
    return Index(root, Encoder(), cache=tmp_path / "cache")


def test_permission_and_filters(ctx):
    with pytest.raises(PermissionError):
        ctx.refresh()
    with pytest.raises(PermissionError):
        ctx.search("invoice")
    assert ctx.refresh(consent=True)["indexed"] == 2
    assert [x["path"] for x in ctx.search("invoice")["files"]] == ["bill.py", "time.ts"]
    assert b"invoice = 1" not in ctx.path.read_bytes()
    ctx.forget()
    with pytest.raises(PermissionError):
        ctx.search("invoice")


def test_stale_changes_and_removed(ctx):
    ctx.refresh(consent=True)
    assert ctx.refresh(consent=True)["changed"] == 0
    ctx.remember("s", ["bill.py"])
    (ctx.root / "bill.py").write_text("invoice=2")
    (ctx.root / "time.ts").unlink()
    assert not ctx.search("invoice")["files"]
    assert ctx.refresh(consent=True) == {"indexed": 1, "changed": 1, "removed": 1}
    assert ctx.search("invoice", session="s")["files"][0]["path"] == "bill.py"
    (ctx.root / "bill.py").unlink()
    (ctx.root / "bill.py").symlink_to(ctx.root / "new.py")
    assert not ctx.search("invoice")["files"]


def test_space_isolation(ctx):
    ctx.refresh(consent=True)
    other = Encoder()
    other.identity = "test_4b"
    other.dim = 2560
    with pytest.raises(PermissionError):
        Index(ctx.root, other, cache=ctx.path.parent).search("invoice")


def test_windowing():
    items = list(chunks("a.py", "invoice\n" * 1200, Encoder()))
    assert items[0][0] == 1 and items[1][0] < items[0][1] and items[-1][1] == 1200


@pytest.mark.parametrize(
    "answer",
    [
        {},
        "garbage",
        {"error": True, "numFiles": 0},
        {"numFiles": 1},
        {"filenames": ["a.py"], "numFiles": 0},
        None,
        {"numLines": 0, "numMatches": 1},
    ],
)
def test_silent(answer):
    assert not missed(answer)


def test_hook(ctx):
    ctx.refresh(consent=True)
    e = {
        "session_id": "a",
        "hook_event_name": "PostToolUse",
        "cwd": str(ctx.root),
        "tool_name": "Grep",
        "tool_input": {"pattern": r"find\b|invoice"},
        "tool_response": {"numFiles": 0, "filenames": []},
    }
    assert not handle({**e, "cwd": "/"}, ctx)
    assert not handle({**e, "tool_input": {"pattern": "invoice", "glob": "*.js"}}, ctx)
    assert "bill.py" in handle(e, ctx)["hookSpecificOutput"]["additionalContext"]
    assert not handle(e, ctx)
    handle(
        {**e, "session_id": "b", "tool_name": "Read", "tool_input": {"file_path": "bill.py"}}, ctx
    )
    # No fixed cutoff: the order is the signal. A file the agent already read is never repeated.
    out = handle({**e, "session_id": "b"}, ctx)["hookSpecificOutput"]["additionalContext"]
    assert "bill.py" not in out and "time.ts" in out
    # Scoped searches and unknown responses stay silent; repo-wide hits also get pointers unless fire="miss".
    hit = {**e, "session_id": "c", "tool_response": {"numFiles": 1, "filenames": ["time.ts"]}}
    assert not handle(hit, ctx, fire="miss")
    assert "bill.py" in handle(hit, ctx)["hookSpecificOutput"]["additionalContext"]
    assert not handle({**e, "session_id": "d", "tool_response": {"error": "x"}}, ctx)


@pytest.mark.parametrize("provider", ["jev", "nemotron"])
def test_opt_in(ctx, provider, monkeypatch):
    with pytest.raises(PermissionError):
        Decisions(provider=provider)
    d = Decisions(provider=provider, consent=True, key="dummy" if provider == "jev" else None)
    if provider == "nemotron":
        assert d.url.startswith("http://127.0.0.1:") and not d.headers
    ctx.refresh(consent=True)

    async def score(payload):
        assert [v.split("\n")[0] for v in payload["state"]["candidates"].values()] == ["bill.py", "time.ts"]
        assert len(payload["questions"]) == 2
        return {"c0": {"noul": 0.1}, "c1": {"noul": 0.9}}

    monkeypatch.setattr(d, "_scores", score)
    assert ctx.search("invoice", ranker=d)["files"][0]["path"] == "time.ts"

    async def malformed(payload):
        return {"c0": {"noul": float("nan")}, "c1": {"noul": 0.9}}

    monkeypatch.setattr(d, "_scores", malformed)
    assert ctx.search("invoice", ranker=d)["ranking"] == "local:fallback"


@pytest.mark.parametrize("port", ["8000", 0, 65536, True])
def test_loopback_only(port):
    with pytest.raises(ValueError):
        Decisions(provider="nemotron", consent=True, port=port)


def test_timeout(ctx, monkeypatch):
    ctx.refresh(consent=True)
    d = Decisions(provider="nemotron", consent=True)

    async def slow(payload):
        await asyncio.sleep(5)

    monkeypatch.setattr(d, "_scores", slow)
    assert ctx.search("invoice", ranker=d)["ranking"] == "local:fallback"


def test_restricted_subfolder(ctx):
    d = ctx.root / "src"
    d.mkdir()
    with pytest.raises(ValueError):
        Index(d, Encoder())


def test_http_decision_wire_contract():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                    self.headers.get("Authorization"),
                )
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"answers":{"c0":{"noul":0.05},"c1":{"noul":0.8}}}')

    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        srv.timeout = 3
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()
        ranked, provider = Decisions(
            provider="nemotron", consent=True, port=srv.server_port
        ).order("which file?", [{"path": "a.py"}, {"path": "b.py"}])
        t.join(4)
        assert provider == "nemotron" and ranked[0]["path"] == "b.py"
        assert (
            calls[0][0] == "/v1/systemone"
            and calls[0][1]["questions"]["c0"]["type"] == "noul"
            and calls[0][2] is None
        )


def test_replaced_worktree(ctx):
    ctx.refresh(consent=True)
    ctx.root.rename(ctx.root.parent / "moved")
    ctx.root.mkdir()
    with pytest.raises(PermissionError):
        ctx.search("invoice")


def test_no_implicit_remote(monkeypatch, tmp_path):
    from papr_code_context import client
    from papr_code_context import decisions as dmod

    # "auto" never picks a hosted service, even when keys are in the environment.
    monkeypatch.setenv("TYPESAFE_API_KEY", "irrelevant")
    monkeypatch.setenv("PAPR_API_KEY", "irrelevant")
    monkeypatch.setattr(client, "find_nemotron", lambda: None)
    assert client.decisions({}) is None
    assert client.decisions({"rerank": {"provider": "auto"}}) is None  # no recorded consent
    assert client.decisions({"rerank": {"provider": "auto", "consent": True}}) is None
    monkeypatch.setattr(client, "find_nemotron", lambda: 8080)
    assert client.decisions({"rerank": {"provider": "auto", "consent": True}}) is None  # graph order by default
    d = client.decisions({"rerank": {"provider": "nemotron", "consent": True}})
    assert d.provider == "nemotron" and d.url == "http://127.0.0.1:8080/v1/systemone" and not d.headers
    assert d.layout == "throughput" and d.timeout == 3.0
    # Jev only when chosen, and only with the user's own key.
    assert client.decisions({"rerank": {"provider": "jev", "consent": True}}).provider == "jev"
    monkeypatch.delenv("TYPESAFE_API_KEY")
    assert client.decisions({"rerank": {"provider": "jev", "consent": True}}) is None
    with pytest.raises(ValueError):
        Decisions(provider="nemotron", consent=True, snippets="false")
    with pytest.raises(ValueError):
        Decisions(provider="nemotron", consent=True, layout="fast")
    p = Decisions(provider="nemotron", consent=True, layout="throughput").payload("q", [{"path": "a"}])
    assert p["read_kwargs"] == {"decision_attention_layout": "state_sees_no_questions"}
    assert Decisions(provider="nemotron", consent=True, layout="accuracy").payload("q", [{"path": "a"}])[
        "read_kwargs"] == {"decision_attention_layout": "state_sees_own_question"}
    # Probe: nothing listening -> None, and the answer is cached (no second probe).
    calls = []
    monkeypatch.setattr(dmod, "_get", lambda *a: calls.append(a) or (_ for _ in ()).throw(OSError()))
    assert dmod.find_nemotron(cache=tmp_path) is None and len(calls) == 2
    assert dmod.find_nemotron(cache=tmp_path) is None and len(calls) == 2


def test_probe_only_trusts_a_decision_model(monkeypatch, tmp_path):
    import json

    from papr_code_context import decisions as dmod

    other = json.dumps({"data": [{"id": "llama-3-chat"}]}).encode()
    nemo = json.dumps({"data": [{"id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"}]}).encode()
    monkeypatch.setattr(dmod, "_get", lambda port, *a: (True, other if port == 8080 else nemo))
    assert dmod.find_nemotron(cache=tmp_path) == 8000
    assert oct((tmp_path / "nemotron.json").stat().st_mode & 0o777) == "0o600"


def test_key_filter_does_not_skip_its_own_source(tmp_path):
    from pathlib import Path

    from papr_code_context import index

    path = tmp_path / "source.py"
    path.write_text(Path(index.__file__).read_text())
    assert index.source(tmp_path, "source.py")
    for header in [
        "PRIVATE KEY",
        "EC PRIVATE KEY",
        "OPENSSH PRIVATE KEY",
        "ENCRYPTED PRIVATE KEY",
        "RSA PRIVATE KEY",
    ]:
        path.write_text("-----BEGIN " + header + "-----\nfixture only\n")
        assert index.source(tmp_path, "source.py") is None


def test_seen_not_sent_again(ctx):
    ctx.refresh(consent=True)
    ctx.remember("round", ["bill.py"])

    class Reject:
        def order(self, *args, **kwargs):
            raise AssertionError("no decision needed for a single fresh file")

    assert [h["path"] for h in ctx.search("invoice", session="round", ranker=Reject())["files"]] == ["time.ts"]
