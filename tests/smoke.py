"""Opt-in, real model and real MCP transport; never downloads. Use installed wheel."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from papr_code_context import configured, setup


async def mcp_check():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-m", "papr_code_context.server"],
        env={k: os.environ[k] for k in ["HOME", "PAPR_CONTEXT_CONFIG", "HF_HUB_OFFLINE"]},
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        assert [t.name for t in (await session.list_tools()).tools] == ["code_search"]
        for i in range(2):
            out = await session.call_tool(
                "code_search", {"query": "reverse a sequence of elements", "limit": 1}
            )
            assert not out.isError
            data = out.structuredContent or json.loads(out.content[0].text)
            assert data["status"] == "ready" and data["files"][0]["path"] == "flip.py", data


def run():
    model = Path(os.environ["PAPR_MODEL_DIR"]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder).resolve()
        os.environ.update(
            HOME=str(home), HF_HUB_OFFLINE="1", PAPR_CONTEXT_CONFIG=str(home / "settings.json")
        )
        repo = home / "example"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        for name, src in [
            ("flip", "def flip(xs): return xs[::-1]"),
            ("flatten", "def flatten(rows): return [v for row in rows for v in row]"),
            ("distinct", "def unique(xs): return list(dict.fromkeys(xs))"),
        ]:
            (repo / (name + ".py")).write_text(src + "\n")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        config = home / "settings.json"
        start = time.monotonic()
        summary = setup(repo, model, consent=True, config=config)
        assert summary["indexed"] == 3
        print("index seconds", round(time.monotonic() - start, 3))
        idx = configured()
        for q, expect in [
            ("reverse a sequence of elements", "flip.py"),
            ("remove duplicates from list", "distinct.py"),
            ("flatten nested lists", "flatten.py"),
        ]:
            hit = idx.search(q)["files"][0]
            print(q, hit)
            assert hit["path"] == expect
        assert idx.refresh(consent=True)["changed"] == 0
        event = {
            "hook_event_name": "PostToolUse",
            "tool_name": "Grep",
            "tool_input": {"pattern": "reverse a sequence of elements"},
            "tool_response": {"numFiles": 0, "filenames": []},
            "session_id": "smoke",
            "cwd": str(repo),
        }

        def hook(e):
            return subprocess.run(
                [sys.executable, "-I", "-m", "papr_code_context.hook"],
                input=json.dumps(e),
                text=True,
                capture_output=True,
                cwd=repo,
                timeout=6,
                check=True,
            ).stdout

        # A repo-wide hit should add only files not already printed by grep. Miss-only
        # mode is the setting that must stay silent on a hit. Sessions are independent.
        hit = {**event, "session_id": "hit", "tool_response": {"numFiles": 1, "filenames": ["flip.py"]}}
        text = json.loads(hook(hit))["hookSpecificOutput"]["additionalContext"]
        assert "flip.py" not in text and "flatten.py" in text
        assert not hook({**event, "tool_input": {"pattern": "reverse", "glob": "*.py"}})
        settings = json.loads(config.read_text())
        config.write_text(json.dumps({**settings, "fire": "miss"}))
        assert not hook({**hit, "session_id": "miss-only"})
        config.write_text(json.dumps(settings))
        start = time.monotonic()
        assert "flip.py" in hook(event)
        print("cold hook seconds", round(time.monotonic() - start, 3))
        assert "flip.py" not in hook(event)
        asyncio.run(mcp_check())
        # New artifacts go through Git, the real encoder, SQLite and the subprocess hook.
        for name, body in [("docs/guide.md", "# Reversing lists and sequences"),
                           ("app/(main)/page.tsx", "export const Page = () => null;"),
                           ("tests/test_flip.py", "def test_reverse(): pass"),
                           ("credentials.md", "never index this")]:
            path = repo / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(body)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        assert idx.refresh(consent=True)["changed"] == 3
        transcript = home / "turn.jsonl"
        for i, name in enumerate(["docs/guide.md", "app/(main)/page.tsx", "tests/test_flip.py"]):
            msg = {"role": "user", "content": "Please update " + name}
            transcript.write_text(json.dumps({"type": "user", "message": msg}))
            response = hook({**event, "tool_input": {"pattern": "xs"}, "session_id": str(i),
                             "transcript_path": str(transcript)})
            ctx = json.loads(response)["hookSpecificOutput"]["additionalContext"]
            assert name in ctx.split("also check")[0] and "credentials.md" not in ctx
        print("private cache bytes", idx.path.stat().st_size)
        idx.forget()
        assert not idx.path.exists() and not hook({**event, "session_id": "revoked"})
        print("MCP initialize/list/call ×2, repo-wide/scoped/miss-only/repeat, refresh, short pattern, revoke OK")


if __name__ == "__main__":
    run()
