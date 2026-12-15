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
        print(setup(repo, model, consent=True, config=home / "settings.json"))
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
                timeout=7,
                check=True,
            ).stdout

        assert not hook({**event, "tool_response": {"numFiles": 1, "filenames": ["flip.py"]}})
        start = time.monotonic()
        assert "flip.py" in hook(event)
        print("cold hook seconds", round(time.monotonic() - start, 3))
        assert "flip.py" not in hook(event)
        asyncio.run(mcp_check())
        idx.forget()
        print("MCP initialize/list/call ×2, grep hit/miss/repeat, revoke OK")


if __name__ == "__main__":
    run()
