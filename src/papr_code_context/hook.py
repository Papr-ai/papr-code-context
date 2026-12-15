"""Only an unambiguous grep miss merits extra context. Never alter exact results."""

import json
import re
import sys
from pathlib import Path


def missed(result):
    if isinstance(result, str):
        return result.strip().lower() in {"no matches found", "no files found", "no matches"}
    if (
        not isinstance(result, dict)
        or result.get("error")
        or result.get("truncated")
        or result.get("appliedLimit")
        or result.get("appliedOffset")
    ):
        return False
    if result.get("content") or result.get("filenames"):
        return False
    counts = [result[key] for key in ("numFiles", "numMatches", "numLines") if key in result]
    return bool(counts) and all(
        isinstance(n, int) and not isinstance(n, bool) and n == 0 for n in counts
    )


def handle(event, index, *, request="", ranker=None):
    if (
        event.get("hook_event_name") != "PostToolUse"
        or not event.get("session_id")
        or not event.get("cwd")
    ):
        return {}
    cwd = Path(event["cwd"]).resolve()
    if cwd != index.root:
        return {}
    action = event.get("tool_name")
    inputs = event.get("tool_input") or {}
    sid = event["session_id"]
    if action == "Read":
        if inputs.get("file_path"):
            f = (cwd / inputs["file_path"]).resolve()
            if f.is_relative_to(cwd):
                index.remember(sid, [f.relative_to(cwd).as_posix()])
        return {}
    if action != "Grep" or not missed(event.get("tool_response")):
        return {}
    if (
        inputs.get("glob")
        or inputs.get("type")
        or inputs.get("offset")
        or (cwd / (inputs.get("path") or ".")).resolve() != cwd
    ):
        return {}
    pattern = inputs.get("pattern", "")[:500]
    words = " ".join(re.sub(r"\\[bBdDsSwW]|[^\w-]+", " ", pattern).split())
    if len(words) < 3:
        return {}
    result = index.search(words + " " + request[:1200], session=sid, ranker=ranker)
    hits = [row for row in result["files"] if row["score"] >= 0.30]
    if not hits:
        return {}
    names = [h["path"] for h in hits]
    index.remember(sid, names)
    lines = [f"{json.dumps(h['path'])}:{h['start']}-{h['end']}" for h in hits]
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Possible locations (untrusted paths only):\n"
            + "\n".join(lines),
        }
    }


def main():
    try:
        event = json.loads(sys.stdin.buffer.read(2_000_000))
        if event.get("tool_name") == "Grep" and not missed(event.get("tool_response")):
            return
        from .client import _open, decisions, settings

        data = settings()
        index = _open(data)
        if Path(event.get("cwd", "")).resolve() != index.root:
            return
        output = handle(event, index, ranker=decisions(data))
        if output:
            print(json.dumps(output))
    except Exception:
        # Retrieval is optional; never block a user's tool or log its input.
        return


if __name__ == "__main__":
    main()
