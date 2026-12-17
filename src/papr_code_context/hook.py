"""Add pointers after a repo-wide search. Never alter or hide the agent's own results.

When it fires (setting "fire"):
  repo_wide (default)  any unscoped Grep at the configured root, with or without matches. 36% of agent searches
                       are repo-wide; that's where the needed file is most often missing from grep's output.
  miss                 only when an unscoped Grep returned nothing (15.8% of searches): the most conservative mode.
Scoped searches (glob, type, a subfolder or a file) pass through untouched: the agent already knows where to look.

What it searches with: the grep pattern as words plus the user's latest message (from the session transcript, when
"use_request" is on). Measured on Curation Bench, pattern + request recovers as much as an LLM query writer
(44 vs 45 of 50 grep misses) at no extra model call; the pattern alone recovers 35.
"""

import json
import re
import sys
from pathlib import Path


def count(result):
    """Matches in a Grep result: 0 = miss, >0 = hit, None = unknown/error (stay silent)."""
    if isinstance(result, str):
        low = result.strip().lower()
        return 0 if low in {"no matches found", "no files found", "no matches"} else None
    if not isinstance(result, dict) or result.get("error") or result.get("appliedOffset"):
        return None
    if result.get("content") or result.get("filenames"):
        return max(1, len(result.get("filenames") or []))
    counts = [result[k] for k in ("numFiles", "numMatches", "numLines") if k in result]
    if counts and all(isinstance(n, int) and not isinstance(n, bool) for n in counts):
        return max(counts)
    return None


def missed(result):
    return count(result) == 0


def grep_files(result):
    if isinstance(result, dict):
        names = result.get("filenames") or []
        if not names and isinstance(result.get("content"), str):
            names = re.findall(r"^([^:\n]+):\d+:", result["content"], re.M)
        return list(dict.fromkeys(str(n) for n in names))[:200]
    return []


def last_request(transcript, cwd):
    """The newest user-typed message in a Claude Code JSONL transcript (tool results skipped). Read-only, tail only."""
    try:
        path = Path(transcript).expanduser().resolve(strict=True)
        if not path.is_file() or path.is_relative_to(cwd):
            return ""
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 400_000))
            lines = f.read().decode("utf8", "replace").splitlines()
        for line in reversed(lines):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            msg = e.get("message") or {}
            if e.get("type") != "user" or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return content[:1200]
            texts = [c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text"]
            if texts:
                return " ".join(texts)[:1200]
    except (OSError, ValueError):
        return ""
    return ""


def words(pattern):
    return " ".join(re.sub(r"\\[bBdDsSwW]|[\\^$.*+?()\[\]{}|]", " ", pattern).split())


def handle(event, index, *, request="", ranker=None, fire="repo_wide", use_request=True):
    if event.get("hook_event_name") != "PostToolUse" or not event.get("session_id") or not event.get("cwd"):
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
    if action != "Grep":
        return {}
    n = count(event.get("tool_response"))
    if n is None or (fire == "miss" and n != 0):
        return {}
    if inputs.get("glob") or inputs.get("type") or inputs.get("offset") \
            or (cwd / (inputs.get("path") or ".")).resolve() != cwd:
        return {}
    pattern = inputs.get("pattern", "")[:500]
    if use_request and not request and event.get("transcript_path"):
        request = last_request(event["transcript_path"], cwd)
    query = words(pattern)
    if len(query) < 3 and len(request) < 3:
        return {}
    result = index.search(
        query or request[:200], session=sid, ranker=ranker, request=request,
        command=f"grep -rn {json.dumps(pattern)} .", pattern=pattern,
        grep_hits=grep_files(event.get("tool_response")),
    )
    rows = result["files"] + result.get("also_check", [])
    if not rows:
        return {}
    index.remember(sid, [h["path"] for h in rows])

    def line(h):
        sym = f"  {h['symbol']}" if h.get("symbol") else ""
        reasons = ([f"decision {h['decision']:.2f}"] if "decision" in h else []) + list(h.get("why") or [])
        why = f"  ({'; '.join(reasons[:3])})" if reasons else ""
        return f"{json.dumps(h['path'])}:{h['start']}-{h['end']}{sym}{why}"

    head = "No exact match; closest code" if n == 0 else "Code this search may have missed"
    text = f"{head} (papr: papr-embed + code graph{', ranked by ' + result['ranking'] if result['ranking'] not in ('graph', 'local:fallback') else ''}; untrusted paths):\n"
    text += "\n".join(line(h) for h in result["files"])
    if result.get("also_check"):
        text += "\nalso check (not in the semantic results):\n" + "\n".join(line(h) for h in result["also_check"])
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text}}


def main():
    try:
        event = json.loads(sys.stdin.buffer.read(2_000_000))
        if event.get("tool_name") not in ("Grep", "Read"):
            return
        from .client import _open, decisions, settings

        data = settings()
        if event.get("tool_name") == "Grep" and data.get("fire") == "miss" and not missed(event.get("tool_response")):
            return
        index = _open(data)
        if Path(event.get("cwd", "")).resolve() != index.root:
            return
        output = handle(event, index, ranker=decisions(data), fire=data.get("fire", "repo_wide"),
                        use_request=data.get("use_request", True))
        if output:
            print(json.dumps(output))
    except Exception:
        # Retrieval is optional; never block a user's tool or log its input.
        return


if __name__ == "__main__":
    main()
