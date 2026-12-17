"""Configuration belongs to the user, outside the repository. Never accept a root from a tool call."""

import json
import os
import shlex
import sys
from pathlib import Path

from .decisions import Decisions, find_nemotron
from .index import Index, repo
from .models import Large, Local, verify_small


def setup(root, model_dir, *, consent=False, profile="0.6b", config=None, rerank="auto", fire="repo_wide",
          use_request=True):
    """Index one trusted worktree and write private settings.

    Defaults: pointers on every repo-wide grep (fire="repo_wide"), the user's latest message as part of the query
    (use_request=True) and a decision pass over the top 20 with rerank="auto": NVIDIA Nemotron 3.5 Decision 8B if
    you run it on 127.0.0.1, else the local graph order. "auto" never calls a hosted service and needs no key.
    rerank="jev" (your own TYPESAFE_API_KEY) or "papr" (your own PAPR_API_KEY) are opt-in; with them,
    consent=True also covers sending the query, your latest message, up to 20 paths and 900-character snippets.
    rerank=None turns the decision pass off.
    """
    if consent is not True:
        raise PermissionError("Select a specific repository and confirm indexing")
    if rerank not in (None, "auto", "jev", "papr", "nemotron"):
        raise ValueError("rerank: None, auto, jev, papr or nemotron")
    if fire not in ("repo_wide", "miss"):
        raise ValueError("fire: repo_wide or miss")
    root = repo(root)
    if profile not in ("0.6b", "4b"):
        raise ValueError("Choose 0.6b or 4b")
    target = (
        Path(config or Path.home() / ".config" / "papr-code-context" / "settings.json")
        .expanduser()
        .absolute()
    )
    if target.parent.resolve().is_relative_to(root) or target.exists() or target.is_symlink():
        raise ValueError("Choose a new private settings path outside the repository")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if profile == "0.6b":
        verify_small(model_dir)
    data = {
        "root": str(root),
        "model_dir": str(Path(model_dir).expanduser().resolve(strict=True)),
        "profile": profile,
        "fire": fire,
        "use_request": bool(use_request),
    }
    if rerank:
        data["rerank"] = {"provider": rerank, "consent": True}
    index = _open(data)
    summary = index.refresh(consent=consent)
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump(data, out)
    return {"settings": str(target), **summary}


def _open(data):
    model = {"0.6b": Local, "4b": Large}[data["profile"]](data["model_dir"])
    return Index(data["root"], model)


def settings():
    path = Path(
        os.environ.get(
            "PAPR_CONTEXT_CONFIG", Path.home() / ".config" / "papr-code-context" / "settings.json"
        )
    ).expanduser()
    if (
        not path.is_absolute()
        or path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or path.stat().st_mode & 0o077
    ):
        raise PermissionError("Private absolute settings path required")
    data = json.loads(path.read_text())
    if path.resolve().is_relative_to(Path(data["root"]).resolve()):
        raise PermissionError("Settings must live outside the repo")
    return data


def configured():
    return _open(settings())


def decisions(data):
    """The configured decision model, or None (local graph ranking). Never remote without a recorded consent."""
    if not data.get("rerank") or data["rerank"].get("consent") is not True:
        return None
    options = dict(data["rerank"])
    provider = options.get("provider")
    if provider == "auto":
        # Open model on your own machine, or nothing. Never a hosted service, never a key we provide.
        port = find_nemotron()
        if port is None:
            return None
        options.update(provider="nemotron", port=port)
    elif provider == "nemotron" and "port" not in options:
        port = find_nemotron()
        if port is None:
            return None
        options["port"] = port
    if provider in ("jev", "papr"):
        options["key"] = os.environ.get("TYPESAFE_API_KEY" if provider == "jev" else "PAPR_API_KEY")
        if not options["key"]:
            return None
    return Decisions(**options)


def integrations():
    """Return snippets. Never edit a user's client settings."""
    py = sys.executable
    cmd = shlex.quote(py) + " -I -m papr_code_context.hook"
    return {
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": "^(Grep|Read)$",
                    "hooks": [{"type": "command", "command": cmd, "timeout": 6}],
                }
            ]
        },
        "mcpServers": {
            "papr-context": {"command": py, "args": ["-I", "-m", "papr_code_context.server"]}
        },
    }
