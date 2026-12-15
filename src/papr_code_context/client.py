"""Configuration belongs to the user, outside the repository. Never accept a root from a tool call."""

import json
import os
import shlex
import sys
from pathlib import Path

from .decisions import Decisions
from .index import Index, repo
from .models import Large, Local, verify_small


def setup(root, model_dir, *, consent=False, profile="0.6b", config=None):
    if consent is not True:
        raise PermissionError("Select a specific repository and confirm indexing")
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
    }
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
    if not data.get("rerank"):
        return None
    options = dict(data["rerank"])
    if options.get("provider") == "jev":
        options["key"] = os.environ.get("TYPESAFE_API_KEY")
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
