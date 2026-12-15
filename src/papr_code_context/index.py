"""An explicitly built, per-worktree local cache of file locations and vectors."""

import hashlib
import os
import re
import sqlite3
import stat
import subprocess
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from .models import PREFIX, normalize

SUFFIX = set(
    [
        "py",
        "pyw",
        "js",
        "jsx",
        "ts",
        "tsx",
        "mjs",
        "cjs",
        "rs",
        "go",
        "rb",
        "java",
        "kt",
        "kts",
        "c",
        "cc",
        "h",
        "hpp",
        "cpp",
        "cs",
        "php",
        "swift",
        "scala",
        "sql",
        "vue",
        "svelte",
        "dart",
        "sh",
        "lua",
        "r",
        "jl",
        "ex",
        "exs",
    ]
)
DENY = {
    "vendor",
    "node_modules",
    "dist",
    "build",
    "coverage",
    "target",
    "venv",
    "generated",
    "third_party",
    "__pycache__",
}
SECRET = re.compile(
    r"(^|[-_.])(secrets?|creds?|credentials?|auth_tokens?|private_key|passwords?|api_keys?)([_.-]|$)",
    re.IGNORECASE,
)
LIMIT = 256 * 1024


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "-C", str(root), *args],
        env=env,
        stderr=subprocess.DEVNULL,
        timeout=12,
    )


def repo(path):
    root = Path(path).expanduser().resolve(strict=True)
    if (
        Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel")).rstrip("\n")).resolve()
        != root
    ):
        raise ValueError("Choose the exact Git worktree root")
    return root


def tracked(root):
    def names(*args):
        return set(git(root, "ls-files", "-z", *args).split(b"\0")) - {b""}

    raw = names("--cached") - names("--cached", "--ignored", "--exclude-standard")
    return sorted(p.decode("ascii") for p in raw if p.isascii() and allowed(p.decode("ascii")))


def allowed(name):
    if not re.fullmatch(r"[a-zA-Z0-9_@][a-zA-Z0-9_@./+ -]{0,239}", name):
        return False
    parts = name.lower().split("/")
    return (
        not any(not p or p.startswith(".") or p in DENY or SECRET.search(p) for p in parts)
        and parts[-1].rsplit(".", 1)[-1] in SUFFIX
        and ".min." not in name
    )


def source(root, name):
    # Do not follow symlinks, including intermediate directories. POSIX only.
    if not allowed(name):
        return None
    parts = name.split("/")
    fd = None
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for d in parts[:-1]:
            child = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        st = os.stat(parts[-1], dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(st.st_mode) or st.st_size > LIMIT or st.st_nlink != 1:
            return None
        with os.fdopen(
            os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb"
        ) as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                return None
            data = f.read(LIMIT + 1)
        if (
            len(data) > LIMIT
            or b"\0" in data
            or re.search(rb"-----BEGIN (?:[A-Z0-9 -]+ )?PRIVATE KEY-----", data)
        ):
            return None
        text = data.decode("utf8")
        return text if text.strip() else None
    except (OSError, UnicodeError):
        return None
    finally:
        if fd is not None:
            os.close(fd)


def chunks(name, text, model):
    prefix = f"File: {name}\n"
    lines = text.splitlines(keepends=True)
    i = 0
    for _ in range(64):
        if i >= len(lines):
            break
        j = i
        size = len(model.ids(prefix))
        last = []
        while j < len(lines):
            n = len(model.ids(lines[j]))
            if size + n > 1000 and j > i:
                break
            last.append(n)
            size += n
            j += 1
        yield i + 1, j, prefix + "".join(lines[i:j])
        if j >= len(lines):
            break
        k = j
        overlap = 0
        while k > i + 1 and overlap + last[k - i - 1] <= 100:
            k -= 1
            overlap += last[k - i]
        i = k


class Index:
    def __init__(self, root, model, *, cache=None):
        self.root = repo(root)
        self.model = model
        self.worktree = (self.root.stat().st_dev, self.root.stat().st_ino)
        target = (
            Path(cache or Path.home() / ".cache" / "papr-code-context").expanduser().resolve()
        )
        if target.is_relative_to(self.root):
            raise ValueError("Use a private cache outside this repository")
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        if target.stat().st_mode & 0o077 or target.stat().st_uid != os.getuid():
            raise PermissionError("Use an owner-only cache")
        st = self.root.stat()
        key = digest(
            f"{self.root}:{st.st_dev}:{st.st_ino}:{model.identity}:{model.dim}:{PREFIX}:lines-v1"
        )
        self.path = target / (key + ".sqlite3")

    def connect(self, build=False):
        if (
            self.root.resolve() != self.root
            or (self.root.stat().st_dev, self.root.stat().st_ino) != self.worktree
        ):
            raise PermissionError("Worktree changed")
        if self.path.is_symlink():
            raise PermissionError("Unexpected symlink in cache")
        if not build and not self.path.is_file():
            raise PermissionError("No authorized index for that repository and model")
        return sqlite3.connect(
            self.path.as_uri() + ("?mode=rwc" if build else "?mode=rw"), uri=True, timeout=2
        )

    def refresh(self, *, consent=False):
        """Only the calling host can request indexing. One atomic revision, no source saved."""
        if consent is not True:
            raise PermissionError("Explicit consent required")
        names = tracked(self.root)
        changed = 0
        with closing(self.connect(True)) as db, db:
            db.executescript("""CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,sha TEXT);
            CREATE TABLE IF NOT EXISTS chunks(path TEXT,start INT,end INT,v BLOB,PRIMARY KEY(path,start));
            CREATE TABLE IF NOT EXISTS seen(session TEXT,path TEXT,sha TEXT,t INT,PRIMARY KEY(session,path));
            CREATE TABLE IF NOT EXISTS build(n INT);""")
            db.execute("BEGIN IMMEDIATE")
            prev = dict(db.execute("SELECT * FROM files"))
            keep = set()
            for name in names:
                text = source(self.root, name)
                if not text:
                    continue
                keep.add(name)
                sha = digest(text)
                if prev.get(name) == sha:
                    continue
                db.execute("DELETE FROM chunks WHERE path=?", (name,))
                for start, end, doc in chunks(name, text, self.model):
                    v = normalize(self.model.embed(doc), self.model.dim)
                    db.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?)",
                        (name, start, end, v.astype("<f4").tobytes()),
                    )
                db.execute("INSERT OR REPLACE INTO files VALUES (?,?)", (name, sha))
                changed += 1
            for name in prev.keys() - keep:
                for table in ("files", "chunks", "seen"):
                    db.execute(f"DELETE FROM {table} WHERE path=?", (name,))
            db.execute("DELETE FROM build")
            db.execute("INSERT INTO build VALUES (?)", (len(keep),))
            return {"indexed": len(keep), "changed": changed, "removed": len(prev.keys() - keep)}

    def forget(self):
        """Revoke this specific index. Stop clients first."""
        self.path.unlink(missing_ok=True)

    def remember(self, session, names):
        with closing(self.connect()) as db, db:
            now = int(time.time())
            db.execute("DELETE FROM seen WHERE t<?", (now - 86400,))
            db.executemany(
                "INSERT OR REPLACE INTO seen SELECT ?,path,sha,? FROM files WHERE path=?",
                [(digest(session), now, p) for p in names],
            )

    def search(self, query, *, limit=3, session=None, ranker=None):
        query = " ".join(query.split())[:1800]
        if len(query) < 3:
            raise ValueError("Provide a specific query")
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            if not db.execute("SELECT n FROM build").fetchone():
                raise RuntimeError("Index not ready")
            seen = (
                dict(
                    db.execute(
                        "SELECT path,sha FROM seen WHERE session=? AND t>?",
                        (digest(session), int(time.time()) - 86400),
                    )
                )
                if session
                else {}
            )
            q = normalize(self.model.embed(query, query=True), self.model.dim)
            best = {}
            for name, lo, hi, data, sha in db.execute(
                "SELECT path,start,end,v,sha FROM chunks JOIN files USING(path)"
            ):
                if seen.get(name) == sha:
                    continue
                score = float(q @ np.frombuffer(data, dtype="<f4"))
                if name not in best or score > best[name]["score"]:
                    best[name] = {
                        "path": name,
                        "start": lo,
                        "end": hi,
                        "score": score,
                        "sha": sha,
                    }
        live = set(tracked(self.root))
        picks = []
        for item in sorted(best.values(), key=lambda r: (-r["score"], r["path"])):
            name = item["path"]
            text = source(self.root, name) if name in live else None
            if not text or digest(text) != item.pop("sha"):
                continue
            if ranker and ranker.snippets:
                item["snippet"] = "\n".join(text.splitlines()[item["start"] - 1 : item["end"]])[
                    :300
                ]
            picks.append(item)
            if len(picks) == 20:
                break
        status = "local"
        if ranker and len(picks) > 1:
            picks, status = ranker.order(query, picks)
        for hit in picks:
            hit.pop("snippet", None)
        return {"ranking": status, "files": picks[: min(3, max(1, limit))]}
