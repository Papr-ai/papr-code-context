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

from .evidence import prepare
from .graph import Definition, Graph, Links, definitions, imports, is_reexport
from .models import PREFIX, normalize
from .rank import DEPTH, Lexicon, rank, toks

SUFFIX = set(
    [
        "py",
        "pyw",
        "md",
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
    if not 1 <= len(name) <= 240:
        return False
    # Permit complete route-group directories, not arbitrary shell punctuation.
    # Apply the same hidden/credential/vendor checks *inside* a group.
    parts = name.lower().split("/")
    for i, part in enumerate(parts[:-1]):
        if re.fullmatch(r"\([a-z0-9_@][a-z0-9_@.+ -]*\)", part):
            parts[i] = part[1:-1]
    if not re.fullmatch(r"[a-z0-9_@][a-z0-9_@./+ -]*", "/".join(parts), re.ASCII) or not name.isascii():
        return False
    return (
        not any(not p or p.startswith(".") or p in DENY or SECRET.search(p) for p in parts)
        and parts[-1].rsplit(".", 1)[-1] in SUFFIX
        and ".min." not in name.lower()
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


BOUNDARY = re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:def|class|function|interface|type|enum)\b")


def chunks(name, text, model, defs=()):
    """Line windows of <=1000 tokens that prefer to end at a top-level definition. Each window is prefixed
    with the path and the enclosing symbols it covers ("File: a.py › Class › method")."""
    lines = text.splitlines(keepends=True)
    for lo, hi, body in _windows(name, lines, model):
        names = [d.name if not d.parent else f"{d.parent} › {d.name}" for d in defs if d.l0 >= lo and d.l0 <= hi]
        head = f"File: {name}" + (" › " + ", ".join(names[:4]) if names else "") + "\n"
        yield lo, hi, head + body


def _windows(name, lines, model):
    prefix = f"File: {name} › \n"
    i = 0
    for _ in range(64):
        if i >= len(lines):
            break
        j = i
        size = len(model.ids(prefix))
        last = []
        while j < len(lines):
            n = len(model.ids(lines[j]))
            if size + n > 900 and j > i:
                break
            last.append(n)
            size += n
            j += 1
        if j < len(lines):
            # Prefer to cut just before a top-level definition in the last third of the window.
            cut = next((k for k in range(j - 1, i + (j - i) * 2 // 3, -1) if BOUNDARY.match(lines[k])), None)
            if cut and cut > i:
                last, j = last[: cut - i], cut
        yield i + 1, j, "".join(lines[i:j])
        if j >= len(lines):
            break
        k = j
        overlap = 0
        while k > i + 1 and overlap + last[k - i - 1] <= 100:
            k -= 1
            overlap += last[k - i]
        i = k


def embedding_query(query, request):
    message = " ".join(request[:1200].split())
    if message and not message.startswith(query):
        return query + "\n" + message
    return message or query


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
            f"{self.root}:{st.st_dev}:{st.st_ino}:{model.identity}:{model.dim}:{PREFIX}:ast-v2"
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

    def _chunk_vectors(self, name, text, found):
        for start, end, doc in chunks(name, text, self.model, found):
            yield start, end, self.model.embed(doc)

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
            CREATE TABLE IF NOT EXISTS build(n INT);
            CREATE TABLE IF NOT EXISTS defs(path TEXT,name TEXT,kind TEXT,parent TEXT,l0 INT,l1 INT);
            CREATE INDEX IF NOT EXISTS defs_name ON defs(name);
            CREATE TABLE IF NOT EXISTS edges(src TEXT,dst TEXT,kind TEXT,PRIMARY KEY(src,dst,kind));""")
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
                db.execute("DELETE FROM defs WHERE path=?", (name,))
                found = [d for ds in definitions({name: text}).values() for d in ds]
                db.executemany(
                    "INSERT INTO defs VALUES (?,?,?,?,?,?)",
                    [(d.path, d.name, d.kind, d.parent, d.l0, d.l1) for d in found],
                )
                for start, end, vector in self._chunk_vectors(name, text, found):
                    v = normalize(vector, self.model.dim)
                    db.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?)",
                        (name, start, end, v.astype("<f4").tobytes()),
                    )
                db.execute("INSERT OR REPLACE INTO files VALUES (?,?)", (name, sha))
                changed += 1
            for name in prev.keys() - keep:
                for table in ("files", "chunks", "seen", "defs"):
                    # Table names come from the fixed tuple above, never from input.
                    db.execute(f"DELETE FROM {table} WHERE path=?", (name,))  # nosec B608
            if changed or prev.keys() - keep:
                # Import edges are cheap to recompute and depend on which files exist: rebuild them whole.
                db.execute("DELETE FROM edges")
                live = {n: source(self.root, n) or "" for n in keep}
                db.executemany(
                    "INSERT OR IGNORE INTO edges VALUES (?,?,'imports')",
                    [(a, b) for a, bs in imports(live).items() for b in bs],
                )
                db.executemany(
                    "INSERT OR IGNORE INTO edges VALUES (?,?,'reexport')",
                    [(n, n) for n, t in live.items() if is_reexport(n, t)],
                )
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

    def _graph(self, db):
        defs = {}
        for path, name, kind, parent, l0, l1 in db.execute("SELECT path,name,kind,parent,l0,l1 FROM defs"):
            defs.setdefault(name, []).append(Definition(path, l0, l1, name, kind, parent))
        edges, reexports = {}, set()
        for a, b, kind in db.execute("SELECT src,dst,kind FROM edges"):
            if kind == "reexport":
                reexports.add(a)
            else:
                edges.setdefault(a, set()).add(b)
        graph = Graph.__new__(Graph)
        graph.defs, graph.links = defs, Links(edges, reexports)
        return graph

    def search(self, query, *, limit=3, session=None, ranker=None, request="", command="", pattern="",
               grep_hits=()):
        """Up to 3 pointers (hybrid shortlist ordered by the code graph, then by the decision model when one is
        configured) plus up to 2 "also check" complementary files. No score cutoff: the order is
        the signal. `request` is the user's message this turn; it sharpens both the embedding and the decision."""
        query = " ".join(query.split())[:1800]
        if len(query) < 3:
            raise ValueError("Provide a specific query")
        request = request[:1200]
        embed_text = embedding_query(query, request)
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
            q = normalize(self.model.embed(embed_text, query=True), self.model.dim)
            best = {}
            for name, lo, hi, data, sha in db.execute(
                "SELECT path,start,end,v,sha FROM chunks JOIN files USING(path)"
            ):
                score = float(q @ np.frombuffer(data, dtype="<f4"))
                if name not in best or score > best[name]["score"]:
                    best[name] = {"path": name, "start": lo, "end": hi, "score": score, "sha": sha}
            graph = self._graph(db)
            shas = dict(db.execute("SELECT path,sha FROM files"))
        live = set(tracked(self.root))
        texts, hits = {}, []
        for item in sorted(best.values(), key=lambda r: (-r["score"], r["path"])):
            name = item["path"]
            text = source(self.root, name) if name in live else None
            if not text or digest(text) != item.pop("sha"):
                continue
            texts[name] = text
            hits.append(item)
            if len(hits) == DEPTH:
                break
        # Lexical + link sources read the current tracked source (capped like Papr Work: 3,000 files).
        for name in sorted(shas)[:3000]:
            if name not in texts and name in live:
                text = source(self.root, name)
                if text and digest(text) == shas[name]:
                    texts[name] = text
        suppressed = {p for p, sha in seen.items() if shas.get(p) == sha}
        ranked = rank(texts, hits, query=query, command=command, pattern=pattern, request=request,
                      grep_hits=grep_hits, exclude=suppressed, graph=graph, lexicon=Lexicon(texts))
        pointers, status = ranked["pointers"], "graph"
        span = {h["path"]: (h["start"], h["end"]) for h in hits}
        if ranker and len(ranked["pool"]) > 1:
            hosted = getattr(ranker, "provider", None) != "nemotron"
            pool = prepare(ranked["pool"], texts, span, toks(embed_text), hosted=hosted)
            ordered, status = ranker.order(query, pool, request=request, command=command)
            if status != "local:fallback":
                pointers = ordered

        def out(h):
            d = h.get("def")
            lo, hi = (d.l0, d.l1) if d else span.get(h["path"], (1, 1))
            row = {"path": h["path"], "start": lo, "end": hi, "why": h.get("why", [])}
            if d:
                row["symbol"] = d.name if not d.parent else f"{d.parent}.{d.name}"
            if "decision" in h:
                row["decision"] = h["decision"]
            return row

        primary = pointers[:min(3, max(1, limit))]
        paths = {h["path"] for h in primary}
        return {
            "ranking": status,
            "files": [out(h) for h in primary],
            "also_check": [out(h) for h in ranked["also_check"] if h["path"] not in paths],
        }
