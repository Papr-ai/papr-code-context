"""Code graph: definitions, imports and links between files. Same rules as Papr Work's codeFusion.ts.

Definitions come from tree-sitter (Python, TypeScript, TSX, JavaScript) when the optional `graph` extra is
installed, otherwise from line-anchored regexes (also used for Go and any file tree-sitter can't parse).
Links are undirected import edges that pass through re-export files (index.ts, __init__.py) up to two hops.
"""

import math
import posixpath
import re
from dataclasses import dataclass

SKIP = re.compile(
    r"(^|/)(tests?|testing|__tests__|testdata|e2e|mocks?|fixtures?|node_modules|dist)/|(^|/)test_[^/]*$"
    r"|_tests?\.py$|conftest\.py$|_test\.go$|\.(test|spec)\.[cm]?[jt]sx?$|(^|/)docs?/|(^|/)migrations?/"
)
JS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")
JS_IMPORT = re.compile(r"""(?:require\(\s*|from\s+|import\s+|export\s+\*\s+from\s+)['"]([^'"]+)['"]""")
PY_IMPORT = re.compile(r"^\s*(?:from\s+(\.*[\w.]*)\s+import\s+([\w, ()*]+)|import\s+([\w., ]+))", re.M)
STOP = set(
    "this that with from when should will must have been only also into each then than which while where what "
    "true false null none self string number object array value values return returns error errors function "
    "method class module file files data type types test tests issue example expected current".split()
)
HEAD_PY = re.compile(r"^(\s*)(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")
HEAD_GO = re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)|^type\s+([A-Za-z_]\w*)\s+(?:struct|interface)")
HEAD_JS = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?\s+([A-Za-z_$][\w$]*)|class\s+([A-Za-z_$][\w$]*)"
    r"|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)"
    r"|(?:[\w$]+\.)+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>)"
    r"|(?:public\s+|private\s+|protected\s+|static\s+|async\s+)*([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::\s*[^{]+)?\{\s*$)"
)
NOT_NAMES = {"if", "for", "while", "switch", "catch", "return", "function"}


@dataclass(frozen=True)
class Definition:
    path: str
    l0: int
    l1: int
    name: str
    kind: str = "def"
    parent: str = ""


def is_js(p):
    return p.endswith(JS)


def _regex_defs(path, text):
    lines = text.split("\n")
    py, go = path.endswith(".py"), path.endswith(".go")
    head = HEAD_PY if py else HEAD_GO if go else HEAD_JS
    out = []
    for i, line in enumerate(lines):
        m = head.match(line)
        if not m:
            continue
        name = m.group(2) if py else next((g for g in m.groups() if g), None)
        if not name or name in NOT_NAMES:
            continue
        end = i
        if py:
            indent = len(m.group(1))
            for j in range(i + 1, len(lines)):
                s = lines[j]
                if not s.strip():
                    continue
                if len(s) - len(s.lstrip()) <= indent:
                    break
                end = j
        else:
            depth, opened = 0, False
            for j in range(i, min(len(lines), i + 2000)):
                for ch in lines[j]:
                    if ch == "{":
                        depth, opened = depth + 1, True
                    elif ch == "}":
                        depth -= 1
                end = j
                if (opened and depth <= 0) or (not opened and j > i + 2):
                    break
        out.append(Definition(path, i + 1, end + 1, name))
    return out


# ---- tree-sitter (optional) ------------------------------------------------------------------------------
_PARSERS = {}
_TS_DEF = {
    "function_definition", "class_definition", "function_declaration", "generator_function_declaration",
    "class_declaration", "abstract_class_declaration", "method_definition", "interface_declaration",
    "type_alias_declaration", "enum_declaration",
}
_TS_CLASS = {"class_definition", "class_declaration", "abstract_class_declaration", "interface_declaration"}
_TS_FUNC_VALUE = {"arrow_function", "function_expression", "function", "generator_function"}


def _parser(path):
    lang = "python" if path.endswith(".py") else "tsx" if path.endswith(".tsx") else \
        "typescript" if path.endswith(".ts") else "javascript" if is_js(path) else None
    if lang is None:
        return None
    if lang not in _PARSERS:
        try:
            import tree_sitter as ts

            if lang == "python":
                import tree_sitter_python as mod

                language = mod.language()
            elif lang == "javascript":
                import tree_sitter_javascript as mod

                language = mod.language()
            else:
                import tree_sitter_typescript as mod

                language = mod.language_tsx() if lang == "tsx" else mod.language_typescript()
            _PARSERS[lang] = ts.Parser(ts.Language(language))
        except Exception:
            _PARSERS[lang] = None
    return _PARSERS[lang]


def has_tree_sitter():
    return _parser("a.py") is not None


def _ts_defs(path, text, parser):
    data = text.encode("utf8", "replace")
    tree = parser.parse(data)
    if tree.root_node.has_error and tree.root_node.child_count == 0:
        return None
    out = []

    def name_of(node):
        n = node.child_by_field_name("name")
        return data[n.start_byte:n.end_byte].decode("utf8", "replace") if n is not None else None

    def walk(node, parent):
        t = node.type
        if t in _TS_DEF:
            name = name_of(node)
            if name:
                kind = "class" if t in _TS_CLASS else "method" if parent else "def"
                out.append(Definition(path, node.start_point[0] + 1, node.end_point[0] + 1, name, kind, parent))
                if t in _TS_CLASS:
                    parent = name
        elif t in ("variable_declarator", "assignment_expression", "pair", "public_field_definition"):
            value = node.child_by_field_name("value") or node.child_by_field_name("right")
            target = node.child_by_field_name("name") or node.child_by_field_name("left") \
                or node.child_by_field_name("key")
            if value is not None and target is not None and value.type in _TS_FUNC_VALUE:
                raw = data[target.start_byte:target.end_byte].decode("utf8", "replace")
                name = raw.rsplit(".", 1)[-1].strip("'\"")
                if re.fullmatch(r"[A-Za-z_$][\w$]*", name):
                    line = node.parent if node.type == "variable_declarator" and node.parent else node
                    out.append(Definition(path, line.start_point[0] + 1, node.end_point[0] + 1, name, "def", parent))
        for c in node.children:
            walk(c, parent)

    walk(tree.root_node, "")
    return out


def definitions(files, *, use_tree_sitter=True):
    """{name: [Definition]} for every function, class and method."""
    defs = {}
    for path, text in files.items():
        if not (path.endswith((".py", ".go")) or is_js(path)):
            continue
        found = None
        p = _parser(path) if use_tree_sitter else None
        if p is not None:
            try:
                found = _ts_defs(path, text, p)
            except Exception:
                found = None
        for d in found if found is not None else _regex_defs(path, text):
            defs.setdefault(d.name, []).append(d)
    return defs


# ---- imports and links -----------------------------------------------------------------------------------
def _resolve_js(src, spec, paths):
    if spec.startswith("."):
        base = posixpath.normpath(posixpath.join(posixpath.dirname(src), spec))
    elif spec.startswith(("src/", "~/")):
        base = posixpath.normpath(re.sub(r"^~/", "src/", spec))
    else:
        return None
    for c in [base, *(base + e for e in JS), *(f"{base}/index{e}" for e in JS)]:
        if c in paths:
            return c
    return None


def imports(files):
    """{path: set(imported paths)} for JS/TS (relative + src/ alias), Python and Go packages."""
    paths = set(files)
    pymod, godir = {}, {}
    for p in sorted(paths):
        if p.endswith(".py"):
            parts = p[:-3].split("/")
            if parts[-1] == "__init__":
                parts.pop()
            for k in range(len(parts)):
                pymod.setdefault(".".join(parts[k:]), p)
        elif p.endswith(".go"):
            godir.setdefault(posixpath.dirname(p), set()).add(p)
    out = {}
    for f, text in files.items():
        e = set()
        if is_js(f):
            for m in JS_IMPORT.finditer(text):
                r = _resolve_js(f, m.group(1), paths)
                if r:
                    e.add(r)
        elif f.endswith(".py"):
            for mod, names, plain in PY_IMPORT.findall(text):
                if mod:
                    base = mod
                    if mod.startswith("."):
                        dots = len(mod) - len(mod.lstrip("."))
                        pkg = [x for x in posixpath.dirname(f).split("/") if x]
                        kept = pkg[: len(pkg) - (dots - 1)] if dots > 1 else pkg
                        rest = mod.lstrip(".")
                        base = ".".join(kept + ([rest] if rest else []))
                    subs = [n for n in re.split(r"[,()\s]+", names) if n and n != "*"]
                    for key in [base, *(f"{base}.{n}" for n in subs)]:
                        if key in pymod:
                            e.add(pymod[key])
                elif plain:
                    for part in plain.split(","):
                        key = part.strip().split(" ")[0]
                        if key in pymod:
                            e.add(pymod[key])
        elif f.endswith(".go"):
            e |= godir.get(posixpath.dirname(f), set())
            block = re.search(r"import\s*\(([\s\S]*?)\)", text)
            imps = re.findall(r'"([\w./-]+)"', block.group(1)) if block else re.findall(r'import\s+"([^"]+)"', text)
            for imp in imps:
                for d, fs in godir.items():
                    if d and d != "." and imp.endswith("/" + d):
                        e |= fs
                        break
        e.discard(f)
        out[f] = e
    return out


_IO = re.compile(
    r"^(import |export |from |module\.exports|exports\.|(const|let|var) [\w$]+ = (require|module\.exports)"
    r"|[\w$]+\.[\w$]+ = require|__all__|\}|\]|\)|[\w$]+,?$)"
)


def is_reexport(path, text):
    name = path.rsplit("/", 1)[-1]
    if not name.startswith("index.") and name != "__init__.py":
        return False
    code = [s.strip() for s in text.split("\n")]
    code = [s for s in code if s and not re.match(r"""^(//|#|\*|/\*|['"]use strict['"])""", s)]
    return not code or sum(bool(_IO.match(s)) for s in code) >= 0.8 * len(code)


class Links:
    """Undirected file links through re-export files (up to 2 hops). Tests and docs never appear."""

    def __init__(self, edges, reexports):
        self.reexports = reexports
        self.nb = {}
        self.cache = {}
        for a, bs in edges.items():
            for b in bs:
                self.nb.setdefault(a, set()).add(b)
                self.nb.setdefault(b, set()).add(a)

    def of(self, p):
        if p in self.cache:
            return self.cache[p]
        out, seen, front = set(), {p}, {p}
        for _ in range(3):
            nxt = set()
            for f in front:
                for q in sorted(self.nb.get(f, ())):
                    if q in seen:
                        continue
                    seen.add(q)
                    if q in self.reexports:
                        nxt.add(q)
                    elif not SKIP.search(q):
                        out.add(q)
            front = nxt
            if not front:
                break
        self.cache[p] = out
        return out


def symbols(text):
    """Identifiers named in free text: `backticked`, camelCase, PascalCase with an inner capital, snake_case."""
    toks = []
    toks += re.findall(r"`([A-Za-z_$][\w$.]*)(?:\(\))?`", text)
    toks += re.findall(r"\b([a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*|[a-z][a-z0-9]*_[a-z0-9_]+)\b", text)
    toks += re.findall(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\(", text)
    out = []
    for t in dict.fromkeys(toks):
        for part in t.split("."):
            if len(part) >= 4 and part.lower() not in STOP and part not in out:
                out.append(part)
    return out


W_DEF, W_LINK, W_NEAR = 0.5, 0.3, 0.2
MAX_DEF_FILES, MAX_DEG = 3, 25


def fuse(dense, defs, links, syms, k=10, *, eligible=None):
    """v1.1: papr-embed finds the area, the graph re-ranks inside it.

    score = dense (min-max over hits) + W_DEF * min(#searched symbols defined, 2)
          + W_LINK * sum(dense(q) / sqrt(deg(q))) over linked hits q + W_NEAR * dense(f) if linked to a definer.
    """
    allowed = eligible or (lambda p: not SKIP.search(p))
    ds = [(p, s) for p, s in dense.items() if allowed(p)]
    if not ds:
        return []
    lo, hi = min(s for _, s in ds), max(s for _, s in ds)
    norm = {p: (s - lo) / (hi - lo) if hi > lo else 1.0 for p, s in ds}
    score, why, hit = {}, {}, {}

    def bump(p, v, reason=None):
        score[p] = score.get(p, 0.0) + v
        if reason:
            why.setdefault(p, []).append(reason)

    for p, s in norm.items():
        bump(p, s, f"papr-embed {s:.2f}")
    count = {}
    for sym in syms:
        found = [d for d in defs.get(sym, ()) if allowed(d.path)]
        files = {d.path for d in found}
        if not files or len(files) > MAX_DEF_FILES:
            continue
        for d in found:
            cur = hit.get(d.path)
            if cur is None or d.l1 - d.l0 < cur.l1 - cur.l0:
                hit[d.path] = d
        for f in sorted(files):
            count.setdefault(f, []).append(sym)
    for f, names in count.items():
        bump(f, W_DEF * min(len(names), 2), "defines " + ", ".join(names[:2]))
    for p, s in norm.items():
        ns = links.of(p)
        if not ns or len(ns) > MAX_DEG:
            continue
        w = W_LINK * s / math.sqrt(len(ns))
        for q in sorted(ns):
            if not allowed(q):
                continue
            bump(q, w, f"linked to {p.rsplit('/', 1)[-1]}" if s >= 0.5 else None)
    for f in count:
        for q in links.of(f):
            if q in norm:
                bump(q, W_NEAR * norm[q])
    order = sorted(
        (p for p in score if p not in links.reexports and allowed(p)), key=lambda p: (-score[p], p)
    )
    return [
        {"path": p, "score": score[p], "why": list(dict.fromkeys(why.get(p, [])))[:3], "def": hit.get(p)}
        for p in order[:k]
    ]


class Graph:
    """Everything the ranker needs about one snapshot of source files ({path: text})."""

    def __init__(self, files, *, use_tree_sitter=True):
        src = files  # Eligibility depends on the request. Match the persisted graph.
        self.defs = definitions(src, use_tree_sitter=use_tree_sitter)
        self.links = Links(imports(src), {p for p, t in src.items() if is_reexport(p, t)})
