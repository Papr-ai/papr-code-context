"""Code graph, fusion and also-check sources (no model weights needed)."""

import json

import pytest

from papr_code_context.graph import (
    Graph,
    Links,
    definitions,
    fuse,
    has_tree_sitter,
    imports,
    is_reexport,
    symbols,
)
from papr_code_context.hook import last_request
from papr_code_context.index import chunks
from papr_code_context.rank import Lexicon, candidates, rank

FILES = {
    "src/billing/reconcile.py": "from .ledger import Ledger\n\nclass Reconciler:\n    def match_invoices(self, rows):\n        return Ledger().post(rows)\n",
    "src/billing/ledger.py": "class Ledger:\n    def post(self, rows):\n        return rows\n",
    "src/billing/__init__.py": "from .reconcile import Reconciler\n",
    "src/api/routes.ts": "import { charge } from './pay';\nexport function route() { return charge(); }\n",
    "src/api/pay.ts": "export const charge = async () => {\n  return db.query('SELECT * FROM invoices');\n};\n",
    "src/api/index.ts": "export * from './routes';\n",
    "tests/test_reconcile.py": "def test_match_invoices():\n    pass\n",
    "docs/billing.md": "See reconcile.py for the matching rules.\n",
}


@pytest.mark.parametrize("ts", [True, False])
def test_definitions(ts):
    if ts and not has_tree_sitter():
        pytest.skip("graph extra not installed")
    d = definitions(FILES, use_tree_sitter=ts)
    assert d["match_invoices"][0].path == "src/billing/reconcile.py"
    assert (d["Reconciler"][0].l0, d["Reconciler"][0].l1) == (3, 5)
    assert d["charge"][0].path == "src/api/pay.ts" and d["route"][0].l0 == 2
    if ts:
        assert d["match_invoices"][0].parent == "Reconciler"


def test_imports_and_reexports():
    e = imports(FILES)
    assert "src/billing/ledger.py" in e["src/billing/reconcile.py"]
    assert e["src/api/routes.ts"] == {"src/api/pay.ts"}
    assert is_reexport("src/api/index.ts", FILES["src/api/index.ts"])
    assert is_reexport("src/billing/__init__.py", FILES["src/billing/__init__.py"])
    assert not is_reexport("src/api/pay.ts", FILES["src/api/pay.ts"])
    links = Links(e, {"src/api/index.ts"})
    assert "tests/test_reconcile.py" not in links.of("src/billing/reconcile.py")


def test_symbols_ignore_generic_words():
    assert symbols("where does `match_invoices` call Ledger.post() for the data") == ["match_invoices", "Ledger", "post"]


def test_fusion_lifts_definition_and_links():
    g = Graph(FILES)
    dense = {"src/api/pay.ts": 0.62, "src/api/routes.ts": 0.5, "src/billing/reconcile.py": 0.55, "src/billing/ledger.py": 0.3}
    top = fuse(dense, g.defs, g.links, ["match_invoices"], 3)
    assert top[0]["path"] == "src/billing/reconcile.py" and "defines match_invoices" in top[0]["why"]
    assert top[0]["def"].name == "match_invoices"
    # Tests and re-export files never rank.
    assert all(not h["path"].startswith("tests/") and not h["path"].endswith("index.ts") for h in top)


def test_also_check_adds_unreached_files_only():
    lex = Lexicon(FILES)
    c = dict(candidates(lex, ["src/api/routes.ts"], "sed -n 1,9p src/api/routes.ts", "invoices table", [], {}))
    assert c.get("src/api/pay.ts") in ("load", "bm25", "table")
    assert "src/api/routes.ts" not in c
    out = rank(FILES, [{"path": "src/api/routes.ts", "score": 0.8}, {"path": "src/billing/ledger.py", "score": 0.3}],
               query="where are invoices matched", command="grep -rn match_invoices .", pattern="match_invoices")
    assert out["pointers"] and len(out["also_check"]) <= 2
    assert "src/billing/reconcile.py" in [h["path"] for h in out["pointers"] + out["also_check"]]
    assert len(out["pool"]) <= 20


def test_ast_chunks_carry_symbols():
    class Tok:
        def ids(self, t):
            return t.split()

    text = "".join(f"def f{i}():\n" + "    x = 1 2 3 4 5 6 7 8\n" * 30 for i in range(12))
    defs = [d for ds in definitions({"a.py": text}).values() for d in ds]
    out = list(chunks("a.py", text, Tok(), defs))
    assert len(out) > 1 and out[0][2].startswith("File: a.py › f0")
    # Windows end right before a definition, not mid-function.
    assert all(text.splitlines()[hi].startswith("def ") for _, hi, _ in out[:-1])


def test_last_request_reads_user_text_only(tmp_path):
    t = tmp_path / "t.jsonl"
    rows = [
        {"type": "user", "message": {"role": "user", "content": "fix the invoice matching"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}},
    ]
    t.write_text("\n".join(json.dumps(r) for r in rows))
    assert last_request(t, tmp_path / "repo") == "fix the invoice matching"
    assert last_request(t, tmp_path) == ""  # never read a transcript from inside the repo
