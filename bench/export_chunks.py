"""Curation Bench, step 1 for this package: cut every corpus blob with THIS package's chunker (AST-aware windows with
`File: path › Class › def` headers), so the GPU step embeds the chunks this package would index.

  python bench/export_chunks.py <dataDir> <tokenizer.json>

Writes <dataDir>/chunks.jsonl.gz ({blob, chunk, line_start, line_end, text}), the same layout Papr Work's
export-chunks.mts writes, so embed_chunks.py / run_gpu.sh run unchanged. Prints the sha used as the vectors key.
"""

import gzip
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tokenizers import Tokenizer  # noqa: E402

from papr_code_context.graph import definitions  # noqa: E402
from papr_code_context.index import chunks  # noqa: E402

TEXT = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py", ".go", ".md", ".html", ".css", ".json", ".sql", ".sh")


class Tok:
    def __init__(self, path):
        self.tok = Tokenizer.from_file(path)

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids


def main():
    data, tok_path = sys.argv[1], sys.argv[2]
    tok = Tok(tok_path)
    out_path = os.path.join(data, "chunks.jsonl.gz")
    h = hashlib.sha256()
    blobs = n = skipped = 0
    with gzip.open(os.path.join(data, "blobs.jsonl.gz"), "rt") as src, gzip.open(out_path, "wt") as out:
        for line in src:
            b = json.loads(line)
            path, text = b["path"], b["text"]
            if not path.endswith(TEXT) or len(text.encode()) > 400_000 or not text.strip():
                skipped += 1
                continue
            defs = [d for ds in definitions({path: text}).values() for d in ds]
            for i, (lo, hi, doc) in enumerate(chunks(path, text, tok, defs)):
                row = json.dumps({"blob": b["blob"], "chunk": i, "line_start": lo, "line_end": hi, "text": doc})
                out.write(row + "\n")
                h.update(row.encode())
                n += 1
            blobs += 1
    print(json.dumps({"blobs": blobs, "chunks": n, "skipped": skipped, "sha": h.hexdigest()[:12]}))


if __name__ == "__main__":
    main()
