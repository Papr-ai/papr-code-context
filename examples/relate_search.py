"""Local code search smoke test (not a quality benchmark).
pip install "fastembed>=0.10.0" "onnxruntime>=1.23" "relate-db" numpy
"""

import os

import numpy as np
import relate
from fastembed import TextEmbedding

# Instruction for natural-language questions only. Never prefix source text.
prefix = "Instruct: Given a code search query about a repository, retrieve the source code file that must be read or edited\nQuery:"
code = [
    "def window(xs, n): return [xs[i:i+n] for i in range(0, len(xs), n)]",
    "def flip(items): return items[::-1]",
    "def ordered_unique(xs): return list(dict.fromkeys(xs))",
    "def flatten(xss): return [x for xs in xss for x in xs]",
]
questions = [
    "Split a sequence into batches of four",
    "Reverse a list",
    "Remove duplicates without changing order",
    "Turn nested lists into a single list",
]
# Default: first run downloads ~1.1 GB. For offline runs set PAPR_MODEL_DIR
# to a local snapshot with the tokenizer, config and onnx/model_quantized.onnx.
local = os.getenv("PAPR_MODEL_DIR")
model = TextEmbedding(
    "papr-ai/papr-embed-code-1-0.6b-Q",
    **({"specific_model_path": local} if local else {}),
)
docs = np.stack(list(model.passage_embed(code)))
queries = np.stack(list(model.query_embed([prefix + text for text in questions])))
assert docs.shape == queries.shape == (4, 1024)
for vectors in (docs, queries):
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
expected = np.argmax(queries @ docs.T, axis=1).tolist()
found = []

db = relate.connect(":memory:")
for i, text in enumerate(code):
    db.execute(
        """
        CREATE (:Test {name:$name})-[:COVERS]->
            (:Fn {id:$id, code:$code, v:vector($v,1024,FLOAT32)})
    """,
        {"id": i, "name": "test_" + text.split("(")[0][4:], "code": text, "v": docs[i].tolist()},
    )
for query in queries:
    hit = db.execute(
        """
        MATCH (f:Fn)
        WITH f, vector.similarity.cosine(f.v, $q) AS score
        ORDER BY score DESC LIMIT 1
        MATCH (t:Test)-[:COVERS]->(f)
        RETURN f.id AS id, t.name AS test
    """,
        {"q": query.tolist()},
    ).fetchone()
    print("Related test:", hit["test"])
    found.append(hit["id"])

for text, idx in zip(questions, found):
    print(text, "->", code[idx])
assert found == expected, (found, expected)
print(
    "Top-1 agrees with exact cosine. Intended matches:",
    sum(i == j for i, j in enumerate(found)),
    "/ 4",
)
