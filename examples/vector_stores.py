"""Build MongoDB and turbopuffer requests from the same local vectors. No writes on import/run."""

import os

from papr_code_context import Local


def example(model):
    code = {
        "billing.py": "def total(invoices): return sum(i.amount for i in invoices)",
        "format.py": "def heading(s): return s.strip().title()",
    }
    docs = [
        dict(id=i + 1, repo="sample", branch="main", path=p, vector=model.embed(t).tolist())
        for i, (p, t) in enumerate(code.items())
    ]
    q = model.embed("sum invoice amounts", query=True).tolist()
    return docs, q


def mongo(model):
    docs, q = example(model)
    fields = [
        {"type": "vector", "path": "vector", "numDimensions": model.dim, "similarity": "cosine"},
        {"type": "filter", "path": "repo"},
        {"type": "filter", "path": "branch"},
    ]
    pipeline = [
        {
            "$vectorSearch": {
                "index": "functions",
                "path": "vector",
                "queryVector": q,
                "limit": 1,
                "exact": True,
                "filter": {"$and": [{"repo": {"$eq": "sample"}}, {"branch": {"$eq": "main"}}]},
            }
        },
        {"$project": {"_id": 0, "path": 1, "similarity": {"$meta": "vectorSearchScore"}}},
    ]
    return docs, {"fields": fields}, pipeline


def turbopuffer(model):
    docs, q = example(model)
    write = {"upsert_rows": docs, "distance_metric": "cosine_distance"}
    query = {
        "rank_by": ("vector", "ANN", q),
        "top_k": 1,
        "include_attributes": ["path"],
        "filters": ("And", [("repo", "Eq", "sample"), ("branch", "Eq", "main")]),
    }
    return write, query


if __name__ == "__main__":
    model = Local(os.environ["PAPR_MODEL_DIR"])
    docs, index, pipe = mongo(model)
    write, query = turbopuffer(model)
    assert (
        index["fields"][0]["numDimensions"]
        == len(docs[0]["vector"])
        == len(query["rank_by"][2])
        == 1024
    )
    assert len(write["upsert_rows"]) == 2 and pipe[0]["$vectorSearch"]["exact"]
    q = query["rank_by"][2]
    hit = max(docs, key=lambda d: sum(x * y for x, y in zip(d["vector"], q)))
    assert hit["path"] == "billing.py"
    print("Local cosine:", hit["path"], "· requests prepared, neither service contacted")
