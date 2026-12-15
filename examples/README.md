# From a question to a file to a test

`relate_search.py` uses FastEmbed 0.10+ and `relate-db` with an ephemeral graph. Set `PAPR_MODEL_DIR` to your 0.6B snapshot, including FastEmbed tokenizer metadata, or let FastEmbed download its own files. A four-function cosine scan finds a function, then follows a synthetic `COVERS` edge. This is not an indexed ANN benchmark.

`vector_stores.py` prepares **synthetic** documents, index definitions and read requests for two other backends without keys. Point `PAPR_MODEL_DIR` at the pinned 0.6B directory. By default it verifies only local ranking and request structure. The following are optional, unverified online operations: use separate, **new** test stores per model and revision. Never use production data. Vectors and paths can disclose information. Filters select a branch; they are not authorization.

```python
from vector_stores import mongo, turbopuffer
from papr_code_context import Local
import os

model = Local(os.environ["PAPR_MODEL_DIR"])  # or a separately provisioned Large

# PyMongo: db is your authenticated database with Vector Search support.
from pymongo.operations import SearchIndexModel
from uuid import uuid4

collection = db.create_collection("demo_" + uuid4().hex)
rows, definition, pipeline = mongo(model)
collection.insert_many(rows)
collection.create_search_index(
    SearchIndexModel(name="functions", type="vectorSearch", definition=definition)
)
# Wait for the search index to become queryable and the two rows to be visible.
print(list(collection.aggregate(pipeline)))

# turbopuffer: client is your authenticated SDK client in the correct region.
ns = client.namespace("demo-" + uuid4().hex)
write, query = turbopuffer(model)
ns.write(**write)
print(ns.query(**query).rows)
```

Expected top path: `billing.py`. Clean up only your new resources after inspection. See [MongoDB Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/), [turbopuffer writes](https://turbopuffer.com/docs/write) and [queries](https://turbopuffer.com/docs/query). Bring-your-own vectors do not add a hosted model to a provider's catalog.
