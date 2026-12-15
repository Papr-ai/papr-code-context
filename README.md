# Papr Code Context

**Find the file a literal search missed.** A developer preview for trusted Git repositories on macOS and Linux. Use it as a Python library, a Claude Code `PostToolUse` hook, or a read-only MCP server. No account, separate CLI or hosted database required.

```text
Grep finds a match  →  no extra output
Grep misses         →  up to three paths and line ranges, skipping recent reads
MCP code_search     →  ask explicitly, even if your agent doesn't support hooks
```

This is a standalone implementation of the [Papr Work](https://github.com/Papr-ai/paprwork) retrieval pattern. It doesn't include the full desktop graph or watch files in the background. It's neither a coding LLM nor a training service.

## Try the public example first

From a checkout of this repository, in a fresh Python 3.11 or 3.12 environment, install `python -m pip install '.[mcp]'`. Alternatively install the wheel from [Releases](https://github.com/Papr-ai/papr-code-context/releases) with the `mcp` extra. No PyPI release is assumed. Use a trusted interpreter outside the repo you intend to search.

To use the published wheel with MCP, in a fresh environment:

```sh
python -m pip install 'papr-code-context[mcp] @ https://github.com/Papr-ai/papr-code-context/releases/download/v0.1.0a2/papr_code_context-0.1.0a2-py3-none-any.whl'
```

```python
from papr_code_context import fetch_small, Local

folder = fetch_small()  # explicit ~1.13 GB download from Hugging Face
model = Local(folder)
query = model.embed('reverse a sequence of elements', query=True)
files = {'flip.py': 'def flip(xs): return xs[::-1]',
         'clock.py': 'def now(): return time.time()'}
print(max(files, key=lambda name: query @ model.embed(files[name])))  # flip.py
```

Already have the [pinned 0.6B model](https://huggingface.co/papr-ai/papr-embed-code-1-0.6b/tree/a6aa3453a8a3c6959ac1807af479c05eff0efb79)? Set `folder` to its directory with `config.json`, `tokenizer.json` and `onnx/model_quantized.onnx` instead. Setup checks the tokenizer and weight hashes. Set `HF_HUB_OFFLINE=1` for offline use after provisioning.

## Connect one trusted worktree

Use the Python API from a trusted directory. Review the tracked files first. Start small: the initial index is synchronous and embeds each chunk on CPU. It can be slow on large repositories. Indexing is never triggered by the agent.

```python
import json
from papr_code_context import setup, configured, integrations

print(setup('/absolute/path/to/your/repo', folder, consent=True))
print(configured().search('where are invoices reconciled?'))
print(json.dumps(integrations(), indent=2))
```

Copy only the `hooks` section into your **user-controlled** Claude Code settings, merging with existing hooks. The command uses your current environment's Python in isolated mode. Restart the client and check its hooks list. Only an unrestricted, zero-result built-in `Grep` at the exact configured root can add context. It ignores shell `rg`, scoped searches, unknown responses and successful matches. `Read` records the file for that session. A missed search starts a fresh process, so expect cold-start overhead. It does not read chat history. Library callers can pass a request to `hook.handle` if they have permission.

Alternatively merge the `mcpServers` section into a trusted MCP client supporting that shape, and enable it **only for that project**. `code_search(query, limit=3)` accepts no path or indexing instruction. A connected agent can query the configured repo even if started elsewhere. The client may send returned paths to its own model. Keep this in mind before using a cloud agent. The two integrations are independent; start with one.

Settings: `~/.config/papr-code-context/settings.json` (owner-only). Setup won't replace it. For distinct projects, pass `config=` to setup and provide the matching absolute `PAPR_CONTEXT_CONFIG` in the client process. Never load a config from an untrusted checkout. After edits, `configured().refresh(consent=True)` updates changed files. Unrefreshed changes are not returned. To revoke access, stop clients, call `configured().forget()`, remove that settings file and the client entries. Removing the index doesn't remove shared model weights.

### What stays local

- Default: no reranker, telemetry, new service, upload, or training. The library reads eligible tracked source in the working tree, including modified files. It excludes ignored, hidden, untracked, symlinked, multiply linked and over-256 KiB files, generated directories, non-ASCII/unsupported paths and common credential names. This is **not** secret detection. Use only repositories you are authorized to index.
- A private cache at `~/.cache/papr-code-context` stores paths, hashes, ranges, vectors and hashed session IDs, not source or prompts. Treat embeddings as sensitive. Separate worktrees, model profiles and preprocessing versions have separate caches. A maximum of 64 overlapping windows per file; very long lines are truncated. A missing/expired index never triggers a download. MCP reports a status; optional hooks fail silently.
- The default profile uses 0.6B INT8 ONNX, EOS, last-token pooling, L2 normalization and 1,024 dimensions. Documents start with the path, not a query instruction. Only queries receive `code_query`. The small demo is not a quality benchmark.

### Optional 4B and decision models

For [4B](https://huggingface.co/papr-ai/papr-embed-code-1-4b/tree/1c7d4003c610eea8310ac2f7966db3650a2f4dd3) install `.[large]`, separately provision the pinned Sentence Transformers snapshot (about 16.1 GB of weight files) on suitable hardware, then use `setup(root, folder4, consent=True, profile='4b', config=other_config)` with a different settings path. This 2,560-dimensional path is experimental. It is **not** a FastEmbed alias. No automatic fallback or model download.

Optional reranking is off. Add **one** `rerank` object to private settings only after approving the service. The service gets the query and up to 20 relative paths. Setting `snippets: true` additionally sends up to 300 characters per candidate. Only trust services permitted to receive those fields. Never commit a key.

- Local server: `"rerank": {"provider":"nemotron","consent":true,"port":8000}`. Supply your own [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) server on `127.0.0.1` supporting `/v1/systemone`. Set `model` to your served alias if needed. This does not install NVIDIA weights, verify the server's privacy or promise Mac compatibility.
- Remote: `"rerank": {"provider":"jev","consent":true}` and supply `TYPESAFE_API_KEY` through your host's secret store. This option sends data to TypeSafe. Missing key keeps local ranking.

Timeout (~1.5 s), invalid scores and service errors preserve local order. No automatic handoff between services. Both connectors have fixture tests, not a comparative benchmark. See [examples](examples/) for a graph traversal and optional external database requests.

## Verify

Install `.[test]`, run `python -m pytest -q`. No weights required. For real 0.6B inference, set `PAPR_MODEL_DIR` to the pinned snapshot and run `python -I tests/smoke.py` after installation. It uses a temporary three-file worktree, synthetic hook events and a real MCP stdio client. Client UI behavior, a live NVIDIA deployment, 4B inference and task-level savings have not been validated here.

Apache-2.0. Models and services have their own terms. Contributions welcome; use synthetic or public fixtures, never private code or logs.
