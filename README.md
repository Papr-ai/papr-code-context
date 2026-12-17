# Papr Code Context

**Find the file a literal search missed.** A developer preview for trusted Git repositories on macOS and Linux. Use it as a Python library, a Claude Code `PostToolUse` hook, or a read-only MCP server. No account, separate CLI or hosted database required.

```text
Scoped grep (a file, a glob)   →  no extra output
Repo-wide grep, hit or miss    →  3 pointers (path:lines + symbol + why) and up to 2 "also check" files
MCP code_search                →  ask explicitly, even if your agent doesn't support hooks
```

This is the [Papr Work](https://github.com/Papr-ai/paprwork) code-search harness as a standalone package:

| Stage | What it does |
|---|---|
| **papr-embed-code** | 0.6B INT8 on CPU (4B optional). Chunks end at function/class boundaries and carry `File: path › Class › def`. The query is the grep pattern as words + the user's latest message. |
| **Code graph** | tree-sitter (Python, TypeScript, TSX, JavaScript; regex fallback incl. Go) → definitions with line ranges, imports, re-export links. Stored in the same SQLite file as the vectors. |
| **Fusion (v1.1)** | papr-embed finds the area; files that define a searched symbol or link to strong hits move up. Tests, docs and re-export files never rank. |
| **Also check (v2)** | Up to 2 files semantic search couldn't reach: exact words (BM25), files the command names and what they load, definitions + callers, SQL table users, doc → code mentions. Weighted reciprocal-rank fusion; it adds, never removes. |
| **Decision (v2.1)** | One call scores the top 20 against the user's request; its top 3 become the pointers. Jev (Papr or TypeSafe) or NVIDIA Nemotron Decision 8B on your own machine. Over 1.5 s or any error → the graph's order. **No score cutoff**: a fixed 0.7 threshold hid the needed file in 31 of 50 grep misses. |

### Curation Bench (50 real grep misses + 25 controls from Papr Work sessions)

Same rows, same chunk vectors and the same writer queries as Papr Work's CI gate. Needed file …

| Arm | in semantic top 10 | in top 10 + pointers + also check | **in the 3 pointers** | ranked first |
|---|---|---|---|---|
| papr-embed alone (v0.1 of this package) | 42 / 50 | 42 | 34 | 18 |
| + code graph + also check (no decision model) | 42 | 45 | 33 | 18 |
| **+ Jev decision (default when a key is set)** | 42 | **46** | **42** | **33** |
| Papr Work TypeScript reference, + Jev | 42 | 46 | 41 | 30 |

Controls (grep already found it): 16 → 17 of 25 in the harness, 14 → 16 in the 3 pointers: nothing that worked got worse. tree-sitter and the regex parser score the same here; tree-sitter adds methods' classes and arrow functions for the chunk headers. Jev p50 0.33 s, p90 0.44 s, 0 fallbacks. The dataset contains private source, so it stays in a private bucket; `bench/curation_bench.py` is the runner. Not yet measured: this package's AST chunker (the bench uses the desktop chunk vectors) and Nemotron on this set.

It's neither a coding LLM nor a training service, and it doesn't watch files in the background.

## Try the public example first

From a checkout of this repository, in a fresh Python 3.11 or 3.12 environment, install `python -m pip install '.[mcp,graph]'`. Alternatively install the wheel from [Releases](https://github.com/Papr-ai/papr-code-context/releases) with the `mcp` extra. No PyPI release is assumed. Use a trusted interpreter outside the repo you intend to search.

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

Copy only the `hooks` section into your **user-controlled** Claude Code settings, merging with existing hooks. The command uses your current environment's Python in isolated mode. Restart the client and check its hooks list. Only an unrestricted built-in `Grep` at the exact configured root can add context (by default with or without matches; `fire: "miss"` limits it to zero results). It ignores shell `rg`, scoped searches and unknown responses. `Read` records the file for that session. A missed search starts a fresh process, so expect cold-start overhead. With `use_request` on it reads the newest user message from the session transcript Claude Code passes to the hook; nothing else from chat history. Library callers can pass a request to `hook.handle` if they have permission.

Alternatively merge the `mcpServers` section into a trusted MCP client supporting that shape, and enable it **only for that project**. `code_search(query, limit=3)` accepts no path or indexing instruction. A connected agent can query the configured repo even if started elsewhere. The client may send returned paths to its own model. Keep this in mind before using a cloud agent. The two integrations are independent; start with one.

Settings: `~/.config/papr-code-context/settings.json` (owner-only). Setup won't replace it. For distinct projects, pass `config=` to setup and provide the matching absolute `PAPR_CONTEXT_CONFIG` in the client process. Never load a config from an untrusted checkout. After edits, `configured().refresh(consent=True)` updates changed files. Unrefreshed changes are not returned. To revoke access, stop clients, call `configured().forget()`, remove that settings file and the client entries. Removing the index doesn't remove shared model weights.

### What stays local

- No telemetry, upload or training. The only network call is the decision pass you configured (`rerank`); `rerank=None` keeps everything local. The library reads eligible tracked source in the working tree, including modified files. It excludes ignored, hidden, untracked, symlinked, multiply linked and over-256 KiB files, generated directories, non-ASCII/unsupported paths and common credential names. This is **not** secret detection. Use only repositories you are authorized to index.
- A private cache at `~/.cache/papr-code-context` stores paths, hashes, ranges, vectors, definition names with line ranges, import edges and hashed session IDs, not source or prompts. Treat embeddings as sensitive. Separate worktrees, model profiles and preprocessing versions have separate caches. Up to 64 windows per file (≤ 900 tokens, preferring to end at a top-level definition); very long lines are truncated. A missing/expired index never triggers a download. MCP reports a status; optional hooks fail silently.
- The default profile uses 0.6B INT8 ONNX, EOS, last-token pooling, L2 normalization and 1,024 dimensions. Documents start with the path, not a query instruction. Only queries receive `code_query`. The small demo is not a quality benchmark.

### Options and our defaults

`setup(root, folder, consent=True, rerank="auto", fire="repo_wide", use_request=True)`

| Setting | Our default (best on the bench) | Alternatives |
|---|---|---|
| `rerank` | `"auto"`: the local graph order. No model call, no key, no hosted service. | `"nemotron"` (NVIDIA's open model on your own machine, no key), `"jev"` / `"papr"` (Jev, with **your own** key) |
| `fire` | `"repo_wide"`: every unscoped grep, hit or miss | `"miss"`: only when grep found nothing |
| `use_request` | `True`: read the newest user message from the Claude Code transcript (read-only, tail only) | `False`: the grep pattern alone (35 vs 44 of 50 misses recovered) |
| graph parser | tree-sitter when `.[graph]` is installed | regex fallback, no extra dependency |

With the default, nothing leaves your machine and no model is called. With `"nemotron"` the model runs on your own loopback server. If you choose Jev, `consent=True` also approves sending the query, your latest message, the grep command, up to 20 relative paths and 900-character snippets to that service. We never provide or bundle a key.

### Optional 4B and decision models

For [4B](https://huggingface.co/papr-ai/papr-embed-code-1-4b/tree/1c7d4003c610eea8310ac2f7966db3650a2f4dd3) install `.[large]`, separately provision the pinned Sentence Transformers snapshot (about 16.1 GB of weight files) on suitable hardware, then use `setup(root, folder4, consent=True, profile='4b', config=other_config)` with a different settings path. This 2,560-dimensional path is experimental. It is **not** a FastEmbed alias. No automatic fallback or model download.

A decision service gets the query, the user's latest message, the grep command and up to 20 relative paths with 900-character snippets (`"snippets": false` sends paths only, which scores lower). Only trust services permitted to receive those fields. Never commit a key.

#### Open, keyless option: NVIDIA Nemotron 3.5 Decision 8B on your machine

[`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) v1.0 (revision `cb83b363e8cb`, released 2026-12-15, [OpenMDW-1.1](https://openmdw.ai/license/1-1/)). Hosted by NVIDIA at [build.nvidia.com](https://build.nvidia.com/nvidia/nemotron-3.5-decision-8b); this package only talks to a server on `127.0.0.1`. With `rerank="nemotron"` the hook checks `127.0.0.1:8080` then `:8000` once (results cached 10 minutes), trusts only a server whose `/v1/models` names a Nemotron Decision model, and never starts one for you. It uses throughput layout and a 3 s budget by default.

Curation Bench, same 50 grep misses and chunk vectors as the Jev row above, one NVIDIA L4, vLLM, BF16:

| Layout | needed file in the 3 pointers | ranked first | latency p50 / p90 |
|---|---|---|---|
| graph only (default) | 33 / 50 | 18 | none |
| Nemotron, throughput layout | **40** | **33** | 2.3 s / 2.8 s |
| Nemotron, accuracy layout | 36 (20 of 75 timed out at 30 s) | 30 | 25 s / 30 s |
| Jev (your own key) | 42 | 33 | 0.33 s / 0.44 s |

On an L4 it misses the 1.5 s budget we use for Jev, and it is 2 rows short of our 41/50 bar, so it's opt-in rather than the default. Faster GPUs (Hopper, Blackwell + NVFP4) should be quicker; we haven't measured them.

- **Linux + NVIDIA GPU (official, Ampere or newer, ~17 GB BF16):**
  `docker run --rm --gpus all -p 127.0.0.1:8000:8000 vllm/vllm-openai:nemotron-3.5-decision-8b nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --dtype bfloat16 --max-model-len 16384 --max-num-batched-tokens 16384`
  or `transformers serve nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --trust-remote-code --device cuda:0 --dtype bfloat16 --host 127.0.0.1 --port 8000` (Transformers 5.23.x).
- **Mac / CPU (community conversion, not from NVIDIA):** llama.cpp b13263 or later with [`dbirks/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`](https://huggingface.co/dbirks/NVIDIA-Nemotron-3.5-Decision-8B-GGUF):
  `llama-server -hf dbirks/NVIDIA-Nemotron-3.5-Decision-8B-GGUF:Q8_0 -ngl 999 --host 127.0.0.1 --port 8080 --ctx-size 16384 --batch-size 16384 --ubatch-size 16384` (Q8_0 ≈ 9 GB; Q4_K_M ≈ 5.2 GB for 16 GB machines).

Pin a port explicitly with `"rerank": {"provider":"nemotron","consent":true,"port":8000}`; `"layout": "throughput"` reads all 20 candidates in one pass (faster, can change scores).

#### Optional: Jev (bring your own key)

`"rerank": {"provider":"jev","consent":true}` with **your own** `TYPESAFE_API_KEY`, or `"papr"` with your own `PAPR_API_KEY`. Never picked automatically, even if those keys are in your environment. Missing key keeps local ranking.

Timeout (~1.5 s), invalid scores and service errors preserve local order. No automatic handoff between services. Both connectors have fixture tests, not a comparative benchmark. See [examples](examples/) for a graph traversal and optional external database requests.

## Verify

Install `.[test]`, run `python -m pytest -q`. No weights required. For real 0.6B inference, set `PAPR_MODEL_DIR` to the pinned snapshot and run `python -I tests/smoke.py` after installation. It uses a temporary three-file worktree, synthetic hook events and a real MCP stdio client. Client UI behavior, a live NVIDIA deployment, 4B inference and task-level savings have not been validated here.

Apache-2.0. Models and services have their own terms. Contributions welcome; use synthetic or public fixtures, never private code or logs.
