# Curation Bench checks

**Use the wheel, not the source import path.** From the repo root in a fresh virtual environment:

```sh
python -m pip wheel --no-deps -w dist .
python -m pip install "$(echo dist/*.whl)[graph,mcp]"
export PAPR_MODEL_DIR="$(python -I -c 'from papr_code_context import fetch_small; print(fetch_small())')"
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0
python -I tests/smoke.py
```

This uses a temporary Git worktree, the pinned 0.6B INT8 encoder, real AST document embeddings, the configured API, a hook subprocess (hit, miss, repeat, scoped, short pattern, transcript and revocation) and MCP over stdio. No hosted decision call. No private corpus needed.

## Private replay

Use only a reviewed, authorized corpus. Set `DATA` to a private copy of the v1 dataset (`blobs.jsonl.gz`, `set.json`, `snapshots.json`), `VECS` to its matching AST vectors (`chunks.json`, `chunks.npy`, `meta.json`) and `OUT` to a new private directory **outside** the checkout. The workflow derives the cache key from the chunk export. Never publish fixtures, private paths, commands, per-row results or logs.

```sh
umask 077
mkdir -m 700 "$OUT"
python bench/product.py "$DATA" "$VECS" "$OUT/default.json"
python bench/gate.py "$OUT/default.json" --arm graph --product
python bench/gate.py "$OUT/default.json" --arm graph --product --launch
```

- Each snapshot becomes a temporary Git repository. Files must pass the wheel's path and source checks. The runner substitutes cached document vectors at the iterator only; refresh, graph/SQLite, query embedding, hook input limits, ranking, decision fallback, suppression, session state and output are the installed package. It observes pre-decision ranks without supplying labels. Each case gets a fresh session. Missing vectors fail closed.
- These are **reconstructed repo-wide Grep events**, not raw shell execution or an estimate of hook fire rate. Extract the first grep pattern without executing it, supply the recorded output and at most 1,200 characters of the user request. No rewritten queries, reasoning or answer paths. The snapshot export lacks original ignored/link metadata, and cached vectors use one header path per blob, even when paths differ. A clean, real-index run on independent worktrees is still necessary.
- Composite cases use a synthetic tree with the recorded prefixes; the product **never** opens a second root. The 39 single-root misses and 11 composite misses are reported separately. All 25 controls remain in the denominator, even when unlabelled or already printed by grep. `pool20` counts a hit in up to 20 candidates. `top3` counts only primary pointers. `harness` also counts semantic top 10 and extras; it cannot satisfy either target. `hook` timing is in-process, not cold-process latency.
- Run with `--rerank nemotron` for a provisioned local server on port 8000. For a corpus explicitly approved for remote processing **only**, `--rerank papr --allow-remote` or `--rerank jev --allow-remote` uses your environment key. Those modes can disclose requests, patterns, paths and source excerpts, including docs and tests. Use a new output filename for each run. `--arm graph_nemotron` and `--arm graph_jev` verify provider identity and reject fallback runs. No hosted key in CI.
- `curation_bench.py` with default writer queries is a historical diagnostic on a broader file set. Only its own baselines apply to it. The product baseline comes from replaying the parent (`4409046`) with the same parser and snapshot inputs, substituting cached documents for the parent's `chunks`/document embed calls; short-query failures count as misses.

The keyless arm (no decision model) must have the file in its 20-file shortlist for 41/50 misses; arms that use a decision model (Nemotron, Jev) must clear 41/50 in the first three. The historical writer comparison keeps its first-three floor. Launch checks (reported on every run, required before release, not blocking a PR) additionally require ≥49/50 pool coverage and ≥47/50 primary hits on default search, no aggregate control regression and no handler taking 6 s. The workflow fails on a miss; it does not modify branch protection. A green development-set check alone does not authorize launch. Require independent validation, review of individual control losses, real cold-hook latency and security approval before release.
