## Ticket
Ticket: #

## What changed and why


## How I tested it
- [ ] Offline tests pass (`python -m pytest -q`) and CI is green on the latest run
- [ ] Curation Bench result posted (if ranking, chunking or the model changed)

## Impact
Write "none" if it doesn't apply. Give numbers where you have them.
- **Speed:** hook latency (p50/p90) and index time, before/after.
- **Memory and payload size:** peak RSS, cache size, what a decision service receives.
- **Security:** new inputs, files read, network calls, keys or secrets; what leaves the machine and when.
- **Data:** cache schema changes (does the cache key change?); works with existing caches.
- **Rollback:** revert is enough, or users must clear the cache.

## Risk
- [ ] Touches what is sent off the machine, consent, key handling, or CI workflows (needs a careful review)

<!-- Process: every PR links a ticket. main is protected: merging needs passing checks and an approval from someone other than the author. -->
