# Changelog

## 2026-12-22 paged reading: a first part of its own size

- `set_window(..., first=)` and `page(..., first_chars=)`: part 1 can have a
  size of its own when it reaches the reader by another way than the parts
  after it. A result that fits the first reading comes whole. Without `first`,
  paging is exactly as before (the random test gives the same parts).
- Why: in the Claude Code plugin, part 1 of the memory block rides on the
  prompt (100K limit), but parts 2 on are tool results (50K limit). With one
  size of 90,000 for the block, parts 2 and 3 of a live block (75,009 and
  62,396 characters) were reduced to a 2K preview; with one size of 45,000,
  part 1 would have held only a third of the related memories it holds at
  90,000.
- `tests/test_pager.py`: the 160 random results run again with a first size
  of 2K to 150K, plus the block case (90,000 then 45,000) and the API.

## 2026-12-22 paged reading

- `V2/memoryPager.py` and three API methods, `set_window`, `page` and
  `page_part`: a reader states its window in characters, and a result bigger
  than that comes in parts read one at a time, as a book is. Joined, the parts
  are the result exactly; parts break between memories first, then at line
  breaks; notes on each part say what it holds and how to read the next. A
  result that fits, or a reader with no window, is unchanged. Held in the
  process, never in the store.
- Why: two separate readers outgrew their windows on whole results. A mind's
  two recalls (257K and 279K characters) jammed its 131K-token engine window
  for 25 minutes (2026-12-15). Claude Code's hook limit (100K characters) cut
  48% of the plugin's memory blocks to a 2K preview, about 70% in December.
- `tests/test_pager.py`: 160 random results (memories of 0 to 195K characters,
  emoji, CJK, CR LF, runs with no line break, windows of 2K to 120K), plus the
  API on a throwaway store.

## 2026-11 memory-fixes branch

Measured on two real stores with `tools/bench_self_query.py` (for each
long-term memory, a query made of its three rarest content words; a hit is
that memory, or one with the same prompt text, in the top six). Numbers are
from those two stores, not a benchmark suite; your store will differ.

| | store A (148 memories) | store B (204 memories) |
|---|---|---|
| recall@6, before this branch | 0.14 | 0.09 |
| recall@6, this branch | 0.91 | 0.79 (same-text; 0.40 exact id, since one message was stored many times) |
| seconds per query, before | 0.3 to 0.5 idle; 5 to 20 under load | 13 to 21 under load |
| seconds per query, this branch | 0.02 | 0.02 |

### Retrieval
- Overlap hits (entity and content-word channels) are interleaved with the
  FAISS hits in rank order. They used to be appended only into the slots
  FAISS left free, which was none once the index held more than k memories,
  so the channel that works best was discarded.
- Content-word scores are weighted by inverse document frequency.
- Answer words are indexed beside prompt words (`responseWords`).
- The short-term window is scanned for exact-word overlap; the inverted
  index covers long-term memory only.
- The chain traversal skips a linked memory whose text was already placed.
- Entities are extracted by merging consecutive proper nouns instead of
  running the NLTK chunker: sub-millisecond instead of 0.3 s per call, and
  no more lowercase chat words tagged as places and people. Multi-word
  names are entities, single names are technical terms; the reverse index
  takes both. The tokenizer passes are cached per line.
- An entity whose posting list exceeds 500 memories is treated as templated
  text and skipped at query time.

### Integrity
- The window checkpoint is written after the promoted entry is popped and
  written to long-term memory, never before, and always on a promotion. An
  unclean exit used to promote that entry again on the next start and leave
  the window one over its maximum for good.
- One re-entrant lock around `queryMemory` and `addMemory`. Threaded callers
  were racing a FAISS write against a search on an unlocked index.
- A window over its maximum is drained on open, skipping entries long-term
  memory already holds.
- `counter.json` is written atomically and recovered from the FAISS count if
  found corrupt.

### Web and speed
- The stitcher links each memory to its nearest few (`ASMC_STITCH_NEIGHBOURS`,
  default 5) within `ASMC_STITCH_MAX_DIST`, instead of everything inside a
  fixed 0.40 radius, which in a tight store was everything.
- FAISS is pinned to one thread at index load (`ASMC_FAISS_THREADS`); the
  per-link searches no longer wait on OpenMP under load.
- Chain traversal resolves all linked positions in one batched search.
- A memory with `ltm_id` 0 is no longer skipped by the stitcher.

### Store location
- The word cache follows `ASMC_STORE_DIR` like the window and the long-term
  store, so two stores never share a cache.
- `create_memory(db_path=..., max_entries=...)` now takes effect; both
  arguments were accepted and ignored.

### Repository
- Runtime store files and bytecode are no longer tracked.
- `tools/migrate_store.py`, `tools/bench_self_query.py`,
  `tests/test_window_checkpoint.py`.

Existing stores: run `python tools/migrate_store.py --store <dir> --dry-run`
with the owning process stopped, then without `--dry-run`.
