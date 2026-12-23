# Adaptive Radix Tree Index Engine

A from-scratch implementation of the **Adaptive Radix Tree (ART)** in pure
Python (standard library only for the core), built as an ordered byte-key
index engine: point lookup/insert/delete, prefix scan, range scan,
longest-prefix match, ordered iteration, bulk loading, CRC-checked
persistence, and memory accounting.

ART (Leis, Kemper & Neumann, ICDE 2013) is the index structure behind
several main-memory databases. It keeps keys in a radix tree whose inner
nodes change shape with their fanout, so sparse nodes stay tiny while
dense nodes get direct addressing. Unlike a hash table it preserves key
order, which makes prefix and range queries proportional to the answer
size instead of the whole index.

> **Honest headline:** in pure Python this does **not** beat `dict` at
> point operations (dict is about 16 to 17x faster there, see results
> below), and a bisect sorted list beats it at scans and memory. What
> ART buys you is ordered operations that a dict cannot do without a
> full scan, update costs that do not grow linearly like a sorted list,
> and 4.5x less memory than a naive trie. The point of this project is
> a correct, measured implementation of the data structure, not a claim
> to outrun CPython's C hash table.

## Features

- **Adaptive nodes** exactly as in the paper: `Node4`, `Node16`,
  `Node48` (256-byte index into a compact child array), `Node256`
  (direct 256-slot array), with growth on insert and shrinkage on delete.
- **Path compression:** each inner node stores the compressed prefix
  shared by its subtree; splits and collapses re-merge prefixes.
- **Operations:** `insert` / `search` / `delete`, `prefix_scan`,
  `prefix_count`, `range_scan` (with subtree pruning),
  `longest_prefix_match` (routing-table style), `floor` / `ceiling`,
  ordered `keys()` / `values()` / `items()`, dict-style access
  (`tree[key]`, `in`, `pop`, `setdefault`, `update`).
- **Bulk load** from sorted items: partitions the sorted run recursively
  and creates each node directly in its final size class.
- **Persistence:** binary format with magic, version, entry count and
  CRC32 over the payload; atomic save via temp file + rename; values
  encoded with a small safe codec (no pickle, loading never runs code).
- **Memory accounting:** shallow `sys.getsizeof` walk of nodes, prefixes,
  child arrays and keys, plus structural `stats()` (node-type counts,
  depth, compressed prefix bytes).
- **Correctness oracle:** randomised workloads checked operation by
  operation against a `dict` + sorted-list reference, including
  deletions, prefix-heavy keys, empty keys, and raw `0x00` / `0xFF` bytes.
- **Baselines included:** naive uncompressed trie and a bisect sorted
  list, benchmarked head to head with `dict`.

Keys are normalised to `bytes` (`str` keys are UTF-8 encoded); iteration
always yields `bytes` keys in bytewise order. Values may be any object
in memory; persistence supports `None`, `bool`, `int`, `float`, `str`,
`bytes`, `list`, `tuple` and `dict` (nested).

## Quick start

```python
from src.tree import AdaptiveRadixTree

tree = AdaptiveRadixTree()
tree.insert("tenant-042/region-ap-south/svc-auth/key-000123", {"user": 7})
tree.insert("tenant-042/region-ap-south/svc-auth/key-000124", {"user": 8})
tree.insert("tenant-007/region-eu-west/svc-media/key-000001", {"user": 9})

tree.search("tenant-042/region-ap-south/svc-auth/key-000123")   # {'user': 7}
tree.prefix_scan("tenant-042/")                                  # 2 entries, sorted
tree.range_scan("tenant-000/", "tenant-010/")                    # tenant-007 entry
tree.longest_prefix_match("tenant-042/region-ap-south/svc-auth/key-000123/extra")

tree.save("index.art")
restored = AdaptiveRadixTree.load("index.art")   # CRC verified on load
print(tree.stats())
```

Run the demo, tests, and full experiment:

```bash
python scripts/demo.py
python -m unittest discover -s tests -v     # 85 tests
python scripts/run_experiment.py             # rewrites results/ + docs/images/
```

Core has no dependencies. `requirements.txt` (numpy, matplotlib) is only
for regenerating the charts.

## Design

### Node layouts

| Node | Children | Layout | Lookup |
|---|---|---|---|
| `Node4` | 1 to 4 | sorted key list + child list | C-speed `list.index` scan |
| `Node16` | 5 to 16 | sorted key list + child list | C-speed `list.index` scan |
| `Node48` | 17 to 48 | 256-byte index array into compact child array | O(1) index |
| `Node256` | 49 to 256 | direct 256-slot child array | O(1) index |

Nodes grow when a child is added beyond capacity and shrink back when
deletions bring the count within a smaller class (256 to 48 at 48
children, 48 to 16 at 16, 16 to 4 at 4). In the paper, Node16 lookup
uses SIMD; here `list.index` gives the equivalent C-level scan.

### Path compression, splits, collapse

Each inner node stores a compressed `prefix` (bytes shared by every key
below it, excluding branch bytes) and an optional terminal leaf for a
key ending exactly there. Leaves store the full key, so search verifies
the complete key and delete can collapse safely:

- Inserting a key that diverges inside a compressed prefix **splits**
  the node at the divergence point.
- Deleting until an inner node has a single endpoint **collapses** it,
  re-merging `prefix + branch byte + child prefix`.
- Prefix scan descends directly to the subtree matching the prefix
  (including when the query ends inside a compressed prefix) and walks
  only that subtree. Range scan prunes subtrees whose path prefix puts
  every key below them outside `[lo, hi)`.

### Bulk loading

`bulk_load(sorted_items)` / `AdaptiveRadixTree.from_items(items)` build
top-down: for a sorted run, the prefix common to all keys equals the
common prefix of the first and last keys, so one pass partitions the run
by branch byte and creates each node in its final size class. Measured
at 129,434 entries/sec vs 69,311 inserts/sec for random-order insert
at n=100,000 (below).

### Persistence format

```text
magic (8B "ARTIDX01") | version u32 | count u64 | payload_len u64 | crc32 u32 | payload
payload: entries in strictly increasing key order,
         each = key_len u32 + key bytes + encoded value
```

Loading verifies magic, version, payload length, CRC32, key ordering
and exact payload consumption, then bulk-builds the tree. Corruption,
truncation and trailing bytes raise `CorruptIndexError`. Saving is
atomic (temp file in the same directory, fsync, `os.replace`).

## Results

Synthetic benchmark disclaimer: seeded generated keys, wall-clock
timings on one machine (Python 3.12.3, Linux x86-64). Absolute numbers
will differ on other hardware; ratios between structures are the
meaningful signal. Full raw data in
[`results/results.json`](results/results.json), regenerated by
`scripts/run_experiment.py`.

Workload: **n = 100,000** prefix-heavy multi-tenant keys, mean length
47.07 bytes, e.g. `tenant-042/region-ap-south/svc-auth/key-000123`.

### Throughput (operations/sec, higher is better)

| Operation | ART | dict | Sorted list (bisect) | Naive trie |
|---|---:|---:|---:|---:|
| Insert, random order | 69,311 | 1,126,034 | 42,094 | 48,681 |
| Bulk load, sorted input | 129,434 | 4,833,716 | 2,059,706 | n/a |
| Lookup hit | 270,391 | 4,705,480 | 919,219 | 216,830 |
| Delete all, random order | 135,185 | 6,496,675 | 103,960 | 125,241 |

Lookup misses (10,000 keys diverging early at `tenant-999/...`) cost
328 ns/op for ART, 226 for dict, 396 for sorted list, 568 for the trie;
early divergence makes ART misses cheap because the compressed prefix
rejects them near the root.

![Throughput](docs/images/throughput.png)

### Scans (microseconds per scan, lower is better)

| Scan | Matches | ART | dict | Sorted list | Naive trie |
|---|---:|---:|---:|---:|---:|
| Prefix `tenant-042/` | 1,000 | 389.7 | 10,080.5 | 120.3 | 2,916.0 |
| Range `tenant-040/` to `tenant-045/` | 5,000 | 6,957.9 | 8,956.0 | 725.3 | n/a |

The dict prefix scan filters all 100,000 entries (and the range scan
also sorts), so ART is about 26x faster on prefix scan. The sorted list
wins scans outright because slicing a contiguous run is C-level work;
its weakness is updates (insert/delete shift the list), where ART is
about 1.6x and 1.3x faster respectively at this size, and the gap grows
with n.

### Memory (shallow accounting, values excluded)

| Structure | Bytes/key | Total at n=100,000 |
|---|---:|---:|
| ART | 249.31 | 24,930,763 |
| dict | 132.50 | 13,249,708 |
| Sorted list | 96.09 | 9,608,716 |
| Naive trie | 1,126.11 | 112,610,696 |

![Memory per key](docs/images/memory_per_key.png)

Python object overhead dominates ART memory: 41,172 inner nodes
(33,757 Node4 + 7,415 Node16; this key family never branches wider
than 16, so Node48/Node256 appear in tests rather than here), 38,683
compressed prefix bytes, max branch depth 8, mean leaf depth 6.62.
The naive trie needs 457,211 nodes for the same keys, which is why ART
uses 4.5x less memory than the trie despite storing full keys in leaves.
In C, ART nodes are far smaller relative to keys; treat the absolute
bytes/key here as a Python artefact, not a property of the algorithm.

### Lookup latency vs n (ns/op)

| n | ART | dict | Sorted list | Naive trie |
|---:|---:|---:|---:|---:|
| 1,000 | 1,960 | 40 | 500 | 2,952 |
| 10,000 | 2,542 | 61 | 613 | 3,561 |
| 50,000 | 3,137 | 108 | 676 | 3,188 |
| 100,000 | 3,077 | 134 | 650 | 3,108 |

![Lookup latency vs n](docs/images/lookup_latency_vs_n.png)

ART lookup cost tracks key length and branching depth, not n, so it
grows slowly; dict stays in a different league throughout because it
is a C hash table doing one probe instead of a Python-level tree walk.

### Correctness and persistence

- Oracle workloads: 2 seeds x 30,000 mixed operations (insert,
  overwrite, delete hit/miss, search, prefix scan, range scan,
  longest-prefix match, full-iteration checks) against a dict +
  sorted-list reference: **0 mismatches**, final sizes 5,543 and 5,443.
  Keys are short strings over a tiny alphabet plus raw-byte keys, which
  forces constant splits, shared prefixes and delete collapses.
- Test suite: **85 tests**, all passing
  (`python -m unittest discover -s tests`).
- Persistence at n=100,000: 5,498,524 bytes serialised
  (54.99 bytes/entry), dump 0.2145 s, load 0.6609 s, round-trip
  verified entry by entry.

## Project layout

```text
src/
  nodes.py        Node4/16/48/256, Leaf, grow/shrink conversion
  tree.py         AdaptiveRadixTree: CRUD, scans, LPM, bulk load, stats
  persistence.py  CRC-checked binary format + safe value codec
  baselines.py    NaiveTrie, SortedListIndex, dict memory accounting
  oracle.py       seeded key generators + randomised oracle checker
  benchmarks.py   ART vs dict vs sorted list vs naive trie
scripts/
  demo.py             small end-to-end tour
  run_experiment.py   oracle + benchmarks + charts -> results/results.json
tests/                85 unittest tests (tree, persistence, oracle/baselines)
docs/images/          charts generated from the measured run
results/results.json  raw measured results
```

## Limitations

- Pure Python: point operations lose badly to `dict`, and scans lose
  to a sorted list's C-level slicing. Use this to learn or prototype
  ART semantics, or where ordered operations on a mutable index matter
  more than raw point speed; use a C implementation (or a database)
  for production throughput.
- Memory per key is dominated by Python object overhead (see above).
- Insert/delete recurse over branching depth; pathologically long keys
  that branch at nearly every byte can approach Python's recursion
  limit. Search and iteration are iterative.
- Single-threaded, no concurrent-read snapshot isolation; mutating
  during iteration raises `RuntimeError` instead of corrupting results.
- `floor()` currently scans the range below the key; `ceiling()` is
  pruned. `prefix_count()` walks the matching subtree (no subtree
  size counters are maintained).
- Persistence value codec supports JSON-like types plus `bytes` and
  `tuple`; arbitrary objects raise `TypeError` on save.

## References

- Leis, V., Kemper, A., Neumann, T. "The Adaptive Radix Tree: ARTful
  Indexing for Main-Memory Databases." ICDE 2013.

## License

MIT. See [LICENSE](LICENSE).
