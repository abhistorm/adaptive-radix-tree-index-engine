"""Benchmarks: ART vs dict vs bisect sorted list vs naive trie.

All keys are synthetic (seeded generators in ``src/oracle.py``).
Timings are wall-clock on the machine that ran the experiment;
absolute numbers will differ elsewhere, ratios are the point.
Each timed phase runs the operation over the full key set (or a
stated repeat count) and reports throughput and per-op latency.
"""

from __future__ import annotations

import random
import statistics
import time
from typing import Callable, Dict, List

from .baselines import NaiveTrie, SortedListIndex, dict_memory_bytes
from .oracle import prefix_heavy_keys
from .tree import AdaptiveRadixTree

__all__ = ["run_benchmarks"]


def _timeit(fn: Callable[[], object], repeats: int = 1) -> float:
    """Best-of-``repeats`` wall time in seconds for one call of fn."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def _throughput(ops: int, seconds: float) -> dict:
    return {
        "ops": ops,
        "seconds": round(seconds, 6),
        "ops_per_second": round(ops / seconds) if seconds > 0 else None,
        "ns_per_op": round(seconds / ops * 1e9) if ops else None,
    }


def _build_art(keys, values):
    tree = AdaptiveRadixTree()
    for k, v in zip(keys, values):
        tree.insert(k, v)
    return tree


def _build_trie(keys, values):
    trie = NaiveTrie()
    for k, v in zip(keys, values):
        trie.insert(k, v)
    return trie


def run_benchmarks(n: int = 100_000, seed: int = 42) -> dict:
    keys = prefix_heavy_keys(n, seed=seed)
    values = list(range(n))
    rng = random.Random(seed + 1)
    shuffled = list(zip(keys, values))
    rng.shuffle(shuffled)
    shuffled_keys = [k for k, _ in shuffled]
    shuffled_values = [v for _, v in shuffled]
    miss_keys = [b"tenant-999/region-xx/svc-none/key-%06d" % i for i in range(10_000)]

    results: Dict[str, dict] = {}

    # ---- insert (random order) -------------------------------------
    insert_seconds = {
        "art": _timeit(lambda: _build_art(shuffled_keys, shuffled_values)),
        "dict": _timeit(lambda: dict(zip(shuffled_keys, shuffled_values))),
        "sorted_list": _timeit(
            lambda: _insert_sorted(shuffled_keys, shuffled_values)
        ),
        "naive_trie": _timeit(lambda: _build_trie(shuffled_keys, shuffled_values)),
    }

    # Structures kept for lookup / scan / memory phases.
    art = _build_art(keys, values)
    plain = dict(zip(keys, values))
    sorted_index = SortedListIndex()
    sorted_index.bulk_load_sorted(zip(keys, values))
    trie = _build_trie(keys, values)

    # ---- bulk load (sorted input) ----------------------------------
    sorted_pairs = sorted(zip(keys, values))
    bulk_seconds = {
        "art": _timeit(lambda: AdaptiveRadixTree.from_items(sorted_pairs)),
        "dict": _timeit(lambda: dict(sorted_pairs)),
        "sorted_list": _timeit(lambda: _bulk_sorted(sorted_pairs)),
    }

    # ---- lookup hit / miss ------------------------------------------
    lookup_keys = shuffled_keys  # every key once, random order
    lookup_seconds = {
        "art": _timeit(lambda: [art.search(k) for k in lookup_keys]),
        "dict": _timeit(lambda: [plain.get(k) for k in lookup_keys]),
        "sorted_list": _timeit(
            lambda: [sorted_index.search(k) for k in lookup_keys]
        ),
        "naive_trie": _timeit(lambda: [trie.search(k) for k in lookup_keys]),
    }
    miss_seconds = {
        "art": _timeit(lambda: [art.search(k) for k in miss_keys]),
        "dict": _timeit(lambda: [plain.get(k) for k in miss_keys]),
        "sorted_list": _timeit(
            lambda: [sorted_index.search(k) for k in miss_keys]
        ),
        "naive_trie": _timeit(lambda: [trie.search(k) for k in miss_keys]),
    }

    # ---- prefix scan -------------------------------------------------
    prefix = b"tenant-042/"
    expected_matches = sum(1 for k in keys if k.startswith(prefix))
    scan_repeats = {"art": 200, "dict": 20, "sorted_list": 200, "naive_trie": 200}

    def dict_prefix_scan():
        return [(k, v) for k, v in plain.items() if k.startswith(prefix)]

    assert len(art.prefix_scan(prefix)) == expected_matches
    assert len(sorted_index.prefix_scan(prefix)) == expected_matches
    assert len(trie.prefix_scan(prefix)) == expected_matches
    assert len(dict_prefix_scan()) == expected_matches

    prefix_seconds = {
        "art": _timeit(
            lambda: [art.prefix_scan(prefix) for _ in range(scan_repeats["art"])]
        )
        / scan_repeats["art"],
        "dict": _timeit(
            lambda: [dict_prefix_scan() for _ in range(scan_repeats["dict"])]
        )
        / scan_repeats["dict"],
        "sorted_list": _timeit(
            lambda: [
                sorted_index.prefix_scan(prefix)
                for _ in range(scan_repeats["sorted_list"])
            ]
        )
        / scan_repeats["sorted_list"],
        "naive_trie": _timeit(
            lambda: [trie.prefix_scan(prefix) for _ in range(scan_repeats["naive_trie"])]
        )
        / scan_repeats["naive_trie"],
    }

    # ---- range scan --------------------------------------------------
    lo, hi = b"tenant-040/", b"tenant-045/"
    range_matches = len(art.range_scan(lo, hi))
    range_seconds = {
        "art": _timeit(lambda: [art.range_scan(lo, hi) for _ in range(50)]) / 50,
        "sorted_list": _timeit(
            lambda: [_sorted_range(sorted_index, lo, hi) for _ in range(50)]
        )
        / 50,
        "dict": _timeit(
            lambda: [
                sorted((k, v) for k, v in plain.items() if lo <= k < hi)
                for _ in range(10)
            ]
        )
        / 10,
    }

    # ---- delete (all keys, random order; fresh structure each) -----
    def delete_art():
        tree = _build_art(keys, values)
        start = time.perf_counter()
        for k in shuffled_keys:
            tree.delete(k)
        assert len(tree) == 0
        return time.perf_counter() - start

    def delete_dict():
        d = dict(zip(keys, values))
        start = time.perf_counter()
        for k in shuffled_keys:
            del d[k]
        return time.perf_counter() - start

    def delete_sorted():
        idx = SortedListIndex()
        idx.bulk_load_sorted(zip(keys, values))
        start = time.perf_counter()
        for k in shuffled_keys:
            idx.delete(k)
        return time.perf_counter() - start

    def delete_trie():
        t = _build_trie(keys, values)
        start = time.perf_counter()
        for k in shuffled_keys:
            t.delete(k)
        assert len(t) == 0
        return time.perf_counter() - start

    delete_seconds = {
        "art": delete_art(),
        "dict": delete_dict(),
        "sorted_list": delete_sorted(),
        "naive_trie": delete_trie(),
    }

    # ---- memory -------------------------------------------------------
    memory = {
        "art": art.memory_bytes(),
        "dict": dict_memory_bytes(plain),
        "sorted_list": sorted_index.memory_bytes(),
        "naive_trie": trie.memory_bytes(),
    }

    # ---- lookup latency vs n -----------------------------------------
    scaling = []
    for size in (1_000, 10_000, 50_000, n):
        sub_keys = prefix_heavy_keys(size, seed=seed)
        sub_values = list(range(size))
        probe = sub_keys[:: max(1, size // 5_000)][:5_000]
        reps = max(1, 20_000 // max(1, len(probe)))
        s_art = _build_art(sub_keys, sub_values)
        s_dict = dict(zip(sub_keys, sub_values))
        s_sorted = SortedListIndex()
        s_sorted.bulk_load_sorted(zip(sub_keys, sub_values))
        s_trie = _build_trie(sub_keys, sub_values)
        ops = len(probe) * reps
        def probe_time(search):
            def run():
                for _ in range(reps):
                    for k in probe:
                        search(k)
            return round(_timeit(run) / ops * 1e9)

        scaling.append(
            {
                "n": size,
                "probe_ops": ops,
                "art_ns_per_lookup": probe_time(s_art.search),
                "dict_ns_per_lookup": probe_time(s_dict.get),
                "sorted_list_ns_per_lookup": probe_time(s_sorted.search),
                "naive_trie_ns_per_lookup": probe_time(s_trie.search),
            }
        )

    stats = art.stats()
    results = {
        "n": n,
        "seed": seed,
        "key_family": "prefix-heavy multi-tenant keys, e.g. "
        "tenant-042/region-ap-south/svc-auth/key-000123",
        "mean_key_length_bytes": round(
            statistics.mean(len(k) for k in keys), 2
        ),
        "insert_random_order": {
            name: _throughput(n, sec) for name, sec in insert_seconds.items()
        },
        "bulk_load_sorted": {
            name: _throughput(n, sec) for name, sec in bulk_seconds.items()
        },
        "lookup_hit": {
            name: _throughput(n, sec) for name, sec in lookup_seconds.items()
        },
        "lookup_miss": {
            name: _throughput(len(miss_keys), sec)
            for name, sec in miss_seconds.items()
        },
        "delete_all_random_order": {
            name: _throughput(n, sec) for name, sec in delete_seconds.items()
        },
        "prefix_scan": {
            "prefix": prefix.decode(),
            "matches": expected_matches,
            "repeats_averaged": scan_repeats,
            "seconds_per_scan": {
                name: round(sec, 6) for name, sec in prefix_seconds.items()
            },
            "microseconds_per_scan": {
                name: round(sec * 1e6, 1) for name, sec in prefix_seconds.items()
            },
        },
        "range_scan": {
            "lo": lo.decode(),
            "hi": hi.decode(),
            "matches": range_matches,
            "microseconds_per_scan": {
                name: round(sec * 1e6, 1) for name, sec in range_seconds.items()
            },
        },
        "memory_bytes_excluding_values": memory,
        "memory_bytes_per_key_excluding_values": {
            name: round(total / n, 2) for name, total in memory.items()
        },
        "art_structure": stats,
        "naive_trie_node_count": trie.node_count(),
        "lookup_latency_vs_n": scaling,
    }
    return results


def _insert_sorted(keys, values) -> SortedListIndex:
    idx = SortedListIndex()
    for k, v in zip(keys, values):
        idx.insert(k, v)
    return idx


def _bulk_sorted(pairs) -> SortedListIndex:
    idx = SortedListIndex()
    idx.bulk_load_sorted(pairs)
    return idx


def _sorted_range(idx: SortedListIndex, lo: bytes, hi: bytes):
    import bisect

    left = bisect.bisect_left(idx._keys, lo)
    right = bisect.bisect_left(idx._keys, hi)
    return list(zip(idx._keys[left:right], idx._values[left:right]))
