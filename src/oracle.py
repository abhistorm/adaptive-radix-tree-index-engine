"""Randomised correctness oracle: ART vs dict + sorted-list reference.

Every operation in a seeded random workload is applied to both the
AdaptiveRadixTree and a plain ``dict``; scans are checked against
``sorted(dict.items())``. Any divergence raises ``AssertionError``
with the operation that caused it.
"""

from __future__ import annotations

import bisect
import random
import string
from typing import List, Tuple

from .tree import AdaptiveRadixTree

__all__ = [
    "prefix_heavy_keys",
    "random_hex_keys",
    "url_like_keys",
    "sequential_keys",
    "run_oracle_workload",
]


def prefix_heavy_keys(n: int, seed: int = 42) -> List[bytes]:
    """Multi-tenant style keys with long shared prefixes.

    ``tenant-042/region-ap-south/svc-auth/key-000123`` -- 100 tenants,
    so a tenant prefix matches about n/100 keys.
    """
    rng = random.Random(seed)
    regions = ["ap-south", "eu-west", "us-east", "ap-north", "sa-east"]
    services = ["auth", "billing", "search", "media", "notify", "ledger"]
    keys = []
    for i in range(n):
        keys.append(
            (
                f"tenant-{i % 100:03d}/region-{regions[rng.randrange(len(regions))]}"
                f"/svc-{services[rng.randrange(len(services))]}"
                f"/key-{i:06d}"
            ).encode()
        )
    return keys


def random_hex_keys(n: int, seed: int = 7, length: int = 24) -> List[bytes]:
    rng = random.Random(seed)
    alphabet = "0123456789abcdef"
    seen = set()
    keys = []
    while len(keys) < n:
        key = "".join(rng.choice(alphabet) for _ in range(length)).encode()
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def url_like_keys(n: int, seed: int = 11) -> List[bytes]:
    rng = random.Random(seed)
    hosts = ["api.example.com", "cdn.example.com", "www.example.org"]
    words = ["users", "orders", "items", "v1", "v2", "admin", "public"]
    keys = []
    for i in range(n):
        depth = rng.randint(2, 4)
        path = "/".join(rng.choice(words) for _ in range(depth))
        keys.append(f"https://{rng.choice(hosts)}/{path}/{i}".encode())
    return keys


def sequential_keys(n: int) -> List[bytes]:
    return [f"key-{i:08d}".encode() for i in range(n)]


def _random_key(rng: random.Random) -> bytes:
    """Short keys over a tiny alphabet: forces splits, shared prefixes,
    keys that are prefixes of other keys, and node collapse on delete."""
    style = rng.random()
    if style < 0.55:
        length = rng.randint(0, 8)
        return "".join(rng.choice("abc") for _ in range(length)).encode()
    if style < 0.8:
        length = rng.randint(1, 12)
        return "".join(rng.choice(string.ascii_lowercase[:6]) for _ in range(length)).encode()
    # Raw bytes incl. 0x00 and 0xFF edge bytes.
    length = rng.randint(0, 6)
    return bytes(rng.choice((0, 1, 97, 98, 254, 255)) for _ in range(length))


def run_oracle_workload(
    operations: int = 30_000, seed: int = 1234
) -> dict:
    """Run a mixed random workload, verifying every operation.

    Returns a summary dict; raises AssertionError on any mismatch.
    """
    rng = random.Random(seed)
    tree = AdaptiveRadixTree()
    oracle: dict = {}
    sorted_keys: list = []  # maintained with bisect; the sorted oracle
    counts = {
        "insert": 0,
        "overwrite": 0,
        "delete_hit": 0,
        "delete_miss": 0,
        "search_hit": 0,
        "search_miss": 0,
        "prefix_scan": 0,
        "range_scan": 0,
        "longest_prefix_match": 0,
        "full_iteration_check": 0,
    }

    for step in range(operations):
        roll = rng.random()
        key = _random_key(rng)
        if roll < 0.42:
            value = rng.randint(0, 10**9)
            was_present = key in oracle
            added = tree.insert(key, value)
            if not was_present:
                bisect.insort(sorted_keys, key)
            oracle[key] = value
            assert added == (not was_present), (step, key, added, was_present)
            counts["overwrite" if was_present else "insert"] += 1
        elif roll < 0.62:
            expected = key in oracle
            deleted = tree.delete(key)
            if expected:
                del sorted_keys[bisect.bisect_left(sorted_keys, key)]
            oracle.pop(key, None)
            assert deleted == expected, (step, key, deleted, expected)
            counts["delete_hit" if expected else "delete_miss"] += 1
        elif roll < 0.78:
            got = tree.search(key, default=None)
            expected = oracle.get(key)
            assert got == expected, (step, key, got, expected)
            assert (key in tree) == (key in oracle), (step, key)
            counts["search_hit" if key in oracle else "search_miss"] += 1
        elif roll < 0.86:
            prefix = key[: rng.randint(0, len(key))] if key else b""
            lo_i = bisect.bisect_left(sorted_keys, prefix)
            stripped = prefix.rstrip(b"\xff")
            if stripped:
                hi_key = stripped[:-1] + bytes((stripped[-1] + 1,))
                hi_i = bisect.bisect_left(sorted_keys, hi_key)
            else:
                hi_i = len(sorted_keys)
            expected = [(k, oracle[k]) for k in sorted_keys[lo_i:hi_i]]
            if len(expected) > 200:
                # Verify head + total count instead of materialising
                # thousands of rows on every scan.
                assert tree.prefix_scan(prefix, limit=200) == expected[:200], step
            else:
                assert tree.prefix_scan(prefix) == expected, (step, prefix)
            if len(expected) <= 200 or step % 10 == 0:
                assert tree.prefix_count(prefix) == len(expected), (step, prefix)
            counts["prefix_scan"] += 1
        elif roll < 0.93:
            lo = _random_key(rng)
            hi = _random_key(rng)
            if lo > hi:
                lo, hi = hi, lo
            lo_i = bisect.bisect_left(sorted_keys, lo)
            hi_i = bisect.bisect_left(sorted_keys, hi)
            expected = [(k, oracle[k]) for k in sorted_keys[lo_i:hi_i]]
            if len(expected) > 200:
                assert tree.range_scan(lo, hi, limit=200) == expected[:200], step
            else:
                assert tree.range_scan(lo, hi) == expected, (step, lo, hi)
            counts["range_scan"] += 1
        elif roll < 0.995:
            query = key + _random_key(rng)
            got = tree.longest_prefix_match(query)
            best = None
            for end in range(len(query), -1, -1):
                if query[:end] in oracle:
                    best = query[:end]
                    break
            if best is not None:
                assert got == (best, oracle[best]), (step, query, got, best)
            else:
                assert got is None, (step, query, got)
            counts["longest_prefix_match"] += 1
        else:
            assert list(tree.items()) == [(k, oracle[k]) for k in sorted_keys], step
            assert len(tree) == len(oracle), step
            counts["full_iteration_check"] += 1

    assert list(tree.items()) == [(k, oracle[k]) for k in sorted_keys]
    assert len(tree) == len(oracle)
    return {
        "operations": operations,
        "seed": seed,
        "final_size": len(oracle),
        "operation_counts": counts,
        "mismatches": 0,
    }
