#!/usr/bin/env python3
"""Small end-to-end tour of the Adaptive Radix Tree."""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.tree import AdaptiveRadixTree


def main() -> int:
    tree = AdaptiveRadixTree()
    rows = [
        ("tenant-042/region-ap-south/svc-auth/key-000123", {"user": 7}),
        ("tenant-042/region-ap-south/svc-auth/key-000124", {"user": 8}),
        ("tenant-042/region-ap-south/svc-billing/key-000001", {"user": 9}),
        ("tenant-007/region-eu-west/svc-media/key-000001", {"user": 10}),
        ("10.", "route-a"),
        ("10.1.", "route-b"),
    ]
    for key, value in rows:
        tree.insert(key, value)

    print("size:", len(tree))
    print("lookup:", tree.search("tenant-042/region-ap-south/svc-auth/key-000123"))
    print("prefix scan tenant-042/:")
    for key, value in tree.prefix_scan("tenant-042/"):
        print("  ", key.decode(), value)
    print("range scan tenant-000/ .. tenant-010/:",
          [k.decode() for k, _ in tree.range_scan("tenant-000/", "tenant-010/")])
    print("longest prefix match 10.1.2.3:", tree.longest_prefix_match("10.1.2.3"))
    print("stats:", tree.stats())

    tree.delete("10.")
    print("after deleting 10. , LPM 10.9.9.9:", tree.longest_prefix_match("10.9.9.9"))

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "index.art")
        tree.save(path)
        restored = AdaptiveRadixTree.load(path)
        print("persistence round-trip ok:",
              list(restored.items()) == list(tree.items()),
              f"({os.path.getsize(path)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
