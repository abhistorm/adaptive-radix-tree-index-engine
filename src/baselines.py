"""Baseline indexes benchmarked against the ART.

* ``NaiveTrie`` -- one dict of children per node, no compression,
  no adaptive sizing. The textbook trie.
* ``SortedListIndex`` -- parallel sorted key/value lists with
  ``bisect`` lookup; insert/delete shift the lists (O(n)).
* ``dict`` itself is used directly in the benchmarks.
"""

from __future__ import annotations

import bisect
import sys
from typing import List, Optional, Tuple

from .tree import normalise_key

__all__ = ["NaiveTrie", "SortedListIndex", "dict_memory_bytes"]


class _TrieNode:
    __slots__ = ("children", "value", "has_value")

    def __init__(self) -> None:
        self.children = {}
        self.value = None
        self.has_value = False


class NaiveTrie:
    """Uncompressed byte trie with a dict of children per node."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._size = 0

    def insert(self, key, value) -> bool:
        k = normalise_key(key)
        node = self._root
        for byte in k:
            nxt = node.children.get(byte)
            if nxt is None:
                nxt = _TrieNode()
                node.children[byte] = nxt
            node = nxt
        added = not node.has_value
        node.value = value
        node.has_value = True
        if added:
            self._size += 1
        return added

    def search(self, key, default=None):
        node = self._walk(normalise_key(key))
        if node is None or not node.has_value:
            return default
        return node.value

    def _walk(self, key: bytes) -> Optional[_TrieNode]:
        node = self._root
        for byte in key:
            node = node.children.get(byte)
            if node is None:
                return None
        return node

    def delete(self, key) -> bool:
        k = normalise_key(key)
        path = [self._root]
        node = self._root
        for byte in k:
            node = node.children.get(byte)
            if node is None:
                return False
            path.append(node)
        if not node.has_value:
            return False
        node.has_value = False
        node.value = None
        self._size -= 1
        # Prune now-childless, valueless nodes from the bottom up.
        for depth in range(len(k), 0, -1):
            child = path[depth]
            if child.children or child.has_value:
                break
            del path[depth - 1].children[k[depth - 1]]
        return True

    def prefix_scan(self, prefix) -> List[Tuple[bytes, object]]:
        p = normalise_key(prefix)
        node = self._walk(p)
        if node is None:
            return []
        out: List[Tuple[bytes, object]] = []
        stack = [(node, p)]
        while stack:
            current, key = stack.pop()
            if current.has_value:
                out.append((key, current.value))
            for byte in sorted(current.children, reverse=True):
                stack.append((current.children[byte], key + bytes((byte,))))
        # Stack order above is already sorted; sort defensively is
        # avoided so the benchmark measures the real traversal.
        return out

    def __contains__(self, key) -> bool:
        node = self._walk(normalise_key(key))
        return node is not None and node.has_value

    def __len__(self) -> int:
        return self._size

    def node_count(self) -> int:
        count = 0
        stack = [self._root]
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children.values())
        return count

    def memory_bytes(self) -> int:
        """Shallow accounting: node objects + children dicts (no keys,
        since a naive trie stores no key bytes -- they are implicit
        in the path; values excluded)."""
        total = 0
        stack = [self._root]
        while stack:
            node = stack.pop()
            total += sys.getsizeof(node) + sys.getsizeof(node.children)
            stack.extend(node.children.values())
        return total


class SortedListIndex:
    """Sorted parallel lists + bisect. Lookup O(log n), update O(n)."""

    def __init__(self) -> None:
        self._keys: List[bytes] = []
        self._values: list = []

    def insert(self, key, value) -> bool:
        k = normalise_key(key)
        i = bisect.bisect_left(self._keys, k)
        if i < len(self._keys) and self._keys[i] == k:
            self._values[i] = value
            return False
        self._keys.insert(i, k)
        self._values.insert(i, value)
        return True

    def bulk_load_sorted(self, items) -> None:
        pairs = sorted((normalise_key(k), v) for k, v in items)
        self._keys = [k for k, _ in pairs]
        self._values = [v for _, v in pairs]

    def search(self, key, default=None):
        k = normalise_key(key)
        i = bisect.bisect_left(self._keys, k)
        if i < len(self._keys) and self._keys[i] == k:
            return self._values[i]
        return default

    def delete(self, key) -> bool:
        k = normalise_key(key)
        i = bisect.bisect_left(self._keys, k)
        if i < len(self._keys) and self._keys[i] == k:
            del self._keys[i]
            del self._values[i]
            return True
        return False

    def prefix_scan(self, prefix) -> List[Tuple[bytes, object]]:
        p = normalise_key(prefix)
        lo = bisect.bisect_left(self._keys, p)
        # Upper bound: prefix with last non-0xFF byte incremented.
        stripped = p.rstrip(b"\xff")
        if stripped:
            hi_key = stripped[:-1] + bytes((stripped[-1] + 1,))
            hi = bisect.bisect_left(self._keys, hi_key)
        else:
            hi = len(self._keys)
        return list(zip(self._keys[lo:hi], self._values[lo:hi]))

    def __contains__(self, key) -> bool:
        k = normalise_key(key)
        i = bisect.bisect_left(self._keys, k)
        return i < len(self._keys) and self._keys[i] == k

    def __len__(self) -> int:
        return len(self._keys)

    def memory_bytes(self) -> int:
        """Lists plus stored key objects (values excluded)."""
        return (
            sys.getsizeof(self._keys)
            + sys.getsizeof(self._values)
            + sum(sys.getsizeof(k) for k in self._keys)
        )


def dict_memory_bytes(d: dict) -> int:
    """Shallow accounting for a dict: table plus key objects.

    Values are excluded to match the other structures. Note this
    counts each key object once, as the ART accounting does.
    """
    return sys.getsizeof(d) + sum(sys.getsizeof(k) for k in d)
