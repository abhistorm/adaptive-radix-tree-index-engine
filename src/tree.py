"""Adaptive Radix Tree index engine (pure Python, stdlib only).

Keys are normalised to ``bytes`` (``str`` keys are UTF-8 encoded,
``bytearray`` keys are copied). Iteration always yields ``bytes`` keys
in lexicographic (bytewise) order. Values may be any object in memory;
persistence supports JSON-like values plus ``bytes``/``tuple`` (see
``src/persistence.py``).
"""

from __future__ import annotations

from typing import Iterable, Iterator, List, Optional, Tuple

from .nodes import (
    Leaf,
    Node4,
    common_prefix_len,
    node_class_for_count,
)

__all__ = ["AdaptiveRadixTree", "ART", "normalise_key"]

_MISSING = object()


def normalise_key(key) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    if isinstance(key, (bytearray, memoryview)):
        return bytes(key)
    raise TypeError(f"key must be str or bytes, got {type(key).__name__}")


class AdaptiveRadixTree:
    """Ordered byte-key index with adaptive nodes and path compression.

    Supports point lookup/insert/delete, prefix scan, range scan,
    longest-prefix match, ordered iteration, bulk loading from sorted
    items, CRC-checked persistence, and memory accounting.
    """

    def __init__(self, items: Optional[Iterable[Tuple[object, object]]] = None):
        self._root = None  # Leaf | InnerNode | None
        self._size = 0
        self._version = 0  # bumped on mutation; guards iterators
        if items is not None:
            for key, value in items:
                self.insert(key, value)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_items(cls, items: Iterable[Tuple[object, object]]) -> "AdaptiveRadixTree":
        """Build from arbitrary items (sorted internally, last wins)."""
        dedup = {}
        for key, value in items:
            dedup[normalise_key(key)] = value
        tree = cls()
        tree.bulk_load(sorted(dedup.items()))
        return tree

    def bulk_load(self, sorted_items: Iterable[Tuple[object, object]]) -> int:
        """Bulk-build into an empty tree from strictly sorted unique items.

        Partitions the sorted run recursively by branch byte, creating
        each inner node directly in its final size class. This avoids
        per-key split/grow work. Raises ``ValueError`` if the tree is
        not empty or the input is not strictly increasing by key.
        Returns the number of items loaded.
        """
        if self._root is not None:
            raise ValueError("bulk_load requires an empty tree")
        items = [(normalise_key(k), v) for k, v in sorted_items]
        for i in range(1, len(items)):
            if items[i - 1][0] >= items[i][0]:
                raise ValueError(
                    "bulk_load input must be strictly increasing by key "
                    f"(violated at index {i})"
                )
        if items:
            self._root = self._build(items, 0, len(items), 0)
            self._size = len(items)
            self._version += 1
        return len(items)

    def _build(self, items, lo: int, hi: int, depth: int):
        """Build a subtree from items[lo:hi], all sharing key[:depth]."""
        if hi - lo == 1:
            key, value = items[lo]
            return Leaf(key, value)
        first, last = items[lo][0], items[hi - 1][0]
        # For a sorted run, the prefix common to all keys equals the
        # common prefix of the first and last keys.
        shared = common_prefix_len(first, last, depth, depth)
        pos = depth + shared
        prefix = first[depth:pos]

        terminal = None
        groups: List[Tuple[int, int, int]] = []  # (byte, lo, hi)
        i = lo
        while i < hi:
            key = items[i][0]
            if len(key) == pos:
                terminal = Leaf(key, items[i][1])
                i += 1
                continue
            byte = key[pos]
            j = i + 1
            while j < hi and len(items[j][0]) > pos and items[j][0][pos] == byte:
                j += 1
            groups.append((byte, i, j))
            i = j

        node = node_class_for_count(len(groups))(prefix, terminal)
        for byte, glo, ghi in groups:
            child = self._build(items, glo, ghi, pos + 1)
            # add_child cannot overflow: class was sized for len(groups).
            node = node.add_child(byte, child)
        return node

    # ------------------------------------------------------------------
    # point operations
    # ------------------------------------------------------------------
    def insert(self, key, value) -> bool:
        """Insert or overwrite. Returns True if the key is new."""
        k = normalise_key(key)
        self._root, added = self._insert(self._root, k, value, 0)
        if added:
            self._size += 1
        self._version += 1
        return added

    def _insert(self, node, key: bytes, value, depth: int):
        if node is None:
            return Leaf(key, value), True
        if isinstance(node, Leaf):
            if node.key == key:
                node.value = value
                return node, False
            shared = common_prefix_len(node.key, key, depth, depth)
            pos = depth + shared
            inner = Node4(key[depth:pos])
            # Old leaf: terminal if it ends here, else a branch child.
            if len(node.key) == pos:
                inner.terminal = node
            else:
                inner = inner.add_child(node.key[pos], node)
            if len(key) == pos:
                inner.terminal = Leaf(key, value)
            else:
                inner = inner.add_child(key[pos], Leaf(key, value))
            return inner, True

        # Inner node: match its compressed prefix against the key.
        # Fast path: whole-prefix slice compare runs in C; the
        # byte loop is only needed to locate a split point.
        if key[depth : depth + len(node.prefix)] == node.prefix:
            shared = len(node.prefix)
        else:
            shared = common_prefix_len(node.prefix, key, 0, depth)
        if shared < len(node.prefix):
            # Key diverges inside the compressed prefix: split here.
            inner = Node4(node.prefix[:shared])
            branch_old = node.prefix[shared]
            node.prefix = node.prefix[shared + 1 :]
            inner = inner.add_child(branch_old, node)
            pos = depth + shared
            if len(key) == pos:
                inner.terminal = Leaf(key, value)
            else:
                inner = inner.add_child(key[pos], Leaf(key, value))
            return inner, True

        pos = depth + len(node.prefix)
        if pos == len(key):
            if node.terminal is not None:
                node.terminal.value = value
                return node, False
            node.terminal = Leaf(key, value)
            return node, True
        byte = key[pos]
        child = node.find_child(byte)
        if child is None:
            return node.add_child(byte, Leaf(key, value)), True
        new_child, added = self._insert(child, key, value, pos + 1)
        if new_child is not child:
            node.replace_child(byte, new_child)
        return node, added

    def search(self, key, default=None):
        """Return the value for ``key`` or ``default`` if absent."""
        k = normalise_key(key)
        leaf = self._find_leaf(k)
        return leaf.value if leaf is not None else default

    get = search

    def _find_leaf(self, key: bytes) -> Optional[Leaf]:
        node, depth = self._root, 0
        while node is not None:
            if isinstance(node, Leaf):
                return node if node.key == key else None
            plen = len(node.prefix)
            if key[depth : depth + plen] != node.prefix:
                return None
            pos = depth + plen
            if pos == len(key):
                return node.terminal
            node = node.find_child(key[pos])
            depth = pos + 1
        return None

    def __contains__(self, key) -> bool:
        return self._find_leaf(normalise_key(key)) is not None

    def __getitem__(self, key):
        leaf = self._find_leaf(normalise_key(key))
        if leaf is None:
            raise KeyError(key)
        return leaf.value

    def __setitem__(self, key, value) -> None:
        self.insert(key, value)

    def __delitem__(self, key) -> None:
        if not self.delete(key):
            raise KeyError(key)

    def delete(self, key) -> bool:
        """Delete ``key``. Returns True if it was present.

        Inner nodes that shrink to a single endpoint are collapsed
        (prefixes re-merged) and oversized node classes shrink.
        """
        k = normalise_key(key)
        self._root, deleted = self._delete(self._root, k, 0)
        if deleted:
            self._size -= 1
            self._version += 1
        return deleted

    def _delete(self, node, key: bytes, depth: int):
        if node is None:
            return None, False
        if isinstance(node, Leaf):
            return (None, True) if node.key == key else (node, False)

        plen = len(node.prefix)
        if key[depth : depth + plen] != node.prefix:
            return node, False
        pos = depth + plen
        if pos == len(key):
            if node.terminal is None:
                return node, False
            node.terminal = None
        else:
            byte = key[pos]
            child = node.find_child(byte)
            if child is None:
                return node, False
            new_child, deleted = self._delete(child, key, pos + 1)
            if not deleted:
                return node, False
            if new_child is None:
                node = node.remove_child(byte)  # may shrink class
            elif new_child is not child:
                node.replace_child(byte, new_child)

        # Collapse: an inner node needs at least two endpoints.
        if node.child_count == 0:
            return node.terminal, True  # Leaf or None
        if node.terminal is None and node.child_count == 1:
            byte, child = next(iter(node.iter_children()))
            if isinstance(child, Leaf):
                return child, True
            child.prefix = node.prefix + bytes((byte,)) + child.prefix
            return child, True
        return node, True

    def pop(self, key, default=_MISSING):
        leaf = self._find_leaf(normalise_key(key))
        if leaf is None:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = leaf.value
        self.delete(key)
        return value

    def setdefault(self, key, default=None):
        leaf = self._find_leaf(normalise_key(key))
        if leaf is not None:
            return leaf.value
        self.insert(key, default)
        return default

    def update(self, items) -> None:
        if hasattr(items, "items"):
            items = items.items()
        for key, value in items:
            self.insert(key, value)

    def clear(self) -> None:
        self._root = None
        self._size = 0
        self._version += 1

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    # ------------------------------------------------------------------
    # ordered traversal / scans
    # ------------------------------------------------------------------
    def _iter_subtree(self, node, version: int) -> Iterator[Tuple[bytes, object]]:
        """Yield (key, value) under ``node`` in bytewise order."""
        stack = [node] if node is not None else []
        while stack:
            if version != self._version:
                raise RuntimeError("tree mutated during iteration")
            current = stack.pop()
            if isinstance(current, Leaf):
                yield current.key, current.value
                continue
            # Children pushed reversed so they pop in byte order;
            # terminal pushed last so it pops first (a key that is a
            # prefix of others sorts before its extensions).
            stack.extend(current.child_nodes_reversed())
            if current.terminal is not None:
                stack.append(current.terminal)

    def items(self) -> Iterator[Tuple[bytes, object]]:
        return self._iter_subtree(self._root, self._version)

    def keys(self) -> Iterator[bytes]:
        for key, _ in self.items():
            yield key

    def values(self) -> Iterator[object]:
        for _, value in self.items():
            yield value

    def __iter__(self) -> Iterator[bytes]:
        return self.keys()

    def _subtree_for_prefix(self, prefix: bytes):
        """Return the node whose subtree is exactly keys with prefix."""
        node, depth = self._root, 0
        while node is not None:
            if isinstance(node, Leaf):
                return node if node.key.startswith(prefix) else None
            remaining = prefix[depth:]
            if remaining.startswith(node.prefix):
                pos = depth + len(node.prefix)
                if pos == len(prefix):
                    return node
                node = node.find_child(prefix[pos])
                depth = pos + 1
            elif node.prefix.startswith(remaining):
                # Query ends inside the compressed prefix: every key
                # below carries the full prefix, hence the query.
                return node
            else:
                return None
        return None

    def prefix_scan(self, prefix, limit: Optional[int] = None) -> List[Tuple[bytes, object]]:
        """All (key, value) with ``key`` starting with ``prefix``, sorted."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        node = self._subtree_for_prefix(normalise_key(prefix))
        out: List[Tuple[bytes, object]] = []
        if node is None or limit == 0:
            return out
        for item in self._iter_subtree(node, self._version):
            out.append(item)
            if limit is not None and len(out) >= limit:
                break
        return out

    def prefix_count(self, prefix) -> int:
        """Number of keys with ``prefix`` (walks the matching subtree)."""
        node = self._subtree_for_prefix(normalise_key(prefix))
        if node is None:
            return 0
        return sum(1 for _ in self._iter_subtree(node, self._version))

    def range_scan(self, lo=None, hi=None, limit: Optional[int] = None) -> List[Tuple[bytes, object]]:
        """All (key, value) with ``lo <= key < hi``, sorted.

        ``lo=None`` means unbounded below, ``hi=None`` unbounded above.
        Subtrees entirely outside the range are pruned using the path
        prefix that bounds every key beneath them.
        """
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        lo_b = normalise_key(lo) if lo is not None else None
        hi_b = normalise_key(hi) if hi is not None else None
        if limit == 0 or (lo_b is not None and hi_b is not None and lo_b >= hi_b):
            return []

        out: List[Tuple[bytes, object]] = []
        version = self._version
        # Stack entries: (node, path) where path is the byte prefix
        # shared by every key in the subtree (branch bytes + node
        # prefixes consumed so far, excluding this node's own prefix
        # for inner nodes -- added when the node is expanded).
        stack = [(self._root, b"")] if self._root is not None else []
        while stack:
            if version != self._version:
                raise RuntimeError("tree mutated during iteration")
            node, path = stack.pop()
            if isinstance(node, Leaf):
                if (lo_b is None or node.key >= lo_b) and (
                    hi_b is None or node.key < hi_b
                ):
                    out.append((node.key, node.value))
                    if limit is not None and len(out) >= limit:
                        return out
                continue
            subtree_prefix = path + node.prefix
            if hi_b is not None and subtree_prefix >= hi_b:
                # Every key below is >= subtree_prefix >= hi.
                continue
            bound = _prefix_upper_bound(subtree_prefix)
            if lo_b is not None and bound is not None and bound <= lo_b:
                # Every key below is < upper bound <= lo.
                continue
            children = list(node.iter_children())
            for byte, child in reversed(children):
                stack.append((child, subtree_prefix + bytes((byte,))))
            if node.terminal is not None:
                stack.append((node.terminal, subtree_prefix))
        return out

    def longest_prefix_match(self, query) -> Optional[Tuple[bytes, object]]:
        """Longest stored key that is a prefix of ``query``, or None.

        This is the routing-table operation: e.g. with keys ``10.`` and
        ``10.1.`` stored, querying ``10.1.2.3`` returns ``10.1.``.
        """
        q = normalise_key(query)
        node, depth = self._root, 0
        best: Optional[Leaf] = None
        while node is not None:
            if isinstance(node, Leaf):
                if q.startswith(node.key):
                    best = node
                break
            plen = len(node.prefix)
            if q[depth : depth + plen] != node.prefix:
                break
            pos = depth + plen
            if node.terminal is not None:
                best = node.terminal
            if pos >= len(q):
                break
            node = node.find_child(q[pos])
            depth = pos + 1
        return (best.key, best.value) if best is not None else None

    def floor(self, key) -> Optional[Tuple[bytes, object]]:
        """Greatest stored key <= ``key``, or None."""
        k = normalise_key(key)
        result = None
        for item in self.range_scan(hi=_successor(k)):
            result = item
        return result

    def ceiling(self, key) -> Optional[Tuple[bytes, object]]:
        """Smallest stored key >= ``key``, or None."""
        found = self.range_scan(lo=key, limit=1)
        return found[0] if found else None

    # ------------------------------------------------------------------
    # statistics / memory accounting
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Structural statistics gathered by one traversal."""
        counts = {"Node4": 0, "Node16": 0, "Node48": 0, "Node256": 0}
        leaves = 0
        prefix_bytes = 0
        max_depth = 0
        depth_sum = 0
        memory = 0
        stack = [(self._root, 0)] if self._root is not None else []
        while stack:
            node, depth = stack.pop()
            if isinstance(node, Leaf):
                leaves += 1
                depth_sum += depth
                max_depth = max(max_depth, depth)
                memory += node.memory_bytes()
                continue
            counts[type(node).__name__] += 1
            prefix_bytes += len(node.prefix)
            memory += node.memory_bytes()
            if node.terminal is not None:
                leaves += 1
                depth_sum += depth + 1
                max_depth = max(max_depth, depth + 1)
            for _, child in node.iter_children():
                stack.append((child, depth + 1))
        inner = sum(counts.values())
        return {
            "size": self._size,
            "leaf_count": leaves,
            "inner_nodes": inner,
            "node_counts": counts,
            "compressed_prefix_bytes": prefix_bytes,
            "max_branch_depth": max_depth,
            "mean_leaf_depth": (depth_sum / leaves) if leaves else 0.0,
            "memory_bytes_excluding_values": memory,
            "bytes_per_key_excluding_values": (
                memory / self._size if self._size else 0.0
            ),
        }

    def node_type_counts(self) -> dict:
        return self.stats()["node_counts"]

    def memory_bytes(self, include_values: bool = False) -> int:
        """Shallow ``sys.getsizeof`` accounting of the index structure.

        Counts node/leaf objects, compressed prefixes, child arrays and
        stored keys. Values are excluded unless ``include_values`` (and
        then only shallowly). Shared objects are counted per reference
        site for keys, once for structure; this is an accounting
        estimate, not RSS.
        """
        total = 0
        stack = [self._root] if self._root is not None else []
        while stack:
            node = stack.pop()
            if isinstance(node, Leaf):
                total += node.memory_bytes(include_value=include_values)
                continue
            total += node.memory_bytes()
            if include_values and node.terminal is not None:
                total += _sizeof_value(node.terminal.value)
            stack.extend(child for _, child in node.iter_children())
        return total

    # ------------------------------------------------------------------
    # persistence (delegates to src.persistence; lazy import)
    # ------------------------------------------------------------------
    def dumps(self) -> bytes:
        from . import persistence

        return persistence.dumps(self)

    @classmethod
    def loads(cls, data: bytes) -> "AdaptiveRadixTree":
        from . import persistence

        return persistence.loads(data)

    def save(self, path) -> None:
        from . import persistence

        persistence.save(self, path)

    @classmethod
    def load(cls, path) -> "AdaptiveRadixTree":
        from . import persistence

        return persistence.load(path)

    def __repr__(self) -> str:
        return f"AdaptiveRadixTree(size={self._size})"


ART = AdaptiveRadixTree


def _prefix_upper_bound(prefix: bytes):
    """Smallest byte string greater than every string with ``prefix``.

    Returns None when no finite bound exists (prefix is empty or all
    0xFF bytes), meaning the subtree can never be pruned from below.
    """
    stripped = prefix.rstrip(b"\xff")
    if not stripped:
        return None
    return stripped[:-1] + bytes((stripped[-1] + 1,))


def _successor(key: bytes) -> bytes:
    """A bound ``b`` such that ``key < b`` and no key in (key, b) exists
    with key as a proper prefix issue: ``key + b'\\x00'`` works because
    any string > key and < key+b'\\x00' would have to extend key with
    a byte < 0x00, impossible. Strings extending key are >= that."""
    return key + b"\x00"


def _sizeof_value(value) -> int:
    import sys

    return sys.getsizeof(value)
