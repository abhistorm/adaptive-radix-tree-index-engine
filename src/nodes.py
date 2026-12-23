"""Adaptive node types for the Adaptive Radix Tree (ART).

Implements the four inner-node layouts from Leis, Kemper & Neumann,
"The Adaptive Radix Tree: ARTful Indexing for Main-Memory Databases"
(ICDE 2013):

* ``Node4``   -- up to 4 children, keys in a small sorted list.
* ``Node16``  -- up to 16 children, keys in a sorted list.
* ``Node48``  -- up to 48 children, a 256-byte index array maps a key
  byte to a slot in a compact child array.
* ``Node256`` -- up to 256 children, a direct 256-slot child array.

Every inner node stores a compressed path prefix (the bytes shared by
all keys in its subtree that are not branch bytes) and an optional
terminal leaf for a key that ends exactly at the end of that prefix.
Leaves store the full key, which makes search verification and
collapse-on-delete exact.
"""

from __future__ import annotations

import bisect
import sys
from typing import Iterator, List, Optional, Tuple

__all__ = [
    "Leaf",
    "Node4",
    "Node16",
    "Node48",
    "Node256",
    "InnerNode",
    "common_prefix_len",
    "node_class_for_count",
    "convert_node",
    "shrink_node",
    "grow_node",
]


def common_prefix_len(a: bytes, b: bytes, start_a: int = 0, start_b: int = 0) -> int:
    """Length of the common prefix of ``a[start_a:]`` and ``b[start_b:]``."""
    limit = min(len(a) - start_a, len(b) - start_b)
    i = 0
    # Local-variable loop: this is the hottest helper in the tree.
    while i < limit and a[start_a + i] == b[start_b + i]:
        i += 1
    return i


class Leaf:
    """A stored key/value pair. The full key is kept for verification."""

    __slots__ = ("key", "value")

    def __init__(self, key: bytes, value) -> None:
        self.key = key
        self.value = value

    def memory_bytes(self, include_value: bool = False) -> int:
        total = sys.getsizeof(self) + sys.getsizeof(self.key)
        if include_value:
            total += sys.getsizeof(self.value)
        return total

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Leaf({self.key!r}, {self.value!r})"


class InnerNode:
    """Base class: compressed prefix plus optional terminal leaf."""

    __slots__ = ("prefix", "terminal")
    CAPACITY = 0

    def __init__(self, prefix: bytes = b"", terminal: Optional[Leaf] = None) -> None:
        self.prefix = prefix
        self.terminal = terminal

    # -- interface implemented by subclasses ------------------------------
    @property
    def child_count(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def find_child(self, byte: int):  # pragma: no cover - abstract
        raise NotImplementedError

    def add_child(self, byte: int, child) -> "InnerNode":  # pragma: no cover
        raise NotImplementedError

    def replace_child(self, byte: int, child) -> None:  # pragma: no cover
        raise NotImplementedError

    def remove_child(self, byte: int) -> "InnerNode":  # pragma: no cover
        raise NotImplementedError

    def iter_children(self) -> Iterator[Tuple[int, object]]:  # pragma: no cover
        raise NotImplementedError
        yield  # pragma: no cover

    def child_nodes_reversed(self) -> list:  # pragma: no cover - abstract
        raise NotImplementedError

    def memory_bytes(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def _base_memory(self) -> int:
        total = sys.getsizeof(self) + sys.getsizeof(self.prefix)
        if self.terminal is not None:
            total += self.terminal.memory_bytes()
        return total

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{type(self).__name__}(prefix={self.prefix!r}, "
            f"children={self.child_count}, terminal={self.terminal is not None})"
        )


class _SortedNode(InnerNode):
    """Shared implementation for Node4 / Node16 (sorted key list)."""

    __slots__ = ("keys", "children")

    def __init__(self, prefix: bytes = b"", terminal: Optional[Leaf] = None) -> None:
        super().__init__(prefix, terminal)
        self.keys: List[int] = []
        self.children: list = []

    @property
    def child_count(self) -> int:
        return len(self.keys)

    def find_child(self, byte: int):
        # list.index scans in C; at <=16 entries this is the CPython
        # analogue of the SIMD key scan in the paper.
        try:
            return self.children[self.keys.index(byte)]
        except ValueError:
            return None

    def add_child(self, byte: int, child) -> InnerNode:
        if len(self.keys) >= self.CAPACITY:
            grown = grow_node(self)
            return grown.add_child(byte, child)
        pos = bisect.bisect_left(self.keys, byte)
        self.keys.insert(pos, byte)
        self.children.insert(pos, child)
        return self

    def replace_child(self, byte: int, child) -> None:
        try:
            self.children[self.keys.index(byte)] = child
        except ValueError:
            raise KeyError(byte) from None

    def remove_child(self, byte: int) -> InnerNode:
        try:
            i = self.keys.index(byte)
        except ValueError:
            raise KeyError(byte) from None
        del self.keys[i]
        del self.children[i]
        return shrink_node(self)

    def iter_children(self) -> Iterator[Tuple[int, object]]:
        return iter(list(zip(self.keys, self.children)))

    def child_nodes_reversed(self) -> list:
        return self.children[::-1]

    def memory_bytes(self) -> int:
        return (
            self._base_memory()
            + sys.getsizeof(self.keys)
            + sys.getsizeof(self.children)
        )


class Node4(_SortedNode):
    __slots__ = ()
    CAPACITY = 4


class Node16(_SortedNode):
    __slots__ = ()
    CAPACITY = 16


class Node48(InnerNode):
    """256-byte index into a compact child array (max 48 children)."""

    __slots__ = ("index", "keys", "children")
    CAPACITY = 48

    def __init__(self, prefix: bytes = b"", terminal: Optional[Leaf] = None) -> None:
        super().__init__(prefix, terminal)
        self.index = bytearray(256)  # 0 = empty, else slot + 1
        self.keys: List[int] = []  # parallel to children, for removal
        self.children: list = []

    @property
    def child_count(self) -> int:
        return len(self.children)

    def find_child(self, byte: int):
        slot = self.index[byte]
        return self.children[slot - 1] if slot else None

    def add_child(self, byte: int, child) -> InnerNode:
        if len(self.children) >= self.CAPACITY:
            grown = grow_node(self)
            return grown.add_child(byte, child)
        self.index[byte] = len(self.children) + 1
        self.keys.append(byte)
        self.children.append(child)
        return self

    def replace_child(self, byte: int, child) -> None:
        slot = self.index[byte]
        if not slot:
            raise KeyError(byte)
        self.children[slot - 1] = child

    def remove_child(self, byte: int) -> InnerNode:
        slot = self.index[byte]
        if not slot:
            raise KeyError(byte)
        pos = slot - 1
        last = len(self.children) - 1
        if pos != last:
            # Swap the last child into the freed slot, fix its index.
            moved_byte = self.keys[last]
            self.children[pos] = self.children[last]
            self.keys[pos] = moved_byte
            self.index[moved_byte] = pos + 1
        self.children.pop()
        self.keys.pop()
        self.index[byte] = 0
        return shrink_node(self)

    def iter_children(self) -> Iterator[Tuple[int, object]]:
        # Scanning the index in byte order yields sorted children even
        # though the compact array itself is unordered.
        index, children = self.index, self.children
        return iter(
            [(b, children[index[b] - 1]) for b in range(256) if index[b]]
        )

    def child_nodes_reversed(self) -> list:
        index, children = self.index, self.children
        return [children[index[b] - 1] for b in range(255, -1, -1) if index[b]]

    def memory_bytes(self) -> int:
        return (
            self._base_memory()
            + sys.getsizeof(self.index)
            + sys.getsizeof(self.keys)
            + sys.getsizeof(self.children)
        )


class Node256(InnerNode):
    """Direct 256-slot child array."""

    __slots__ = ("children", "_count")
    CAPACITY = 256

    def __init__(self, prefix: bytes = b"", terminal: Optional[Leaf] = None) -> None:
        super().__init__(prefix, terminal)
        self.children: list = [None] * 256
        self._count = 0

    @property
    def child_count(self) -> int:
        return self._count

    def find_child(self, byte: int):
        return self.children[byte]

    def add_child(self, byte: int, child) -> InnerNode:
        if self.children[byte] is None:
            self._count += 1
        self.children[byte] = child
        return self

    def replace_child(self, byte: int, child) -> None:
        if self.children[byte] is None:
            raise KeyError(byte)
        self.children[byte] = child

    def remove_child(self, byte: int) -> InnerNode:
        if self.children[byte] is None:
            raise KeyError(byte)
        self.children[byte] = None
        self._count -= 1
        return shrink_node(self)

    def iter_children(self) -> Iterator[Tuple[int, object]]:
        return iter(
            [(b, c) for b, c in enumerate(self.children) if c is not None]
        )

    def child_nodes_reversed(self) -> list:
        return [c for c in reversed(self.children) if c is not None]

    def memory_bytes(self) -> int:
        return self._base_memory() + sys.getsizeof(self.children)


_NODE_CLASSES = (Node4, Node16, Node48, Node256)


def node_class_for_count(count: int):
    """Smallest node class that can hold ``count`` children."""
    for cls in _NODE_CLASSES:
        if count <= cls.CAPACITY:
            return cls
    raise ValueError(f"too many children: {count}")  # pragma: no cover


def convert_node(node: InnerNode, target_cls) -> InnerNode:
    """Copy ``node`` into ``target_cls``, preserving prefix/terminal."""
    if type(node) is target_cls:
        return node
    new = target_cls(node.prefix, node.terminal)
    for byte, child in node.iter_children():
        # Bypass capacity checks: the target is sized to fit by caller.
        if target_cls is Node256:
            new.children[byte] = child
            new._count += 1
        elif target_cls is Node48:
            new.index[byte] = len(new.children) + 1
            new.keys.append(byte)
            new.children.append(child)
        else:
            new.keys.append(byte)
            new.children.append(child)
    if target_cls in (Node4, Node16):
        # iter_children is sorted, so keys are already in order.
        pass
    return new


def grow_node(node: InnerNode) -> InnerNode:
    """Grow a full node to the next size class."""
    idx = _NODE_CLASSES.index(type(node))
    if idx == len(_NODE_CLASSES) - 1:  # pragma: no cover - Node256 is max
        return node
    return convert_node(node, _NODE_CLASSES[idx + 1])


def shrink_node(node: InnerNode) -> InnerNode:
    """Shrink a node whose child count now fits a smaller class.

    Thresholds are the smaller class capacities (256->48 at <=48,
    48->16 at <=16, 16->4 at <=4), matching the paper's scheme.
    """
    target = node_class_for_count(node.child_count)
    if _NODE_CLASSES.index(target) < _NODE_CLASSES.index(type(node)):
        return convert_node(node, target)
    return node
