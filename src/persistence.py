"""CRC-checked binary persistence for AdaptiveRadixTree.

File format (all integers big-endian)::

    magic        8 bytes   b"ARTIDX01"
    version      uint32    currently 1
    count        uint64    number of entries
    payload_len  uint64    length of payload in bytes
    crc32        uint32    zlib.crc32(payload)
    payload      entries in strictly increasing key order:
                   key_len uint32, key bytes, encoded value

Values are encoded with a small safe codec (no pickle, so loading a
file never executes code). Supported value types: None, bool, int
(arbitrary precision), float, str, bytes, list, tuple, and dict with
supported keys/values, nested to a bounded depth.
"""

from __future__ import annotations

import os
import struct
import tempfile
import zlib

from .tree import AdaptiveRadixTree

__all__ = ["dumps", "loads", "save", "load", "encode_value", "decode_value",
           "CorruptIndexError", "MAGIC", "VERSION"]

MAGIC = b"ARTIDX01"
VERSION = 1
_HEADER = struct.Struct(">8sIQQI")
_MAX_DEPTH = 100


class CorruptIndexError(ValueError):
    """Raised when serialised data fails integrity/format checks."""


# ----------------------------------------------------------------------
# value codec
# ----------------------------------------------------------------------
def encode_value(value, _depth: int = 0) -> bytes:
    if _depth > _MAX_DEPTH:
        raise ValueError("value nested too deeply to serialise")
    if value is None:
        return b"\x00"
    if isinstance(value, bool):  # before int: bool is an int subclass
        return b"\x01\x01" if value else b"\x01\x00"
    if isinstance(value, int):
        # Zigzag + unsigned LEB128, arbitrary precision.
        zz = (value << 1) if value >= 0 else ((-value << 1) - 1)
        out = bytearray(b"\x02")
        while True:
            byte = zz & 0x7F
            zz >>= 7
            if zz:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                return bytes(out)
    if isinstance(value, float):
        return b"\x03" + struct.pack(">d", value)
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"\x04" + struct.pack(">I", len(data)) + data
    if isinstance(value, (bytes, bytearray)):
        data = bytes(value)
        return b"\x05" + struct.pack(">I", len(data)) + data
    if isinstance(value, list):
        parts = [b"\x06", struct.pack(">I", len(value))]
        parts.extend(encode_value(v, _depth + 1) for v in value)
        return b"".join(parts)
    if isinstance(value, tuple):
        parts = [b"\x07", struct.pack(">I", len(value))]
        parts.extend(encode_value(v, _depth + 1) for v in value)
        return b"".join(parts)
    if isinstance(value, dict):
        parts = [b"\x08", struct.pack(">I", len(value))]
        for k, v in value.items():
            parts.append(encode_value(k, _depth + 1))
            parts.append(encode_value(v, _depth + 1))
        return b"".join(parts)
    raise TypeError(
        f"value of type {type(value).__name__} is not serialisable; "
        "supported: None, bool, int, float, str, bytes, list, tuple, dict"
    )


class _Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise CorruptIndexError("unexpected end of payload")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]


def _decode(reader: _Reader, depth: int):
    if depth > _MAX_DEPTH:
        raise CorruptIndexError("value nested too deeply")
    tag = reader.u8()
    if tag == 0:
        return None
    if tag == 1:
        byte = reader.u8()
        if byte not in (0, 1):
            raise CorruptIndexError(f"invalid bool byte {byte}")
        return bool(byte)
    if tag == 2:
        zz = 0
        shift = 0
        while True:
            byte = reader.u8()
            zz |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
            if shift > 100_000:  # sanity bound on corrupt input
                raise CorruptIndexError("integer encoding too long")
        return (zz >> 1) if zz % 2 == 0 else -((zz + 1) >> 1)
    if tag == 3:
        return struct.unpack(">d", reader.take(8))[0]
    if tag == 4:
        return reader.take(reader.u32()).decode("utf-8")
    if tag == 5:
        return reader.take(reader.u32())
    if tag in (6, 7):
        count = reader.u32()
        items = [_decode(reader, depth + 1) for _ in range(count)]
        return items if tag == 6 else tuple(items)
    if tag == 8:
        count = reader.u32()
        out = {}
        for _ in range(count):
            k = _decode(reader, depth + 1)
            v = _decode(reader, depth + 1)
            try:
                out[k] = v
            except TypeError as exc:
                raise CorruptIndexError(f"unhashable dict key: {exc}") from exc
        return out
    raise CorruptIndexError(f"unknown value tag {tag}")


def decode_value(data: bytes):
    """Decode one value produced by :func:`encode_value` (exact)."""
    reader = _Reader(data)
    value = _decode(reader, 0)
    if reader.pos != len(data):
        raise CorruptIndexError("trailing bytes after value")
    return value


# ----------------------------------------------------------------------
# whole-tree serialisation
# ----------------------------------------------------------------------
def dumps(tree: AdaptiveRadixTree) -> bytes:
    parts = []
    count = 0
    for key, value in tree.items():
        parts.append(struct.pack(">I", len(key)))
        parts.append(key)
        parts.append(encode_value(value))
        count += 1
    payload = b"".join(parts)
    header = _HEADER.pack(
        MAGIC, VERSION, count, len(payload), zlib.crc32(payload) & 0xFFFFFFFF
    )
    return header + payload


def loads(data: bytes) -> AdaptiveRadixTree:
    if len(data) < _HEADER.size:
        raise CorruptIndexError("data shorter than header")
    magic, version, count, payload_len, crc = _HEADER.unpack(
        data[: _HEADER.size]
    )
    if magic != MAGIC:
        raise CorruptIndexError(f"bad magic {magic!r}")
    if version != VERSION:
        raise CorruptIndexError(f"unsupported version {version}")
    payload = data[_HEADER.size :]
    if len(payload) != payload_len:
        raise CorruptIndexError(
            f"payload length mismatch: header {payload_len}, actual {len(payload)}"
        )
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise CorruptIndexError("CRC32 mismatch: payload is corrupt")

    reader = _Reader(payload)
    items = []
    previous = None
    for _ in range(count):
        key = reader.take(reader.u32())
        if previous is not None and key <= previous:
            raise CorruptIndexError("keys not strictly increasing")
        previous = key
        items.append((key, _decode(reader, 0)))
    if reader.pos != len(payload):
        raise CorruptIndexError("trailing bytes in payload")

    tree = AdaptiveRadixTree()
    tree.bulk_load(items)
    return tree


def save(tree: AdaptiveRadixTree, path) -> None:
    """Write atomically: temp file in the same directory, then replace."""
    data = dumps(tree)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".art-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load(path) -> AdaptiveRadixTree:
    with open(path, "rb") as fh:
        return loads(fh.read())
