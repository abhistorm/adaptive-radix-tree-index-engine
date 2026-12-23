import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import persistence
from src.persistence import CorruptIndexError, decode_value, encode_value
from src.tree import AdaptiveRadixTree


class TestValueCodec(unittest.TestCase):
    def roundtrip(self, value):
        self.assertEqual(decode_value(encode_value(value)), value)

    def test_scalars(self):
        for v in [None, True, False, 0, 1, -1, 63, -64, 10**30, -(10**30),
                  3.25, -0.5, "", "héllo", b"", b"\x00\xff"]:
            self.roundtrip(v)

    def test_bool_is_not_int(self):
        self.assertIs(decode_value(encode_value(True)), True)
        self.assertEqual(type(decode_value(encode_value(1))), int)

    def test_nested_containers(self):
        self.roundtrip([1, "two", [3.0], {"k": (4, 5)}])
        self.roundtrip((1, (2, 3), "x"))
        self.roundtrip({"a": [1, 2], "b": {"c": None}})

    def test_tuple_stays_tuple_list_stays_list(self):
        self.assertIsInstance(decode_value(encode_value((1,))), tuple)
        self.assertIsInstance(decode_value(encode_value([1])), list)

    def test_unsupported_type_raises(self):
        with self.assertRaises(TypeError):
            encode_value(object())
        with self.assertRaises(TypeError):
            encode_value({1, 2})

    def test_trailing_bytes_rejected(self):
        with self.assertRaises(CorruptIndexError):
            decode_value(encode_value(1) + b"\x00")


class TestTreePersistence(unittest.TestCase):
    def test_roundtrip(self):
        items = [(f"tenant-{i % 9}/key-{i:04d}".encode(), i) for i in range(2000)]
        t = AdaptiveRadixTree.from_items(items)
        restored = AdaptiveRadixTree.loads(t.dumps())
        self.assertEqual(list(restored.items()), list(t.items()))

    def test_roundtrip_empty_and_single(self):
        self.assertEqual(len(AdaptiveRadixTree.loads(AdaptiveRadixTree().dumps())), 0)
        t = AdaptiveRadixTree([(b"", "empty-key"), (b"a", [1, {"x": (2,)}])])
        restored = AdaptiveRadixTree.loads(t.dumps())
        self.assertEqual(list(restored.items()), list(t.items()))

    def test_roundtrip_mixed_value_types(self):
        t = AdaptiveRadixTree([
            (b"i", -42), (b"f", 2.5), (b"s", "text"), (b"b", b"\x01"),
            (b"n", None), (b"t", True), (b"l", [1, 2]), (b"d", {"k": "v"}),
        ])
        restored = AdaptiveRadixTree.loads(t.dumps())
        self.assertEqual(list(restored.items()), list(t.items()))

    def test_crc_detects_payload_corruption(self):
        t = AdaptiveRadixTree([(b"alpha", 1), (b"beta", 2)])
        data = bytearray(t.dumps())
        data[-1] ^= 0xFF
        with self.assertRaises(CorruptIndexError):
            AdaptiveRadixTree.loads(bytes(data))

    def test_truncated_data_rejected(self):
        data = AdaptiveRadixTree([(b"alpha", 1)]).dumps()
        with self.assertRaises(CorruptIndexError):
            AdaptiveRadixTree.loads(data[:-3])
        with self.assertRaises(CorruptIndexError):
            AdaptiveRadixTree.loads(data[:5])

    def test_bad_magic_rejected(self):
        data = bytearray(AdaptiveRadixTree([(b"a", 1)]).dumps())
        data[0:8] = b"NOTART!!"
        with self.assertRaises(CorruptIndexError):
            AdaptiveRadixTree.loads(bytes(data))

    def test_extra_trailing_data_rejected(self):
        data = AdaptiveRadixTree([(b"a", 1)]).dumps() + b"junk"
        with self.assertRaises(CorruptIndexError):
            AdaptiveRadixTree.loads(data)

    def test_unserialisable_value_raises_on_dumps(self):
        t = AdaptiveRadixTree([(b"a", object())])
        with self.assertRaises(TypeError):
            t.dumps()

    def test_save_and_load_file(self):
        t = AdaptiveRadixTree([(f"k{i}".encode(), i) for i in range(500)])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.art")
            t.save(path)
            restored = AdaptiveRadixTree.load(path)
            self.assertEqual(list(restored.items()), list(t.items()))
            # Atomic save leaves no temp files behind.
            self.assertEqual(os.listdir(tmp), ["index.art"])

    def test_save_overwrites_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.art")
            AdaptiveRadixTree([(b"a", 1)]).save(path)
            AdaptiveRadixTree([(b"b", 2)]).save(path)
            self.assertEqual(list(AdaptiveRadixTree.load(path).items()), [(b"b", 2)])

    def test_module_level_functions(self):
        t = AdaptiveRadixTree([(b"x", 1)])
        self.assertEqual(list(persistence.loads(persistence.dumps(t)).items()),
                         [(b"x", 1)])
        self.assertTrue(persistence.dumps(t).startswith(persistence.MAGIC))


if __name__ == "__main__":
    unittest.main()
