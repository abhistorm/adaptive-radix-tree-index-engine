import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tree import AdaptiveRadixTree


class TestPointOperations(unittest.TestCase):
    def test_empty_tree(self):
        t = AdaptiveRadixTree()
        self.assertEqual(len(t), 0)
        self.assertFalse(t)
        self.assertIsNone(t.search(b"anything"))
        self.assertEqual(list(t.items()), [])
        self.assertFalse(t.delete(b"anything"))

    def test_insert_and_search(self):
        t = AdaptiveRadixTree()
        self.assertTrue(t.insert(b"hello", 1))
        self.assertEqual(t.search(b"hello"), 1)
        self.assertEqual(t[b"hello"], 1)
        self.assertIn(b"hello", t)

    def test_overwrite_returns_false_and_keeps_size(self):
        t = AdaptiveRadixTree([(b"a", 1)])
        self.assertFalse(t.insert(b"a", 2))
        self.assertEqual(len(t), 1)
        self.assertEqual(t.search(b"a"), 2)

    def test_str_keys_are_utf8_normalised(self):
        t = AdaptiveRadixTree()
        t.insert("héllo", 5)
        self.assertEqual(t.search("héllo"), 5)
        self.assertEqual(t.search("héllo".encode("utf-8")), 5)
        self.assertEqual(list(t.keys()), ["héllo".encode("utf-8")])

    def test_bytearray_key(self):
        t = AdaptiveRadixTree()
        t.insert(bytearray(b"abc"), 3)
        self.assertEqual(t.search(b"abc"), 3)

    def test_bad_key_type_raises(self):
        t = AdaptiveRadixTree()
        with self.assertRaises(TypeError):
            t.insert(123, 1)
        with self.assertRaises(TypeError):
            t.search(None)

    def test_empty_key(self):
        t = AdaptiveRadixTree([(b"", 0), (b"a", 1), (b"aa", 2)])
        self.assertEqual(t.search(b""), 0)
        self.assertEqual(list(t.keys()), [b"", b"a", b"aa"])
        self.assertTrue(t.delete(b""))
        self.assertIsNone(t.search(b""))

    def test_key_that_is_prefix_of_others(self):
        t = AdaptiveRadixTree(
            [(b"hell", 1), (b"hello", 2), (b"hello world", 3), (b"help", 4)]
        )
        self.assertEqual(
            list(t.keys()), [b"hell", b"hello", b"hello world", b"help"]
        )
        self.assertEqual(t.search(b"hell"), 1)
        self.assertEqual(t.search(b"hello"), 2)

    def test_insert_shorter_after_longer(self):
        t = AdaptiveRadixTree([(b"abcdef", 1)])
        t.insert(b"abc", 2)
        t.insert(b"ab", 3)
        self.assertEqual(list(t.items()), [(b"ab", 3), (b"abc", 2), (b"abcdef", 1)])

    def test_binary_keys_with_zero_and_ff(self):
        keys = [b"\x00", b"\x00\x00", b"\x00\xff", b"\xff", b"\xff\xff", b"a\x00b"]
        t = AdaptiveRadixTree([(k, i) for i, k in enumerate(keys)])
        self.assertEqual(list(t.keys()), sorted(keys))
        for i, k in enumerate(keys):
            self.assertEqual(t.search(k), i)

    def test_search_miss_default(self):
        t = AdaptiveRadixTree([(b"a", 1)])
        self.assertIsNone(t.search(b"b"))
        self.assertEqual(t.search(b"b", default=-1), -1)
        self.assertEqual(t.get(b"a"), 1)

    def test_getitem_missing_raises(self):
        t = AdaptiveRadixTree()
        with self.assertRaises(KeyError):
            t[b"nope"]

    def test_setitem_delitem(self):
        t = AdaptiveRadixTree()
        t[b"x"] = 9
        self.assertEqual(t[b"x"], 9)
        del t[b"x"]
        self.assertNotIn(b"x", t)
        with self.assertRaises(KeyError):
            del t[b"x"]

    def test_pop_and_setdefault(self):
        t = AdaptiveRadixTree([(b"a", 1)])
        self.assertEqual(t.setdefault(b"a", 99), 1)
        self.assertEqual(t.setdefault(b"b", 2), 2)
        self.assertEqual(t.pop(b"b"), 2)
        self.assertEqual(t.pop(b"b", -1), -1)
        with self.assertRaises(KeyError):
            t.pop(b"b")

    def test_update_and_clear(self):
        t = AdaptiveRadixTree()
        t.update({b"a": 1, b"b": 2})
        t.update([(b"c", 3)])
        self.assertEqual(len(t), 3)
        t.clear()
        self.assertEqual(len(t), 0)
        self.assertEqual(list(t.items()), [])

    def test_values_can_be_any_object(self):
        sentinel = object()
        t = AdaptiveRadixTree([(b"a", sentinel), (b"b", [1, 2]), (b"c", None)])
        self.assertIs(t.search(b"a"), sentinel)
        self.assertEqual(t.search(b"b"), [1, 2])
        self.assertIn(b"c", t)
        self.assertIsNone(t.search(b"c"))


class TestDeleteAndCollapse(unittest.TestCase):
    def test_delete_leaf(self):
        t = AdaptiveRadixTree([(b"abc", 1), (b"abd", 2)])
        self.assertTrue(t.delete(b"abc"))
        self.assertEqual(list(t.items()), [(b"abd", 2)])

    def test_delete_missing(self):
        t = AdaptiveRadixTree([(b"abc", 1)])
        self.assertFalse(t.delete(b"ab"))
        self.assertFalse(t.delete(b"abcd"))
        self.assertFalse(t.delete(b"xyz"))
        self.assertEqual(len(t), 1)

    def test_delete_terminal_keeps_children(self):
        t = AdaptiveRadixTree([(b"ab", 1), (b"abc", 2), (b"abd", 3)])
        self.assertTrue(t.delete(b"ab"))
        self.assertEqual(list(t.items()), [(b"abc", 2), (b"abd", 3)])

    def test_delete_all_collapses_to_empty(self):
        items = [(f"key-{i:03d}".encode(), i) for i in range(200)]
        t = AdaptiveRadixTree(items)
        for k, _ in items:
            self.assertTrue(t.delete(k))
        self.assertEqual(len(t), 0)
        self.assertEqual(t.stats()["inner_nodes"], 0)

    def test_delete_then_reinsert(self):
        t = AdaptiveRadixTree([(b"shared/prefix/a", 1), (b"shared/prefix/b", 2)])
        t.delete(b"shared/prefix/a")
        t.insert(b"shared/prefix/c", 3)
        self.assertEqual(
            list(t.keys()), [b"shared/prefix/b", b"shared/prefix/c"]
        )

    def test_long_shared_prefix_compression(self):
        prefix = b"a" * 500
        t = AdaptiveRadixTree([(prefix + b"x", 1), (prefix + b"y", 2)])
        stats = t.stats()
        # One inner node carries the whole 500-byte compressed prefix.
        self.assertEqual(stats["inner_nodes"], 1)
        self.assertEqual(stats["compressed_prefix_bytes"], 500)
        self.assertEqual(t.search(prefix + b"x"), 1)


class TestAdaptiveNodes(unittest.TestCase):
    def _tree_with_first_bytes(self, count):
        t = AdaptiveRadixTree()
        for i in range(count):
            t.insert(bytes([i]) + b"tail", i)
        return t

    def test_node4_up_to_four_children(self):
        counts = self._tree_with_first_bytes(4).node_type_counts()
        self.assertEqual(counts["Node4"], 1)

    def test_grows_to_node16(self):
        counts = self._tree_with_first_bytes(5).node_type_counts()
        self.assertEqual(counts["Node16"], 1)
        counts = self._tree_with_first_bytes(16).node_type_counts()
        self.assertEqual(counts["Node16"], 1)

    def test_grows_to_node48(self):
        counts = self._tree_with_first_bytes(17).node_type_counts()
        self.assertEqual(counts["Node48"], 1)
        counts = self._tree_with_first_bytes(48).node_type_counts()
        self.assertEqual(counts["Node48"], 1)

    def test_grows_to_node256(self):
        counts = self._tree_with_first_bytes(49).node_type_counts()
        self.assertEqual(counts["Node256"], 1)
        t = self._tree_with_first_bytes(256)
        self.assertEqual(t.node_type_counts()["Node256"], 1)
        for i in range(256):
            self.assertEqual(t.search(bytes([i]) + b"tail"), i)

    def test_shrinks_back_down(self):
        t = self._tree_with_first_bytes(256)
        for i in range(256 - 48):
            t.delete(bytes([i]) + b"tail")
        self.assertEqual(t.node_type_counts()["Node48"], 1)
        for i in range(256 - 48, 256 - 16):
            t.delete(bytes([i]) + b"tail")
        self.assertEqual(t.node_type_counts()["Node16"], 1)
        for i in range(256 - 16, 256 - 4):
            t.delete(bytes([i]) + b"tail")
        self.assertEqual(t.node_type_counts()["Node4"], 1)
        self.assertEqual(len(t), 4)

    def test_node48_ordered_iteration_after_removals(self):
        t = self._tree_with_first_bytes(48)
        for i in range(0, 48, 2):
            t.delete(bytes([i]) + b"tail")
        keys = list(t.keys())
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), 24)

    def test_stats_fields(self):
        t = AdaptiveRadixTree([(b"a/b/c", 1), (b"a/b/d", 2), (b"a/e", 3)])
        stats = t.stats()
        self.assertEqual(stats["size"], 3)
        self.assertEqual(stats["leaf_count"], 3)
        self.assertGreater(stats["inner_nodes"], 0)
        self.assertGreater(stats["memory_bytes_excluding_values"], 0)
        self.assertGreater(stats["bytes_per_key_excluding_values"], 0)
        self.assertGreaterEqual(stats["max_branch_depth"], 1)

    def test_memory_grows_with_size(self):
        small = AdaptiveRadixTree([(f"k{i}".encode(), i) for i in range(10)])
        big = AdaptiveRadixTree([(f"k{i}".encode(), i) for i in range(1000)])
        self.assertGreater(big.memory_bytes(), small.memory_bytes())


class TestScans(unittest.TestCase):
    def setUp(self):
        self.items = [
            (b"tenant-001/key-1", 1),
            (b"tenant-001/key-2", 2),
            (b"tenant-002/key-1", 3),
            (b"tenant-010/key-1", 4),
            (b"other/key-1", 5),
        ]
        self.t = AdaptiveRadixTree(self.items)

    def test_prefix_scan(self):
        got = self.t.prefix_scan(b"tenant-001/")
        self.assertEqual(got, [(b"tenant-001/key-1", 1), (b"tenant-001/key-2", 2)])

    def test_prefix_scan_empty_prefix_returns_all_sorted(self):
        self.assertEqual(self.t.prefix_scan(b""), sorted(self.items))

    def test_prefix_scan_no_match(self):
        self.assertEqual(self.t.prefix_scan(b"tenant-999/"), [])
        self.assertEqual(self.t.prefix_scan(b"tenant-001/key-9"), [])

    def test_prefix_scan_ends_inside_compressed_prefix(self):
        # "tenant-0" ends inside shared compressed path segments.
        got = self.t.prefix_scan(b"tenant-0")
        self.assertEqual(len(got), 4)

    def test_prefix_scan_exact_key(self):
        self.assertEqual(
            self.t.prefix_scan(b"other/key-1"), [(b"other/key-1", 5)]
        )

    def test_prefix_scan_limit(self):
        self.assertEqual(len(self.t.prefix_scan(b"tenant-", limit=2)), 2)
        self.assertEqual(self.t.prefix_scan(b"tenant-", limit=0), [])
        with self.assertRaises(ValueError):
            self.t.prefix_scan(b"tenant-", limit=-1)

    def test_prefix_count(self):
        self.assertEqual(self.t.prefix_count(b"tenant-"), 4)
        self.assertEqual(self.t.prefix_count(b"nope"), 0)

    def test_range_scan_bounds(self):
        got = self.t.range_scan(b"tenant-001/", b"tenant-010/")
        self.assertEqual(
            [k for k, _ in got],
            [b"tenant-001/key-1", b"tenant-001/key-2", b"tenant-002/key-1"],
        )

    def test_range_scan_unbounded(self):
        self.assertEqual(self.t.range_scan(), sorted(self.items))
        self.assertEqual(len(self.t.range_scan(lo=b"tenant-002/")), 2)
        self.assertEqual(len(self.t.range_scan(hi=b"other0")), 1)

    def test_range_scan_empty_and_inverted(self):
        self.assertEqual(self.t.range_scan(b"z", b"a"), [])
        self.assertEqual(self.t.range_scan(b"a", b"a"), [])

    def test_range_scan_limit(self):
        self.assertEqual(len(self.t.range_scan(limit=3)), 3)

    def test_longest_prefix_match(self):
        t = AdaptiveRadixTree([(b"10.", "a"), (b"10.1.", "b"), (b"192.168.", "c")])
        self.assertEqual(t.longest_prefix_match(b"10.1.2.3"), (b"10.1.", "b"))
        self.assertEqual(t.longest_prefix_match(b"10.9.9.9"), (b"10.", "a"))
        self.assertEqual(t.longest_prefix_match(b"10.1."), (b"10.1.", "b"))
        self.assertIsNone(t.longest_prefix_match(b"8.8.8.8"))

    def test_longest_prefix_match_empty_key(self):
        t = AdaptiveRadixTree([(b"", "root"), (b"a", "a")])
        self.assertEqual(t.longest_prefix_match(b"zzz"), (b"", "root"))

    def test_floor_and_ceiling(self):
        t = AdaptiveRadixTree([(b"b", 2), (b"d", 4), (b"f", 6)])
        self.assertEqual(t.floor(b"d"), (b"d", 4))
        self.assertEqual(t.floor(b"e"), (b"d", 4))
        self.assertIsNone(t.floor(b"a"))
        self.assertEqual(t.ceiling(b"d"), (b"d", 4))
        self.assertEqual(t.ceiling(b"c"), (b"d", 4))
        self.assertIsNone(t.ceiling(b"z"))

    def test_iteration_is_sorted_regardless_of_insert_order(self):
        keys = [b"m", b"a", b"z", b"ab", b"aa", b"m/n"]
        t = AdaptiveRadixTree([(k, i) for i, k in enumerate(keys)])
        self.assertEqual(list(t.keys()), sorted(keys))
        self.assertEqual(list(t), sorted(keys))
        self.assertEqual(sorted(t.values()), list(range(len(keys))))

    def test_mutation_during_iteration_raises(self):
        t = AdaptiveRadixTree([(b"a", 1), (b"b", 2), (b"c", 3)])
        it = t.items()
        next(it)
        t.insert(b"d", 4)
        with self.assertRaises(RuntimeError):
            next(it)


class TestBulkLoad(unittest.TestCase):
    def test_bulk_load_sorted(self):
        items = [(f"k{i:05d}".encode(), i) for i in range(1000)]
        t = AdaptiveRadixTree()
        self.assertEqual(t.bulk_load(items), 1000)
        self.assertEqual(list(t.items()), items)

    def test_bulk_load_rejects_unsorted(self):
        t = AdaptiveRadixTree()
        with self.assertRaises(ValueError):
            t.bulk_load([(b"b", 1), (b"a", 2)])

    def test_bulk_load_rejects_duplicates(self):
        t = AdaptiveRadixTree()
        with self.assertRaises(ValueError):
            t.bulk_load([(b"a", 1), (b"a", 2)])

    def test_bulk_load_rejects_nonempty_tree(self):
        t = AdaptiveRadixTree([(b"a", 1)])
        with self.assertRaises(ValueError):
            t.bulk_load([(b"b", 2)])

    def test_bulk_load_empty(self):
        t = AdaptiveRadixTree()
        self.assertEqual(t.bulk_load([]), 0)
        self.assertEqual(len(t), 0)

    def test_from_items_sorts_and_dedups_last_wins(self):
        t = AdaptiveRadixTree.from_items([(b"b", 1), (b"a", 2), (b"b", 3)])
        self.assertEqual(list(t.items()), [(b"a", 2), (b"b", 3)])

    def test_bulk_built_matches_incrementally_built(self):
        items = [(f"tenant-{i % 17}/svc-{i % 5}/key-{i:05d}".encode(), i)
                 for i in range(3000)]
        bulk = AdaptiveRadixTree.from_items(items)
        inc = AdaptiveRadixTree(items)
        self.assertEqual(list(bulk.items()), list(inc.items()))
        self.assertEqual(bulk.node_type_counts(), inc.node_type_counts())

    def test_bulk_then_insert_delete(self):
        items = [(f"k{i:04d}".encode(), i) for i in range(500)]
        t = AdaptiveRadixTree.from_items(items)
        t.insert(b"k0250x", -1)
        t.delete(b"k0000")
        self.assertEqual(t.search(b"k0250x"), -1)
        self.assertIsNone(t.search(b"k0000"))
        self.assertEqual(len(t), 500)


if __name__ == "__main__":
    unittest.main()
