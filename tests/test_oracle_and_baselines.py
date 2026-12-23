import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.baselines import NaiveTrie, SortedListIndex, dict_memory_bytes
from src.oracle import (
    prefix_heavy_keys,
    random_hex_keys,
    run_oracle_workload,
    sequential_keys,
    url_like_keys,
)
from src.tree import AdaptiveRadixTree


class TestOracleWorkloads(unittest.TestCase):
    def test_oracle_seed_1(self):
        summary = run_oracle_workload(operations=6_000, seed=1)
        self.assertEqual(summary["mismatches"], 0)
        self.assertGreater(summary["operation_counts"]["delete_hit"], 0)
        self.assertGreater(summary["operation_counts"]["prefix_scan"], 0)

    def test_oracle_seed_2(self):
        summary = run_oracle_workload(operations=6_000, seed=2024)
        self.assertEqual(summary["mismatches"], 0)

    def test_oracle_seed_3_prefix_heavy_deletions(self):
        summary = run_oracle_workload(operations=8_000, seed=777)
        self.assertEqual(summary["mismatches"], 0)
        self.assertGreater(summary["operation_counts"]["range_scan"], 0)
        self.assertGreater(
            summary["operation_counts"]["longest_prefix_match"], 0
        )

    def test_random_insert_delete_against_dict(self):
        rng = random.Random(5)
        keys = random_hex_keys(2_000, seed=5)
        t = AdaptiveRadixTree()
        oracle = {}
        for k in keys:
            t.insert(k, len(k))
            oracle[k] = len(k)
        rng.shuffle(keys)
        for k in keys[:1_000]:
            self.assertTrue(t.delete(k))
            del oracle[k]
        self.assertEqual(list(t.items()), sorted(oracle.items()))


class TestKeyGenerators(unittest.TestCase):
    def test_prefix_heavy_keys_unique_and_shared(self):
        keys = prefix_heavy_keys(1_000, seed=3)
        self.assertEqual(len(set(keys)), 1_000)
        self.assertTrue(all(k.startswith(b"tenant-") for k in keys))
        tenant0 = [k for k in keys if k.startswith(b"tenant-000/")]
        self.assertEqual(len(tenant0), 10)

    def test_random_hex_keys_unique(self):
        keys = random_hex_keys(500, seed=3)
        self.assertEqual(len(set(keys)), 500)
        self.assertTrue(all(len(k) == 24 for k in keys))

    def test_url_and_sequential_keys(self):
        self.assertTrue(all(k.startswith(b"https://") for k in url_like_keys(50)))
        self.assertEqual(sequential_keys(3),
                         [b"key-00000000", b"key-00000001", b"key-00000002"])

    def test_generators_are_deterministic(self):
        self.assertEqual(prefix_heavy_keys(100, seed=9),
                         prefix_heavy_keys(100, seed=9))


class TestBaselines(unittest.TestCase):
    def test_naive_trie_basic(self):
        trie = NaiveTrie()
        trie.insert(b"hello", 1)
        trie.insert(b"hell", 2)
        self.assertEqual(trie.search(b"hello"), 1)
        self.assertEqual(trie.search(b"hell"), 2)
        self.assertIsNone(trie.search(b"hel"))
        self.assertEqual(trie.prefix_scan(b"hell"),
                         [(b"hell", 2), (b"hello", 1)])
        self.assertTrue(trie.delete(b"hell"))
        self.assertFalse(trie.delete(b"hell"))
        self.assertEqual(len(trie), 1)

    def test_naive_trie_matches_dict(self):
        keys = prefix_heavy_keys(1_000, seed=4)
        trie = NaiveTrie()
        for i, k in enumerate(keys):
            trie.insert(k, i)
        for i, k in enumerate(keys):
            self.assertEqual(trie.search(k), i)
        self.assertGreater(trie.node_count(), 1_000)
        self.assertGreater(trie.memory_bytes(), 0)

    def test_sorted_list_index_basic(self):
        idx = SortedListIndex()
        for k, v in [(b"c", 3), (b"a", 1), (b"b", 2), (b"ab", 4)]:
            idx.insert(k, v)
        self.assertEqual(idx.search(b"ab"), 4)
        self.assertIsNone(idx.search(b"d"))
        self.assertEqual(idx.prefix_scan(b"a"), [(b"a", 1), (b"ab", 4)])
        self.assertFalse(idx.insert(b"a", 10))
        self.assertEqual(idx.search(b"a"), 10)
        self.assertTrue(idx.delete(b"a"))
        self.assertFalse(idx.delete(b"a"))
        self.assertEqual(len(idx), 3)

    def test_sorted_list_prefix_with_ff(self):
        idx = SortedListIndex()
        idx.bulk_load_sorted([(b"\xffa", 1), (b"\xff\xff", 2), (b"a", 3)])
        self.assertEqual(idx.prefix_scan(b"\xff"),
                         [(b"\xffa", 1), (b"\xff\xff", 2)])

    def test_dict_memory_bytes_positive(self):
        d = {b"key-%d" % i: i for i in range(100)}
        self.assertGreater(dict_memory_bytes(d), 0)

    def test_art_agrees_with_baselines_on_prefix_scan(self):
        keys = url_like_keys(2_000, seed=8)
        art = AdaptiveRadixTree.from_items([(k, i) for i, k in enumerate(keys)])
        trie = NaiveTrie()
        idx = SortedListIndex()
        for i, k in enumerate(keys):
            trie.insert(k, i)
        idx.bulk_load_sorted([(k, i) for i, k in enumerate(keys)])
        prefix = b"https://api.example.com/"
        self.assertEqual(art.prefix_scan(prefix), trie.prefix_scan(prefix))
        self.assertEqual(art.prefix_scan(prefix), idx.prefix_scan(prefix))


if __name__ == "__main__":
    unittest.main()
