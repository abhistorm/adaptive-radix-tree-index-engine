#!/usr/bin/env python3
"""Run the full experiment: oracle correctness + benchmarks + plots.

Writes ``results/results.json`` and three charts in ``docs/images/``
from the actual measured data. Synthetic seeded keys only; timings
are wall-clock on this machine.

Usage:  python scripts/run_experiment.py [--n 100000]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO_ROOT)

from src.benchmarks import run_benchmarks
from src.oracle import prefix_heavy_keys, run_oracle_workload
from src.tree import AdaptiveRadixTree

LABELS = {
    "art": "ART (this project)",
    "dict": "dict",
    "sorted_list": "sorted list (bisect)",
    "naive_trie": "naive trie",
}
COLORS = {
    "art": "#2563eb",
    "dict": "#dc2626",
    "sorted_list": "#059669",
    "naive_trie": "#d97706",
}
ORDER = ["art", "dict", "sorted_list", "naive_trie"]


def persistence_check(n: int) -> dict:
    keys = prefix_heavy_keys(n, seed=42)
    tree = AdaptiveRadixTree.from_items([(k, i) for i, k in enumerate(keys)])
    start = time.perf_counter()
    data = tree.dumps()
    dump_seconds = time.perf_counter() - start
    start = time.perf_counter()
    restored = AdaptiveRadixTree.loads(data)
    load_seconds = time.perf_counter() - start
    assert list(restored.items()) == list(tree.items())
    return {
        "entries": n,
        "serialised_bytes": len(data),
        "bytes_per_entry": round(len(data) / n, 2),
        "dump_seconds": round(dump_seconds, 4),
        "load_seconds": round(load_seconds, 4),
        "roundtrip_verified": True,
    }


def make_plots(bench: dict, images_dir: str) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(images_dir, exist_ok=True)
    written = []
    n = bench["n"]

    # 1. Throughput: insert / lookup / delete (log scale).
    phases = [
        ("Insert\n(random order)", bench["insert_random_order"]),
        ("Lookup hit", bench["lookup_hit"]),
        ("Delete all\n(random order)", bench["delete_all_random_order"]),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(phases))
    width = 0.19
    for i, name in enumerate(ORDER):
        values = [phase[1][name]["ops_per_second"] for phase in phases]
        bars = ax.bar(
            x + (i - 1.5) * width, values, width,
            label=LABELS[name], color=COLORS[name],
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value/1e6:.2f}M" if value >= 1e6 else f"{value/1e3:.0f}k",
                (bar.get_x() + bar.get_width() / 2, value),
                ha="center", va="bottom", fontsize=8, rotation=0,
            )
    ax.set_xticks(x, [p[0] for p in phases])
    ax.set_ylabel("operations / second (log scale)")
    ax.set_yscale("log")
    ax.set_title(
        f"Throughput at n={n:,} prefix-heavy keys "
        "(synthetic benchmark, this machine)"
    )
    ax.legend(frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = os.path.join(images_dir, "throughput.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path)

    # 2. Memory bytes per key.
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    per_key = bench["memory_bytes_per_key_excluding_values"]
    values = [per_key[name] for name in ORDER]
    bars = ax.bar(
        [LABELS[name] for name in ORDER], values,
        color=[COLORS[name] for name in ORDER], width=0.58,
    )
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.1f} B/key",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center", va="bottom", fontsize=10,
        )
    ax.set_ylabel("bytes per key (shallow accounting, values excluded)")
    ax.set_title(f"Index memory per key at n={n:,}")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = os.path.join(images_dir, "memory_per_key.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path)

    # 3. Lookup latency vs n.
    scaling = bench["lookup_latency_vs_n"]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ns = [row["n"] for row in scaling]
    series = [
        ("art", "art_ns_per_lookup"),
        ("dict", "dict_ns_per_lookup"),
        ("sorted_list", "sorted_list_ns_per_lookup"),
        ("naive_trie", "naive_trie_ns_per_lookup"),
    ]
    for name, field in series:
        ax.plot(
            ns, [row[field] for row in scaling],
            marker="o", linewidth=2, label=LABELS[name], color=COLORS[name],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of keys (n)")
    ax.set_ylabel("lookup latency (ns / op, log scale)")
    ax.set_title("Point-lookup latency vs index size")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    path = os.path.join(images_dir, "lookup_latency_vs_n.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path)

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000,
                        help="benchmark size (default 100000)")
    args = parser.parse_args()

    print("Running oracle correctness workloads (2 seeds x 30,000 ops)...")
    oracle = [run_oracle_workload(30_000, seed=s) for s in (1234, 99)]
    for row in oracle:
        print(f"  seed {row['seed']}: {row['operations']} ops, "
              f"final size {row['final_size']}, mismatches {row['mismatches']}")

    print(f"Running benchmarks at n={args.n:,}...")
    bench = run_benchmarks(n=args.n)

    print("Running persistence round-trip check...")
    persistence = persistence_check(args.n)
    print(f"  {persistence['serialised_bytes']:,} bytes for "
          f"{persistence['entries']:,} entries "
          f"({persistence['bytes_per_entry']} B/entry), verified")

    results = {
        "disclaimer": (
            "Synthetic benchmark: seeded generated keys, wall-clock "
            "timings on one machine. Absolute numbers vary by hardware; "
            "ratios between structures are the meaningful signal. "
            "Memory is shallow sys.getsizeof accounting excluding values."
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "oracle_correctness": oracle,
        "benchmarks": bench,
        "persistence": persistence,
    }

    results_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {os.path.relpath(results_path, REPO_ROOT)}")

    images = make_plots(bench, os.path.join(REPO_ROOT, "docs", "images"))
    for path in images:
        print(f"Wrote {os.path.relpath(path, REPO_ROOT)} "
              f"({os.path.getsize(path):,} bytes)")

    ins = bench["insert_random_order"]
    look = bench["lookup_hit"]
    mem = bench["memory_bytes_per_key_excluding_values"]
    print("\nHeadline numbers:")
    for name in ORDER:
        print(f"  {LABELS[name]:22s} insert {ins[name]['ops_per_second']:>10,} ops/s | "
              f"lookup {look[name]['ops_per_second']:>10,} ops/s | "
              f"{mem[name]:.1f} B/key")
    print(f"  prefix scan ({bench['prefix_scan']['matches']} matches): "
          + ", ".join(
              f"{LABELS[k]} {v} us"
              for k, v in bench["prefix_scan"]["microseconds_per_scan"].items()
          ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
