"""Leakage-free board-level dataset splitting (train / val / test / unseen-style)."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from src.constants import RANDOM_SEED


def create_board_splits(
    catalog_csv_path: str | Path,
    output_manifest_path: str | Path,
    val_fraction: float = 0.125,
    test_fraction: float = 0.125,
    unseen_style_count: int = 3,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Split board images into train/val/test/unseen_style_test with zero leakage.

    Guarantees:
    - Splits happen at board level (all 64 squares from a board stay together).
    - Identical FEN positions and identical image SHA256 hashes never cross splits.
    - Official `test/` directory is preserved if present in the dataset.
    - Holds out `unseen_style_count` board style clusters for out-of-distribution style evaluation.
    """
    rows: List[Dict[str, str]] = []
    with open(catalog_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["fen_valid"] == "True" and row["image_valid"] == "True":
                rows.append(row)

    if not rows:
        raise RuntimeError(f"No valid records found in {catalog_csv_path}")

    rng = np.random.default_rng(seed)

    # Deduplicate exact image hashes deterministically (keep first sorted rel_path)
    rows.sort(key=lambda r: r["rel_path"])
    seen_hashes: Set[str] = set()
    unique_rows: List[Dict[str, str]] = []
    dropped_exact_dups = 0
    for r in rows:
        if r["sha256"] in seen_hashes:
            dropped_exact_dups += 1
            continue
        seen_hashes.add(r["sha256"])
        unique_rows.append(r)

    has_official_test = any(r["split_dir"] == "test" for r in unique_rows)

    splits: Dict[str, List[Dict[str, str]]] = {
        "train": [],
        "val": [],
        "test": [],
        "unseen_style_test": [],
    }

    held_out_styles: List[int] = []

    if has_official_test:
        official_test = [r for r in unique_rows if r["split_dir"] == "test"]
        train_pool = [r for r in unique_rows if r["split_dir"] != "test"]
        splits["test"] = official_test
        test_fens = {r["fen"] for r in official_test}
        # Remove any train_pool boards sharing a FEN with official test
        train_pool = [r for r in train_pool if r["fen"] not in test_fens]
    else:
        train_pool = unique_rows

    # Hold out unseen board style clusters from train_pool for style generalization evaluation
    if unseen_style_count > 0:
        style_counts = Counter(int(r["style_cluster"]) for r in train_pool if int(r["style_cluster"]) >= 0)
        # Pick medium-sized clusters (avoid largest/smallest outliers) deterministically
        sorted_styles = sorted(style_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if len(sorted_styles) > unseen_style_count + 5:
            mid = len(sorted_styles) // 2
            start = max(0, mid - unseen_style_count // 2)
            held_out_styles = [cid for cid, _ in sorted_styles[start : start + unseen_style_count]]
            held_out_set = set(held_out_styles)
            unseen_rows = [r for r in train_pool if int(r["style_cluster"]) in held_out_set]
            unseen_fens = {r["fen"] for r in unseen_rows}
            splits["unseen_style_test"] = unseen_rows
            train_pool = [
                r for r in train_pool
                if int(r["style_cluster"]) not in held_out_set and r["fen"] not in unseen_fens
            ]

    # Group remaining train_pool by FEN so duplicate positions stay in one split
    fen_groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in train_pool:
        fen_groups[r["fen"]].append(r)

    group_keys = sorted(fen_groups.keys())
    perm = rng.permutation(len(group_keys))
    shuffled_groups = [fen_groups[group_keys[i]] for i in perm]

    total_pool = sum(len(g) for g in shuffled_groups)
    target_test = 0 if has_official_test else int(round(total_pool * test_fraction))
    target_val = int(round(total_pool * val_fraction))

    for group in shuffled_groups:
        if not has_official_test and len(splits["test"]) < target_test:
            splits["test"].extend(group)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(group)
        else:
            splits["train"].extend(group)

    # Verify zero FEN and hash overlap across all splits
    split_fens = {name: {r["fen"] for r in items} for name, items in splits.items()}
    split_hashes = {name: {r["sha256"] for r in items} for name, items in splits.items()}
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            assert not (split_fens[a] & split_fens[b]), f"FEN leakage between {a} and {b}"
            assert not (split_hashes[a] & split_hashes[b]), f"Hash leakage between {a} and {b}"

    manifest = {
        "seed": seed,
        "has_official_test_split": has_official_test,
        "dropped_exact_duplicate_images": dropped_exact_dups,
        "held_out_unseen_style_clusters": held_out_styles,
        "counts": {name: len(items) for name, items in splits.items()},
        "square_counts": {name: len(items) * 64 for name, items in splits.items()},
        "splits": {
            name: [
                {
                    "rel_path": r["rel_path"],
                    "fen": r["fen"],
                    "style_cluster": int(r["style_cluster"]),
                }
                for r in items
            ]
            for name, items in splits.items()
        },
    }

    out_path = Path(output_manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {k: v for k, v in manifest.items() if k != "splits"}
