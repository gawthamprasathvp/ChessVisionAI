"""Dataset inspection, validation, duplicate detection, and style profiling."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.constants import CLASS_NAMES, NUM_CLASSES, RANDOM_SEED
from src.fen_generator import (
    fen_to_square_labels,
    normalize_fen_placement,
    validate_chess_position,
    validate_piece_placement_fen,
)

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}


def _inspect_single_image(args: Tuple[str, Path, Path]) -> Dict[str, Any]:
    split_dir, img_path, dataset_root = args
    rel_path = str(img_path.relative_to(dataset_root)).replace("\\", "/")
    raw_stem = img_path.stem
    norm_fen = normalize_fen_placement(raw_stem)

    is_fen_valid, fen_err = validate_piece_placement_fen(norm_fen)
    chess_info = validate_chess_position(norm_fen) if is_fen_valid else {"chess_rules_plausible": False}

    labels: Optional[List[int]] = None
    if is_fen_valid:
        labels = fen_to_square_labels(norm_fen)

    file_bytes = img_path.read_bytes()
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    file_size = len(file_bytes)

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return {
            "split_dir": split_dir,
            "rel_path": rel_path,
            "filename": img_path.name,
            "fen": norm_fen,
            "fen_valid": is_fen_valid,
            "fen_error": fen_err,
            "image_valid": False,
            "image_error": "cv2.imdecode returned None",
            "width": 0,
            "height": 0,
            "channels": 0,
            "file_size_bytes": file_size,
            "sha256": sha256,
            "labels": labels,
            "style_vec": None,
            "chess_rules_plausible": bool(chess_info.get("chess_rules_plausible", False)),
        }

    h, w, c = bgr.shape
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    style_vec: Optional[List[float]] = None
    if labels is not None and h >= 64 and w >= 64:
        row_bounds = np.linspace(0, h, 9, dtype=np.int32)
        col_bounds = np.linspace(0, w, 9, dtype=np.int32)
        light_patches = []
        dark_patches = []
        for idx, cls_id in enumerate(labels):
            if cls_id != 0:
                continue
            r, col = idx // 8, idx % 8
            y0, y1 = int(row_bounds[r]), int(row_bounds[r + 1])
            x0, x1 = int(col_bounds[col]), int(col_bounds[col + 1])
            # Center 50% crop avoids border artifacts and piece bleed
            dy = max(1, (y1 - y0) // 4)
            dx = max(1, (x1 - x0) // 4)
            center = rgb[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
            if (r + col) % 2 == 0:
                light_patches.append(center.reshape(-1, 3))
            else:
                dark_patches.append(center.reshape(-1, 3))

        if light_patches and dark_patches:
            light_med = np.median(np.vstack(light_patches), axis=0)
            dark_med = np.median(np.vstack(dark_patches), axis=0)
            style_vec = np.concatenate([light_med, dark_med]).astype(float).tolist()

    return {
        "split_dir": split_dir,
        "rel_path": rel_path,
        "filename": img_path.name,
        "fen": norm_fen,
        "fen_valid": is_fen_valid,
        "fen_error": fen_err,
        "image_valid": True,
        "image_error": None,
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "file_size_bytes": file_size,
        "sha256": sha256,
        "labels": labels,
        "style_vec": style_vec,
        "chess_rules_plausible": bool(chess_info.get("chess_rules_plausible", False)),
    }


def inspect_dataset(
    dataset_dir: str | Path,
    catalog_csv_path: str | Path,
    report_json_path: str | Path,
    report_md_path: str | Path,
    n_style_clusters: int = 28,
    max_workers: int = 16,
) -> Dict[str, Any]:
    """Inspect all images in dataset_dir, validate FENs/images, detect duplicates/styles, and save reports."""
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    candidates: List[Tuple[str, Path, Path]] = []
    found_dirs: Dict[str, int] = {}

    for sub in sorted(dataset_root.iterdir()):
        if sub.is_dir():
            imgs = sorted(p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if imgs:
                found_dirs[sub.name] = len(imgs)
                for p in imgs:
                    candidates.append((sub.name, p, dataset_root))

    # Also check root-level images if any
    root_imgs = sorted(p for p in dataset_root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if root_imgs:
        found_dirs["root"] = len(root_imgs)
        for p in root_imgs:
            candidates.append(("root", p, dataset_root))

    if not candidates:
        raise RuntimeError(f"No images found under {dataset_root}")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_inspect_single_image, candidates))

    # Cluster board styles from empty-square light/dark median RGB vectors
    valid_style_indices = [i for i, r in enumerate(records) if r["style_vec"] is not None]
    style_summary: List[Dict[str, Any]] = []
    if valid_style_indices:
        style_matrix = np.array([records[i]["style_vec"] for i in valid_style_indices], dtype=np.float32)
        k = min(n_style_clusters, len(valid_style_indices))
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        cluster_ids = kmeans.fit_predict(style_matrix)
        for idx_pos, rec_idx in enumerate(valid_style_indices):
            records[rec_idx]["style_cluster"] = int(cluster_ids[idx_pos])
        for rec in records:
            rec.setdefault("style_cluster", -1)

        counts = Counter(int(c) for c in cluster_ids)
        for cid in range(k):
            center = kmeans.cluster_centers_[cid]
            style_summary.append(
                {
                    "style_cluster": cid,
                    "board_count": counts.get(cid, 0),
                    "light_square_rgb": [round(float(x), 1) for x in center[:3]],
                    "dark_square_rgb": [round(float(x), 1) for x in center[3:]],
                }
            )
        style_summary.sort(key=lambda d: d["board_count"], reverse=True)
    else:
        for rec in records:
            rec["style_cluster"] = -1

    # Aggregate statistics
    total_images = len(records)
    corrupt_images = [r["rel_path"] for r in records if not r["image_valid"]]
    invalid_fens = [{"rel_path": r["rel_path"], "error": r["fen_error"]} for r in records if not r["fen_valid"]]
    resolutions = Counter((r["width"], r["height"], r["channels"]) for r in records if r["image_valid"])

    sha_counts = Counter(r["sha256"] for r in records)
    duplicate_image_hashes = {h: c for h, c in sha_counts.items() if c > 1}

    fen_counts = Counter(r["fen"] for r in records if r["fen_valid"])
    duplicate_fens = {f: c for f, c in fen_counts.items() if c > 1}

    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    plausible_count = 0
    piece_counts_per_board: List[int] = []

    for r in records:
        if r["image_valid"] and r["fen_valid"] and r["labels"] is not None:
            for cls_id in r["labels"]:
                class_counts[cls_id] += 1
            piece_counts_per_board.append(sum(1 for c in r["labels"] if c != 0))
        if r["chess_rules_plausible"]:
            plausible_count += 1

    total_squares = int(class_counts.sum())
    class_distribution = [
        {
            "class_id": i,
            "class_name": CLASS_NAMES[i],
            "count": int(class_counts[i]),
            "percentage": round(float(class_counts[i]) / total_squares * 100.0, 4) if total_squares else 0.0,
        }
        for i in range(NUM_CLASSES)
    ]

    # Save catalog CSV (only clean serializable metadata)
    catalog_path = Path(catalog_csv_path)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split_dir",
        "rel_path",
        "filename",
        "fen",
        "fen_valid",
        "image_valid",
        "width",
        "height",
        "channels",
        "file_size_bytes",
        "sha256",
        "style_cluster",
        "chess_rules_plausible",
    ]
    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fieldnames})

    report: Dict[str, Any] = {
        "dataset_dir": str(dataset_root),
        "directories_found": found_dirs,
        "has_official_test_split": "test" in found_dirs and found_dirs["test"] > 0,
        "total_images": total_images,
        "valid_images": total_images - len(corrupt_images),
        "corrupt_images_count": len(corrupt_images),
        "corrupt_images": corrupt_images[:50],
        "valid_fens_count": total_images - len(invalid_fens),
        "invalid_fens_count": len(invalid_fens),
        "invalid_fens": invalid_fens[:50],
        "chess_rules_plausible_boards": plausible_count,
        "chess_rules_implausible_boards": total_images - plausible_count,
        "resolutions": {f"{w}x{h}x{c}": cnt for (w, h, c), cnt in resolutions.items()},
        "unique_image_hashes": len(sha_counts),
        "duplicate_image_hash_groups": len(duplicate_image_hashes),
        "duplicate_image_extra_copies": sum(c - 1 for c in duplicate_image_hashes.values()),
        "unique_fens": len(fen_counts),
        "duplicate_fen_groups": len(duplicate_fens),
        "duplicate_fen_extra_copies": sum(c - 1 for c in duplicate_fens.values()),
        "total_labeled_squares": total_squares,
        "pieces_per_board": {
            "min": int(min(piece_counts_per_board)) if piece_counts_per_board else 0,
            "max": int(max(piece_counts_per_board)) if piece_counts_per_board else 0,
            "mean": round(float(np.mean(piece_counts_per_board)), 2) if piece_counts_per_board else 0.0,
        },
        "class_distribution": class_distribution,
        "estimated_board_styles_count": len(style_summary),
        "board_style_clusters": style_summary,
    }

    r_json = Path(report_json_path)
    r_json.parent.mkdir(parents=True, exist_ok=True)
    with open(r_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write human-readable Markdown report
    lines = [
        "# ChessVision AI — Dataset Inspection Report",
        "",
        f"- **Dataset Path:** `{dataset_root}`",
        f"- **Directories Found:** `{found_dirs}`",
        f"- **Official `test/` Split Present:** `{report['has_official_test_split']}`",
        f"- **Total Images Found:** {total_images:,}",
        f"- **Valid Decodable Images:** {report['valid_images']:,} (Corrupt: {report['corrupt_images_count']})",
        f"- **Valid FEN Filenames:** {report['valid_fens_count']:,} (Invalid: {report['invalid_fens_count']})",
        f"- **Resolutions:** `{report['resolutions']}`",
        f"- **Unique Image Hashes (SHA256):** {report['unique_image_hashes']:,} (Duplicate groups: {report['duplicate_image_hash_groups']})",
        f"- **Unique FEN Positions:** {report['unique_fens']:,} (Duplicate FEN groups: {report['duplicate_fen_groups']})",
        f"- **Chess-Rule Plausible Boards (both kings, no back-rank pawns):** {plausible_count:,} / {total_images:,}",
        f"- **Pieces per Board:** min={report['pieces_per_board']['min']}, max={report['pieces_per_board']['max']}, mean={report['pieces_per_board']['mean']}",
        f"- **Estimated Board Style Clusters:** {len(style_summary)}",
        "",
        "## Square Class Distribution",
        "",
        "| Class ID | Class Name | Count | Percentage |",
        "|---:|---|---:|---:|",
    ]
    for item in class_distribution:
        lines.append(
            f"| {item['class_id']} | {item['class_name']} | {item['count']:,} | {item['percentage']:.2f}% |"
        )

    lines.extend([
        "",
        "## Top Board Style Clusters (Median Empty Light/Dark RGB)",
        "",
        "| Cluster | Boards | Light Square RGB | Dark Square RGB |",
        "|---:|---:|---|---|",
    ])
    for s in style_summary[:15]:
        lines.append(
            f"| {s['style_cluster']} | {s['board_count']:,} | {s['light_square_rgb']} | {s['dark_square_rgb']} |"
        )

    r_md = Path(report_md_path)
    r_md.parent.mkdir(parents=True, exist_ok=True)
    r_md.write_text("\n".join(lines), encoding="utf-8")

    return report
