"""Comprehensive square-level, board-level, style-level, and confidence evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ml.data_pipeline import create_eval_board_dataset
from src.confidence import compute_calibration_metrics
from src.constants import CLASS_NAMES, DEFAULT_CONFIDENCE_THRESHOLD, NUM_CLASSES
from src.fen_generator import square_labels_to_fen


def _evaluate_board_split(
    model: tf.keras.Model,
    shard_paths: List[str],
    split_name: str,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """Run batched 64-square inference across every board in a split and compute metrics."""
    ds = create_eval_board_dataset(shard_paths)

    all_probs: List[np.ndarray] = []
    all_true: List[np.ndarray] = []
    board_correct_counts: List[int] = []
    board_fen_matches: List[bool] = []
    board_min_conf: List[float] = []
    board_styles: List[int] = []
    difficult_boards: List[Dict[str, Any]] = []

    style_correct_squares: Dict[int, List[int]] = defaultdict(list)
    style_fen_matches: Dict[int, List[bool]] = defaultdict(list)

    for squares, labels, fen_bytes, style_tensor in ds:
        probs = model(squares, training=False).numpy()  # (64, 13)
        y_true = labels.numpy()  # (64,)
        y_pred = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)

        all_probs.append(probs)
        all_true.append(y_true)

        correct_sq = int(np.sum(y_pred == y_true))
        pred_fen = square_labels_to_fen(y_pred.tolist())
        true_fen = fen_bytes.numpy().decode("utf-8")
        fen_match = pred_fen == true_fen
        style_id = int(style_tensor.numpy())
        min_conf = float(np.min(confs))

        board_correct_counts.append(correct_sq)
        board_fen_matches.append(fen_match)
        board_min_conf.append(min_conf)
        board_styles.append(style_id)

        style_correct_squares[style_id].append(correct_sq)
        style_fen_matches[style_id].append(fen_match)

        if not fen_match or min_conf < confidence_threshold:
            difficult_boards.append(
                {
                    "true_fen": true_fen,
                    "pred_fen": pred_fen,
                    "correct_squares": correct_sq,
                    "fen_exact_match": fen_match,
                    "min_square_confidence": round(min_conf, 4),
                    "style_cluster": style_id,
                }
            )

    probs_cat = np.vstack(all_probs)
    y_true_cat = np.concatenate(all_true)
    y_pred_cat = np.argmax(probs_cat, axis=1)
    confs_cat = np.max(probs_cat, axis=1)

    # Square-level metrics
    sq_acc = float(accuracy_score(y_true_cat, y_pred_cat))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_cat, y_pred_cat, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_cat, y_pred_cat, average="weighted", zero_division=0
    )
    cls_report = classification_report(
        y_true_cat,
        y_pred_cat,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=list(range(NUM_CLASSES)))

    # Board-level metrics
    num_boards = len(board_correct_counts)
    all_64_correct = sum(1 for c in board_correct_counts if c == 64)
    fen_exact_count = sum(1 for m in board_fen_matches if m)

    per_style_metrics = []
    for style_id in sorted(style_correct_squares.keys()):
        sq_list = style_correct_squares[style_id]
        fen_list = style_fen_matches[style_id]
        per_style_metrics.append(
            {
                "style_cluster": style_id,
                "boards": len(sq_list),
                "mean_correct_squares": round(float(np.mean(sq_list)), 4),
                "square_accuracy": round(float(np.sum(sq_list) / (len(sq_list) * 64)), 6),
                "fen_exact_match_accuracy": round(float(np.mean(fen_list)), 6),
            }
        )

    # Confidence calibration & abstention trade-off
    calibration = compute_calibration_metrics(probs_cat, y_true_cat, n_bins=15)
    abstention_curve = []
    errors = y_pred_cat != y_true_cat
    total_errors = int(np.sum(errors))
    for thresh in (0.70, 0.80, 0.85, 0.90, 0.95):
        accepted = confs_cat >= thresh
        cov = float(np.mean(accepted))
        accepted_acc = float(np.mean(y_pred_cat[accepted] == y_true_cat[accepted])) if np.any(accepted) else 1.0
        flagged_errors = int(np.sum((~accepted) & errors))
        abstention_curve.append(
            {
                "confidence_threshold": thresh,
                "coverage": round(cov, 6),
                "flagged_squares": int(np.sum(~accepted)),
                "accepted_square_accuracy": round(accepted_acc, 6),
                "errors_caught_fraction": round(flagged_errors / total_errors, 4) if total_errors > 0 else 1.0,
            }
        )

    # Sort difficult boards: lowest correct squares, then lowest confidence
    difficult_boards.sort(key=lambda d: (d["correct_squares"], d["min_square_confidence"]))

    # Difficult subset: bottom 5% lowest min-confidence boards
    sorted_indices = np.argsort(board_min_conf)
    n_hard = max(1, int(0.05 * num_boards))
    hard_indices = sorted_indices[:n_hard]
    hard_fen_acc = float(np.mean([board_fen_matches[i] for i in hard_indices]))
    hard_mean_sq = float(np.mean([board_correct_counts[i] for i in hard_indices]))

    return {
        "split_name": split_name,
        "num_boards": num_boards,
        "num_squares": int(len(y_true_cat)),
        "square_level": {
            "accuracy": round(sq_acc, 6),
            "macro_precision": round(float(prec_macro), 6),
            "macro_recall": round(float(rec_macro), 6),
            "macro_f1": round(float(f1_macro), 6),
            "weighted_precision": round(float(prec_weighted), 6),
            "weighted_recall": round(float(rec_weighted), 6),
            "weighted_f1": round(float(f1_weighted), 6),
            "total_misclassified_squares": total_errors,
            "per_class": cls_report,
            "confusion_matrix": cm.tolist(),
        },
        "board_level": {
            "exact_square_accuracy": round(sq_acc, 6),
            "mean_correct_squares_per_board": round(float(np.mean(board_correct_counts)), 4),
            "min_correct_squares_on_board": int(np.min(board_correct_counts)),
            "boards_all_64_correct_count": all_64_correct,
            "boards_all_64_correct_pct": round(all_64_correct / num_boards * 100.0, 4),
            "piece_placement_fen_exact_match_count": fen_exact_count,
            "piece_placement_fen_exact_match_pct": round(fen_exact_count / num_boards * 100.0, 4),
            "lowest_5pct_confidence_subset": {
                "num_boards": n_hard,
                "mean_correct_squares": round(hard_mean_sq, 4),
                "fen_exact_match_pct": round(hard_fen_acc * 100.0, 4),
            },
            "by_board_style": per_style_metrics,
            "hardest_boards_sample": difficult_boards[:15],
        },
        "confidence_evaluation": {
            "distribution": {
                "mean": round(float(np.mean(confs_cat)), 6),
                "std": round(float(np.std(confs_cat)), 6),
                "p01": round(float(np.percentile(confs_cat, 1)), 6),
                "p05": round(float(np.percentile(confs_cat, 5)), 6),
                "median": round(float(np.median(confs_cat)), 6),
                "min": round(float(np.min(confs_cat)), 6),
            },
            "calibration": calibration,
            "abstention_analysis": abstention_curve,
        },
    }


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path, title: str = "ChessVision AI — Test Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)


def evaluate_model(
    model_path: str | Path,
    shards_index: Dict[str, List[str]],
    models_dir: str | Path,
) -> Dict[str, Any]:
    """Evaluate trained Keras model on test and unseen_style_test splits."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(str(model_path), compile=False)

    results: Dict[str, Any] = {}
    if shards_index.get("test"):
        test_res = _evaluate_board_split(model, shards_index["test"], "test")
        results["test"] = test_res
        cm_arr = np.array(test_res["square_level"]["confusion_matrix"], dtype=np.int64)
        save_confusion_matrix_plot(cm_arr, out_dir / "confusion_matrix.png")

    if shards_index.get("unseen_style_test"):
        unseen_res = _evaluate_board_split(
            model, shards_index["unseen_style_test"], "unseen_style_test"
        )
        results["unseen_style_test"] = unseen_res

    with open(out_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
