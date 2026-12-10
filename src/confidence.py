"""Confidence evaluation, uncertainty detection, and calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from src.constants import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    SQUARE_NAMES,
)


@dataclass
class SquareConfidence:
    """Confidence summary for a single square prediction."""

    square: str
    index: int
    predicted_class: int
    predicted_label: str
    display_name: str
    confidence: float
    second_class: int
    second_label: str
    second_confidence: float
    margin: float
    entropy: float
    is_uncertain: bool
    uncertainty_reasons: List[str]
    top_k: List[Dict[str, Any]]


def evaluate_square_probabilities(
    probs: np.ndarray,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    top_k: int = 3,
) -> List[SquareConfidence]:
    """Evaluate per-square prediction probabilities and flag uncertain squares.

    Args:
        probs: Array of shape (64, 13) containing softmax probabilities.
        confidence_threshold: Minimum top-1 probability required to accept without flag.
        margin_threshold: Minimum (top1 - top2) probability margin required.
        top_k: Number of top candidate classes to attach to each square.
    """
    if probs.shape != (64, len(CLASS_NAMES)):
        raise ValueError(f"Expected probabilities of shape (64, {len(CLASS_NAMES)}), got {probs.shape}")

    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0)
    entropies = -np.sum(clipped * np.log(clipped), axis=1)

    results: List[SquareConfidence] = []
    for idx in range(64):
        p = probs[idx]
        order = np.argsort(p)[::-1]
        c1, c2 = int(order[0]), int(order[1])
        p1, p2 = float(p[c1]), float(p[c2])
        margin = p1 - p2
        entropy = float(entropies[idx])

        reasons: List[str] = []
        if p1 < confidence_threshold:
            reasons.append(f"confidence {p1:.3f} < {confidence_threshold:.2f}")
        if margin < margin_threshold:
            reasons.append(f"margin {margin:.3f} < {margin_threshold:.2f}")

        candidates = [
            {
                "class_id": int(cid),
                "class_name": CLASS_NAMES[int(cid)],
                "display_name": CLASS_DISPLAY_NAMES[int(cid)],
                "probability": float(p[int(cid)]),
            }
            for cid in order[:top_k]
        ]

        results.append(
            SquareConfidence(
                square=SQUARE_NAMES[idx],
                index=idx,
                predicted_class=c1,
                predicted_label=CLASS_NAMES[c1],
                display_name=CLASS_DISPLAY_NAMES[c1],
                confidence=p1,
                second_class=c2,
                second_label=CLASS_NAMES[c2],
                second_confidence=p2,
                margin=margin,
                entropy=entropy,
                is_uncertain=len(reasons) > 0,
                uncertainty_reasons=reasons,
                top_k=candidates,
            )
        )

    return results


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, Brier score, and reliability bins."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    if probs.shape[0] != y_arr.shape[0]:
        raise ValueError("probs and y_true must have the same number of samples")

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_arr).astype(np.float64)

    # Multiclass Brier score
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_arr)), y_arr] = 1.0
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_info: List[Dict[str, Any]] = []
    total = len(y_arr)

    for b in range(n_bins):
        low, high = float(bin_edges[b]), float(bin_edges[b + 1])
        if b == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / total) * gap
            mce = max(mce, gap)
        else:
            avg_conf = None
            avg_acc = None
            gap = None

        bins_info.append(
            {
                "bin_lower": low,
                "bin_upper": high,
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "gap": gap,
            }
        )

    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier_score,
        "mean_confidence": float(np.mean(confidences)),
        "overall_accuracy": float(np.mean(accuracies)),
        "n_bins": n_bins,
        "bins": bins_info,
    }
