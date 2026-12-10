"""Chessboard reconstruction and manual square correction logic."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from src.confidence import SquareConfidence, evaluate_square_probabilities
from src.constants import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CLASS_TO_FEN,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    NUM_CLASSES,
    SQUARE_NAMES,
)
from src.fen_generator import square_labels_to_fen, validate_chess_position


def reconstruct_board(
    probs: np.ndarray,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    manual_overrides: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Reconstruct a full 8x8 board, piece counts, uncertainty info, and FEN from (64, 13) probs."""
    square_evals: List[SquareConfidence] = evaluate_square_probabilities(
        probs=probs,
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
    )

    labels = [sq.predicted_class for sq in square_evals]
    overrides = dict(manual_overrides or {})

    squares_payload: List[Dict[str, Any]] = []
    uncertain_squares: List[Dict[str, Any]] = []

    for idx, sq_eval in enumerate(square_evals):
        sq_name = sq_eval.square
        overridden = sq_name in overrides
        effective_class = sq_eval.predicted_class
        if overridden:
            override_cls = int(overrides[sq_name])
            if override_cls < 0 or override_cls >= NUM_CLASSES:
                raise ValueError(f"Invalid override class {override_cls} for square {sq_name}")
            effective_class = override_cls
            labels[idx] = effective_class

        is_uncertain = False if overridden else sq_eval.is_uncertain
        entry = {
            "square": sq_name,
            "index": idx,
            "row": idx // 8,
            "col": idx % 8,
            "class_id": effective_class,
            "class_name": CLASS_NAMES[effective_class],
            "display_name": CLASS_DISPLAY_NAMES[effective_class],
            "fen_symbol": CLASS_TO_FEN[effective_class],
            "confidence": sq_eval.confidence,
            "margin": sq_eval.margin,
            "entropy": sq_eval.entropy,
            "is_uncertain": is_uncertain,
            "uncertainty_reasons": [] if overridden else sq_eval.uncertainty_reasons,
            "top_k": sq_eval.top_k,
            "overridden": overridden,
        }
        squares_payload.append(entry)
        if is_uncertain:
            uncertain_squares.append(entry)

    piece_placement_fen = square_labels_to_fen(labels)
    chess_validation = validate_chess_position(piece_placement_fen)

    white_count = sum(1 for c in labels if 1 <= c <= 6)
    black_count = sum(1 for c in labels if 7 <= c <= 12)
    empty_count = sum(1 for c in labels if c == 0)

    board_matrix = [
        [squares_payload[r * 8 + c]["fen_symbol"] or "." for c in range(8)]
        for r in range(8)
    ]

    confidences = [sq.confidence for sq in square_evals]

    return {
        "piece_placement_fen": piece_placement_fen,
        "fen_type": "piece_placement_only",
        "board_matrix": board_matrix,
        "labels": labels,
        "squares": squares_payload,
        "uncertain_squares": uncertain_squares,
        "uncertain_count": len(uncertain_squares),
        "counts": {
            "white_pieces": white_count,
            "black_pieces": black_count,
            "empty_squares": empty_count,
            "total_pieces": white_count + black_count,
        },
        "confidence_summary": {
            "mean_confidence": float(np.mean(confidences)),
            "min_confidence": float(np.min(confidences)),
            "confidence_threshold": confidence_threshold,
            "margin_threshold": margin_threshold,
        },
        "chess_validation": chess_validation,
    }


def apply_manual_corrections(
    labels: Sequence[int],
    corrections: Mapping[str, int],
) -> Dict[str, Any]:
    """Apply manual square corrections to 64 class labels and recalculate piece-placement FEN."""
    if len(labels) != 64:
        raise ValueError(f"Expected 64 labels, got {len(labels)}")

    updated = [int(x) for x in labels]
    square_to_idx = {name: i for i, name in enumerate(SQUARE_NAMES)}

    for sq_name, cls_id in corrections.items():
        if sq_name not in square_to_idx:
            raise ValueError(f"Unknown chess square '{sq_name}'")
        cls_int = int(cls_id)
        if cls_int < 0 or cls_int >= NUM_CLASSES:
            raise ValueError(f"Invalid class ID {cls_int} for square {sq_name}")
        updated[square_to_idx[sq_name]] = cls_int

    fen = square_labels_to_fen(updated)
    white_count = sum(1 for c in updated if 1 <= c <= 6)
    black_count = sum(1 for c in updated if 7 <= c <= 12)
    empty_count = sum(1 for c in updated if c == 0)

    return {
        "piece_placement_fen": fen,
        "fen_type": "piece_placement_only",
        "labels": updated,
        "counts": {
            "white_pieces": white_count,
            "black_pieces": black_count,
            "empty_squares": empty_count,
            "total_pieces": white_count + black_count,
        },
        "chess_validation": validate_chess_position(fen),
    }
