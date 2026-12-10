"""Unit tests for confidence evaluation, board reconstruction, and manual correction."""

import numpy as np

from src.board_reconstructor import apply_manual_corrections, reconstruct_board
from src.confidence import compute_calibration_metrics, evaluate_square_probabilities


def _make_confident_probs(labels):
    probs = np.full((64, 13), 0.001, dtype=np.float32)
    for idx, cls_id in enumerate(labels):
        probs[idx, cls_id] = 0.988
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def test_confidence_flags_uncertain_squares():
    labels = [0] * 64
    labels[0] = 10  # a8 black rook
    probs = _make_confident_probs(labels)
    # Make e4 (row 4, col 4 -> index 36) ambiguous between empty and white pawn
    probs[36] = 0.0
    probs[36, 0] = 0.52
    probs[36, 1] = 0.48

    evals = evaluate_square_probabilities(probs, confidence_threshold=0.85, margin_threshold=0.25)
    assert evals[0].is_uncertain is False
    assert evals[36].square == "e4"
    assert evals[36].is_uncertain is True
    assert len(evals[36].top_k) == 3
    assert evals[36].top_k[0]["class_id"] == 0
    assert evals[36].top_k[1]["class_id"] == 1


def test_board_reconstruction_and_manual_correction():
    labels = [0] * 64
    labels[4] = 12   # e8 black king
    labels[60] = 6   # e1 white king
    labels[36] = 0   # e4 currently empty (uncertain)
    probs = _make_confident_probs(labels)
    probs[36] = 0.0
    probs[36, 0] = 0.55
    probs[36, 1] = 0.45

    board = reconstruct_board(probs, confidence_threshold=0.85)
    assert board["piece_placement_fen"] == "4k3/8/8/8/8/8/8/4K3"
    assert board["uncertain_count"] == 1
    assert board["uncertain_squares"][0]["square"] == "e4"
    assert board["counts"] == {
        "white_pieces": 1,
        "black_pieces": 1,
        "empty_squares": 62,
        "total_pieces": 2,
    }

    # Apply manual override on e4 -> white pawn (1)
    corrected = apply_manual_corrections(board["labels"], {"e4": 1})
    assert corrected["piece_placement_fen"] == "4k3/8/8/8/4P3/8/8/4K3"
    assert corrected["counts"]["white_pieces"] == 2
    assert corrected["counts"]["empty_squares"] == 61


def test_calibration_metrics_sanity():
    probs = np.array(
        [
            [0.9, 0.1] + [0.0] * 11,
            [0.2, 0.8] + [0.0] * 11,
        ],
        dtype=np.float64,
    )
    cal = compute_calibration_metrics(probs, [0, 1], n_bins=5)
    assert cal["overall_accuracy"] == 1.0
    assert 0.0 <= cal["ece"] <= 0.2
