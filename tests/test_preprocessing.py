"""Unit tests for OpenCV 8x8 square extraction and preprocessing consistency."""

import numpy as np
import pytest

from src.constants import SQUARE_IMAGE_SIZE
from src.square_extractor import extract_squares, preprocess_squares_for_model


def test_extract_squares_order_and_shape():
    # Paint each 50x50 square of a 400x400 board with a unique RGB signature encoding (row, col)
    board = np.zeros((400, 400, 3), dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            y0, y1 = r * 50, (r + 1) * 50
            x0, x1 = c * 50, (c + 1) * 50
            board[y0:y1, x0:x1] = [r * 30, c * 30, (r * 8 + c) * 3]

    squares = extract_squares(board, square_size=SQUARE_IMAGE_SIZE, normalize=False)
    assert squares.shape == (64, 64, 64, 3)
    assert squares.dtype == np.uint8

    # Check a8 (idx 0 -> row=0, col=0)
    assert np.all(squares[0, 32, 32] == np.array([0, 0, 0]))
    # Check h8 (idx 7 -> row=0, col=7)
    assert np.all(squares[7, 32, 32] == np.array([0, 210, 21]))
    # Check a1 (idx 56 -> row=7, col=0)
    assert np.all(squares[56, 32, 32] == np.array([210, 0, 168]))
    # Check h1 (idx 63 -> row=7, col=7)
    assert np.all(squares[63, 32, 32] == np.array([210, 210, 189]))


def test_extract_squares_normalization_and_validation():
    board = np.full((512, 512, 3), 255, dtype=np.uint8)
    squares_norm = extract_squares(board, normalize=True)
    assert squares_norm.dtype == np.float32
    assert np.allclose(squares_norm, 1.0)

    squares_uint8 = extract_squares(board, normalize=False)
    squares_proc = preprocess_squares_for_model(squares_uint8)
    assert np.allclose(squares_proc, squares_norm)

    with pytest.raises(ValueError):
        extract_squares(np.zeros((32, 32, 3), dtype=np.uint8))

    with pytest.raises(ValueError):
        extract_squares(np.zeros((400, 400), dtype=np.uint8))
