"""OpenCV-based 8x8 square extraction and preprocessing for ChessVision AI."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.constants import SQUARE_IMAGE_SIZE


def extract_squares(
    board_rgb: np.ndarray,
    square_size: int = SQUARE_IMAGE_SIZE,
    normalize: bool = False,
) -> np.ndarray:
    """Slice an aligned RGB board image into 64 squares in a8..h1 row-major order.

    Args:
        board_rgb: Aligned board image as (H, W, 3) uint8 or float array in RGB order.
        square_size: Target output height/width for each square (default 64).
        normalize: If True, returns float32 in [0.0, 1.0]; otherwise uint8 in [0, 255].

    Returns:
        Array of shape (64, square_size, square_size, 3) in RGB order.
    """
    if board_rgb.ndim != 3 or board_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB board image, got shape {board_rgb.shape}")

    height, width, _ = board_rgb.shape
    if height < 64 or width < 64:
        raise ValueError(f"Board image too small ({width}x{height}); minimum is 64x64")

    if np.issubdtype(board_rgb.dtype, np.floating):
        scale = 255.0 if float(np.max(board_rgb)) <= 1.0 else 1.0
        board_u8 = np.clip(np.round(board_rgb * scale), 0, 255).astype(np.uint8)
    else:
        board_u8 = np.clip(board_rgb, 0, 255).astype(np.uint8)

    # Compute exact integer grid boundaries so all 64 squares tile cleanly even if
    # height/width is not divisible by 8.
    row_bounds = np.linspace(0, height, 9, dtype=np.int32)
    col_bounds = np.linspace(0, width, 9, dtype=np.int32)

    squares = np.empty((64, square_size, square_size, 3), dtype=np.uint8)
    idx = 0
    for row in range(8):
        y0, y1 = int(row_bounds[row]), int(row_bounds[row + 1])
        for col in range(8):
            x0, x1 = int(col_bounds[col]), int(col_bounds[col + 1])
            patch = board_u8[y0:y1, x0:x1]
            if patch.shape[0] != square_size or patch.shape[1] != square_size:
                interp = cv2.INTER_AREA if (patch.shape[0] > square_size or patch.shape[1] > square_size) else cv2.INTER_LINEAR
                patch = cv2.resize(patch, (square_size, square_size), interpolation=interp)
            squares[idx] = patch
            idx += 1

    if normalize:
        return squares.astype(np.float32) / 255.0
    return squares


def preprocess_squares_for_model(squares_uint8: np.ndarray) -> np.ndarray:
    """Convert (N, 64, 64, 3) uint8 RGB squares into float32 [0.0, 1.0] tensors."""
    if squares_uint8.dtype == np.float32:
        return squares_uint8
    return squares_uint8.astype(np.float32) / 255.0


def load_board_image_rgb(image_path: str) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Load an image file via OpenCV and convert BGR -> RGB."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to read image file: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, (rgb.shape[1], rgb.shape[0])
