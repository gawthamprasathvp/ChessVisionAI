"""Optional chessboard region detection and perspective alignment for uncropped screenshots."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.constants import BOARD_CANONICAL_SIZE


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def _is_square_like_quad(ordered_pts: np.ndarray, min_aspect: float = 0.75) -> bool:
    """Check whether an ordered 4-point polygon is reasonably square and convex."""
    tl, tr, br, bl = ordered_pts
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_left = float(np.linalg.norm(bl - tl))
    h_right = float(np.linalg.norm(br - tr))
    widths = [w_top, w_bot]
    heights = [h_left, h_right]
    if min(widths) < 64 or min(heights) < 64:
        return False
    mean_w = 0.5 * (w_top + w_bot)
    mean_h = 0.5 * (h_left + h_right)
    aspect = min(mean_w, mean_h) / max(mean_w, mean_h)
    return aspect >= min_aspect


def _has_checkerboard_edges(gray: np.ndarray, min_edge_contrast: float = 8.0) -> bool:
    """Check whether the outer edge strips already exhibit an 8-column alternating board pattern."""
    h, w = gray.shape
    if abs(w - h) > max(4, int(0.03 * max(w, h))):
        return False

    col_bounds = np.linspace(0, w, 9, dtype=np.int32)
    row_bounds = np.linspace(0, h, 9, dtype=np.int32)

    def _strip_alternates(vals: list[float]) -> bool:
        diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
        return float(np.median(diffs)) >= min_edge_contrast

    top_strip = gray[: max(2, h // 64), :]
    bot_strip = gray[h - max(2, h // 64) :, :]
    left_strip = gray[:, : max(2, w // 64)]
    right_strip = gray[:, w - max(2, w // 64) :]

    top_means = [float(np.mean(top_strip[:, col_bounds[c] : col_bounds[c + 1]])) for c in range(8)]
    bot_means = [float(np.mean(bot_strip[:, col_bounds[c] : col_bounds[c + 1]])) for c in range(8)]
    left_means = [float(np.mean(left_strip[row_bounds[r] : row_bounds[r + 1], :])) for r in range(8)]
    right_means = [float(np.mean(right_strip[row_bounds[r] : row_bounds[r + 1], :])) for r in range(8)]

    checks = sum(
        [
            _strip_alternates(top_means),
            _strip_alternates(bot_means),
            _strip_alternates(left_means),
            _strip_alternates(right_means),
        ]
    )
    return checks >= 3


def detect_and_align_board(
    image_rgb: np.ndarray,
    output_size: int = BOARD_CANONICAL_SIZE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Detect and warp a chessboard region from a screenshot or padded image.

    If the image already appears to be an aligned square board (aspect ratio ~1:1
    and no smaller inner board contour is confidently detected), it is returned
    directly (resized only if smaller than 64x64).
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}")

    h, w, _ = image_rgb.shape
    img_area = float(h * w)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if _has_checkerboard_edges(gray):
        return image_rgb, {
            "method": "direct_passthrough",
            "original_size": [w, h],
            "aligned_size": [w, h],
        }

    # Search for a strong square-like outer contour (e.g., board inside a screenshot)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best_quad: Optional[np.ndarray] = None
    best_area = 0.0
    for cnt in contours[:15]:
        area = cv2.contourArea(cnt)
        if area < 0.15 * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            ordered = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            if _is_square_like_quad(ordered):
                best_quad = ordered
                best_area = area
                break

    if best_quad is not None:
        dst = np.array(
            [
                [0, 0],
                [output_size - 1, 0],
                [output_size - 1, output_size - 1],
                [0, output_size - 1],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(best_quad, dst)
        warped = cv2.warpPerspective(
            image_rgb,
            matrix,
            (output_size, output_size),
            flags=cv2.INTER_AREA if best_area > output_size * output_size else cv2.INTER_LINEAR,
        )
        return warped, {
            "method": "contour_perspective_warp",
            "detected_corners": best_quad.tolist(),
            "area_fraction": round(best_area / img_area, 4),
            "original_size": [w, h],
            "aligned_size": [output_size, output_size],
        }

    # If non-square screenshot with no clean contour, center-crop to largest square
    if abs(w - h) > max(4, int(0.03 * max(w, h))):
        side = min(w, h)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        cropped = image_rgb[y0 : y0 + side, x0 : x0 + side]
        return cropped, {
            "method": "center_square_crop",
            "original_size": [w, h],
            "aligned_size": [side, side],
        }

    return image_rgb, {
        "method": "direct_passthrough",
        "original_size": [w, h],
        "aligned_size": [w, h],
    }
