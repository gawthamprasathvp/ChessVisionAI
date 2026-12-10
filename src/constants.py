"""Shared constants and label mappings for ChessVision AI."""

from typing import Dict, List

# 13-class mapping required by specification
CLASS_NAMES: List[str] = [
    "empty",         # 0
    "white_pawn",    # 1
    "white_knight",  # 2
    "white_bishop",  # 3
    "white_rook",    # 4
    "white_queen",   # 5
    "white_king",    # 6
    "black_pawn",    # 7
    "black_knight",  # 8
    "black_bishop",  # 9
    "black_rook",    # 10
    "black_queen",   # 11
    "black_king",    # 12
]

NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_DISPLAY_NAMES: Dict[int, str] = {
    0: "Empty",
    1: "White Pawn",
    2: "White Knight",
    3: "White Bishop",
    4: "White Rook",
    5: "White Queen",
    6: "White King",
    7: "Black Pawn",
    8: "Black Knight",
    9: "Black Bishop",
    10: "Black Rook",
    11: "Black Queen",
    12: "Black King",
}

FEN_TO_CLASS: Dict[str, int] = {
    "P": 1,
    "N": 2,
    "B": 3,
    "R": 4,
    "Q": 5,
    "K": 6,
    "p": 7,
    "n": 8,
    "b": 9,
    "r": 10,
    "q": 11,
    "k": 12,
}

CLASS_TO_FEN: Dict[int, str] = {
    0: "",
    1: "P",
    2: "N",
    3: "B",
    4: "R",
    5: "Q",
    6: "K",
    7: "p",
    8: "n",
    9: "b",
    10: "r",
    11: "q",
    12: "k",
}

FILES: str = "abcdefgh"
RANKS: str = "87654321"

# Standard top-down orientation: a8 (index 0) .. h8 (7) .. a1 (56) .. h1 (63)
SQUARE_NAMES: List[str] = [f"{f}{r}" for r in RANKS for f in FILES]

SQUARE_IMAGE_SIZE: int = 64
BOARD_CANONICAL_SIZE: int = 400
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.85
DEFAULT_MARGIN_THRESHOLD: float = 0.25
RANDOM_SEED: int = 42
