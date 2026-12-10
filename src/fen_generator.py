"""FEN parsing, validation, and piece-placement generation using python-chess."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import chess

from src.constants import CLASS_TO_FEN, FEN_TO_CLASS, NUM_CLASSES, SQUARE_NAMES

VALID_PIECE_CHARS = set(FEN_TO_CLASS.keys())
VALID_DIGIT_CHARS = set("12345678")


def normalize_fen_placement(raw_fen: str) -> str:
    """Normalize a filename-encoded or slash-separated piece-placement FEN.

    Takes either the first field of a full FEN, a slash-separated piece-placement
    string, or a dash-separated filename stem (e.g., from kaggle-chess-positions).
    """
    token = raw_fen.strip().split()[0]
    if "-" in token and "/" not in token:
        token = token.replace("-", "/")
    return token


def validate_piece_placement_fen(fen_placement: str) -> Tuple[bool, Optional[str]]:
    """Validate that a piece-placement FEN represents an exact 8x8 grid."""
    normalized = normalize_fen_placement(fen_placement)
    ranks = normalized.split("/")
    if len(ranks) != 8:
        return False, f"Expected 8 ranks separated by '/', got {len(ranks)}"

    for rank_idx, rank_str in enumerate(ranks):
        if not rank_str:
            return False, f"Rank {8 - rank_idx} is empty"
        count = 0
        prev_digit = False
        for ch in rank_str:
            if ch in VALID_DIGIT_CHARS:
                if prev_digit:
                    return False, f"Consecutive digits in rank {8 - rank_idx}: '{rank_str}'"
                count += int(ch)
                prev_digit = True
            elif ch in VALID_PIECE_CHARS:
                count += 1
                prev_digit = False
            else:
                return False, f"Invalid character '{ch}' in rank {8 - rank_idx}: '{rank_str}'"
        if count != 8:
            return False, f"Rank {8 - rank_idx} sums to {count} squares instead of 8: '{rank_str}'"

    return True, None


def fen_to_square_labels(fen_placement: str) -> List[int]:
    """Convert a piece-placement FEN into 64 class IDs in a8..h1 row-major order."""
    normalized = normalize_fen_placement(fen_placement)
    is_valid, err = validate_piece_placement_fen(normalized)
    if not is_valid:
        raise ValueError(f"Invalid piece-placement FEN '{fen_placement}': {err}")

    labels: List[int] = []
    for rank_str in normalized.split("/"):
        for ch in rank_str:
            if ch in VALID_DIGIT_CHARS:
                labels.extend([0] * int(ch))
            else:
                labels.append(FEN_TO_CLASS[ch])

    if len(labels) != 64:
        raise ValueError(f"Expected 64 squares, got {len(labels)}")
    return labels


def square_labels_to_fen(labels: Sequence[int]) -> str:
    """Convert 64 class IDs (a8..h1 order) into a piece-placement FEN string."""
    if len(labels) != 64:
        raise ValueError(f"Expected 64 square labels, got {len(labels)}")

    ranks: List[str] = []
    for rank_idx in range(8):
        row = labels[rank_idx * 8 : (rank_idx + 1) * 8]
        rank_chars: List[str] = []
        empty_run = 0
        for cls_id in row:
            cls_int = int(cls_id)
            if cls_int < 0 or cls_int >= NUM_CLASSES:
                raise ValueError(f"Invalid class ID {cls_int}; expected 0..{NUM_CLASSES - 1}")
            if cls_int == 0:
                empty_run += 1
            else:
                if empty_run > 0:
                    rank_chars.append(str(empty_run))
                    empty_run = 0
                rank_chars.append(CLASS_TO_FEN[cls_int])
        if empty_run > 0:
            rank_chars.append(str(empty_run))
        ranks.append("".join(rank_chars))

    piece_placement = "/".join(ranks)
    # Use python-chess to verify and normalize board formatting without inventing turn/castling.
    board = chess.Board(None)
    board.set_board_fen(piece_placement)
    return board.board_fen()


def labels_to_chess_board(labels: Sequence[int]) -> chess.Board:
    """Create a python-chess Board (piece placement only) from 64 square class IDs."""
    fen = square_labels_to_fen(labels)
    board = chess.Board(None)
    board.set_board_fen(fen)
    return board


def validate_chess_position(fen_placement: str) -> Dict[str, object]:
    """Run optional chess-rule checks on a piece-placement FEN.

    Note: Piece-placement images do not reveal side to move, castling rights,
    en passant, or move clocks. We inspect structural piece rules only.
    """
    normalized = normalize_fen_placement(fen_placement)
    is_struct_valid, struct_err = validate_piece_placement_fen(normalized)
    if not is_struct_valid:
        return {
            "structurally_valid": False,
            "error": struct_err,
            "has_both_kings": False,
            "white_kings": 0,
            "black_kings": 0,
            "pawns_on_back_ranks": False,
            "chess_rules_plausible": False,
        }

    board = chess.Board(None)
    board.set_board_fen(normalized)

    white_kings = len(board.pieces(chess.KING, chess.WHITE))
    black_kings = len(board.pieces(chess.KING, chess.BLACK))

    pawns_on_back_ranks = False
    for sq in list(board.pieces(chess.PAWN, chess.WHITE)) + list(board.pieces(chess.PAWN, chess.BLACK)):
        rank = chess.square_rank(sq)
        if rank in (0, 7):
            pawns_on_back_ranks = True
            break

    has_both_kings = white_kings == 1 and black_kings == 1
    plausible = has_both_kings and not pawns_on_back_ranks

    return {
        "structurally_valid": True,
        "error": None,
        "has_both_kings": has_both_kings,
        "white_kings": white_kings,
        "black_kings": black_kings,
        "pawns_on_back_ranks": pawns_on_back_ranks,
        "chess_rules_plausible": plausible,
    }


def fen_to_square_dict(fen_placement: str) -> Dict[str, int]:
    """Map algebraic square names ('a8'..'h1') to 13-class IDs."""
    labels = fen_to_square_labels(fen_placement)
    return dict(zip(SQUARE_NAMES, labels))
