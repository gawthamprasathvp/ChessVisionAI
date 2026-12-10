"""Unit tests for FEN parsing, validation, and piece-placement generation."""

import pytest

from src.constants import CLASS_NAMES, SQUARE_NAMES
from src.fen_generator import (
    fen_to_square_dict,
    fen_to_square_labels,
    normalize_fen_placement,
    square_labels_to_fen,
    validate_chess_position,
    validate_piece_placement_fen,
)


def test_starting_position_roundtrip():
    start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    labels = fen_to_square_labels(start_fen)
    assert len(labels) == 64
    # a8=black rook (10), e8=black king (12), a1=white rook (4), e1=white king (6)
    assert labels[0] == 10
    assert labels[4] == 12
    assert labels[56] == 4
    assert labels[60] == 6
    # Empty middle ranks
    assert all(lbl == 0 for lbl in labels[16:48])
    assert square_labels_to_fen(labels) == start_fen


def test_filename_dash_fen_normalization():
    raw_stem = "1B1B1K2-3p1N2-6k1-R7-5P2-4q3-7R-1B6"
    norm = normalize_fen_placement(raw_stem)
    assert norm == "1B1B1K2/3p1N2/6k1/R7/5P2/4q3/7R/1B6"
    labels = fen_to_square_labels(raw_stem)
    assert square_labels_to_fen(labels) == norm


def test_square_coordinate_mapping():
    assert len(SQUARE_NAMES) == 64
    assert SQUARE_NAMES[0] == "a8"
    assert SQUARE_NAMES[7] == "h8"
    assert SQUARE_NAMES[56] == "a1"
    assert SQUARE_NAMES[63] == "h1"

    sq_map = fen_to_square_dict("8/8/8/8/4P3/8/8/8")
    assert sq_map["e4"] == 1  # White Pawn
    assert sq_map["e5"] == 0  # Empty


def test_invalid_fens_rejected():
    for bad in [
        "8/8/8/8/8/8/8",            # only 7 ranks
        "9/8/8/8/8/8/8/8",          # invalid digit 9
        "44/8/8/8/8/8/8/8",         # consecutive digits
        "ppppppppp/8/8/8/8/8/8/8",  # 9 squares in rank
        "8/8/8/8/8/8/8/7X",         # invalid char X
    ]:
        ok, err = validate_piece_placement_fen(bad)
        assert not ok
        assert err is not None
        with pytest.raises(ValueError):
            fen_to_square_labels(bad)


def test_empty_board_compression():
    labels = [0] * 64
    assert square_labels_to_fen(labels) == "8/8/8/8/8/8/8/8"


def test_class_mapping_completeness():
    assert len(CLASS_NAMES) == 13
    assert CLASS_NAMES[0] == "empty"
    assert CLASS_NAMES[6] == "white_king"
    assert CLASS_NAMES[12] == "black_king"


def test_chess_position_validation_metadata():
    valid_pos = validate_chess_position("4k3/8/8/8/8/8/8/4K3")
    assert valid_pos["structurally_valid"] is True
    assert valid_pos["chess_rules_plausible"] is True

    pawn_on_rank1 = validate_chess_position("4k3/8/8/8/8/8/8/P3K3")
    assert pawn_on_rank1["structurally_valid"] is True
    assert pawn_on_rank1["pawns_on_back_ranks"] is True
    assert pawn_on_rank1["chess_rules_plausible"] is False
