"""CLI tool for ChessVision AI board-to-FEN inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    FEN_TO_CLASS,
    FILES,
    RANKS,
    SQUARE_NAMES,
)
from src.predictor import ChessSquarePredictor

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}


def _default_model_path() -> Path:
    for candidate in (
        PROJECT_ROOT / "models" / "chessvision_model.keras",
        PROJECT_ROOT / "models" / "chessvision_model.tflite",
        PROJECT_ROOT / "models" / "chessvision_savedmodel",
    ):
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / "models" / "chessvision_model.keras"


def _parse_overrides(raw_items: List[str]) -> Dict[str, int]:
    overrides: Dict[str, int] = {}
    name_to_id = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    valid_squares = set(SQUARE_NAMES)

    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'; expected SQUARE=CLASS (e.g. e4=P)")
        sq, val = item.split("=", 1)
        sq = sq.strip().lower()
        val = val.strip()
        if sq not in valid_squares:
            raise ValueError(f"Unknown chess square '{sq}'")

        if val.isdigit():
            cls_id = int(val)
        elif val in FEN_TO_CLASS:
            cls_id = FEN_TO_CLASS[val]
        elif val in {".", "empty"}:
            cls_id = 0
        elif val.lower() in name_to_id:
            cls_id = name_to_id[val.lower()]
        else:
            raise ValueError(f"Unknown piece/class specification '{val}' for square '{sq}'")
        overrides[sq] = cls_id
    return overrides


def format_ascii_board(board_matrix: List[List[str]]) -> str:
    lines = ["  +-----------------+"]
    for r_idx, row in enumerate(board_matrix):
        lines.append(f"{RANKS[r_idx]} | {' '.join(row)} |")
    lines.append("  +-----------------+")
    lines.append("    " + " ".join(FILES))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict chess piece-placement FEN from board image(s).")
    parser.add_argument("input_path", type=Path, help="Path to a board image or a directory of images")
    parser.add_argument("--model", type=Path, default=_default_model_path(), help="Path to .keras, SavedModel dir, or .tflite")
    parser.add_argument(
        "--preproc-config",
        type=Path,
        default=PROJECT_ROOT / "models" / "preprocessing_config.json",
        help="Optional preprocessing_config.json path",
    )
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--margin-threshold", type=float, default=DEFAULT_MARGIN_THRESHOLD)
    parser.add_argument("--auto-align", action="store_true", help="Auto-detect/crop board region before slicing")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Manual square override SQUARE=CLASS (e.g. --override e4=P or --override d5=0)",
    )
    parser.add_argument("--ascii", action="store_true", help="Print ASCII board diagram")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional file path to save JSON prediction")
    args = parser.parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {args.input_path}")

    overrides = _parse_overrides(args.override) if args.override else None
    preproc = args.preproc_config if args.preproc_config.exists() else None

    predictor = ChessSquarePredictor(
        model_path=args.model,
        preprocessing_config_path=preproc,
        confidence_threshold=args.confidence_threshold,
        margin_threshold=args.margin_threshold,
    )

    if args.input_path.is_dir():
        targets = sorted(
            p for p in args.input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not targets:
            raise RuntimeError(f"No images found in directory: {args.input_path}")
    else:
        targets = [args.input_path]

    results = []
    for img_path in targets:
        res = predictor.predict_image_file(
            image_path=img_path,
            auto_align=args.auto_align,
            manual_overrides=overrides if len(targets) == 1 else None,
        )
        results.append(res)

        fen = res["piece_placement_fen"]
        timing = res["timing_ms"]["total_board_prediction_ms"]
        print(f"File: {img_path}")
        print(f"  FEN (piece-placement): {fen}")
        print(f"  Pieces: W={res['counts']['white_pieces']} B={res['counts']['black_pieces']} Total={res['counts']['total_pieces']}")
        print(f"  Uncertain squares: {res['uncertain_count']} | Mean conf: {res['confidence_summary']['mean_confidence']:.4f} | Time: {timing:.2f} ms")
        if res["uncertain_squares"]:
            flagged = ", ".join(
                f"{sq['square']}({sq['display_name']} {sq['confidence']:.2f})"
                for sq in res["uncertain_squares"]
            )
            print(f"  Flagged: {flagged}")
        if not res["chess_validation"]["chess_rules_plausible"]:
            print(f"  Warning: chess_validation={res['chess_validation']}")
        print(f"  Lichess Editor: https://lichess.org/editor/{fen}")
        if args.ascii:
            print(format_ascii_board(res["board_matrix"]))
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = results[0] if len(results) == 1 else {"predictions": results}
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
