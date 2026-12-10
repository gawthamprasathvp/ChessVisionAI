"""End-to-end Phase 1 runner: inspect -> split -> TFRecords -> train -> evaluate -> export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data_pipeline import build_tfrecord_cache
from ml.data_splitter import create_board_splits
from ml.dataset_inspector import inspect_dataset
from ml.evaluate import evaluate_model
from ml.export import export_and_verify_models
from ml.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChessVision AI Phase 1 ML Pipeline")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "kaggle-chess-positions",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    catalog_csv = PROJECT_ROOT / "data" / "processed" / "dataset_catalog.csv"
    report_json = PROJECT_ROOT / "reports" / "dataset_inspection_report.json"
    report_md = PROJECT_ROOT / "reports" / "dataset_inspection_report.md"
    manifest_path = PROJECT_ROOT / "data" / "splits" / "split_manifest.json"
    tfrecord_dir = PROJECT_ROOT / "data" / "tfrecords"
    models_dir = PROJECT_ROOT / "models"
    logs_dir = PROJECT_ROOT / "logs"

    print("=== Stage 1: Dataset Inspection & Validation ===")
    inspect_report = inspect_dataset(
        dataset_dir=args.dataset_dir,
        catalog_csv_path=catalog_csv,
        report_json_path=report_json,
        report_md_path=report_md,
    )
    print(
        f"Inspected {inspect_report['total_images']:,} images | "
        f"Valid: {inspect_report['valid_images']:,} | "
        f"Styles: {inspect_report['estimated_board_styles_count']}"
    )

    print("=== Stage 2: Leakage-Free Board Splitting & TFRecord Build ===")
    split_summary = create_board_splits(
        catalog_csv_path=catalog_csv,
        output_manifest_path=manifest_path,
    )
    print("Split summary:", json.dumps(split_summary, indent=2))
    shards_index = build_tfrecord_cache(
        manifest_path=manifest_path,
        dataset_root=args.dataset_dir,
        tfrecord_dir=tfrecord_dir,
    )
    print("TFRecord shards ready:", {k: len(v) for k, v in shards_index.items()})

    print("=== Stage 3: Custom CNN Training ===")
    train_cfg = train_model(
        manifest_path=manifest_path,
        shards_index=shards_index,
        models_dir=models_dir,
        logs_dir=logs_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        run_batch_benchmark=not args.skip_benchmark,
    )
    print(
        f"Training finished in {train_cfg['training_duration_sec']}s "
        f"({train_cfg['epochs_trained']} epochs, batch_size={train_cfg['batch_size']})"
    )

    print("=== Stage 4: Comprehensive Evaluation ===")
    keras_path = models_dir / "chessvision_model.keras"
    eval_results = evaluate_model(
        model_path=keras_path,
        shards_index=shards_index,
        models_dir=models_dir,
    )
    for split_name, metrics in eval_results.items():
        sq = metrics["square_level"]
        bd = metrics["board_level"]
        print(
            f"[{split_name}] Square Acc: {sq['accuracy']:.4f} | "
            f"Macro F1: {sq['macro_f1']:.4f} | "
            f"Board 64/64: {bd['boards_all_64_correct_pct']:.2f}% | "
            f"FEN Exact Match: {bd['piece_placement_fen_exact_match_pct']:.2f}%"
        )

    print("=== Stage 5: Model Export, Parity Verification & Benchmarking ===")
    export_report = export_and_verify_models(
        keras_model_path=keras_path,
        models_dir=models_dir,
        test_shards=shards_index["test"],
    )
    print("Export & benchmark summary:", json.dumps(export_report, indent=2))


if __name__ == "__main__":
    main()
