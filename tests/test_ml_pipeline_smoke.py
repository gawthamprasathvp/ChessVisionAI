"""End-to-end smoke test of the Phase 1 ML pipeline on synthetic 400x400 boards."""

import cv2
import numpy as np

from ml.data_pipeline import build_tfrecord_cache
from ml.data_splitter import create_board_splits
from ml.dataset_inspector import inspect_dataset
from ml.evaluate import evaluate_model
from ml.export import export_and_verify_models
from ml.train import train_model
from src.fen_generator import fen_to_square_labels


def _render_synthetic_board(fen_dash: str, light_rgb: tuple, dark_rgb: tuple) -> np.ndarray:
    labels = fen_to_square_labels(fen_dash)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    for idx, cls_id in enumerate(labels):
        r, c = idx // 8, idx % 8
        y0, y1 = r * 50, (r + 1) * 50
        x0, x1 = c * 50, (c + 1) * 50
        bg = light_rgb if (r + c) % 2 == 0 else dark_rgb
        img[y0:y1, x0:x1] = bg
        if cls_id != 0:
            # Draw deterministic distinct geometric signature per class
            color = (245, 245, 245) if cls_id <= 6 else (30, 30, 30)
            radius = 6 + (cls_id % 6) * 2
            cv2.circle(img, (x0 + 25, y0 + 25), radius, color, -1)
    return img


def test_phase1_pipeline_smoke(tmp_path):
    ds_dir = tmp_path / "dataset" / "train"
    ds_dir.mkdir(parents=True)

    styles = [
        ((235, 235, 210), (118, 150, 86)),
        ((240, 217, 181), (181, 136, 99)),
        ((220, 220, 220), (168, 168, 168)),
        ((230, 230, 240), (100, 120, 170)),
        ((245, 225, 190), (195, 135, 65)),
        ((210, 200, 190), (130, 110, 100)),
        ((250, 245, 235), (175, 140, 150)),
        ((200, 215, 200), (80, 120, 85)),
    ]

    pieces = ["P", "N", "B", "R", "Q", "p", "n", "b", "r", "q"]
    idx = 0
    for s_idx, (l_rgb, d_rgb) in enumerate(styles):
        for b in range(3):
            piece_a = pieces[idx % len(pieces)]
            piece_b = pieces[(idx + 3) % len(pieces)]
            left = f"{s_idx}" if s_idx > 0 else ""
            right = f"{7 - s_idx}" if 7 - s_idx > 0 else ""
            rank2 = f"{left}{piece_b}{right}"
            rank7 = f"{b + 1}{piece_a}{7 - (b + 1)}"
            fen = f"4k3-{rank7}-8-8-8-8-{rank2}-4K3"
            rgb = _render_synthetic_board(fen, l_rgb, d_rgb)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(ds_dir / f"{fen}.jpeg"), bgr)
            idx += 1

    catalog_csv = tmp_path / "catalog.csv"
    report_json = tmp_path / "report.json"
    report_md = tmp_path / "report.md"
    report = inspect_dataset(
        dataset_dir=tmp_path / "dataset",
        catalog_csv_path=catalog_csv,
        report_json_path=report_json,
        report_md_path=report_md,
        n_style_clusters=8,
        max_workers=4,
    )
    assert report["total_images"] == 24
    assert report["valid_images"] == 24
    assert report["valid_fens_count"] == 24

    manifest_path = tmp_path / "manifest.json"
    split_summary = create_board_splits(
        catalog_csv_path=catalog_csv,
        output_manifest_path=manifest_path,
        val_fraction=0.2,
        test_fraction=0.2,
        unseen_style_count=1,
    )
    assert sum(split_summary["counts"].values()) == 24

    shards = build_tfrecord_cache(
        manifest_path=manifest_path,
        dataset_root=tmp_path / "dataset",
        tfrecord_dir=tmp_path / "tfrecords",
        num_train_shards=2,
    )
    assert len(shards["train"]) == 2

    models_dir = tmp_path / "models"
    logs_dir = tmp_path / "logs"
    train_cfg = train_model(
        manifest_path=manifest_path,
        shards_index=shards,
        models_dir=models_dir,
        logs_dir=logs_dir,
        epochs=1,
        batch_size=32,
        run_batch_benchmark=False,
    )
    assert train_cfg["epochs_trained"] == 1
    assert (models_dir / "chessvision_model.keras").exists()

    eval_res = evaluate_model(
        model_path=models_dir / "chessvision_model.keras",
        shards_index=shards,
        models_dir=models_dir,
    )
    assert "test" in eval_res
    assert (models_dir / "confusion_matrix.png").exists()

    export_res = export_and_verify_models(
        keras_model_path=models_dir / "chessvision_model.keras",
        models_dir=models_dir,
        test_shards=shards["test"],
        num_verify_boards=2,
        num_benchmark_runs=2,
    )
    assert (models_dir / "chessvision_model.tflite").exists()
    assert (models_dir / "chessvision_savedmodel").exists()
    assert export_res["parity_verification"]["saved_model_vs_keras"]["fen_agreement_pct"] == 100.0
    assert export_res["parity_verification"]["tflite_vs_keras"]["fen_agreement_pct"] == 100.0
