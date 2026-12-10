"""Model export (.keras, SavedModel, .tflite), parity verification, and benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tensorflow as tf

from ml.data_pipeline import create_eval_board_dataset
from src.constants import SQUARE_IMAGE_SIZE
from src.fen_generator import square_labels_to_fen
from src.predictor import ChessSquarePredictor
from src.square_extractor import extract_squares


def _dir_size_mb(path: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 4)


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def export_and_verify_models(
    keras_model_path: str | Path,
    models_dir: str | Path,
    test_shards: List[str],
    num_verify_boards: int = 50,
    num_benchmark_runs: int = 50,
) -> Dict[str, Any]:
    """Export trained Keras model to SavedModel and TFLite, verify parity, and benchmark."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keras_path = Path(keras_model_path)

    model = tf.keras.models.load_model(str(keras_path), compile=False)

    # 1. Export SavedModel
    saved_model_dir = out_dir / "chessvision_savedmodel"
    model.export(str(saved_model_dir))

    # 2. Export TFLite (float32 standard conversion — avoids quantization degradation)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    tflite_bytes = converter.convert()
    tflite_path = out_dir / "chessvision_model.tflite"
    tflite_path.write_bytes(tflite_bytes)

    sizes_mb = {
        "keras_mb": _file_size_mb(keras_path),
        "saved_model_mb": _dir_size_mb(saved_model_dir),
        "tflite_mb": _file_size_mb(tflite_path),
    }

    # 3. Verify parity across .keras, SavedModel, and .tflite
    preproc_cfg = out_dir / "preprocessing_config.json"
    pred_keras = ChessSquarePredictor(keras_path, preproc_cfg)
    pred_saved = ChessSquarePredictor(saved_model_dir, preproc_cfg)
    pred_tflite = ChessSquarePredictor(tflite_path, preproc_cfg)

    ds = create_eval_board_dataset(test_shards).take(num_verify_boards)
    sample_boards_float: List[np.ndarray] = []
    for sqs, _lbls, _fen, _style in ds:
        sample_boards_float.append(sqs.numpy())

    max_diff_saved = 0.0
    max_diff_tflite = 0.0
    saved_sq_agree = 0
    tflite_sq_agree = 0
    saved_fen_agree = 0
    tflite_fen_agree = 0
    total_sq = 0

    for board_sq in sample_boards_float:
        p_k = pred_keras.predict_probabilities(board_sq)
        p_s = pred_saved.predict_probabilities(board_sq)
        p_t = pred_tflite.predict_probabilities(board_sq)

        max_diff_saved = max(max_diff_saved, float(np.max(np.abs(p_k - p_s))))
        max_diff_tflite = max(max_diff_tflite, float(np.max(np.abs(p_k - p_t))))

        c_k = np.argmax(p_k, axis=1)
        c_s = np.argmax(p_s, axis=1)
        c_t = np.argmax(p_t, axis=1)

        saved_sq_agree += int(np.sum(c_k == c_s))
        tflite_sq_agree += int(np.sum(c_k == c_t))
        total_sq += 64

        if square_labels_to_fen(c_k.tolist()) == square_labels_to_fen(c_s.tolist()):
            saved_fen_agree += 1
        if square_labels_to_fen(c_k.tolist()) == square_labels_to_fen(c_t.tolist()):
            tflite_fen_agree += 1

    parity_report = {
        "boards_tested": len(sample_boards_float),
        "saved_model_vs_keras": {
            "max_abs_prob_diff": round(max_diff_saved, 8),
            "square_top1_agreement_pct": round(saved_sq_agree / total_sq * 100.0, 4),
            "fen_agreement_pct": round(saved_fen_agree / len(sample_boards_float) * 100.0, 4),
        },
        "tflite_vs_keras": {
            "max_abs_prob_diff": round(max_diff_tflite, 8),
            "square_top1_agreement_pct": round(tflite_sq_agree / total_sq * 100.0, 4),
            "fen_agreement_pct": round(tflite_fen_agree / len(sample_boards_float) * 100.0, 4),
        },
    }

    # 4. Benchmark inference latencies on current hardware
    rng = np.random.default_rng(42)
    dummy_board_rgb = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
    dummy_batch_64 = extract_squares(dummy_board_rgb, square_size=SQUARE_IMAGE_SIZE, normalize=True)
    dummy_single_1 = dummy_batch_64[:1]

    def _bench_predictor(predictor: ChessSquarePredictor) -> Dict[str, float]:
        # Warmup
        for _ in range(5):
            predictor.predict_probabilities(dummy_single_1)
            predictor.predict_probabilities(dummy_batch_64)
            predictor.predict_board(dummy_board_rgb)

        t_single = []
        for _ in range(num_benchmark_runs):
            t0 = time.perf_counter()
            predictor.predict_probabilities(dummy_single_1)
            t_single.append((time.perf_counter() - t0) * 1000.0)

        t_batch = []
        for _ in range(num_benchmark_runs):
            t0 = time.perf_counter()
            predictor.predict_probabilities(dummy_batch_64)
            t_batch.append((time.perf_counter() - t0) * 1000.0)

        t_full = []
        for _ in range(num_benchmark_runs):
            t0 = time.perf_counter()
            predictor.predict_board(dummy_board_rgb)
            t_full.append((time.perf_counter() - t0) * 1000.0)

        return {
            "single_square_mean_ms": round(float(np.mean(t_single)), 3),
            "batch_64_squares_mean_ms": round(float(np.mean(t_batch)), 3),
            "complete_board_mean_ms": round(float(np.mean(t_full)), 3),
            "complete_board_p95_ms": round(float(np.percentile(t_full, 95)), 3),
        }

    gpus = tf.config.list_physical_devices("GPU")
    benchmarks = {
        "device_executed": "GPU" if gpus else "CPU",
        "num_runs": num_benchmark_runs,
        "keras": _bench_predictor(pred_keras),
        "saved_model": _bench_predictor(pred_saved),
        "tflite": _bench_predictor(pred_tflite),
    }

    report = {
        "model_sizes_mb": sizes_mb,
        "parity_verification": parity_report,
        "latency_benchmarks": benchmarks,
    }
    with open(out_dir / "export_and_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
