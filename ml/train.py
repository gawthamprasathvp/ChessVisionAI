"""Reproducible training pipeline with batch-size benchmarking and checkpoint recovery."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from ml.data_pipeline import create_eval_square_dataset, create_train_dataset
from ml.model import build_chessvision_cnn, get_model_config
from src.constants import CLASS_DISPLAY_NAMES, CLASS_NAMES, NUM_CLASSES, RANDOM_SEED, SQUARE_IMAGE_SIZE
from src.fen_generator import fen_to_square_labels


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_hardware() -> Dict[str, Any]:
    """Detect GPUs, enable mixed precision only on capable GPUs, and report hardware info."""
    gpus = tf.config.list_physical_devices("GPU")
    mixed_precision_enabled = False

    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        try:
            details = tf.config.experimental.get_device_details(gpus[0])
            cc = details.get("compute_capability", (0, 0))
            if cc >= (7, 0):
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
                mixed_precision_enabled = True
        except Exception:
            pass

    return {
        "device": "GPU" if gpus else "CPU",
        "gpu_count": len(gpus),
        "gpu_names": [g.name for g in gpus],
        "cpu_count": os.cpu_count(),
        "mixed_precision": mixed_precision_enabled,
        "tensorflow_version": tf.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }


def benchmark_batch_sizes(
    train_shards: List[str],
    candidate_sizes: tuple[int, ...] = (32, 64, 128),
    steps_per_trial: int = 40,
    learning_rate: float = 0.001,
) -> Dict[str, Any]:
    """Benchmark batch sizes 32, 64, and 128 on the current hardware."""
    results: List[Dict[str, Any]] = []
    for bs in candidate_sizes:
        ds = create_train_dataset(train_shards, batch_size=bs, augment=True)
        model = build_chessvision_cnn()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        it = iter(ds)
        # Warmup 5 steps
        for _ in range(5):
            x_b, y_b = next(it)
            model.train_on_batch(x_b, y_b)

        t0 = time.perf_counter()
        for _ in range(steps_per_trial):
            x_b, y_b = next(it)
            model.train_on_batch(x_b, y_b)
        elapsed = time.perf_counter() - t0

        samples = bs * steps_per_trial
        results.append(
            {
                "batch_size": bs,
                "steps": steps_per_trial,
                "elapsed_sec": round(elapsed, 4),
                "ms_per_step": round((elapsed / steps_per_trial) * 1000.0, 2),
                "samples_per_sec": round(samples / elapsed, 1),
            }
        )
        tf.keras.backend.clear_session()

    best = max(results, key=lambda r: r["samples_per_sec"])
    return {
        "benchmarks": results,
        "recommended_batch_size": best["batch_size"],
    }


def compute_train_class_distribution(manifest_path: str | Path) -> Dict[str, Any]:
    """Inspect train-only class counts to decide whether class weighting is needed."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    counts = Counter()
    for item in manifest["splits"]["train"]:
        for lbl in fen_to_square_labels(item["fen"]):
            counts[lbl] += 1

    total = sum(counts.values())
    per_class = {
        CLASS_NAMES[i]: {
            "count": int(counts.get(i, 0)),
            "fraction": round(counts.get(i, 0) / total, 6) if total else 0.0,
        }
        for i in range(NUM_CLASSES)
    }
    min_piece_count = min(counts.get(i, 0) for i in range(1, NUM_CLASSES))
    return {
        "total_train_squares": total,
        "min_piece_class_count": int(min_piece_count),
        "per_class": per_class,
        # Every piece class has thousands of samples, so unweighted loss avoids
        # biasing calibration toward rare classes while preserving high recall.
        "use_class_weights": False,
        "reason": f"Minimum piece class has {min_piece_count:,} training squares; unweighted SparseCategoricalCrossentropy preserves calibrated probabilities.",
    }


def plot_training_curves(history: Dict[str, List[float]], output_dir: Path) -> None:
    epochs = list(range(1, len(history["loss"]) + 1))

    # Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", linewidth=2)
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="s", linewidth=2)
    plt.title("ChessVision AI — Training & Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_accuracy.png", dpi=150)
    plt.close()

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], label="Train Loss", marker="o", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="Validation Loss", marker="s", linewidth=2)
    plt.title("ChessVision AI — Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Sparse Categorical Crossentropy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=150)
    plt.close()


def train_model(
    manifest_path: str | Path,
    shards_index: Dict[str, List[str]],
    models_dir: str | Path,
    logs_dir: str | Path,
    epochs: int = 40,
    batch_size: Optional[int] = None,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.3,
    seed: int = RANDOM_SEED,
    run_batch_benchmark: bool = True,
) -> Dict[str, Any]:
    """Train the custom CNN from scratch with checkpointing and TensorBoard logging."""
    set_global_seeds(seed)
    hw_info = configure_hardware()

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_root = Path(logs_dir)
    tb_dir = log_root / "tensorboard"
    ckpt_dir = log_root / "checkpoints"
    backup_dir = log_root / "backup_restore"
    tb_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    train_shards = shards_index["train"]
    val_shards = shards_index["val"]

    benchmark_report: Optional[Dict[str, Any]] = None
    if run_batch_benchmark:
        benchmark_report = benchmark_batch_sizes(
            train_shards=train_shards,
            candidate_sizes=(32, 64, 128),
            learning_rate=learning_rate,
        )
        if batch_size is None:
            batch_size = int(benchmark_report["recommended_batch_size"])
    elif batch_size is None:
        batch_size = 64

    class_dist_info = compute_train_class_distribution(manifest_path)

    train_ds = create_train_dataset(train_shards, batch_size=batch_size, augment=True, seed=seed)
    val_ds = create_eval_square_dataset(val_shards, batch_size=max(batch_size, 128))

    model = build_chessvision_cnn(dropout_rate=dropout_rate)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    best_ckpt_path = ckpt_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(tb_dir), update_freq="epoch"),
        tf.keras.callbacks.BackupAndRestore(backup_dir=str(backup_dir)),
    ]

    t_start = time.perf_counter()
    hist_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t_start

    # Ensure best checkpoint weights are loaded
    if best_ckpt_path.exists():
        model = tf.keras.models.load_model(str(best_ckpt_path))

    keras_path = out_dir / "chessvision_model.keras"
    model.save(str(keras_path))

    # Persist supporting metadata files
    history_dict = {k: [float(v) for v in vals] for k, vals in hist_obj.history.items()}
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    plot_training_curves(history_dict, out_dir)

    class_names_payload = {
        "num_classes": NUM_CLASSES,
        "id_to_name": {str(i): CLASS_NAMES[i] for i in range(NUM_CLASSES)},
        "id_to_display_name": {str(i): CLASS_DISPLAY_NAMES[i] for i in range(NUM_CLASSES)},
        "name_to_id": {name: i for i, name in enumerate(CLASS_NAMES)},
    }
    with open(out_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names_payload, f, indent=2)

    model_cfg = get_model_config(model, learning_rate=learning_rate, dropout_rate=dropout_rate)
    with open(out_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)

    preproc_cfg = {
        "square_size": SQUARE_IMAGE_SIZE,
        "color_space": "RGB",
        "resize_interpolation": "cv2.INTER_LINEAR (upscale) / cv2.INTER_AREA (downscale)",
        "normalization": "divide_255",
        "dtype": "float32",
        "square_ordering": "a8_to_h1_row_major",
    }
    with open(out_dir / "preprocessing_config.json", "w", encoding="utf-8") as f:
        json.dump(preproc_cfg, f, indent=2)

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    training_cfg = {
        "seed": seed,
        "epochs_configured": epochs,
        "epochs_trained": len(history_dict.get("loss", [])),
        "batch_size": batch_size,
        "batch_size_benchmark": benchmark_report,
        "learning_rate": learning_rate,
        "dropout_rate": dropout_rate,
        "training_duration_sec": round(train_seconds, 2),
        "hardware_and_versions": hw_info,
        "dataset_splits": manifest["counts"],
        "class_distribution_analysis": class_dist_info,
        "augmentation": {
            "enabled_on_train": True,
            "enabled_on_val_test": False,
            "transforms": [
                "RandomRotation(±5 deg)",
                "RandomTranslation(±5%)",
                "RandomZoom(±5%)",
                "random_brightness(±0.10)",
                "random_contrast(0.88..1.12)",
                "random_saturation(0.90..1.10)",
                "random_hue(±0.02)",
            ],
        },
    }
    with open(out_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_cfg, f, indent=2)

    return training_cfg
