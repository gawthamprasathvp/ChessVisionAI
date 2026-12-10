"""TensorFlow tf.data pipelines and TFRecord builder for ChessVision AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import tensorflow as tf

from src.constants import RANDOM_SEED, SQUARE_IMAGE_SIZE
from src.fen_generator import fen_to_square_labels
from src.square_extractor import extract_squares


def _bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _int64_list_feature(values: List[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def build_tfrecord_cache(
    manifest_path: str | Path,
    dataset_root: str | Path,
    tfrecord_dir: str | Path,
    num_train_shards: int = 16,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[str]]:
    """Pre-extract 64x64x3 RGB squares via OpenCV into sharded TFRecords.

    Using src.square_extractor.extract_squares directly ensures 100% preprocessing
    parity between training and inference while keeping RAM bounded.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    root = Path(dataset_root)
    out_dir = Path(tfrecord_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "tfrecord_index.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("counts") == manifest.get("counts"):
            return existing["shards"]

    shards_index: Dict[str, List[str]] = {}
    rng = np.random.default_rng(seed)

    # 1. Train split: write shuffled square-level examples across shards
    train_items = manifest["splits"]["train"]
    train_shard_paths = [str(out_dir / f"train-{i:02d}.tfrecord") for i in range(num_train_shards)]
    writers = [tf.io.TFRecordWriter(p) for p in train_shard_paths]
    try:
        # Shuffle board order first; TFRecord shards + tf.data shuffle buffer mix across boards
        board_order = rng.permutation(len(train_items))
        for b_idx in board_order:
            item = train_items[int(b_idx)]
            img_path = root / item["rel_path"]
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            squares = extract_squares(rgb, square_size=SQUARE_IMAGE_SIZE, normalize=False)
            labels = fen_to_square_labels(item["fen"])
            # Assign each square to a random shard so every shard has mixed boards/styles
            shard_ids = rng.integers(0, num_train_shards, size=64)
            for sq_i in range(64):
                example = tf.train.Example(
                    features=tf.train.Features(
                        feature={
                            "image_raw": _bytes_feature(squares[sq_i].tobytes()),
                            "label": _int64_feature(int(labels[sq_i])),
                        }
                    )
                )
                writers[int(shard_ids[sq_i])].write(example.SerializeToString())
    finally:
        for w in writers:
            w.close()
    shards_index["train"] = train_shard_paths

    # 2. Validation and test splits: store board-level examples (64 squares together)
    #    so both square-level and board-level evaluations are fast and deterministic.
    for split_name in ("val", "test", "unseen_style_test"):
        items = manifest["splits"].get(split_name, [])
        if not items:
            shards_index[split_name] = []
            continue
        shard_path = str(out_dir / f"{split_name}.tfrecord")
        with tf.io.TFRecordWriter(shard_path) as writer:
            for item in items:
                img_path = root / item["rel_path"]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                squares = extract_squares(rgb, square_size=SQUARE_IMAGE_SIZE, normalize=False)
                labels = fen_to_square_labels(item["fen"])
                example = tf.train.Example(
                    features=tf.train.Features(
                        feature={
                            "squares_raw": _bytes_feature(squares.tobytes()),
                            "labels": _int64_list_feature(labels),
                            "fen": _bytes_feature(item["fen"].encode("utf-8")),
                            "style_cluster": _int64_feature(int(item["style_cluster"])),
                        }
                    )
                )
                writer.write(example.SerializeToString())
        shards_index[split_name] = [shard_path]

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"counts": manifest["counts"], "shards": shards_index}, f, indent=2)

    return shards_index


def _parse_train_square(serialized: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    features = tf.io.parse_single_example(
        serialized,
        {
            "image_raw": tf.io.FixedLenFeature([], tf.string),
            "label": tf.io.FixedLenFeature([], tf.int64),
        },
    )
    img = tf.io.decode_raw(features["image_raw"], tf.uint8)
    img = tf.reshape(img, (SQUARE_IMAGE_SIZE, SQUARE_IMAGE_SIZE, 3))
    img = tf.cast(img, tf.float32) / 255.0
    label = tf.cast(features["label"], tf.int32)
    return img, label


def _parse_eval_board(serialized: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    features = tf.io.parse_single_example(
        serialized,
        {
            "squares_raw": tf.io.FixedLenFeature([], tf.string),
            "labels": tf.io.FixedLenFeature([64], tf.int64),
            "fen": tf.io.FixedLenFeature([], tf.string),
            "style_cluster": tf.io.FixedLenFeature([], tf.int64),
        },
    )
    squares = tf.io.decode_raw(features["squares_raw"], tf.uint8)
    squares = tf.reshape(squares, (64, SQUARE_IMAGE_SIZE, SQUARE_IMAGE_SIZE, 3))
    squares = tf.cast(squares, tf.float32) / 255.0
    labels = tf.cast(features["labels"], tf.int32)
    return squares, labels, features["fen"], features["style_cluster"]


def build_training_augmentation(seed: int = RANDOM_SEED) -> tf.keras.Sequential:
    """Create realistic augmentation pipeline that preserves chess piece identity."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=0.014, fill_mode="nearest", interpolation="bilinear", seed=seed
            ),
            tf.keras.layers.RandomTranslation(
                height_factor=0.05, width_factor=0.05, fill_mode="nearest", seed=seed + 1
            ),
            tf.keras.layers.RandomZoom(
                height_factor=(-0.05, 0.05), fill_mode="nearest", seed=seed + 2
            ),
        ],
        name="square_spatial_augmentation",
    )


def _augment_batch(
    images: tf.Tensor,
    labels: tf.Tensor,
    spatial_aug: tf.keras.Sequential,
) -> Tuple[tf.Tensor, tf.Tensor]:
    images = spatial_aug(images, training=True)
    images = tf.image.random_brightness(images, max_delta=0.10)
    images = tf.image.random_contrast(images, lower=0.88, upper=1.12)
    images = tf.image.random_saturation(images, lower=0.90, upper=1.10)
    images = tf.image.random_hue(images, max_delta=0.02)
    images = tf.clip_by_value(images, 0.0, 1.0)
    return images, labels


def create_train_dataset(
    shard_paths: List[str],
    batch_size: int = 64,
    augment: bool = True,
    shuffle_buffer: int = 16384,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """Create high-throughput tf.data training dataset from square-level TFRecord shards."""
    files_ds = tf.data.Dataset.from_tensor_slices(shard_paths)
    files_ds = files_ds.shuffle(len(shard_paths), seed=seed, reshuffle_each_iteration=True)

    ds = files_ds.interleave(
        lambda p: tf.data.TFRecordDataset(p),
        cycle_length=min(8, len(shard_paths)),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=False,
    )
    ds = ds.map(_parse_train_square, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)

    if augment:
        spatial_aug = build_training_augmentation(seed=seed)
        ds = ds.map(
            lambda x, y: _augment_batch(x, y, spatial_aug),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def create_eval_square_dataset(
    shard_paths: List[str],
    batch_size: int = 128,
) -> tf.data.Dataset:
    """Create unaugmented square-level tf.data dataset from board-level TFRecords."""
    ds = tf.data.TFRecordDataset(shard_paths)
    ds = ds.map(_parse_eval_board, num_parallel_calls=tf.data.AUTOTUNE)
    # Flatten each board (64, 64, 64, 3) into 64 squares for validation/metrics
    ds = ds.flat_map(
        lambda sqs, lbls, _fen, _style: tf.data.Dataset.from_tensor_slices((sqs, lbls))
    )
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def create_eval_board_dataset(shard_paths: List[str]) -> tf.data.Dataset:
    """Create unaugmented board-level dataset yielding (squares[64,64,64,3], labels[64], fen, style)."""
    ds = tf.data.TFRecordDataset(shard_paths)
    ds = ds.map(_parse_eval_board, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
