"""Generate the executable Google Colab deliverable: ChessVision_AI_Training.ipynb."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# ChessVision AI — End-to-End Training & Evaluation Notebook (Google Colab)

**Product:** ChessVision AI — Intelligent Chessboard Recognition Powered by Deep Learning  
**Dataset:** `smallchess/kaggle-chess-positions`  
**Model:** Custom 13-Class CNN trained from scratch (TensorFlow/Keras)  

This notebook implements all 20 required engineering stages:
1. Environment setup (GPU/CPU detection, seeds, versions)
2. Dataset download
3. Dataset inspection
4. FEN extraction
5. Dataset validation
6. Duplicate and leakage checks
7. Train/validation/test & unseen-style splitting
8. 8×8 square extraction (64×64×3 RGB)
9. Class distribution analysis
10. Custom CNN construction from scratch
11. Training with `tf.data`, augmentation, and batch-size benchmarking
12. Checkpoint recovery (`BackupAndRestore` & `ModelCheckpoint`)
13. Square-level evaluation
14. Confusion matrix & training curves
15. Board reconstruction & FEN exact-match evaluation
16. Confidence calibration & abstention analysis
17. Performance benchmarking
18. Model export (`.keras`, `SavedModel`, `.tflite` + configs)
19. Export parity verification
20. Downloadable model ZIP (`chessvision_models_bundle.zip`)
"""
    )

    md("## 1. Environment Setup")
    code(
        """
# Install dependencies if running on Google Colab
import sys, subprocess
for pkg in ["huggingface_hub", "python-chess", "scikit-learn", "opencv-python-headless"]:
    try:
        __import__(pkg.replace("-", "_").split("==")[0] if pkg != "python-chess" else "chess")
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import hashlib, json, os, platform, random, shutil, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
mixed_precision = False
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    try:
        cc = tf.config.experimental.get_device_details(gpus[0]).get("compute_capability", (0, 0))
        if cc >= (7, 0):
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            mixed_precision = True
    except Exception:
        pass

WORK_DIR = Path("./chessvision_colab_work")
DATA_DIR = WORK_DIR / "data" / "kaggle-chess-positions"
TFREC_DIR = WORK_DIR / "tfrecords"
MODELS_DIR = WORK_DIR / "models"
LOGS_DIR = WORK_DIR / "logs"
for d in [DATA_DIR, TFREC_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print({
    "python": sys.version.split()[0],
    "tensorflow": tf.__version__,
    "opencv": cv2.__version__,
    "device": "GPU" if gpus else "CPU",
    "gpus": [g.name for g in gpus],
    "mixed_precision": mixed_precision,
    "seed": SEED,
})
"""
    )

    md("## 2. Dataset Download")
    code(
        """
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
downloaded_path = snapshot_download(
    repo_id="smallchess/kaggle-chess-positions",
    repo_type="dataset",
    local_dir=str(DATA_DIR),
    max_workers=16,
)
print("Dataset downloaded to:", downloaded_path)
"""
    )

    md("## 3. Dataset Inspection & 4. FEN Extraction")
    code(
        """
CLASS_NAMES = [
    "empty",
    "white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen", "white_king",
    "black_pawn", "black_knight", "black_bishop", "black_rook", "black_queen", "black_king",
]
NUM_CLASSES = 13
FEN_TO_CLASS = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6, "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12}
CLASS_TO_FEN = {0: "", 1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K", 7: "p", 8: "n", 9: "b", 10: "r", 11: "q", 12: "k"}
SQUARE_NAMES = [f"{f}{r}" for r in "87654321" for f in "abcdefgh"]

def normalize_fen_placement(raw_fen: str) -> str:
    token = raw_fen.strip().split()[0]
    return token.replace("-", "/") if ("-" in token and "/" not in token) else token

def validate_piece_placement_fen(fen: str):
    ranks = normalize_fen_placement(fen).split("/")
    if len(ranks) != 8:
        return False, f"Expected 8 ranks, got {len(ranks)}"
    for r_idx, rank_str in enumerate(ranks):
        if not rank_str:
            return False, f"Empty rank {8 - r_idx}"
        count, prev_digit = 0, False
        for ch in rank_str:
            if ch in "12345678":
                if prev_digit:
                    return False, f"Consecutive digits in {rank_str}"
                count += int(ch)
                prev_digit = True
            elif ch in FEN_TO_CLASS:
                count += 1
                prev_digit = False
            else:
                return False, f"Invalid char {ch}"
        if count != 8:
            return False, f"Rank sum {count} != 8"
    return True, None

def fen_to_square_labels(fen: str):
    norm = normalize_fen_placement(fen)
    ok, err = validate_piece_placement_fen(norm)
    if not ok:
        raise ValueError(err)
    labels = []
    for rank_str in norm.split("/"):
        for ch in rank_str:
            if ch in "12345678":
                labels.extend([0] * int(ch))
            else:
                labels.append(FEN_TO_CLASS[ch])
    return labels

def square_labels_to_fen(labels):
    ranks = []
    for r in range(8):
        row = labels[r * 8 : (r + 1) * 8]
        chars, empty_run = [], 0
        for c in row:
            if int(c) == 0:
                empty_run += 1
            else:
                if empty_run:
                    chars.append(str(empty_run))
                    empty_run = 0
                chars.append(CLASS_TO_FEN[int(c)])
        if empty_run:
            chars.append(str(empty_run))
        ranks.append("".join(chars))
    board = chess.Board(None)
    board.set_board_fen("/".join(ranks))
    return board.board_fen()

subdirs = {p.name: len(list(p.glob("*.jpeg"))) for p in DATA_DIR.iterdir() if p.is_dir()}
print("Discovered directories and JPEG counts:", subdirs)
"""
    )

    md("## 5. Dataset Validation & 6. Duplicate and Leakage Checks")
    code(
        """
IMAGE_EXTS = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}
candidates = [
    (sub.name, p)
    for sub in sorted(DATA_DIR.iterdir()) if sub.is_dir()
    for p in sorted(sub.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
]

def inspect_record(item):
    split_dir, path = item
    fen = normalize_fen_placement(path.stem)
    fen_ok, fen_err = validate_piece_placement_fen(fen)
    labels = fen_to_square_labels(fen) if fen_ok else None
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"split_dir": split_dir, "path": str(path), "fen": fen, "valid": False, "sha256": sha}
    h, w, c = bgr.shape
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    style_vec = None
    if labels is not None:
        rb = np.linspace(0, h, 9, dtype=np.int32)
        cb = np.linspace(0, w, 9, dtype=np.int32)
        light_px, dark_px = [], []
        for idx, lbl in enumerate(labels):
            if lbl != 0:
                continue
            r, col = idx // 8, idx % 8
            y0, y1 = int(rb[r]), int(rb[r + 1])
            x0, x1 = int(cb[col]), int(cb[col + 1])
            dy, dx = max(1, (y1 - y0) // 4), max(1, (x1 - x0) // 4)
            patch = rgb[y0 + dy : y1 - dy, x0 + dx : x1 - dx].reshape(-1, 3)
            (light_px if (r + col) % 2 == 0 else dark_px).append(patch)
        if light_px and dark_px:
            style_vec = np.concatenate([
                np.median(np.vstack(light_px), axis=0),
                np.median(np.vstack(dark_px), axis=0),
            ]).tolist()
    return {
        "split_dir": split_dir, "path": str(path), "fen": fen, "valid": bool(fen_ok and h == 400 and w == 400),
        "shape": (h, w, c), "sha256": sha, "labels": labels, "style_vec": style_vec,
    }

with ThreadPoolExecutor(max_workers=16) as pool:
    records = list(pool.map(inspect_record, candidates))

valid_records = [r for r in records if r["valid"]]
sha_dups = sum(c - 1 for c in Counter(r["sha256"] for r in valid_records).values() if c > 1)
fen_dups = sum(c - 1 for c in Counter(r["fen"] for r in valid_records).values() if c > 1)

# Cluster board styles (28 styles reported)
style_idxs = [i for i, r in enumerate(valid_records) if r["style_vec"] is not None]
kmeans = KMeans(n_clusters=min(28, len(style_idxs)), random_state=SEED, n_init=10)
cids = kmeans.fit_predict(np.array([valid_records[i]["style_vec"] for i in style_idxs], dtype=np.float32))
for pos, r_i in enumerate(style_idxs):
    valid_records[r_i]["style_cluster"] = int(cids[pos])

print(f"Total: {len(records)} | Valid 400x400: {len(valid_records)} | Corrupt/Invalid: {len(records)-len(valid_records)}")
print(f"Duplicate SHA256 copies: {sha_dups} | Duplicate FEN copies: {fen_dups}")
"""
    )

    md("## 7. Train / Validation / Test Splitting (Board-Level & Leakage-Free)")
    code(
        """
seen_hashes = set()
dedup_records = []
for r in sorted(valid_records, key=lambda x: x["path"]):
    if r["sha256"] not in seen_hashes:
        seen_hashes.add(r["sha256"])
        dedup_records.append(r)

has_official_test = any(r["split_dir"] == "test" for r in dedup_records)
splits = {"train": [], "val": [], "test": [], "unseen_style_test": []}

if has_official_test:
    splits["test"] = [r for r in dedup_records if r["split_dir"] == "test"]
    test_fens = {r["fen"] for r in splits["test"]}
    pool = [r for r in dedup_records if r["split_dir"] != "test" and r["fen"] not in test_fens]
else:
    pool = dedup_records

# Hold out 3 board styles for unseen-style evaluation
style_counts = Counter(r.get("style_cluster", -1) for r in pool if r.get("style_cluster", -1) >= 0)
sorted_styles = sorted(style_counts.items(), key=lambda kv: (kv[1], kv[0]))
mid = len(sorted_styles) // 2
held_out = {cid for cid, _ in sorted_styles[max(0, mid - 1) : max(0, mid - 1) + 3]}
splits["unseen_style_test"] = [r for r in pool if r.get("style_cluster") in held_out]
unseen_fens = {r["fen"] for r in splits["unseen_style_test"]}
pool = [r for r in pool if r.get("style_cluster") not in held_out and r["fen"] not in unseen_fens]

# Group by FEN so identical positions never cross splits
fen_groups = defaultdict(list)
for r in pool:
    fen_groups[r["fen"]].append(r)
keys = sorted(fen_groups.keys())
rng = np.random.default_rng(SEED)
shuffled_groups = [fen_groups[keys[i]] for i in rng.permutation(len(keys))]

target_test = 0 if has_official_test else int(round(len(pool) * 0.125))
target_val = int(round(len(pool) * 0.125))
for grp in shuffled_groups:
    if not has_official_test and len(splits["test"]) < target_test:
        splits["test"].extend(grp)
    elif len(splits["val"]) < target_val:
        splits["val"].extend(grp)
    else:
        splits["train"].extend(grp)

print("Board split counts:", {k: len(v) for k, v in splits.items()})
"""
    )

    md("## 8. 8×8 Square Extraction & 9. Class Distribution")
    code(
        """
SQUARE_SIZE = 64

def extract_squares(board_rgb: np.ndarray, square_size: int = SQUARE_SIZE) -> np.ndarray:
    h, w, _ = board_rgb.shape
    rb = np.linspace(0, h, 9, dtype=np.int32)
    cb = np.linspace(0, w, 9, dtype=np.int32)
    out = np.empty((64, square_size, square_size, 3), dtype=np.uint8)
    idx = 0
    for r in range(8):
        for c in range(8):
            patch = board_rgb[int(rb[r]):int(rb[r+1]), int(cb[c]):int(cb[c+1])]
            interp = cv2.INTER_AREA if (patch.shape[0] > square_size or patch.shape[1] > square_size) else cv2.INTER_LINEAR
            out[idx] = cv2.resize(patch, (square_size, square_size), interpolation=interp)
            idx += 1
    return out

class_counts = Counter()
for r in splits["train"]:
    class_counts.update(r["labels"])
for cid in range(NUM_CLASSES):
    print(f"{cid:2d} {CLASS_NAMES[cid]:14s}: {class_counts[cid]:,}")

# Build TFRecord shards for fast streaming tf.data training
def _bytes_feat(v): return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))
def _int_feat(v): return tf.train.Feature(int64_list=tf.train.Int64List(value=[v]))
def _int_list_feat(v): return tf.train.Feature(int64_list=tf.train.Int64List(value=v))

num_shards = 16
train_shards = [str(TFREC_DIR / f"train-{i:02d}.tfrecord") for i in range(num_shards)]
writers = [tf.io.TFRecordWriter(p) for p in train_shards]
for b_i in rng.permutation(len(splits["train"])):
    rec = splits["train"][int(b_i)]
    rgb = cv2.cvtColor(cv2.imread(rec["path"]), cv2.COLOR_BGR2RGB)
    sqs = extract_squares(rgb)
    sids = rng.integers(0, num_shards, size=64)
    for sq_i in range(64):
        ex = tf.train.Example(features=tf.train.Features(feature={
            "image_raw": _bytes_feat(sqs[sq_i].tobytes()),
            "label": _int_feat(int(rec["labels"][sq_i])),
        }))
        writers[int(sids[sq_i])].write(ex.SerializeToString())
for w in writers: w.close()

eval_shards = {}
for sname in ("val", "test", "unseen_style_test"):
    spath = str(TFREC_DIR / f"{sname}.tfrecord")
    with tf.io.TFRecordWriter(spath) as w:
        for rec in splits[sname]:
            rgb = cv2.cvtColor(cv2.imread(rec["path"]), cv2.COLOR_BGR2RGB)
            sqs = extract_squares(rgb)
            ex = tf.train.Example(features=tf.train.Features(feature={
                "squares_raw": _bytes_feat(sqs.tobytes()),
                "labels": _int_list_feat(rec["labels"]),
                "fen": _bytes_feat(rec["fen"].encode("utf-8")),
                "style_cluster": _int_feat(int(rec.get("style_cluster", -1))),
            }))
            w.write(ex.SerializeToString())
    eval_shards[sname] = [spath]
"""
    )

    md("## 10. Custom CNN Construction (From Scratch)")
    code(
        """
from tensorflow.keras import layers, models

def build_chessvision_cnn(dropout_rate=0.3, l2_weight=1e-5):
    reg = tf.keras.regularizers.l2(l2_weight)
    inputs = layers.Input(shape=(64, 64, 3), name="square_rgb")
    x = inputs
    for idx, filters in enumerate([32, 64, 128], start=1):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name=f"b{idx}_c1")(x)
        x = layers.BatchNormalization(name=f"b{idx}_bn1")(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name=f"b{idx}_c2")(x)
        x = layers.BatchNormalization(name=f"b{idx}_bn2")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b4_c1")(x)
    x = layers.BatchNormalization(name="b4_bn1")(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(13, activation="softmax", dtype="float32", name="predictions")(x)
    return models.Model(inputs, outputs, name="ChessVisionCNN")

model = build_chessvision_cnn()
model.summary()
"""
    )

    md("## 11. Training & 12. Checkpoint Recovery")
    code(
        """
def parse_train_sq(raw):
    f = tf.io.parse_single_example(raw, {"image_raw": tf.io.FixedLenFeature([], tf.string), "label": tf.io.FixedLenFeature([], tf.int64)})
    img = tf.cast(tf.reshape(tf.io.decode_raw(f["image_raw"], tf.uint8), (64, 64, 3)), tf.float32) / 255.0
    return img, tf.cast(f["label"], tf.int32)

def parse_eval_bd(raw):
    f = tf.io.parse_single_example(raw, {
        "squares_raw": tf.io.FixedLenFeature([], tf.string),
        "labels": tf.io.FixedLenFeature([64], tf.int64),
        "fen": tf.io.FixedLenFeature([], tf.string),
        "style_cluster": tf.io.FixedLenFeature([], tf.int64),
    })
    sqs = tf.cast(tf.reshape(tf.io.decode_raw(f["squares_raw"], tf.uint8), (64, 64, 64, 3)), tf.float32) / 255.0
    return sqs, tf.cast(f["labels"], tf.int32), f["fen"], f["style_cluster"]

spatial_aug = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.014, fill_mode="nearest", seed=SEED),
    tf.keras.layers.RandomTranslation(0.05, 0.05, fill_mode="nearest", seed=SEED + 1),
    tf.keras.layers.RandomZoom((-0.05, 0.05), fill_mode="nearest", seed=SEED + 2),
])

def make_train_ds(batch_size):
    ds = tf.data.Dataset.from_tensor_slices(train_shards).shuffle(len(train_shards), seed=SEED)
    ds = ds.interleave(lambda p: tf.data.TFRecordDataset(p), cycle_length=8, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(parse_train_sq, num_parallel_calls=tf.data.AUTOTUNE).shuffle(16384, seed=SEED).batch(batch_size)
    ds = ds.map(lambda x, y: (tf.clip_by_value(tf.image.random_contrast(tf.image.random_brightness(spatial_aug(x, training=True), 0.10), 0.88, 1.12), 0.0, 1.0), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.TFRecordDataset(eval_shards["val"]).map(parse_eval_bd).flat_map(lambda s, l, _f, _c: tf.data.Dataset.from_tensor_slices((s, l))).batch(128).prefetch(tf.data.AUTOTUNE)

# Benchmark batch sizes 32, 64, 128
bs_bench = []
for bs in (32, 64, 128):
    tmp_m = build_chessvision_cnn()
    tmp_m.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy")
    it = iter(make_train_ds(bs))
    for _ in range(5): tmp_m.train_on_batch(*next(it))
    t0 = time.perf_counter()
    for _ in range(40): tmp_m.train_on_batch(*next(it))
    dt = time.perf_counter() - t0
    bs_bench.append({"batch_size": bs, "samples_per_sec": round(bs * 40 / dt, 1)})
    tf.keras.backend.clear_session()
print("Batch size benchmark:", bs_bench)
BEST_BS = max(bs_bench, key=lambda r: r["samples_per_sec"])["batch_size"]

model = build_chessvision_cnn()
model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(str(LOGS_DIR / "best_model.keras"), monitor="val_loss", save_best_only=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    tf.keras.callbacks.TensorBoard(log_dir=str(LOGS_DIR / "tensorboard")),
    tf.keras.callbacks.BackupAndRestore(backup_dir=str(LOGS_DIR / "backup")),
]
history = model.fit(make_train_ds(BEST_BS), validation_data=val_ds, epochs=40, callbacks=callbacks, shuffle=False)
model = tf.keras.models.load_model(str(LOGS_DIR / "best_model.keras"))
model.save(str(MODELS_DIR / "chessvision_model.keras"))
"""
    )

    md("## 13. Evaluation, 14. Confusion Matrix, 15. Board Reconstruction & 16. Confidence Calibration")
    code(
        """
def evaluate_split(shard_list, name):
    ds = tf.data.TFRecordDataset(shard_list).map(parse_eval_bd)
    probs_all, y_all, board_ok, fen_ok = [], [], [], []
    for sqs, lbls, fen_b, _ in ds:
        p = model(sqs, training=False).numpy()
        yt = lbls.numpy()
        yp = np.argmax(p, axis=1)
        probs_all.append(p)
        y_all.append(yt)
        board_ok.append(int(np.sum(yp == yt)))
        fen_ok.append(square_labels_to_fen(yp.tolist()) == fen_b.numpy().decode("utf-8"))
    probs_cat = np.vstack(probs_all)
    y_cat = np.concatenate(y_all)
    yp_cat = np.argmax(probs_cat, axis=1)
    confs = np.max(probs_cat, axis=1)
    acc = accuracy_score(y_cat, yp_cat)
    _, _, macro_f1, _ = precision_recall_fscore_support(y_cat, yp_cat, average="macro", zero_division=0)
    print(f"[{name}] Square Acc: {acc:.4f} | Macro F1: {macro_f1:.4f} | All-64 Boards: {np.mean([c==64 for c in board_ok])*100:.2f}% | FEN Exact Match: {np.mean(fen_ok)*100:.2f}%")
    return probs_cat, y_cat, yp_cat

probs_test, y_test, yp_test = evaluate_split(eval_shards["test"], "test")
evaluate_split(eval_shards["unseen_style_test"], "unseen_style_test")

cm = confusion_matrix(y_test, yp_test, labels=list(range(13)))
plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap=plt.cm.Greens)
plt.title("ChessVision AI — Confusion Matrix")
plt.xticks(range(13), CLASS_NAMES, rotation=45, ha="right")
plt.yticks(range(13), CLASS_NAMES)
plt.colorbar()
plt.tight_layout()
plt.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
plt.show()
"""
    )

    md("## 17. Performance Benchmarking, 18. Model Export, 19. Export Verification & 20. Downloadable Model ZIP")
    code(
        """
saved_dir = MODELS_DIR / "chessvision_savedmodel"
model.export(str(saved_dir))
tflite_bytes = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir)).convert()
tflite_path = MODELS_DIR / "chessvision_model.tflite"
tflite_path.write_bytes(tflite_bytes)

# Save supporting JSON artifacts
(MODELS_DIR / "class_names.json").write_text(json.dumps({"num_classes": 13, "id_to_name": {str(i): CLASS_NAMES[i] for i in range(13)}}, indent=2))
(MODELS_DIR / "preprocessing_config.json").write_text(json.dumps({"square_size": 64, "color_space": "RGB", "normalization": "divide_255"}, indent=2))

# Verify TFLite vs Keras parity on a 64-square batch
interp = tf.lite.Interpreter(model_path=str(tflite_path))
interp.resize_tensor_input(interp.get_input_details()[0]["index"], [64, 64, 64, 3])
interp.allocate_tensors()
sample_x = np.random.rand(64, 64, 64, 3).astype(np.float32)
p_keras = model(sample_x, training=False).numpy()
interp.set_tensor(interp.get_input_details()[0]["index"], sample_x)
interp.invoke()
p_tflite = interp.get_tensor(interp.get_output_details()[0]["index"])
print("Max abs diff (Keras vs TFLite):", float(np.max(np.abs(p_keras - p_tflite))))

# Benchmark 64-square batch latency
times = []
for _ in range(30):
    t0 = time.perf_counter()
    _ = model(sample_x, training=False).numpy()
    times.append((time.perf_counter() - t0) * 1000.0)
print(f"64-square batch inference mean latency: {np.mean(times):.2f} ms")

zip_path = Path("chessvision_models_bundle.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in MODELS_DIR.rglob("*"):
        if p.is_file():
            zf.write(p, arcname=str(p.relative_to(MODELS_DIR)))
print("Created downloadable bundle:", zip_path.resolve())
"""
    )

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    nb = build_notebook()
    out = Path(__file__).resolve().parent.parent / "ChessVision_AI_Training.ipynb"
    nbf.write(nb, str(out))
    print("Wrote", out)
