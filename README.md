# ChessVision AI

**Intelligent Chessboard Recognition Powered by Deep Learning**

ChessVision AI converts chessboard images into valid piece-placement [FEN](https://en.wikipedia.org/wiki/Forsyth%E2%80%93Edwards_Notation) strings using a custom 13-class Convolutional Neural Network (CNN) trained from scratch in TensorFlow/Keras.

---

## Features

- **Custom 13-Class CNN (From Scratch):** Classifies each of the 64 squares (`a8`..`h1`) into `empty`, 6 white pieces (`P, N, B, R, Q, K`), and 6 black pieces (`p, n, b, r, q, k`) in a single 64-square batch.
- **Leakage-Free Board-Level Splitting:** Splits boards by unique FEN and SHA-256 hash, holding out unseen board styles (`unseen_style_test`) for out-of-distribution style evaluation.
- **Uncertainty & Confidence Calibration:** Flags low-confidence or low-margin squares, computes ECE / MCE / Brier score, and supports interactive manual square overrides.
- **Python-Chess Verification:** Generates normalized piece-placement FEN strings and validates structural chess rules (king counts, back-rank pawns).
- **Multi-Format Export & Parity Checks:** Exports `.keras`, `SavedModel`, and `.tflite` artifacts with verified prediction parity and latency benchmarks.
- **Web App & CLI:** Includes a Flask REST API + interactive web UI (`app.py`) with square inspection/manual override and a CLI inference tool (`scripts/predict.py`).

---

## Project Structure

```text
Chess/
├── app.py                        # Flask web application & REST API
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── ChessVision_AI_Training.ipynb # Google Colab training notebook
├── src/
│   ├── constants.py              # 13-class mappings, square names, thresholds
│   ├── square_extractor.py       # OpenCV 8x8 square slicing & preprocessing
│   ├── board_detector.py         # Optional contour/perspective board alignment
│   ├── fen_generator.py          # FEN parsing, validation, and python-chess checks
│   ├── confidence.py             # Uncertainty detection & calibration metrics
│   ├── board_reconstructor.py    # 64-square board assembly & manual overrides
│   └── predictor.py              # Unified Keras / SavedModel / TFLite inference
├── ml/
│   ├── dataset_inspector.py      # Dataset validation, duplicates, style clustering
│   ├── data_splitter.py          # Leakage-free board & unseen-style splits
│   ├── data_pipeline.py          # Sharded TFRecord builder & tf.data pipelines
│   ├── model.py                  # Custom CNN architecture from scratch
│   ├── train.py                  # Training loop, batch benchmarking, checkpoints
│   ├── evaluate.py               # Square/board/style metrics & confusion matrix
│   └── export.py                 # SavedModel / TFLite export & parity checks
├── scripts/
│   ├── run_phase1.py             # End-to-end ML pipeline runner
│   ├── predict.py                # CLI board-to-FEN inference tool
│   └── generate_colab_notebook.py
├── templates/index.html          # Web UI template
├── static/                       # Web UI CSS & JS
└── tests/                        # Unit, pipeline, API, and CLI tests
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Phase 1 ML Pipeline (Inspect, Split, Train, Evaluate, Export)

Place dataset images under `data/kaggle-chess-positions/` (or pass `--dataset-dir`):

```bash
python scripts/run_phase1.py --epochs 40
```

Outputs are written to:
- `reports/dataset_inspection_report.json` & `.md`
- `data/splits/split_manifest.json`
- `data/tfrecords/`
- `models/chessvision_model.keras`, `models/chessvision_savedmodel/`, `models/chessvision_model.tflite`
- `models/evaluation_metrics.json`, `models/export_and_benchmark.json`, `models/confusion_matrix.png`

For GPU training on Google Colab, open `ChessVision_AI_Training.ipynb`.

### 3. Launch the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to upload chessboard images (or test local sample boards), inspect uncertain squares, apply manual overrides, and export FEN/JSON or open directly in Lichess/Chess.com.

### 4. CLI Inference

```bash
python scripts/predict.py path/to/board.jpeg --ascii
```

Options:
- `--model`: Path to `.keras`, `SavedModel`, or `.tflite` model
- `--auto-align`: Detect and perspective-warp chessboard from uncropped screenshots
- `--override e4=P`: Manually override a square before generating FEN
- `--json-out out.json`: Save detailed JSON predictions

### 5. Run Tests

```bash
pytest -q
```
