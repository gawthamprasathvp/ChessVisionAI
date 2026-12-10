"""Tests for board detection, Flask web API, and CLI predictor."""

from __future__ import annotations

import io
import json
import sys

import cv2
import numpy as np
import pytest
import tensorflow as tf

from app import create_app
from ml.model import build_chessvision_cnn
from scripts.predict import _parse_overrides, format_ascii_board
from scripts.predict import main as predict_cli_main
from src.board_detector import detect_and_align_board
from src.constants import SQUARE_IMAGE_SIZE
from src.predictor import ChessSquarePredictor


def _make_board_rgb(size: int = 400) -> np.ndarray:
    board = np.zeros((size, size, 3), dtype=np.uint8)
    step = size // 8
    for r in range(8):
        for c in range(8):
            color = (238, 238, 210) if (r + c) % 2 == 0 else (118, 150, 86)
            board[r * step : (r + 1) * step, c * step : (c + 1) * step] = color
    return board


@pytest.fixture()
def mini_keras_and_samples(tmp_path):
    model = build_chessvision_cnn()
    keras_path = tmp_path / "mini_model.keras"
    model.save(str(keras_path))

    preproc_path = tmp_path / "preprocessing_config.json"
    preproc_path.write_text(
        json.dumps({"square_size": SQUARE_IMAGE_SIZE, "color_space": "RGB", "normalization": "divide_255"}),
        encoding="utf-8",
    )

    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    board_rgb = _make_board_rgb(400)
    board_bgr = cv2.cvtColor(board_rgb, cv2.COLOR_RGB2BGR)
    sample_file = sample_dir / "8-8-8-8-8-8-8-8.jpeg"
    cv2.imwrite(str(sample_file), board_bgr)

    return keras_path, preproc_path, sample_dir, sample_file


def test_board_detector_passthrough_and_padded_contour():
    board = _make_board_rgb(400)
    aligned, meta = detect_and_align_board(board)
    assert aligned.shape == (400, 400, 3)
    assert meta["method"] == "direct_passthrough"

    # Embed board inside a 700x600 dark screenshot canvas with strong border
    canvas = np.full((600, 700, 3), 25, dtype=np.uint8)
    canvas[100:500, 150:550] = board
    cv2.rectangle(canvas, (149, 99), (550, 500), (240, 240, 240), 2)

    warped, warp_meta = detect_and_align_board(canvas)
    assert warped.shape == (400, 400, 3)
    assert warp_meta["method"] == "contour_perspective_warp"


def test_predictor_image_bytes_and_file(mini_keras_and_samples):
    keras_path, preproc_path, _sample_dir, sample_file = mini_keras_and_samples
    predictor = ChessSquarePredictor(keras_path, preproc_path)

    res_file = predictor.predict_image_file(sample_file, auto_align=False)
    assert res_file["model_backend"] == "keras"
    assert len(res_file["labels"]) == 64
    assert res_file["alignment"]["method"] == "direct_passthrough"

    res_bytes = predictor.predict_image_bytes(sample_file.read_bytes(), auto_align=True)
    assert len(res_bytes["squares"]) == 64


def test_flask_app_endpoints(mini_keras_and_samples):
    keras_path, preproc_path, sample_dir, sample_file = mini_keras_and_samples
    app = create_app(
        model_path=keras_path,
        preproc_config_path=preproc_path,
        sample_dir=sample_dir,
    )
    client = app.test_client()

    # HTML index
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert b"ChessVision AI" in r_idx.data

    # Health & /healthz alias
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["model_available"] is True
    r_healthz = client.get("/healthz")
    assert r_healthz.status_code == 200
    assert r_healthz.get_json()["status"] == "ok"

    # Samples listing & fetch
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.get_json()["samples"]
    assert len(samples) == 1
    assert samples[0]["ground_truth_fen"] == "8/8/8/8/8/8/8/8"

    r_img = client.get(samples[0]["url"])
    assert r_img.status_code == 200

    # Predict via JSON sample_filename
    r_pred_sample = client.post("/api/predict", json={"sample_filename": samples[0]["filename"]})
    assert r_pred_sample.status_code == 200
    pred_data = r_pred_sample.get_json()
    assert len(pred_data["labels"]) == 64
    assert "lichess_url" in pred_data

    # Predict via multipart upload
    r_pred_upload = client.post(
        "/api/predict",
        data={
            "image": (io.BytesIO(sample_file.read_bytes()), "board.jpeg"),
            "confidence_threshold": "0.80",
            "auto_align": "true",
        },
        content_type="multipart/form-data",
    )
    assert r_pred_upload.status_code == 200
    assert "preview_data_url" in r_pred_upload.get_json()

    # Manual correction endpoint
    r_corr = client.post(
        "/api/correct",
        json={"labels": [0] * 64, "corrections": {"e8": 12, "e1": 6, "e4": 1}},
    )
    assert r_corr.status_code == 200
    corr_data = r_corr.get_json()
    assert corr_data["piece_placement_fen"] == "4k3/8/8/8/4P3/8/8/4K3"
    assert corr_data["chess_validation"]["chess_rules_plausible"] is True

    # Validate FEN endpoint
    r_val = client.post("/api/validate-fen", json={"fen": "4k3/8/8/8/8/8/8/4K3"})
    assert r_val.status_code == 200
    assert r_val.get_json()["validation"]["chess_rules_plausible"] is True


def test_cli_helpers_and_execution(mini_keras_and_samples, monkeypatch, tmp_path):
    keras_path, preproc_path, _sample_dir, sample_file = mini_keras_and_samples

    overrides = _parse_overrides(["e8=k", "e1=K", "e4=1", "d4=empty"])
    assert overrides == {"e8": 12, "e1": 6, "e4": 1, "d4": 0}

    ascii_str = format_ascii_board([["." for _ in range(8)] for _ in range(8)])
    assert "a b c d e f g h" in ascii_str

    json_out = tmp_path / "cli_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            str(sample_file),
            "--model",
            str(keras_path),
            "--preproc-config",
            str(preproc_path),
            "--override",
            "e8=k",
            "--override",
            "e1=K",
            "--ascii",
            "--json-out",
            str(json_out),
        ],
    )
    predict_cli_main()
    assert json_out.exists()
    out_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(out_payload["labels"]) == 64
