"""Flask Web Application & REST API for ChessVision AI."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.board_reconstructor import apply_manual_corrections
from src.constants import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CLASS_TO_FEN,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    NUM_CLASSES,
    SQUARE_NAMES,
)
from src.fen_generator import fen_to_square_labels, normalize_fen_placement, validate_chess_position
from src.predictor import ChessSquarePredictor

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}


def _resolve_default_model_path() -> Optional[Path]:
    env_path = os.environ.get("CHESSVISION_MODEL_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    for candidate in (
        PROJECT_ROOT / "models" / "chessvision_model.keras",
        PROJECT_ROOT / "models" / "chessvision_model.tflite",
        PROJECT_ROOT / "models" / "chessvision_savedmodel",
    ):
        if candidate.exists():
            return candidate
    return None


def _resolve_default_sample_dir() -> Optional[Path]:
    for candidate in (
        PROJECT_ROOT / "samples",
        PROJECT_ROOT / "data" / "kaggle-chess-positions" / "test",
        PROJECT_ROOT / "data" / "kaggle-chess-positions" / "train",
    ):
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def create_app(
    model_path: Optional[str | Path] = None,
    preproc_config_path: Optional[str | Path] = None,
    sample_dir: Optional[str | Path] = None,
    eager_load: bool = False,
) -> Flask:
    """Create and configure the ChessVision AI Flask application."""
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

    resolved_model = Path(model_path) if model_path is not None else _resolve_default_model_path()
    resolved_preproc = (
        Path(preproc_config_path)
        if preproc_config_path is not None
        else PROJECT_ROOT / "models" / "preprocessing_config.json"
    )
    resolved_samples = Path(sample_dir) if sample_dir is not None else _resolve_default_sample_dir()

    state: Dict[str, Any] = {
        "model_path": resolved_model,
        "preproc_path": resolved_preproc if resolved_preproc and resolved_preproc.exists() else None,
        "sample_dir": resolved_samples,
        "predictor": None,
        "load_error": None,
    }

    def get_predictor() -> ChessSquarePredictor:
        if state["predictor"] is None:
            m_path = state["model_path"]
            if m_path is None or not Path(m_path).exists():
                raise FileNotFoundError(
                    "No trained model found. Run `python scripts/run_phase1.py` first or set CHESSVISION_MODEL_PATH."
                )
            state["predictor"] = ChessSquarePredictor(
                model_path=m_path,
                preprocessing_config_path=state["preproc_path"],
            )
        return state["predictor"]

    @app.get("/")
    def index() -> str:
        classes_meta = [
            {
                "id": i,
                "name": CLASS_NAMES[i],
                "display_name": CLASS_DISPLAY_NAMES[i],
                "fen_symbol": CLASS_TO_FEN[i],
            }
            for i in range(NUM_CLASSES)
        ]
        return render_template(
            "index.html",
            classes_meta=classes_meta,
            square_names=SQUARE_NAMES,
            default_confidence=DEFAULT_CONFIDENCE_THRESHOLD,
            default_margin=DEFAULT_MARGIN_THRESHOLD,
        )

    @app.get("/api/health")
    @app.get("/healthz")
    def api_health():
        model_loaded = state["predictor"] is not None
        backend = state["predictor"].backend_type if model_loaded else None
        model_exists = state["model_path"] is not None and Path(state["model_path"]).exists()

        eval_summary = None
        eval_file = PROJECT_ROOT / "models" / "evaluation_metrics.json"
        if eval_file.exists():
            try:
                raw_eval = json.loads(eval_file.read_text(encoding="utf-8"))
                eval_summary = {
                    split: {
                        "square_accuracy": m["square_level"]["accuracy"],
                        "macro_f1": m["square_level"]["macro_f1"],
                        "fen_exact_match_pct": m["board_level"]["piece_placement_fen_exact_match_pct"],
                    }
                    for split, m in raw_eval.items()
                }
            except Exception:
                eval_summary = None

        return jsonify(
            {
                "status": "ok" if model_exists else "model_missing",
                "model_available": model_exists,
                "model_loaded": model_loaded,
                "model_path": str(state["model_path"]) if state["model_path"] else None,
                "backend": backend,
                "evaluation_summary": eval_summary,
            }
        )

    @app.get("/api/samples")
    def api_samples():
        s_dir = state["sample_dir"]
        if s_dir is None or not Path(s_dir).exists():
            return jsonify({"samples": []})

        samples: List[Dict[str, str]] = []
        for p in sorted(Path(s_dir).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(
                    {
                        "filename": p.name,
                        "ground_truth_fen": normalize_fen_placement(p.stem),
                        "url": f"/api/samples/{p.name}",
                    }
                )
                if len(samples) >= 12:
                    break
        return jsonify({"samples": samples})

    @app.get("/api/samples/<path:filename>")
    def api_sample_image(filename: str):
        s_dir = state["sample_dir"]
        if s_dir is None or not Path(s_dir).exists():
            return jsonify({"error": "No sample directory configured"}), 404
        safe_name = Path(filename).name
        target = Path(s_dir) / safe_name
        if not target.is_file() or target.suffix.lower() not in IMAGE_EXTENSIONS:
            return jsonify({"error": "Sample image not found"}), 404
        return send_from_directory(str(s_dir), safe_name)

    @app.post("/api/predict")
    def api_predict():
        try:
            predictor = get_predictor()
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

        conf_thresh = DEFAULT_CONFIDENCE_THRESHOLD
        marg_thresh = DEFAULT_MARGIN_THRESHOLD
        auto_align = False
        overrides: Optional[Dict[str, int]] = None
        image_bytes: Optional[bytes] = None
        ground_truth_fen: Optional[str] = None

        try:
            if request.content_type and "multipart/form-data" in request.content_type:
                if "image" not in request.files or not request.files["image"].filename:
                    return jsonify({"error": "Missing 'image' file upload"}), 400
                image_bytes = request.files["image"].read()
                if "confidence_threshold" in request.form:
                    conf_thresh = float(request.form["confidence_threshold"])
                if "margin_threshold" in request.form:
                    marg_thresh = float(request.form["margin_threshold"])
                auto_align = request.form.get("auto_align", "false").lower() in {"1", "true", "yes"}
                if "overrides" in request.form and request.form["overrides"].strip():
                    overrides = {
                        str(k): int(v) for k, v in json.loads(request.form["overrides"]).items()
                    }
            else:
                payload = request.get_json(silent=True) or {}
                sample_name = payload.get("sample_filename")
                if not sample_name:
                    return jsonify({"error": "Provide multipart 'image' file or JSON 'sample_filename'"}), 400
                s_dir = state["sample_dir"]
                if s_dir is None:
                    return jsonify({"error": "No sample directory configured"}), 404
                safe_name = Path(str(sample_name)).name
                target = Path(s_dir) / safe_name
                if not target.is_file():
                    return jsonify({"error": f"Sample '{safe_name}' not found"}), 404
                image_bytes = target.read_bytes()
                ground_truth_fen = normalize_fen_placement(target.stem)
                conf_thresh = float(payload.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
                marg_thresh = float(payload.get("margin_threshold", DEFAULT_MARGIN_THRESHOLD))
                auto_align = bool(payload.get("auto_align", False))
                if payload.get("overrides"):
                    overrides = {str(k): int(v) for k, v in payload["overrides"].items()}
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return jsonify({"error": f"Invalid request parameters: {exc}"}), 400

        try:
            result = predictor.predict_image_bytes(
                image_bytes=image_bytes,
                auto_align=auto_align,
                confidence_threshold=conf_thresh,
                margin_threshold=marg_thresh,
                manual_overrides=overrides,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        fen = result["piece_placement_fen"]
        result["lichess_url"] = f"https://lichess.org/editor/{fen}"
        result["chesscom_url"] = f"https://www.chess.com/analysis?fen={fen}"
        if ground_truth_fen is not None:
            result["ground_truth_fen"] = ground_truth_fen
            result["exact_fen_match"] = fen == ground_truth_fen

        # Also return base64 preview of original image when uploaded so UI can show side-by-side
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is not None:
            ok, buf = cv2.imencode(".png", decoded)
            if ok:
                result["preview_data_url"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        return jsonify(result)

    @app.post("/api/correct")
    def api_correct():
        payload = request.get_json(silent=True)
        if not payload or "labels" not in payload or "corrections" not in payload:
            return jsonify({"error": "JSON body must contain 'labels' (64 ints) and 'corrections' dict"}), 400
        try:
            updated = apply_manual_corrections(
                labels=payload["labels"],
                corrections=payload["corrections"],
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        fen = updated["piece_placement_fen"]
        updated["board_matrix"] = [
            [CLASS_TO_FEN[c] or "." for c in updated["labels"][r * 8 : (r + 1) * 8]]
            for r in range(8)
        ]
        updated["lichess_url"] = f"https://lichess.org/editor/{fen}"
        updated["chesscom_url"] = f"https://www.chess.com/analysis?fen={fen}"
        return jsonify(updated)

    @app.post("/api/validate-fen")
    def api_validate_fen():
        payload = request.get_json(silent=True) or {}
        raw_fen = str(payload.get("fen", "")).strip()
        if not raw_fen:
            return jsonify({"error": "Missing 'fen'"}), 400
        validation = validate_chess_position(raw_fen)
        labels = fen_to_square_labels(raw_fen) if validation["structurally_valid"] else None
        return jsonify(
            {
                "normalized_fen": normalize_fen_placement(raw_fen),
                "validation": validation,
                "labels": labels,
            }
        )

    if eager_load or os.environ.get("CHESSVISION_EAGER_LOAD", "").lower() in {"1", "true", "yes"}:
        if resolved_model is not None and resolved_model.exists():
            get_predictor()

    return app


if __name__ == "__main__":
    flask_app = create_app()
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    flask_app.run(host=host, port=port, debug=False)
