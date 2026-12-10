"""Model inference service for ChessVision AI (single-batch 64-square prediction)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

import cv2
import numpy as np

if TYPE_CHECKING:
    import tensorflow as tf

from src.board_detector import detect_and_align_board
from src.board_reconstructor import reconstruct_board
from src.constants import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    NUM_CLASSES,
    SQUARE_IMAGE_SIZE,
)
from src.square_extractor import extract_squares, load_board_image_rgb, preprocess_squares_for_model


class ChessSquarePredictor:
    """Loads a trained Keras, SavedModel, or TFLite model once and predicts 64 squares in one batch."""

    def __init__(
        self,
        model_path: str | Path,
        preprocessing_config_path: Optional[str | Path] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {self.model_path}")

        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.preprocessing_config: Dict[str, Any] = {
            "square_size": SQUARE_IMAGE_SIZE,
            "color_space": "RGB",
            "normalization": "divide_255",
            "dtype": "float32",
        }
        if preprocessing_config_path and Path(preprocessing_config_path).exists():
            with open(preprocessing_config_path, "r", encoding="utf-8") as f:
                self.preprocessing_config.update(json.load(f))

        self.backend_type: str
        self._tf: Any = None
        self._keras_model: Optional[Any] = None
        self._saved_model_fn: Any = None
        self._tflite_interpreter: Any = None
        self._tflite_input_details: Any = None
        self._tflite_output_details: Any = None
        self._tflite_lock = threading.Lock()

        self._load_model()

    @staticmethod
    def _create_tflite_interpreter(model_path: str) -> Any:
        for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
            try:
                mod = __import__(mod_name, fromlist=["Interpreter"])
                return mod.Interpreter(model_path=model_path)
            except ImportError:
                continue
        import tensorflow as tf

        return tf.lite.Interpreter(model_path=model_path)

    def _load_model(self) -> None:
        suffix = self.model_path.suffix.lower()
        if self.model_path.is_dir():
            import tensorflow as tf

            self._tf = tf
            loaded = tf.saved_model.load(str(self.model_path))
            self._saved_model_fn = loaded.signatures["serving_default"]
            self.backend_type = "saved_model"
        elif suffix == ".tflite":
            interpreter = self._create_tflite_interpreter(str(self.model_path))
            interpreter.allocate_tensors()
            self._tflite_interpreter = interpreter
            self._tflite_input_details = interpreter.get_input_details()
            self._tflite_output_details = interpreter.get_output_details()
            self.backend_type = "tflite"
        elif suffix in {".keras", ".h5"}:
            import tensorflow as tf

            self._tf = tf
            self._keras_model = tf.keras.models.load_model(str(self.model_path), compile=False)
            self.backend_type = "keras"
        else:
            raise ValueError(f"Unsupported model format: {self.model_path}")

    def predict_probabilities(self, squares_input: np.ndarray) -> np.ndarray:
        """Run batched inference on (N, 64, 64, 3) RGB squares and return (N, 13) probabilities."""
        if squares_input.ndim != 4 or squares_input.shape[1:] != (
            SQUARE_IMAGE_SIZE,
            SQUARE_IMAGE_SIZE,
            3,
        ):
            raise ValueError(
                f"Expected shape (N, {SQUARE_IMAGE_SIZE}, {SQUARE_IMAGE_SIZE}, 3), got {squares_input.shape}"
            )

        batch = preprocess_squares_for_model(squares_input)

        if self.backend_type == "keras":
            assert self._keras_model is not None
            probs = self._keras_model(batch, training=False).numpy()
        elif self.backend_type == "saved_model":
            outputs = self._saved_model_fn(self._tf.constant(batch, dtype=self._tf.float32))
            first_key = next(iter(outputs.keys()))
            probs = outputs[first_key].numpy()
        elif self.backend_type == "tflite":
            with self._tflite_lock:
                inp_idx = self._tflite_input_details[0]["index"]
                out_idx = self._tflite_output_details[0]["index"]
                target_shape = list(batch.shape)
                current_shape = list(self._tflite_input_details[0]["shape"])
                if current_shape != target_shape:
                    self._tflite_interpreter.resize_tensor_input(inp_idx, target_shape)
                    self._tflite_interpreter.allocate_tensors()
                    self._tflite_input_details = self._tflite_interpreter.get_input_details()
                    self._tflite_output_details = self._tflite_interpreter.get_output_details()
                    inp_idx = self._tflite_input_details[0]["index"]
                    out_idx = self._tflite_output_details[0]["index"]
                self._tflite_interpreter.set_tensor(inp_idx, batch.astype(np.float32))
                self._tflite_interpreter.invoke()
                probs = self._tflite_interpreter.get_tensor(out_idx).copy()
        else:
            raise RuntimeError(f"Unknown backend type: {self.backend_type}")

        if probs.shape != (batch.shape[0], NUM_CLASSES):
            raise RuntimeError(f"Unexpected model output shape {probs.shape}")
        return probs.astype(np.float32)

    def predict_board(
        self,
        aligned_board_rgb: np.ndarray,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        manual_overrides: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, Any]:
        """Extract all 64 squares from an aligned RGB board and predict in a single batch."""
        t0 = time.perf_counter()
        squares_uint8 = extract_squares(
            aligned_board_rgb,
            square_size=int(self.preprocessing_config.get("square_size", SQUARE_IMAGE_SIZE)),
            normalize=False,
        )
        t_extract = time.perf_counter()

        probs = self.predict_probabilities(squares_uint8)
        t_infer = time.perf_counter()

        conf_thresh = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        marg_thresh = self.margin_threshold if margin_threshold is None else margin_threshold

        result = reconstruct_board(
            probs=probs,
            confidence_threshold=conf_thresh,
            margin_threshold=marg_thresh,
            manual_overrides=manual_overrides,
        )
        t_end = time.perf_counter()

        result["timing_ms"] = {
            "square_extraction_ms": round((t_extract - t0) * 1000.0, 3),
            "batch_inference_ms": round((t_infer - t_extract) * 1000.0, 3),
            "reconstruction_ms": round((t_end - t_infer) * 1000.0, 3),
            "total_board_prediction_ms": round((t_end - t0) * 1000.0, 3),
        }
        result["model_backend"] = self.backend_type
        result["class_names"] = CLASS_NAMES
        return result

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        auto_align: bool = False,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        manual_overrides: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, Any]:
        """Decode raw image bytes (PNG/JPEG/WebP), optionally align board, and predict."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        alignment_info: Dict[str, Any] = {
            "method": "direct_passthrough",
            "original_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "aligned_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        }
        if auto_align:
            rgb, alignment_info = detect_and_align_board(rgb)

        result = self.predict_board(
            aligned_board_rgb=rgb,
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
            manual_overrides=manual_overrides,
        )
        result["alignment"] = alignment_info
        return result

    def predict_image_file(
        self,
        image_path: str | Path,
        auto_align: bool = False,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        manual_overrides: Optional[Mapping[str, int]] = None,
    ) -> Dict[str, Any]:
        """Load an image file from disk, optionally align board, and predict."""
        rgb, (w, h) = load_board_image_rgb(str(image_path))
        alignment_info: Dict[str, Any] = {
            "method": "direct_passthrough",
            "original_size": [w, h],
            "aligned_size": [w, h],
        }
        if auto_align:
            rgb, alignment_info = detect_and_align_board(rgb)

        result = self.predict_board(
            aligned_board_rgb=rgb,
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
            manual_overrides=manual_overrides,
        )
        result["alignment"] = alignment_info
        result["source_file"] = str(image_path)
        return result
