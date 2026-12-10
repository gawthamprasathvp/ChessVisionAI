"""Unit tests for the custom CNN architecture built from scratch."""

import numpy as np

from ml.model import build_chessvision_cnn, get_model_config


def test_custom_cnn_architecture_and_forward_pass():
    model = build_chessvision_cnn()
    cfg = get_model_config(model)

    assert cfg["architecture_type"] == "custom_cnn_from_scratch"
    assert cfg["pretrained_weights"] is False
    assert cfg["input_shape"] == [64, 64, 3]
    assert cfg["num_classes"] == 13
    assert cfg["total_params"] > 100_000

    dummy_batch = np.random.rand(64, 64, 64, 3).astype(np.float32)
    probs = model(dummy_batch, training=False).numpy()
    assert probs.shape == (64, 13)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
