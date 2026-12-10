"""Custom CNN built from scratch in TensorFlow/Keras for 13-class chess square recognition."""

from __future__ import annotations

from typing import Any, Dict

import tensorflow as tf
from tensorflow.keras import layers, models

from src.constants import NUM_CLASSES, SQUARE_IMAGE_SIZE


def build_chessvision_cnn(
    input_shape: tuple[int, int, int] = (SQUARE_IMAGE_SIZE, SQUARE_IMAGE_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
    l2_weight: float = 1e-5,
) -> tf.keras.Model:
    """Build custom 13-class square classifier CNN from scratch.

    Architecture follows the specification:
      Conv(32)->BN->Conv(32)->MaxPool
      Conv(64)->BN->Conv(64)->MaxPool
      Conv(128)->BN->Conv(128)->MaxPool
      Conv(256)->BN->GlobalAveragePooling2D
      Dense(128)->Dropout->Dense(13, softmax)
    """
    reg = tf.keras.regularizers.l2(l2_weight) if l2_weight > 0 else None
    inputs = layers.Input(shape=input_shape, name="square_rgb")

    # Block 1: 64x64 -> 32x32
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b1_conv1")(inputs)
    x = layers.BatchNormalization(name="b1_bn1")(x)
    x = layers.Activation("relu", name="b1_relu1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b1_conv2")(x)
    x = layers.BatchNormalization(name="b1_bn2")(x)
    x = layers.Activation("relu", name="b1_relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="b1_pool")(x)

    # Block 2: 32x32 -> 16x16
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b2_conv1")(x)
    x = layers.BatchNormalization(name="b2_bn1")(x)
    x = layers.Activation("relu", name="b2_relu1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b2_conv2")(x)
    x = layers.BatchNormalization(name="b2_bn2")(x)
    x = layers.Activation("relu", name="b2_relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="b2_pool")(x)

    # Block 3: 16x16 -> 8x8
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b3_conv1")(x)
    x = layers.BatchNormalization(name="b3_bn1")(x)
    x = layers.Activation("relu", name="b3_relu1")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b3_conv2")(x)
    x = layers.BatchNormalization(name="b3_bn2")(x)
    x = layers.Activation("relu", name="b3_relu2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="b3_pool")(x)

    # Block 4: 8x8 -> global features
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg, name="b4_conv1")(x)
    x = layers.BatchNormalization(name="b4_bn1")(x)
    x = layers.Activation("relu", name="b4_relu1")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="fc_dropout")(x)
    # Keep float32 output for numerical stability even when mixed precision is active
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ChessVisionCNN")
    return model


def get_model_config(model: tf.keras.Model, learning_rate: float = 0.001, dropout_rate: float = 0.3) -> Dict[str, Any]:
    """Return serializable metadata describing the custom CNN architecture."""
    return {
        "model_name": model.name,
        "architecture_type": "custom_cnn_from_scratch",
        "pretrained_weights": False,
        "input_shape": list(model.input_shape[1:]),
        "num_classes": int(model.output_shape[-1]),
        "total_params": int(model.count_params()),
        "trainable_params": int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)),
        "optimizer": "Adam",
        "initial_learning_rate": learning_rate,
        "loss": "sparse_categorical_crossentropy",
        "dropout_rate": dropout_rate,
    }
