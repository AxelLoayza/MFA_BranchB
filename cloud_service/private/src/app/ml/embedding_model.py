"""
Embedding model for signature biometrics.

The encoder learns a fixed-size representation for each signature. During
inference, the embedding of a new signature is compared against the stored
prototype(s) of the enrolled user.

This module is intentionally lightweight and reusable from training scripts
and future inference endpoints.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    TENSORFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover - TensorFlow is available in the project env
    tf = None
    keras = None
    layers = None
    models = None
    TENSORFLOW_AVAILABLE = False


logger = logging.getLogger(__name__)


class TripletEmbeddingModel:
    """
    Triplet-loss embedding network for signature biometrics.

    The encoder outputs an L2-normalized embedding vector. At inference time,
    comparisons are cheap cosine/L2 distance checks against the stored user
    prototype.
    """

    def __init__(self, input_shape: Tuple[int, int] = (400, 8), embedding_dim: int = 128, margin: float = 0.25, model_path: Optional[str] = None):
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required but not installed")

        self.input_shape = input_shape
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.model_path = model_path
        self.encoder: keras.Model | None = None
        self.trainer: keras.Model | None = None

        if model_path and Path(model_path).exists():
            self.load_encoder(model_path)
        else:
            self.build_encoder()
            self.build_trainer()

    def build_encoder(self) -> keras.Model:
        logger.info("Building embedding encoder with input shape %s and dim %s", self.input_shape, self.embedding_dim)

        inputs = layers.Input(shape=self.input_shape, name="signature_input")
        x = layers.Masking(mask_value=0.0, name="masking")(inputs)
        x = layers.LSTM(64, return_sequences=True, name="lstm_1")(x)
        x = layers.Dropout(0.2, name="dropout_1")(x)
        x = layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
        x = layers.Dropout(0.2, name="dropout_2")(x)
        x = layers.Dense(256, activation="relu", name="dense_1")(x)
        x = layers.Dropout(0.1, name="dropout_3")(x)
        x = layers.Dense(self.embedding_dim, activation=None, name="embedding_dense")(x)
        outputs = layers.Lambda(lambda tensor: tf.math.l2_normalize(tensor, axis=1), name="embedding_norm")(x)

        self.encoder = models.Model(inputs=inputs, outputs=outputs, name="signature_encoder")
        logger.info("Embedding encoder built successfully")
        return self.encoder

    def build_trainer(self, optimizer: Optional[keras.optimizers.Optimizer] = None) -> keras.Model:
        if self.encoder is None:
            self.build_encoder()

        assert self.encoder is not None
        anchor_input = layers.Input(shape=self.input_shape, name="anchor_input")
        positive_input = layers.Input(shape=self.input_shape, name="positive_input")
        negative_input = layers.Input(shape=self.input_shape, name="negative_input")

        anchor_embedding = self.encoder(anchor_input)
        positive_embedding = self.encoder(positive_input)
        negative_embedding = self.encoder(negative_input)

        self.trainer = TripletEmbeddingTrainer(
            anchor_input=anchor_input,
            positive_input=positive_input,
            negative_input=negative_input,
            anchor_embedding=anchor_embedding,
            positive_embedding=positive_embedding,
            negative_embedding=negative_embedding,
            margin=self.margin,
            encoder=self.encoder,
        )
        if optimizer is None:
            optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.trainer.compile(optimizer=optimizer)
        return self.trainer

    def fit(self, train_ds, validation_data=None, epochs: int = 10, callbacks=None):
        if self.trainer is None:
            self.build_trainer()
        assert self.trainer is not None
        return self.trainer.fit(train_ds, validation_data=validation_data, epochs=epochs, verbose=1, callbacks=callbacks)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError("Encoder not built or loaded")
        if len(samples.shape) == 2:
            samples = np.expand_dims(samples, axis=0)
        embeddings = self.encoder.predict(samples, verbose=0)
        return embeddings

    def save_encoder(self, path: str):
        if self.encoder is None:
            raise RuntimeError("No encoder to save")
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        self.encoder.save(str(path))
        logger.info("Embedding encoder saved to %s", path)

    def load_encoder(self, path: str):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Encoder not found: {path}")
        self.encoder = keras.models.load_model(str(path))
        self.build_trainer()
        logger.info("Embedding encoder loaded from %s", path)


if TENSORFLOW_AVAILABLE:

    class TripletEmbeddingTrainer(keras.Model):
        """Custom Keras model that optimizes triplet loss over a shared encoder."""

        def __init__(self, anchor_input, positive_input, negative_input, anchor_embedding, positive_embedding, negative_embedding, margin: float, encoder: keras.Model, **kwargs):
            super().__init__(inputs=[anchor_input, positive_input, negative_input], outputs=[anchor_embedding, positive_embedding, negative_embedding], **kwargs)
            self.margin = margin
            self.encoder = encoder
            self.loss_tracker = keras.metrics.Mean(name="loss")
            self.val_loss_tracker = keras.metrics.Mean(name="val_loss")
            self.acc_tracker = keras.metrics.Mean(name="accuracy")
            self.val_acc_tracker = keras.metrics.Mean(name="val_accuracy")
            self.ap_tracker = keras.metrics.Mean(name="ap_distance")
            self.an_tracker = keras.metrics.Mean(name="an_distance")
            self.val_ap_tracker = keras.metrics.Mean(name="val_ap_distance")
            self.val_an_tracker = keras.metrics.Mean(name="val_an_distance")

        @staticmethod
        def _triplet_metrics(anchor_embedding, positive_embedding, negative_embedding, margin: float):
            ap_distance = tf.reduce_sum(tf.square(anchor_embedding - positive_embedding), axis=1)
            an_distance = tf.reduce_sum(tf.square(anchor_embedding - negative_embedding), axis=1)
            loss = tf.maximum(ap_distance - an_distance + margin, 0.0)
            accuracy = tf.cast(an_distance > ap_distance + margin, tf.float32)
            return loss, accuracy, ap_distance, an_distance

        @property
        def metrics(self):
            return [
                self.loss_tracker,
                self.val_loss_tracker,
                self.acc_tracker,
                self.val_acc_tracker,
                self.ap_tracker,
                self.an_tracker,
                self.val_ap_tracker,
                self.val_an_tracker,
            ]

        def train_step(self, data):
            anchor, positive, negative = data

            with tf.GradientTape() as tape:
                anchor_embedding = self.encoder(anchor, training=True)
                positive_embedding = self.encoder(positive, training=True)
                negative_embedding = self.encoder(negative, training=True)
                loss_vector, accuracy_vector, ap_distance, an_distance = self._triplet_metrics(
                    anchor_embedding, positive_embedding, negative_embedding, self.margin
                )
                loss = tf.reduce_mean(loss_vector) + tf.add_n(self.losses) if self.losses else tf.reduce_mean(loss_vector)

            gradients = tape.gradient(loss, self.encoder.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, self.encoder.trainable_variables))

            self.loss_tracker.update_state(loss)
            self.acc_tracker.update_state(tf.reduce_mean(accuracy_vector))
            self.ap_tracker.update_state(tf.reduce_mean(ap_distance))
            self.an_tracker.update_state(tf.reduce_mean(an_distance))
            return {
                "loss": self.loss_tracker.result(),
                "accuracy": self.acc_tracker.result(),
                "ap_distance": self.ap_tracker.result(),
                "an_distance": self.an_tracker.result(),
            }

        def test_step(self, data):
            anchor, positive, negative = data
            anchor_embedding = self.encoder(anchor, training=False)
            positive_embedding = self.encoder(positive, training=False)
            negative_embedding = self.encoder(negative, training=False)
            loss_vector, accuracy_vector, ap_distance, an_distance = self._triplet_metrics(
                anchor_embedding, positive_embedding, negative_embedding, self.margin
            )
            loss = tf.reduce_mean(loss_vector)

            self.val_loss_tracker.update_state(loss)
            self.val_acc_tracker.update_state(tf.reduce_mean(accuracy_vector))
            self.val_ap_tracker.update_state(tf.reduce_mean(ap_distance))
            self.val_an_tracker.update_state(tf.reduce_mean(an_distance))
            return {
                "val_loss": self.val_loss_tracker.result(),
                "val_accuracy": self.val_acc_tracker.result(),
                "val_ap_distance": self.val_ap_tracker.result(),
                "val_an_distance": self.val_an_tracker.result(),
            }

else:  # pragma: no cover - only used when TensorFlow is unavailable

    class TripletEmbeddingTrainer:  # type: ignore[no-redef]
        """Fallback placeholder when TensorFlow is unavailable."""

        def __init__(self, *args, **kwargs):
            raise ImportError("TensorFlow is required but not installed")
