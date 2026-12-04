"""Lightweight temporal models that retain the webcam's 30 × 225 input."""

from dataclasses import dataclass

from tensorflow import keras
from tensorflow.keras import ops

from landmarks import FEATURES, SEQ_LEN


@dataclass(frozen=True)
class Candidate:
    units: int
    dropout: float
    hand_motion: bool
    bidirectional: bool
    variants: int


CANDIDATES = {
    "body_lstm": Candidate(32, 0.25, False, False, 0),
    "hand_lstm": Candidate(40, 0.30, True, False, 3),
    "hand_bilstm": Candidate(32, 0.35, True, True, 3),
    "hand_bilstm_no_augment": Candidate(32, 0.35, True, True, 0),
}
BODY_POINTS = (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24)


def hand_motion_features(sequence):
    """Combine body-relative position, palm-scale hand shape, and wrist motion."""
    points = ops.reshape(sequence, (-1, SEQ_LEN, 75, 3))
    body = ops.take(points, list(BODY_POINTS), axis=2)
    features = [ops.reshape(ops.clip(body, -6., 6.), (-1, SEQ_LEN, len(BODY_POINTS) * 3))]
    for start in (33, 54):
        hand = points[:, :, start:start + 21, :]
        seen = ops.any(hand != 0, axis=(2, 3), keepdims=True)
        wrist = hand[:, :, :1, :]
        palm = hand[:, :, 9:10, :] - wrist
        scale = ops.sqrt(ops.sum(ops.square(palm), axis=-1, keepdims=True))
        local = ops.where(seen, (hand - wrist) / ops.maximum(scale, 0.03), 0.)
        delta = wrist[:, 1:] - wrist[:, :-1]
        delta = ops.where(ops.logical_and(seen[:, 1:], seen[:, :-1]), delta, 0.)
        velocity = ops.concatenate((ops.zeros_like(wrist[:, :1]), delta), axis=1)
        features.extend([
            ops.reshape(ops.clip(local, -5., 5.), (-1, SEQ_LEN, 63)),
            ops.reshape(ops.clip(wrist, -6., 6.), (-1, SEQ_LEN, 3)),
            ops.reshape(ops.clip(velocity, -2., 2.), (-1, SEQ_LEN, 3)),
            ops.reshape(ops.cast(seen, "float32"), (-1, SEQ_LEN, 1)),
        ])
    return ops.concatenate(features, axis=-1)


def make_model(classes, candidate):
    inputs = keras.Input(shape=(SEQ_LEN, FEATURES))
    features = hand_motion_features(inputs) if candidate.hand_motion else inputs
    x = keras.layers.Masking(mask_value=0.)(features)
    x = keras.layers.Dense(48, activation="tanh")(x)
    x = keras.layers.SpatialDropout1D(candidate.dropout / 2)(x)
    recurrence = keras.layers.LSTM(candidate.units, return_sequences=True,
                                   kernel_regularizer=keras.regularizers.l2(1e-4))
    if candidate.bidirectional:
        recurrence = keras.layers.Bidirectional(recurrence)
    x = recurrence(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dropout(candidate.dropout)(x)
    outputs = keras.layers.Dense(classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001, clipnorm=1.0),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
