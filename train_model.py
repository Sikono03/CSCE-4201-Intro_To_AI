"""Train a compact Keras LSTM from normalized landmark sequences."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from dataset import audit, load_labels, load_split, write_json
from landmarks import FEATURES, SEQ_LEN


def build_model(classes, units=32, dropout=0.2, learning_rate=0.001):
    model = keras.Sequential([
        keras.Input(shape=(SEQ_LEN, FEATURES)),
        keras.layers.Masking(mask_value=0.0),
        keras.layers.LSTM(units, kernel_regularizer=keras.regularizers.l2(1e-4)),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def augment_training(x, y, copies, seed):
    rng = np.random.default_rng(seed)
    sequences = [x]
    for _ in range(copies):
        batch = []
        for sample in x:
            positions = (np.arange(SEQ_LEN) - (SEQ_LEN - 1) / 2) * rng.uniform(0.92, 1.08)
            positions += (SEQ_LEN - 1) / 2 + rng.integers(-2, 3)
            indices = np.clip(positions.round().astype(int), 0, SEQ_LEN - 1)
            points = sample[indices].reshape(SEQ_LEN, -1, 3)
            present = np.any(points != 0, axis=-1, keepdims=True)
            angle = rng.uniform(-0.05, 0.05)
            rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            moved = points.copy()
            moved[..., :2] = points[..., :2] @ rotation
            moved = moved * rng.uniform(0.96, 1.04) + rng.normal(0, 0.003, moved.shape)
            batch.append(np.where(present, moved, 0).reshape(sample.shape))
        sequences.append(np.asarray(batch, dtype=np.float32))
    return np.concatenate(sequences), np.tile(y, copies + 1)


def batches(x, y, batch_size, seed=None):
    data = tf.data.Dataset.from_tensor_slices((x, y))
    if seed is not None:
        data = data.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return data.batch(batch_size).with_options(options)


def train(args):
    if min(args.epochs, args.batch_size, args.units) < 1 or args.augment < 0:
        raise ValueError("Epochs, batch size and units must be positive. Augmentation copies must be nonnegative.")
    started = time.perf_counter()
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    labels = load_labels(args.labels)
    directory = Path(args.data)
    report = audit(directory, labels)
    x, y = load_split(directory, "train", labels)
    train_x, train_y = augment_training(x, y, args.augment, args.seed)
    val = None
    callbacks = []
    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    result_dir = Path(args.results)
    result_dir.mkdir(parents=True, exist_ok=True)
    if "val" in report["splits"]:
        val_x, val_y = load_split(directory, "val", labels)
        val = batches(val_x, val_y, args.batch_size)
        callbacks = [
            keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10),
        ]
    else:
        print("No independent validation split. Using the configured fixed epoch budget.", flush=True)
    model = build_model(len(labels), args.units, args.dropout, args.learning_rate)
    print(f"Training on {len(x)} original recordings and {len(train_x) - len(x)} training-only variants.")
    model.summary()
    history = model.fit(batches(train_x, train_y, args.batch_size, args.seed),
                        validation_data=val, callbacks=callbacks, epochs=args.epochs, verbose=2)
    if val is None:
        model.save(model_path)
    values = {key: [float(value) for value in series] for key, series in history.history.items()}
    write_json(result_dir / "history.json", values)
    write_json(result_dir / "training.json", {
        **vars(args), "classes": labels, "parameters": model.count_params(),
        "selection": "minimum_validation_loss" if val is not None else "fixed_final_epoch",
        "saved_epoch": int(np.argmin(values["val_loss"])) + 1 if val is not None else len(values["loss"]),
        "original_train_samples": len(x), "augmented_train_samples": len(train_x) - len(x),
        "elapsed_seconds": time.perf_counter() - started, "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
        "recording_manifest_sha256": hashlib.sha256((directory / "recordings.json").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    })
    write_json(model_path.with_suffix(".labels.json"), labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/recording_split")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--model", default="model.keras")
    parser.add_argument("--results", default="results")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--units", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--augment", type=int, default=8)
    parser.add_argument("--seed", type=int, default=4201)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
