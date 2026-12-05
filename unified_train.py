"""Train a small joint classifier for comparison with the specialized models."""

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras
import tensorflow as tf

from dataset import load_labels, load_split, write_json
from demo_models import ROOT, sha256
from research_data import load_partition
from research_models import CANDIDATES, make_model
from train_model import augment_training


DATA = ROOT / "data/research"
JOINT = DATA / "unified_joint"


def citizen_partition(directory, split):
    labels = load_labels(directory / "labels.json")
    manifest = json.loads((directory / "manifest.json").read_text())
    x, y = load_partition(directory, split, manifest, labels)
    return x, np.asarray(labels)[y]


def words(split):
    parts = [citizen_partition(DATA / name, split)
             for name in ("vocabulary_landmarks", "citizen_landmarks")]
    return np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])


def legacy_letters(split):
    labels = load_labels(ROOT / "data/labels.json")
    x, y = load_split(ROOT / "data/recording_split", split, labels)
    tokens = np.asarray(labels)[y]
    keep = np.char.str_len(tokens) == 1
    return x[keep], tokens[keep]


def train(output, *, words_only=False):
    output.mkdir(parents=True)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(4201)
    word_x, word_y = words("train")
    letter_x, letter_y = (word_x[:0], word_y[:0]) if words_only else legacy_letters("train")
    train_tokens = np.concatenate((word_y, letter_y))
    labels = sorted(set(train_tokens))
    indices = {token: i for i, token in enumerate(labels)}
    train_y = np.asarray([indices[token] for token in train_tokens])
    val_x, val_tokens = words("val")
    val_y = np.asarray([indices[token] for token in val_tokens])
    x, y = augment_training(np.concatenate((word_x, letter_x)), train_y, 3, 4201)
    weights = len(y) / (len(labels) * np.bincount(y))
    model = make_model(len(labels), CANDIDATES["hand_lstm"])
    path = output / "joint.keras"
    history = model.fit(
        x, y, sample_weight=weights[y], validation_data=(val_x, val_y),
        batch_size=16, epochs=40, verbose=0,
        callbacks=[keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor="val_loss", patience=8)],
    )
    label_file = path.with_suffix(".labels.json")
    write_json(label_file, labels)
    epoch = int(np.argmin(history.history["val_loss"]))
    write_json(output / "selection.json", {
        "epochs": len(history.history["loss"]), "selected_epoch": epoch + 1, "seed": 4201,
        "word_validation_accuracy": history.history["val_accuracy"][epoch],
        "training_records": {"words": len(word_y), "letters": len(letter_y)},
        "parameters": model.count_params(), "model_sha256": sha256(path), "labels_sha256": sha256(label_file),
    })
    print(f"Saved {len(labels)} outputs at epoch {epoch + 1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--words-only", action="store_true", help="train the 22-word challenger without course letters")
    args = parser.parse_args()
    output = args.out or (DATA / "paused_word_challenger" if args.words_only else JOINT)
    train(output, words_only=args.words_only)
