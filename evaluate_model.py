"""Evaluate the frozen LSTM and a training-only nearest-centroid baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from dataset import audit, load_labels, load_split, write_json
from predict import Predictor


def centroid_predictions(train_x, train_y, test_x, class_count):
    train_vectors = train_x.mean(axis=1)
    centroids = np.stack([train_vectors[train_y == i].mean(axis=0) for i in range(class_count)])
    distance = np.sum((test_x.mean(axis=1)[:, None] - centroids[None]) ** 2, axis=-1)
    return distance.argmin(axis=1)


def score(truth, prediction, labels):
    indices = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=indices, zero_division=0)
    observed = support > 0
    return {
        "samples": len(truth), "correct": int(np.count_nonzero(truth == prediction)),
        "accuracy": accuracy_score(truth, prediction),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "supported_classes_macro_f1": float(f1[observed].mean()),
        "label_order": labels, "confusion_matrix": confusion_matrix(truth, prediction, labels=indices).tolist(),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(labels)
        },
    }


def save_figures(results, history, metrics, train_y, test_y, labels):
    for key in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        epochs = np.arange(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="Training")
        validation = history.get(f"val_{key}")
        if validation:
            ax.plot(epochs, validation, label="Validation")
        subtitle = "" if validation else "\nNo independent validation recordings"
        ax.set(title=f"LSTM {key} by epoch{subtitle}", xlabel="Epoch", ylabel=key.capitalize())
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(results / f"training_{key}.png", dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    matrix = np.asarray(metrics["confusion_matrix"])
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
           yticklabels=labels, xlabel="Predicted", ylabel="Actual",
           title=f"LSTM confusion matrix ({len(test_y)} held-out recordings)")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.savefig(results / "confusion_matrix.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    indices = np.arange(len(labels))
    for offset, key in zip((-0.25, 0, 0.25), ("precision", "recall", "f1")):
        ax.bar(indices + offset, [metrics["per_class"][label][key] for label in labels],
               0.24, label=key.upper() if key == "f1" else key.capitalize())
    missing = [label for label in labels if metrics["per_class"][label]["support"] == 0]
    subtitle = f"\nZero test support: {', '.join(missing)}" if missing else ""
    ax.set(xticks=indices, ylim=(0, 1.1), title=f"Per-class performance{subtitle}")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    fig.savefig(results / "per_class.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(indices - 0.19, np.bincount(train_y, minlength=len(labels)), 0.38, label="Train")
    ax.bar(indices + 0.19, np.bincount(test_y, minlength=len(labels)), 0.38, label="Test")
    ax.set(xticks=indices, ylabel="Original recordings", title="Class distribution")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.margins(y=0.22)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.legend()
    fig.savefig(results / "class_distribution.png", dpi=170)
    plt.close(fig)


def evaluate(args):
    results = Path(args.results)
    directory = Path(args.data)
    labels = load_labels(args.labels)
    protocol = audit(directory, labels)
    training = json.loads((results / "training.json").read_text())
    for path, field in ((Path(args.model), "model_sha256"),
                        (directory / "recordings.json", "recording_manifest_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != training[field]:
            raise ValueError(f"{path} does not match the recorded training run")
    train_x, train_y = load_split(directory, "train", labels)
    x, y = load_split(directory, "test", labels)
    scores = Predictor.load(args.model, args.labels).probabilities(x)
    predicted = scores.argmax(axis=1)
    baseline = centroid_predictions(train_x, train_y, x, len(labels))
    metrics = score(y, predicted, labels)
    confidence = scores.max(axis=1)
    accepted = confidence >= args.threshold
    metrics["confidence"] = {
        "threshold": args.threshold, "accepted": int(accepted.sum()), "coverage": float(accepted.mean()),
        "accepted_accuracy": float((y[accepted] == predicted[accepted]).mean()) if accepted.any() else None,
    }
    comparison = {
        "protocol": "whole recording holdout; signer and background identities unavailable",
        "macro_policy": "primary average includes all configured classes; absent classes scored using zero_division=0",
        "missing_test_classes": protocol["splits"]["test"]["missing_classes"],
        "lstm": metrics, "nearest_centroid": score(y, baseline, labels),
    }
    write_json(results / "metrics.json", comparison)
    recordings = json.loads((directory / "recordings.json").read_text())["splits"]["test"]
    fields = ["recording", "actual", "lstm", "centroid", "confidence", "correct", "hand_frames"]
    rows = []
    for i, row in enumerate(recordings):
        rows.append(dict(zip(fields, (row["recording"], labels[y[i]], labels[predicted[i]],
                                      labels[baseline[i]], float(confidence[i]), bool(y[i] == predicted[i]),
                                      int(np.any(x[i, :, 99:], axis=1).sum())))))
    for name, records in (("predictions", rows), ("misclassifications", [r for r in rows if not r["correct"]])):
        with (results / f"{name}.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    save_figures(results, json.loads((results / "history.json").read_text()), metrics, train_y, y, labels)
    print(f"LSTM {metrics['correct']}/{metrics['samples']} accuracy {metrics['accuracy']:.4f}, "
          f"macro F1 {metrics['macro_f1']:.4f}")
    print(f"Nearest centroid accuracy {comparison['nearest_centroid']['accuracy']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/recording_split")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--model", default="model.keras")
    parser.add_argument("--results", default="results")
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    evaluate(args)


if __name__ == "__main__":
    main()
