"""Compare models on validation, then evaluate the frozen winner on test."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from dataset import load_labels, write_json
from evaluate_model import centroid_predictions, save_figures, score
from predict import Predictor
from research_data import aggregate, load_partition, validate_groups
from research_models import CANDIDATES, make_model
from train_model import augment_training, batches


SEED = 4201


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tune(data, run, epochs):
    if run.exists():
        raise FileExistsError(f"Use a new run directory: {run}")
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    labels = load_labels(data / "labels.json")
    manifest = read_json(data / "manifest.json")
    validate_groups(manifest["splits"])
    train_x, train_y = load_partition(data, "train", manifest, labels)
    val_x, val_y = load_partition(data, "val", manifest, labels)
    run.mkdir(parents=True)
    results = []
    validation = batches(val_x, val_y, 8)
    for name, candidate in CANDIDATES.items():
        keras.utils.set_random_seed(SEED)
        start = time.perf_counter()
        model = make_model(len(labels), candidate)
        path = run / f"{name}.keras"
        x, y = augment_training(train_x, train_y, candidate.variants, SEED)
        callbacks = [
            keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5, factor=0.5),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=12),
        ]
        history = model.fit(batches(x, y, 8, SEED), validation_data=validation,
                            epochs=epochs, callbacks=callbacks, verbose=0).history
        write_json(run / f"{name}_history.json", history)
        write_json(path.with_suffix(".labels.json"), labels)
        probabilities = Predictor.load(path, data / "labels.json").probabilities(val_x)
        metrics = score(val_y, probabilities.argmax(axis=1), labels)
        row = {"name": name, **asdict(candidate), "parameters": model.count_params(),
               "epochs": len(history["loss"]), "checkpoint_epoch": int(np.argmin(history["val_loss"]) + 1),
               "val_loss": min(history["val_loss"]), "val_accuracy": metrics["accuracy"],
               "val_macro_f1": metrics["macro_f1"], "seconds": time.perf_counter() - start}
        results.append(row)
        print(json.dumps(row), flush=True)
    winner = max(results, key=lambda row: (row["val_macro_f1"], row["val_accuracy"], -row["val_loss"]))
    path = run / f"{winner['name']}.keras"
    selection = {"winner": winner["name"], "selection_rule": "Validation macro F1, accuracy, then loss",
                 "checkpoint_rule": "Minimum validation loss per candidate",
                 "seed": SEED, "epoch_budget": epochs, "batch_size": 8, "learning_rate": 0.001,
                 "python": platform.python_version(), "tensorflow": tf.__version__,
                 "keras": keras.__version__, "gpu": bool(tf.config.list_physical_devices("GPU")),
                 "comparison": results, "model_sha256": sha(path), "labels_sha256": sha(data / "labels.json"),
                 "manifest_sha256": sha(data / "manifest.json")}
    write_json(run / "selection.json", selection)
    print("Frozen validation winner:", winner["name"], flush=True)


def original_baseline(test_x, test_y, labels):
    original = Predictor.load("model.keras", "data/labels.json")
    values = original.probabilities(test_x)
    projected = values[:, [original.labels.index(label) for label in labels]]
    metrics = score(test_y, projected.argmax(axis=1), labels)
    unrestricted = [original.labels[index] for index in values.argmax(axis=1)]
    truth = [labels[index] for index in test_y]
    metrics["unrestricted_correct"] = sum(ref == guess for ref, guess in zip(truth, unrestricted))
    return metrics


def signer_bootstrap(correct, baseline_correct, signers, seed=SEED):
    """Percentile intervals with whole test signers as the resampling unit."""
    groups = np.unique(signers, return_inverse=True)[1]
    counts = np.bincount(groups)
    successes = np.bincount(groups, weights=correct)
    differences = np.bincount(groups, weights=correct.astype(int) - baseline_correct.astype(int))
    draws = np.random.default_rng(seed).integers(0, len(counts), size=(2000, len(counts)))
    denominators = counts[draws].sum(axis=1)
    return {
        "replicates": len(draws), "signers": len(counts),
        "accuracy_interval_95": np.percentile(successes[draws].sum(axis=1) / denominators, [2.5, 97.5]).tolist(),
        "accuracy_difference_vs_centroid_interval_95": np.percentile(
            differences[draws].sum(axis=1) / denominators, [2.5, 97.5]
        ).tolist(),
    }


def compare_confusion(report, labels, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 4.5), layout="constrained")
    maximum = max(1, *(np.max(stats["confusion_matrix"]) for _, stats in panels))
    for ax, (name, stats) in zip(axes, panels):
        matrix = np.array(stats["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row, column in zip(*np.nonzero(matrix)):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center",
                    color="white" if matrix[row, column] > maximum / 2 else "black")
        ax.set(title=name, xlabel="Predicted", xticks=range(len(labels)), yticks=range(len(labels)),
               yticklabels=labels)
        ax.set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_ylabel("Actual")
    fig.suptitle("Confusion matrices on the same held-out recordings")
    fig.savefig(report / "confusion_comparison.png", dpi=160)
    plt.close(fig)


def evaluate(data, run, report):
    if report.exists():
        raise FileExistsError(f"Report already exists: {report}")
    selection = read_json(run / "selection.json")
    winner = selection["winner"]
    model_path = run / f"{winner}.keras"
    for path, key in ((model_path, "model_sha256"), (data / "manifest.json", "manifest_sha256"),
                      (data / "labels.json", "labels_sha256")):
        if sha(path) != selection[key]:
            raise ValueError(f"Frozen experiment hash mismatch for {path}")
    manifest = read_json(data / "manifest.json")
    validate_groups(manifest["splits"])
    labels = load_labels(data / "labels.json")
    train_x, train_y = load_partition(data, "train", manifest, labels)
    test_x, test_y = load_partition(data, "test", manifest, labels)
    predictor = Predictor.load(model_path, data / "labels.json")
    probabilities = predictor.probabilities(test_x)
    prediction = probabilities.argmax(axis=1)
    baseline = centroid_predictions(train_x, train_y, test_x, len(labels))
    metrics = score(test_y, prediction, labels)
    confident = probabilities.max(axis=1) >= 0.65
    metrics["threshold_0.65"] = {"accepted": int(confident.sum()),
                                "correct": int(np.count_nonzero(confident & (prediction == test_y)))}
    excluded_test = sum(row["split"] == "test" for row in manifest.get("exclusions", []))
    metrics["accuracy_counting_extraction_failures_as_incorrect"] = (
        metrics["correct"] / (len(test_y) + excluded_test)
    )
    hand_frames = np.any(test_x[:, :, 99:] != 0., axis=2).sum(axis=1)
    correct = prediction == test_y
    metrics["signer_bootstrap"] = signer_bootstrap(
        correct, baseline == test_y, [row["signer"] for row in manifest["splits"]["test"]]
    )
    metrics["mean_hand_frames_by_correctness"] = {
        name: float(hand_frames[mask].mean()) if mask.any() else None
        for name, mask in (("correct", correct), ("incorrect", ~correct))
    }
    report.mkdir(parents=True)
    centroid_metrics = score(test_y, baseline, labels)
    old_labels = load_labels(Path("data/labels.json"))
    original_metrics = original_baseline(test_x, test_y, labels) if set(labels) <= set(old_labels) else None
    write_json(report / "dataset.json", aggregate(manifest))
    # Only aggregates go in the report. Clip and participant identifiers remain local.
    comparison = {
        "winner": winner, "selected": metrics, "nearest_centroid": centroid_metrics,
    }
    if original_metrics is not None:
        comparison["original_projected_to_benchmark_classes"] = original_metrics
    write_json(report / "metrics.json", comparison)
    write_json(report / "validation.json", {
        key: value for key, value in selection.items() if not key.endswith("_sha256")
    })
    history = read_json(run / f"{winner}_history.json")
    write_json(report / "selected_history.json", history)
    save_figures(report, history, metrics, train_y, test_y, labels)
    panels = [("Validation winner", metrics), ("Nearest centroid", centroid_metrics)]
    if original_metrics is not None:
        panels.append(("Original model, restricted labels", original_metrics))
    compare_confusion(report, labels, panels)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    names = [row["name"] for row in selection["comparison"]]
    ax.barh(names, [row["val_macro_f1"] for row in selection["comparison"]], color="#366b88")
    ax.set(xlim=(0, 1), xlabel="Macro F1", title="Model selection on the validation split")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(report / "validation_comparison.png", dpi=160)
    plt.close(fig)
    print(f"{winner}: {metrics['correct']}/{metrics['samples']} test, macro F1 {metrics['macro_f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "evaluate"))
    parser.add_argument("--data", type=Path, default=Path("data/research/citizen_landmarks"))
    parser.add_argument("--run", type=Path, default=Path("data/research/citizen_run"))
    parser.add_argument("--report", type=Path, default=Path("results/citizen"))
    parser.add_argument("--epochs", type=int, default=75)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.action == "tune":
        tune(args.data, args.run, args.epochs)
    else:
        evaluate(args.data, args.run, args.report)


if __name__ == "__main__":
    main()
