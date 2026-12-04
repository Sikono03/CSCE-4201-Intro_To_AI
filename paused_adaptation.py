"""Train a cross-source word model while leaving earlier checkpoints untouched."""

import argparse
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tensorflow import keras
import tensorflow as tf

from dataset import write_json
from demo_models import sha256
from landmarks import resample
from paused_benchmark import PROFILE, recording_frames, score_recordings, selection_score, spans_for
from paused_data import DATA, DEVELOPMENT, FRESH, read_cache
from paused_recognition import (
    ADAPT, REJECT, AdaptedRecognition, PausedStream, load_adaptation, load_letters, normalize_pose_z, open_paused,
)
from predict import Predictor
from popsign_holdout import signer_key
from research_models import CANDIDATES, make_model
from train_model import augment_training
from unified_recognition import letter
from unified_train import citizen_partition, words


TRAIN = DATA / "paused_adapt_train.npz"
VALIDATION = DATA / "paused_adapt_val.npz"
TEST = DATA / "paused_adapt_test.npz"
REPORT = Path("results/paused/adaptation.json")


def prepared(records, segmentation):
    tracks, labels = [], []
    for row in records:
        event = max(spans_for(row, segmentation), key=lambda item: item.active_frames, default=None)
        if event is not None and np.any(event.frames[:, 99:]):
            tracks.append(resample(event.frames))
            labels.append(row.label)
    return np.stack(tracks), np.array(labels)


def check_independence(groups):
    for i, rows in enumerate(groups):
        ids = {signer_key(row.signer) for row in rows}
        digests = {row.digest for row in rows}
        for other in groups[:i]:
            if any(signer_key(row.signer) in ids or row.digest in digests for row in other):
                raise ValueError("PopSign partitions overlap by signer or recording hash")


def recording_identities(path):
    """Read exclusion keys without loading held-out landmarks or class labels."""
    with np.load(path, allow_pickle=False) as cache:
        return [SimpleNamespace(signer=str(signer), digest=str(digest))
                for signer, digest in zip(cache["signers"], cache["digests"], strict=True)]


def unsupported_breakdown(records, decoded, labels):
    report = {}
    for row, prediction in zip(records, decoded, strict=True):
        if row.label not in labels:
            counts = report.setdefault(row.label, {"recordings": 0, "rejected": 0})
            counts["recordings"] += 1
            counts["rejected"] += int(not prediction)
    return report


def fit(train_rows, val_rows, directory, segmentation):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(4201)
    x, y = words("train")
    unknown, _ = citizen_partition(DATA / "vocabulary_other_landmarks", "train")
    extra, targets = prepared(train_rows, segmentation)
    val_native, val_native_y = words("val")
    val_external, val_external_y = prepared(val_rows, segmentation)
    known = set(y)
    labels = sorted(known | {REJECT})
    index = {token: i for i, token in enumerate(labels)}
    def map_ids(values):
        return np.array([index[token if token in known else REJECT] for token in values])

    combined = np.concatenate((x, unknown, extra))
    targets = map_ids([*y, *([REJECT] * len(unknown)), *targets])
    augmented, augmented_y = augment_training(combined, targets, 3, 4201)
    valid = np.concatenate((val_native, val_external))
    valid_y = map_ids([*val_native_y, *val_external_y])
    # Equal total training weight for both capture domains, then temper class imbalance.
    batches = len(augmented) // len(combined)
    domain = np.tile([1.] * (len(x) + len(unknown)) + [(len(x) + len(unknown)) / len(extra)] * len(extra), batches)
    weights = domain / np.sqrt(np.bincount(augmented_y)[augmented_y])
    weights /= weights.mean()
    validation_weights = np.array([1.] * len(val_native) + [len(val_native) / len(val_external)] * len(val_external))
    analysis = {}
    for depth in ("xyz", "xy"):
        keras.utils.set_random_seed(4201)
        model = make_model(len(labels), CANDIDATES["hand_lstm"])
        path = directory / f"{depth}.keras"
        projection = normalize_pose_z if depth == "xy" else (lambda value: value)
        history = model.fit(
            projection(augmented), augmented_y, sample_weight=weights, batch_size=16, epochs=38, verbose=0,
            validation_data=(projection(valid), valid_y, validation_weights),
            callbacks=[keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
                       keras.callbacks.EarlyStopping(monitor="val_loss", patience=7)],
        ).history
        write_json(path.with_suffix(".labels.json"), labels)
        epoch = int(np.argmin(history["val_loss"]))
        analysis[depth] = {"epochs": len(history["loss"]), "epoch": epoch + 1, "validation_loss": history["val_loss"][epoch],
                           "weights_sha256": sha256(path), "labels_sha256": sha256(path.with_suffix(".labels.json")),
                           "parameters": model.count_params()}
        print(depth, analysis[depth], flush=True)
    counts = {"citizen_known_train": len(x), "citizen_unknown_train": len(unknown),
              "popsign_train_usable": len(extra), "citizen_known_validation": len(val_native),
              "popsign_validation_usable": len(val_external)}
    return analysis, counts


def predictions(decoder, segmentation, records):
    result = []
    for row in records:
        stream = PausedStream(decoder, **segmentation)
        result.append([token for frame in recording_frames(row) if (token := stream.update(frame))])
    return result


def select(records, native, segmentation, directory, training):
    """Choose on native and external validation before loading the new test."""
    previous, settings = open_paused()
    labels = set(token for token in previous.labels if not letter(token))
    old_native = score_recordings(native, predictions(previous, settings, native), labels)
    old_external = score_recordings(records, predictions(previous, settings, records), labels)
    letters = load_letters()
    pool = []
    for depth in training:
        checkpoint = directory / f"{depth}.keras"
        model = Predictor.load(checkpoint, checkpoint.with_suffix(".labels.json"))
        clips_by_split = [[spans_for(row, segmentation) for row in items] for items in (native, records)]
        # Evaluate each checkpoint once per event. Vary only the final acceptance threshold.
        features = []
        for cases in clips_by_split:
            flat = [resample(span.frames) for spans in cases for span in spans if np.any(span.frames[:, 99:])]
            matrices = np.stack(flat)
            source = normalize_pose_z(matrices) if depth == "xy" else matrices
            probabilities = model.probabilities(source)
            indices = probabilities.argmax(axis=1)
            proposals = iter(zip(np.asarray(model.labels)[indices], probabilities.max(axis=1)))
            rows = []
            for spans in cases:
                segments = []
                for span in spans:
                    if np.any(span.frames[:, 99:]):
                        label, confidence = next(proposals)
                        segments.append((label, confidence, resample(span.frames)))
                rows.append(segments)
            features.append(rows)
        decoder = AdaptedRecognition(model, letters, depth, .5)
        events = [[[(token, score, decoder.letter_candidate(span)) for token, score, span in pieces]
                   for pieces in rows] for rows in features]
        for cutoff, letter_first in product((.50, .65, .75, .85, .92), (False, True)):
            scores = []
            for cohort, windows in zip((native, records), events):
                output = []
                for row in windows:
                    tokens = []
                    for token, confidence, candidate in row:
                        if letter_first and candidate:
                            tokens.append(candidate.sign)
                        elif token != REJECT and confidence >= cutoff:
                            tokens.append(str(token))
                        elif token != REJECT and candidate:
                            tokens.append(candidate.sign)
                    output.append(tokens)
                scores.append(score_recordings(cohort, output, labels))
            score = (selection_score(scores[0]) + selection_score(scores[1])) / 2
            pool.append({"depth": depth, "cutoff": cutoff, "letter_first": letter_first,
                         "native": scores[0], "external": scores[1], "score": score})
    # One native validation signer may contribute several clips, so allow at most four clip-level losses.
    eligible = [row for row in pool if row["native"]["known_exact"] >= old_native["known_exact"] - 4
                and row["external"]["unknown_rejected"] >= old_external["unknown_rejected"]]
    chosen = max(eligible or pool, key=lambda row: (row["score"], row["letter_first"]))
    deploy = bool(eligible and chosen["score"] > (selection_score(old_native) + selection_score(old_external)) / 2)
    return {"chosen": chosen, "deploy": deploy, "old_native": old_native, "old_external": old_external,
            "candidates": pool, "segmentation": segmentation, "training": training}


def research(action, directory, output):
    original_test = recording_identities(FRESH)
    train_rows, val_rows = read_cache(TRAIN), read_cache(VALIDATION)
    check_independence([train_rows, val_rows, original_test])
    if action == "train":
        directory.mkdir(parents=True)
        native = read_cache(DEVELOPMENT)
        profile = json.loads(PROFILE.read_text())
        segmentation = profile["architectures"][profile["selected"]]["segmentation"]
        training, counts = fit(train_rows, val_rows, directory, segmentation)
        results = select(val_rows, native, segmentation, directory, training)
        write_json(directory / "profile.json", {**results, "training_counts": counts,
                                                "legacy_letters_sha256": load_letters().digest,
                                                "pop_train_sha256": sha256(TRAIN), "pop_val_sha256": sha256(VALIDATION),
                                                "original_test_sha256": sha256(FRESH)})
        print("Frozen domain selection:", results["chosen"]["depth"], results["chosen"]["cutoff"], results["deploy"])
    else:
        if output.exists():
            raise FileExistsError("Use a fresh adaptation report path")
        test_rows = read_cache(TEST)
        check_independence([train_rows, val_rows, original_test, test_rows])
        metadata = json.loads((directory / "profile.json").read_text())
        if (metadata["pop_train_sha256"] != sha256(TRAIN) or metadata["pop_val_sha256"] != sha256(VALIDATION)
                or metadata["original_test_sha256"] != sha256(FRESH)):
            raise ValueError("The adaptation corpora no longer match the freeze")
        old, old_settings = open_paused()
        new, new_settings = load_adaptation(directory)
        labels = {token for token in old.labels if not letter(token)}
        report = {"signers": len({row.signer for row in test_rows}), "clips": len(test_rows),
                  "training_clips": len(train_rows), "validation_clips": len(val_rows),
                  "training_signers": len({signer_key(row.signer) for row in train_rows}),
                  "validation_signers": len({signer_key(row.signer) for row in val_rows}), "validation": metadata}
        for name, decoder, settings in (("domain_adapted", new, new_settings), ("pause_first", old, old_settings)):
            decoded = predictions(decoder, settings, test_rows)
            report[name] = score_recordings(test_rows, decoded, labels, details=True)
            report[name]["unsupported_breakdown"] = unsupported_breakdown(test_rows, decoded, labels)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
        for name in ("domain_adapted", "pause_first"):
            print(name, {k: v for k, v in report[name].items() if k not in {"sequence_attempts", "per_class"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--run", type=Path, default=ADAPT)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    research(args.action, args.run, args.out)
