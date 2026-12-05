"""Fit and audit targeted hand-shape and motion models with a frozen test protocol."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from alphabet_data import DIRECTORY as PHOTOS
from asllvd_subset import DIRECTORY as STUDIO
from dataset import write_json
from demo_models import sha256
from focus_word_data import DIRECTORY as POPSIGN
from paused_adaptation import TRAIN, VALIDATION, predictions
from paused_benchmark import spans_for
from paused_data import DATA, DEVELOPMENT, Recording, read_cache
from paused_recognition import ADAPT, REJECT, load_adaptation
from popsign_holdout import signer_key
from precision_recognition import (
    DIRECTORY, FOCUS, LinearScores, PrecisionRecognition, hand_geometry, load_precision,
    motion_geometry, proposal, route,
)
from unified_recognition import letter
from unified_train import words


REPORT = Path("results/precision/benchmark.json")
PRONOUN = DATA / "asllvd_pronoun"


def read_photos(split):
    with np.load(PHOTOS / f"{split}.npz", allow_pickle=False) as archive:
        return tuple(archive[key] for key in ("hands", "labels", "signers", "digests"))


def check_groups(groups, normalize=lambda value: value):
    digests, signers = set(), set()
    for names, hashes in groups:
        group = {normalize(name) for name in names}
        if signers & group or digests.intersection(hashes):
            raise ValueError("Signer or content hash overlap between corpus partitions")
        signers.update(group)
        digests.update(hashes)


def fit_linear(data, labels, depth, strength):
    scaler = StandardScaler().fit(data)
    clf = LogisticRegression(C=strength, class_weight="balanced", max_iter=600, random_state=4201)
    clf.fit(scaler.transform(data), labels)
    return {"center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "weights": clf.coef_.tolist(),
            "bias": clf.intercept_.tolist(), "labels": clf.classes_.tolist(), "depth": depth, "C": strength}


def photo_predictions(model, hands):
    observed = np.any(hands, axis=(1, 2))
    decisions = np.full(len(hands), "", dtype="<U1")
    if observed.any():
        decisions[observed] = np.asarray(model.labels)[model.probabilities(
            hand_geometry(hands[observed], model.depth)).argmax(axis=1)]
    return decisions


def fit_alphabet(training_videos=False):
    train_hands, train_y, train_names, train_hashes = read_photos("train")
    val_hands, val_y, val_names, val_hashes = read_photos("val")
    check_groups([(train_names, train_hashes), (val_names, val_hashes)])
    seen = np.any(train_hands, axis=(1, 2))
    hands, labels = train_hands[seen], train_y[seen]
    video_count = frame_count = 0
    if training_videos:
        with np.load(PHOTOS / "training_videos.npz", allow_pickle=False) as video:
            hands = np.concatenate((hands, video["hands"]))
            labels = np.concatenate((labels, video["labels"]))
            video_count, frame_count = len(video["video_hashes"]), len(video["labels"])
    # The camera normalizes x and y by separate image dimensions.
    augmented = np.concatenate([hands * [aspect, 1., 1.] for aspect in (.85, 1., 1.18)])
    labels = np.tile(labels, 3)
    candidates = []
    for depth, strength in product((False, True), (.12, .6, 2.0)):
        params = fit_linear(hand_geometry(augmented, depth), labels, depth, strength)
        matches = photo_predictions(LinearScores(params), val_hands) == val_y
        candidates.append((int(matches.sum()), params))
    best_count, params = max(candidates, key=lambda item: item[0])
    info = {"train_photos": len(train_y), "detected_train": int(seen.sum()), "validation_photos": len(val_y),
            "video_training_clips": video_count, "video_training_frames": frame_count,
            "validation_correct": best_count, "validation_candidates": [
                {"depth": config["depth"], "C": config["C"], "correct": correct} for correct, config in candidates]}
    print("Alphabet training", info, flush=True)
    return params, info


def samples(records, segmentation):
    for recording in records:
        span = max(spans_for(recording, segmentation), key=lambda view: view.active_frames, default=None)
        if span is not None:
            yield span.frames, recording.label


def fit_motion(extra_train, training_validation, segmentation):
    old_x, old_y = words("train")
    train = [*zip(old_x, old_y, strict=True), *samples(read_cache(TRAIN), segmentation),
             *samples(extra_train, segmentation)]
    development = list(samples(training_validation, segmentation))
    candidates = []
    for depth in (False, True):
        def features(data):
            return [(feature, label if label in FOCUS else REJECT) for frames, label in data
                    if (feature := motion_geometry(frames, depth)) is not None]
        x, y = zip(*features(train), strict=True)
        val_x, val_y = zip(*features(development), strict=True)
        for strength in (.07, .25, 1.):
            params = fit_linear(np.stack(x), y, depth, strength)
            model = LinearScores(params)
            estimate = np.asarray(model.labels)[model.probabilities(np.stack(val_x)).argmax(axis=1)]
            score = float(np.mean([np.mean(estimate[np.array(val_y) == t] == t) for t in sorted(set(val_y))]))
            candidates.append((score, params))
    rate, params = max(candidates, key=lambda item: item[0])
    info = {"training_recordings": len(y), "training_class_counts": dict(Counter(y)),
            "validation_recordings": len(val_y), "balanced_validation_accuracy": rate,
            "validation_candidates": [{"depth": p["depth"], "C": p["C"], "accuracy": a} for a, p in candidates]}
    print("Motion training", info, flush=True)
    return params, info


def routing_data(base, decoder, segments, rows):
    legacy = predictions(base, segments, rows)
    evidence = [[decoder.evidence(span.frames) for span in spans_for(row, segments)] for row in rows]
    return [(row.label, old, features) for row, old, features in zip(rows, legacy, evidence, strict=True)]


def categories(latest, vocabulary):
    return ("focus" if latest in FOCUS else "letter" if letter(latest) and latest not in "JZ"
            else "word" if latest in vocabulary else "unknown")


def summarize(references, decoded, vocabulary):
    overall, by_label = defaultdict(Counter), defaultdict(Counter)
    for reference, actual in zip(references, decoded, strict=True):
        kind = categories(reference, vocabulary)
        ok = actual == ([reference] if kind != "unknown" else [])
        overall[kind].update({"total": 1, "correct": int(ok)})
        by_label[reference].update({"total": 1, "correct": int(ok)})
        by_label[reference][" ".join(actual) if actual else "<missed>"] += 1
    return {"categories": dict(overall), "per_class": dict(by_label)}


def tune(base, segments, validations, alphabet, motion):
    decoder = PrecisionRecognition(base, motion, alphabet, {})
    vocabulary = set(base.model.labels) - {REJECT}
    signals = {name: routing_data(base, decoder, segments, cohort) for name, cohort in validations.items()}
    base_counts = {name: summarize([x[0] for x in values], [x[1] for x in values], vocabulary)["categories"]
                   for name, values in signals.items()}
    totals = defaultdict(Counter)
    for cohort in base_counts.values():
        for key, counts in cohort.items():
            totals[key].update(counts)
    tuning_rows = [(categories(expected, vocabulary), expected, clips)
                   for values in signals.values() for expected, _, clips in values]
    selected, statistics = None, None
    for a, wrist, shape, face, lock, f, rescue, focus_lock in product(
            (.48, .63, .78), (.13, .24), (.08, .15, .34), (.67, .89, 1.10), (.9, 1.01),
            (.42, .57, .74, 1.01), (.75, .89, 1.01), (.62, .80, .94)):
        settings = {"letter_cutoff": a, "letter_gap": .12, "wrist_limit": wrist, "shape_limit": shape,
                    "height_limit": face, "word_lock": lock, "focus_cutoff": f, "focus_rescue": rescue,
                    "focus_lock": focus_lock}
        counts = Counter()
        for kind, expected, clips in tuning_rows:
            decoded = [decision.sign for clip in clips if (decision := route(*clip, settings)).sign]
            if decoded == ([expected] if kind != "unknown" else []):
                counts[kind] += 1
        if counts["word"] < totals["word"]["correct"] or counts["unknown"] < totals["unknown"]["correct"] - 1:
            continue
        focus_gain = counts["focus"] - totals["focus"]["correct"]
        letter_gain = counts["letter"] - totals["letter"]["correct"]
        if focus_gain < 0 or letter_gain < 1:
            continue
        score = (focus_gain / max(1, totals["focus"]["total"]) + letter_gain / max(1, totals["letter"]["total"]),
                 counts["word"], counts["unknown"], a)
        if statistics is None or score > statistics:
            selected, statistics = settings, score
    if selected is None:
        return None
    chosen = {}
    for name, values in signals.items():
        decoded = [[decision.sign for clip in clips if (decision := route(*clip, selected)).sign]
                   for _, _, clips in values]
        chosen[name] = summarize([x[0] for x in values], decoded, vocabulary)
    return statistics, selected, {"before": base_counts, "after": chosen}


def cohorts(split):
    records = read_cache(STUDIO / f"{split}.npz") + read_cache(PRONOUN / f"{split}.npz")
    if len({row.digest for row in records}) != len(records):
        raise ValueError("Duplicate ASLLVD recordings in one partition")
    return records


def check_recordings(*partitions, normalize=lambda value: value):
    check_groups([([r.signer for r in rows], [r.digest for r in rows]) for rows in partitions], normalize)


def train(directory, fitted=None, training_videos=False):
    base, segments = load_adaptation()
    native = read_cache(DEVELOPMENT)
    prior_val = read_cache(VALIDATION)
    current_train, current_val = (read_cache(POPSIGN / f"{kind}.npz") for kind in ("train", "val"))
    check_recordings(read_cache(TRAIN), prior_val, current_train, current_val, normalize=signer_key)
    validations = {"citizen": native, "popsign": prior_val + current_val, "asllvd": cohorts("val")}
    if fitted is None:
        alphabet, alpha_info = fit_alphabet()
        motion, motion_info = fit_motion(current_train, native + prior_val + current_val, segments)
    else:
        profile = json.loads(fitted.read_text())
        if profile["base_sha256"] != sha256(ADAPT / "profile.json"):
            raise ValueError("Fitted candidates use a different baseline")
        alphabet, alpha_info = profile["alphabet"], profile["alphabet_fit"]
        motion, motion_info = profile["motion"], profile["motion_fit"]
    configurations = [("photos", alphabet, alpha_info)]
    if training_videos:
        configurations.append(("photos_and_video", *fit_alphabet(training_videos=True)))
    variants, candidates = {}, []
    for name, params, info in configurations:
        calibrated = tune(base, segments, validations, LinearScores(params), LinearScores(motion))
        if calibrated is not None:
            score, settings, outcomes = calibrated
            variants[name] = {"score": score, "alphabet_fit": info,
                              "validation": {key: value["categories"] for key, value in outcomes["after"].items()}}
            candidates.append((score, name, settings, outcomes, params, info))
    if not candidates:
        raise ValueError("No validation operating point improved alphabet accuracy and preserved word recognition")
    _, selected, settings, outcomes, alphabet, alpha_info = max(candidates, key=lambda row: row[0])
    directory.mkdir(parents=True)
    write_json(directory / "profile.json", {"alphabet": alphabet, "motion": motion, "settings": settings,
                                           "base_sha256": sha256(ADAPT / "profile.json"), "validation": outcomes,
                                           "alphabet_fit": alpha_info, "motion_fit": motion_info,
                                           "selected_alphabet": selected, "alphabet_experiments": variants})
    print("Frozen settings", settings, flush=True)
    print("Alphabet variant", selected, variants, flush=True)
    print("Validation results", outcomes["before"],
          {name: scores["categories"] for name, scores in outcomes["after"].items()}, flush=True)


def evaluate(directory, report):
    if report.exists():
        raise FileExistsError(report)
    base, segments = load_adaptation()
    current, _ = load_precision(directory)
    train_photos, val_photos, test_photos = (read_photos(which) for which in ("train", "val", "test"))
    check_groups([(x[2], x[3]) for x in (train_photos, val_photos, test_photos)])
    street = read_cache(POPSIGN / "test.npz")
    previous_popsign = [read_cache(path) for path in (TRAIN, VALIDATION, DATA / "paused_adapt_test.npz",
                                                     DATA / "paused_popsign.npz", POPSIGN / "train.npz", POPSIGN / "val.npz")]
    check_recordings(*previous_popsign, street, normalize=signer_key)
    studio = cohorts("test")
    check_recordings(cohorts("val"), studio)
    vocabulary = set(base.model.labels) - {REJECT}
    hands, targets, signers, _ = test_photos
    photos = photo_predictions(current.alphabet, hands)
    output = {"profile_sha256": sha256(directory / "profile.json"),
              "validation": json.loads((directory / "profile.json").read_text())["validation"],
              "alphabet_photos": {"signers": len(set(signers)), "detected": int(np.any(hands, axis=(1, 2)).sum()),
                                  "total": len(targets), "correct": int(np.sum(photos == targets)),
                                  "per_class": {token: {"correct": int(((photos == token) & (targets == token)).sum()),
                                                        "total": int((targets == token).sum())}
                                                for token in sorted(set(targets))}}}
    for name, rows in (("popsign", street), ("asllvd", studio)):
        expected = [row.label for row in rows]
        output[name] = {"signers": len({row.signer for row in rows}),
                        "before": summarize(expected, predictions(base, segments, rows), vocabulary),
                        "after": summarize(expected, predictions(current, segments, rows), vocabulary)}
    report.parent.mkdir(exist_ok=True, parents=True)
    write_json(report, output)
    print("Test results", {name: [(model, scores[model]["categories"]) for model in ("before", "after")]
                           for name, scores in output.items() if name in {"popsign", "asllvd"}}, flush=True)


def diagnose_citizen(directory, report):
    """Compare on the historical official test split prepared for isolated recognition."""
    if report.exists():
        raise FileExistsError(report)
    before, segments = load_adaptation()
    after, _ = load_precision(directory)
    tracks, labels = words("test")
    records = [Recording(str(token), "", "asl_citizen_prepared", str(index), 0., track)
               for index, (track, token) in enumerate(zip(tracks, labels, strict=True))]
    vocabulary = set(before.model.labels) - {REJECT}
    output = {"source": "Historical signer-independent ASL Citizen test landmarks, original preparation "
                        "(not webcam tracks). Excluded from all current training and routing selection."}
    for name, model in (("before", before), ("after", after)):
        output[name] = summarize(labels, predictions(model, segments, records), vocabulary)
    report.parent.mkdir(exist_ok=True, parents=True)
    write_json(report, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate", "citizen-diagnostic"))
    parser.add_argument("--run", type=Path, default=DIRECTORY)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fitted", type=Path, help="reuse previously fitted experts when calibrating a new route")
    parser.add_argument("--training-videos", action="store_true", help="compare a second alphabet fit with SignAlphaSet frames")
    args = parser.parse_args()
    if args.action == "train":
        train(args.run, args.fitted, args.training_videos)
    elif args.action == "evaluate":
        evaluate(args.run, args.out or REPORT)
    else:
        diagnose_citizen(args.run, args.out or REPORT.with_name("citizen_diagnostic.json"))
