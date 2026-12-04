"""Train on development signers, then evaluate the frozen decoder on PopSign."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from dataset import write_json
from demo_models import ROOT, sha256
from landmarks import FEATURES, resample
from paused_data import DEVELOPMENT, FRESH, read_cache
from paused_recognition import (
    PROFILE, PauseBuffer, PausedStream, load_letters, load_word_experts, measure,
    open_paused, reliability, word_decision,
)
from sentence_eval import PROMPTS, edits, summarize
from unified_benchmark import ReusedScores, decode, populate
from unified_recognition import RoutedRecognition, load_experts, ROUTER
from unified_train import citizen_partition


REPORT = ROOT / "results/paused/benchmark.json"
NEUTRAL = np.zeros((16, FEATURES), dtype=np.float32)
BOUNDARIES = (
    {"release": 6, "minimum": 8, "context": 0, "rest": False},
    {"release": 6, "minimum": 8, "context": 4, "rest": False},
    {"release": 9, "minimum": 10, "context": 4, "rest": False},
    {"release": 6, "minimum": 8, "context": 4, "rest": True},
)
VIEWS = ("whole", "dual", "tail26", "xy")
ARCHITECTURES = ("specialists", "challenger")
RECIPES = (
    ("HELLO", "PLEASE", "THANKYOU"), ("HELLO", "YES", "THANKYOU"),
    ("PLEASE", "WATER", "THANKYOU"), ("HUNGRY", "LIKE", "WATER"),
    ("HELLO", "NO", "THANKYOU"), ("GO", "HOME"),
)


def recording_frames(recording):
    return np.concatenate((NEUTRAL, recording.frames, NEUTRAL))


def spans_for(recording, settings):
    buffer = PauseBuffer(**settings)
    return [span for frame in recording_frames(recording) if (span := buffer.push(frame))]


def fit_binary(features, correct, use_geometry):
    cols = np.arange(features.shape[1]) if use_geometry else np.array([0, 1, features.shape[1] - 1])
    relevant = features[:, cols]
    if len(set(correct)) == 1:
        return {"weights": [0.] * features.shape[1], "bias": 8.0 if correct[0] else -8.0}
    scale = StandardScaler().fit(relevant)
    model = LogisticRegression(C=0.35, class_weight="balanced", random_state=4201)
    model.fit(scale.transform(relevant), correct)
    effective = model.coef_[0] / scale.scale_
    weights = np.zeros(features.shape[1])
    weights[cols] = effective
    return {"weights": weights.tolist(), "bias": float(model.intercept_[0] - effective @ scale.mean_)}


def calibrate(experts, spans, expected, groups, view, use_geometry):
    outcomes, fitted = [], {}
    for expert in experts:
        labels, features = measure(expert, spans, view)
        correct = labels == expected
        scores = np.empty(len(labels))
        for train, validate in LeaveOneGroupOut().split(features, groups=groups):
            head = fit_binary(features[train], correct[train], use_geometry)
            scores[validate] = reliability(features[validate], head)
        outcomes.append(zip(labels, scores))
        fitted[expert.name] = fit_binary(features, correct, use_geometry)
    return list(zip(*outcomes)), fitted


def cases_for(recordings, labels):
    signer_clips = defaultdict(dict)
    for index, row in enumerate(recordings):
        signer_clips[row.signer].setdefault(row.label, index)
    for signer in sorted(signer_clips):
        items = signer_clips[signer]
        for recipe in dict.fromkeys([*RECIPES, *(entry[1] for entry in PROMPTS)]):
            if set(recipe) <= labels and set(recipe) <= items.keys():
                yield recipe, [items[token] for token in recipe]


def score_recordings(records, results, labels, *, details=False):
    known = [(row.label, tokens) for row, tokens in zip(records, results, strict=True) if row.label in labels]
    other = [tokens for row, tokens in zip(records, results, strict=True) if row.label not in labels]
    cases = []
    for recipe, indices in cases_for(records, labels):
        predicted = [token for index in indices for token in results[index]]
        cases.append({"reference": list(recipe), "actual": predicted, "edits": edits(recipe, predicted)})
    summary = {
        "known_recordings": len(known), "known_exact": sum([token] == pred for token, pred in known),
        "known_with_output": sum(bool(pred) for _, pred in known),
        "unknown_recordings": len(other), "unknown_rejected": sum(not pred for pred in other),
        "sequences": summarize(cases),
    }
    if details:
        summary["sequence_attempts"] = cases
        by_class = defaultdict(Counter)
        for token, pred in known:
            by_class[token].update({"total": 1, "exact": int([token] == pred), "accepted": int(bool(pred))})
        summary["per_class"] = dict(by_class)
    return summary


def selection_score(scores):
    known = scores["known_exact"] / scores["known_recordings"]
    unknown = scores["unknown_rejected"] / scores["unknown_recordings"]
    wer = scores["sequences"]["word_error_rate"]
    return .55 * known + .25 * unknown + .20 * (1 - min(1., wer if wer is not None else 1.))


def comparison(experts, records, spans, expected, groups, sizes, word_labels):
    candidates = []
    best = None
    for view, use_geometry in product(VIEWS, (False, True)):
        proposals, fitted = calibrate(experts, spans, expected, groups, view, use_geometry)
        for cutoff, gap in product((.40, .51, .62, .72, .82), (.04, .14)):
            it = iter(word_decision(options, cutoff, gap).sign for options in proposals)
            decoded = [[token for _ in range(size) if (token := next(it))] for size in sizes]
            result = score_recordings(records, decoded, word_labels)
            settings = {"view": view, "geometry": use_geometry, "cutoff": cutoff, "gap": gap}
            top = selection_score(result)
            candidates.append({"routing": settings, "development": result, "selection_score": top})
            if best is None or top > best["selection_score"]:
                best = {**candidates[-1], "calibration": fitted}
    return best, candidates


def diagnose_original(records, experts, labels):
    """Compare previous routing and individual models on development inputs."""
    old = json.loads(ROUTER.read_text())
    variant = old["architectures"][old["selected"]]
    baseline = RoutedRecognition(load_experts(old["selected"]), variant["calibration"], 0.)
    streams = [recording_frames(row) for row in records]
    cases = [([], frames, frames) for frames in streams]
    cached = ReusedScores(baseline)
    populate(cached, cases, [variant["settings"]])
    cached.cutoff = variant["settings"]["cutoff"]
    previous = [decode(cached, stream, variant["settings"]) for stream in streams]
    outcomes = score_recordings(records, previous, labels)
    baseline.cutoff = variant["settings"]["cutoff"]
    oracle = [baseline.predict(resample(row.frames)).sign if np.any(row.frames[:, 99:]) else None for row in records]
    outcomes["previous_router_oracle"] = score_recordings(records, [[token] if token else [] for token in oracle], labels)
    for expert, directory in zip(experts, ("vocabulary_landmarks", "citizen_landmarks"), strict=True):
        prepared, targets = citizen_partition(ROOT / "data/research" / directory, "val")
        scores = expert.scores(prepared)
        full = [row for row in records if row.label in expert.predictor.labels and np.any(row.frames[:, 99:])]
        prediction = expert.scores(np.stack([resample(row.frames) for row in full]))
        outcomes[expert.name] = {
            "prepared_correct": int((np.asarray(expert.predictor.labels)[scores.argmax(axis=1)] == targets).sum()),
            "prepared_total": len(targets),
            "webcam_whole_correct": int(sum(expert.predictor.labels[i] == row.label
                                            for i, row in zip(prediction.argmax(axis=1), full))),
            "webcam_whole_total": len(full),
        }
    return outcomes


def freeze(records):
    letters = load_letters()
    experts = {kind: load_word_experts(kind) for kind in ARCHITECTURES}
    labels = {token for expert in experts["specialists"] for token in expert.predictor.labels}
    architectures = {}
    ablations = []
    for settings in BOUNDARIES:
        spans = []
        expected, groups, sizes = [], [], []
        for row in records:
            events = spans_for(row, settings)
            main = max(range(len(events)), key=lambda i: events[i].active_frames, default=-1)
            usable = [(i, event) for i, event in enumerate(events) if np.any(event.frames[:, 99:])]
            sizes.append(len(usable))
            for i, event in usable:
                spans.append(event.frames)
                expected.append(row.label if i == main else "")
                groups.append(row.signer)
        groups = np.asarray(groups)
        expected = np.asarray(expected)
        for name, models in experts.items():
            chosen, options = comparison(models, records, spans, expected, groups, sizes, labels)
            for candidate in options:
                ablations.append({"architecture": name, "segmentation": settings, **candidate})
            if name not in architectures or chosen["selection_score"] > architectures[name]["selection_score"]:
                architectures[name] = {**chosen, "segmentation": settings,
                                       "checkpoints": {m.name: m.digest for m in [*models, letters]}}
            print(name, settings, round(chosen["selection_score"], 4), flush=True)
    # A materially better challenger may win; small validation differences favor the preserved specialists.
    selected = "challenger" if architectures["challenger"]["selection_score"] > architectures["specialists"]["selection_score"] + .02 else "specialists"
    original = diagnose_original(records, experts["specialists"], labels)
    assert not PROFILE.exists()
    write_json(PROFILE, {"selected": selected, "architectures": architectures, "validation_cache": sha256(DEVELOPMENT),
                         "original_diagnostics": original, "ablation": ablations})
    print("Frozen selection:", selected, architectures[selected]["routing"], architectures[selected]["development"], flush=True)


def load_fresh(profile):
    if sha256(DEVELOPMENT) != profile["validation_cache"]:
        raise ValueError("Development cache has changed since selection")
    external = read_cache(FRESH)
    training = set()
    for directory in ("vocabulary_landmarks", "citizen_landmarks", "vocabulary_other_landmarks"):
        data = json.loads((ROOT / "data/research" / directory / "manifest.json").read_text())
        training.update(row["video_sha256"] for split in data["splits"].values() for row in split)
    if any(recording.digest in training for recording in external):
        raise ValueError("Fresh videos overlap existing ASL Citizen inputs")
    return external


def final_test(profile, destination):
    records = load_fresh(profile)
    predictor, settings = open_paused()
    labels = set(predictor.labels) - {label for label in predictor.labels if len(label) == 1}
    results = []
    timing = []

    class TimedRecognition:
        def predict(self, frames):
            started = perf_counter()
            decision = predictor.predict(frames)
            timing.append((perf_counter() - started) * 1000)
            return decision

    timed = TimedRecognition()
    for row in records:
        stream = PausedStream(timed, **settings)
        accepted = [token for frame in recording_frames(row) if (token := stream.update(frame))]
        results.append(accepted)
    baseline_profile = json.loads(ROUTER.read_text())
    baseline_variant = baseline_profile["architectures"][baseline_profile["selected"]]
    baseline = RoutedRecognition(load_experts(baseline_profile["selected"]), baseline_variant["calibration"], 0.)
    baseline_cases = [([], recording_frames(row), recording_frames(row)) for row in records]
    cache = ReusedScores(baseline)
    populate(cache, baseline_cases, [baseline_variant["settings"]])
    cache.cutoff = baseline_variant["settings"]["cutoff"]
    baseline_results = [decode(cache, row[1], baseline_variant["settings"]) for row in baseline_cases]
    data = {
        "source": "PopSign ASL v1.0, game/test range subset, CC BY 4.0",
        "protocol": "Isolated video and same-signer concatenations with simulated pauses",
        "signers": len({row.signer for row in records}), "clips": len(records), "selected": profile["selected"],
        "architecture_validation": {key: {k: v for k, v in item.items() if k != "calibration"}
                                    for key, item in profile["architectures"].items()},
        "original_diagnostics": profile["original_diagnostics"], "validation_ablation": profile["ablation"],
        "paused": score_recordings(records, results, labels, details=True),
        "previous": score_recordings(records, baseline_results, labels, details=True),
        "boundary_processing_ms": {"median": float(np.median(timing)) if timing else None,
                                   "p95": float(np.quantile(timing, .95)) if timing else None,
                                   "measured_calls": len(timing)},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, data)
    for name in ("paused", "previous"):
        stats = data[name]
        print(name, {k: v for k, v in stats.items() if k not in {"sequence_attempts", "per_class"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.action == "freeze":
        if PROFILE.exists():
            parser.error("Preserve the frozen paused profile before fitting another")
        freeze(read_cache(DEVELOPMENT))
    else:
        if args.out.exists():
            parser.error("Use a new output path")
        final_test(json.loads(PROFILE.read_text()), args.out)
