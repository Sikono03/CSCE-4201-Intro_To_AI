"""Fit automatic routing on development data and benchmark the frozen candidates."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dataset import write_json
from demo_models import ROOT, sha256
from epee_benchmark import convert
from landmarks import FEATURES, resample
from predict import Prediction
from sentence_eval import edits, summarize
from unified_data import ALIASES, DATA, glosses
from unified_recognition import ROUTER, RoutedRecognition, SignStream, evidence, letter, load_experts, movement
from unified_train import citizen_partition, legacy_letters, words


REPORT = ROOT / "results/unified/benchmark.json"
ARCHITECTURES = ("hybrid", "joint")


def load_clips(splits, split):
    clips = []
    for row in splits["splits"][split]:
        clip_id = row["clip_id"]
        keypoints = np.load(DATA / "keypoints" / f"{clip_id}.npy", allow_pickle=False)
        frames = convert(keypoints)
        annotation = json.loads((DATA / "annotations" / f"{clip_id}.json").read_text())
        if len(frames) != int(row["n_frames"]) or annotation["clip_id"] != clip_id:
            raise ValueError("Épée sample metadata does not match its recording")
        fps = float(row["fps"])
        spans = [(ALIASES.get(segment["gloss"], segment["gloss"]),
                  frames[max(0, round(segment["start"] * fps)):round(segment["end"] * fps)])
                 for segment in annotation["segments"]]
        if [token for token, _ in spans] != glosses(row):
            raise ValueError("Épée timed glosses differ from the frozen manifest")
        clips.append((frames, spans))
    return clips


def valid_window(frames):
    return len(frames) > 0 and np.any(frames[:, 99:])


def calibration_data(clips):
    x, y = words("val")
    unknown_x, unknown_y = citizen_partition(ROOT / "data/research/vocabulary_other_landmarks", "val")
    letter_x, letter_y = legacy_letters("train")
    extra = [(resample(span), token) for _, spans in clips for token, span in spans if valid_window(span)]
    extra_x, extra_y = zip(*extra)
    return (np.concatenate((x, unknown_x, letter_x, extra_x)),
            np.concatenate((y, unknown_y, letter_y, extra_y)))


def fit_experts(experts, x, y):
    geometry = np.stack([movement(window) for window in x])
    result = {}
    for expert in experts:
        probabilities = expert.scores(x)
        tokens = np.asarray(expert.predictor.labels)[probabilities.argmax(axis=1)]
        correct = tokens == y
        if expert.name == "original":
            correct &= np.asarray([letter(token) for token in tokens])
        features = evidence(probabilities, geometry)
        transform = StandardScaler().fit(features)
        model = LogisticRegression(C=0.3, class_weight="balanced", random_state=4201)
        model.fit(transform.transform(features), correct)
        weights = model.coef_[0] / transform.scale_
        result[expert.name] = {"weights": weights.tolist(), "bias": float(model.intercept_[0] - weights @ transform.mean_),
                               "fit_samples": len(y), "correct_proposals": int(correct.sum())}
    return result


class ReusedScores:
    """Batch identical windows offline while exercising the actual decoder."""

    def __init__(self, recognizer):
        self.recognizer, self.cutoff, self.cache = recognizer, 0.0, {}

    def warm(self, pending):
        items = list(pending.items())
        for offset in range(0, len(items), 96):
            batch = items[offset:offset + 96]
            scores = self.recognizer.predict_many([window for _, window in batch])
            self.cache.update((key, score) for (key, _), score in zip(batch, scores))

    def predict(self, window):
        key = window.tobytes()
        if key not in self.cache:
            self.cache[key] = self.recognizer.predict(window)
        value = self.cache[key]
        return replace(value, sign=value.sign if value.confidence >= self.cutoff else None)


def decode(source, frames, settings):
    stream = SignStream(source, **{key: val for key, val in settings.items() if key != "cutoff"})
    result = [token for frame in frames if (token := stream.update(frame))]
    final = stream.finish()
    if final:
        result.append(final)
    return result


def prepare_cases(clips, labels):
    cases = []
    neutral = np.zeros((12, FEATURES), np.float32)
    for frames, spans in clips:
        reference = [token for token, _ in spans if token in labels]
        # Include all annotated signs in paused replay, including out-of-vocabulary signs.
        parts = [part for _, span in spans if len(span) for part in (span, neutral)]
        cases.append((reference, frames, np.concatenate(parts)))
    return cases


def run_cases(source, cases, settings, record=False):
    source.cutoff = settings["cutoff"]
    outputs = {}
    for index, protocol in enumerate(("uncut", "paused"), 1):
        items = []
        for case in cases:
            reference = case[0]
            actual = decode(source, case[index], settings)
            items.append({"reference": reference, "actual": actual, "edits": edits(reference, actual)})
        outputs[protocol] = summarize(items)
        if record:
            outputs[protocol]["attempts"] = items
    return outputs


def populate(cache, cases, options):
    pending = {}

    class Collector:
        def predict(self, window):
            pending[window.tobytes()] = window
            return Prediction(None, "", 0)

    collector = Collector()
    for window in sorted({item["window"] for item in options}):
        for _, raw, paused in cases:
            for frames in (raw, paused):
                decode(collector, frames, {"window": window, "step": 6})
    cache.warm(pending)


def clip_scores(source, clips, labels):
    parts = [(token, span) for _, spans in clips for token, span in spans]
    usable = [(token, resample(span)) for token, span in parts if valid_window(span)]
    counts = Counter()
    per_class = {}
    for token, _ in parts:
        if token in labels:
            counts["supported_segments"] += 1
            per_class.setdefault(token, {"annotated": 0, "correct": 0, "accepted": 0})["annotated"] += 1
        else:
            counts["other_segments"] += 1
    counts["other_rejected"] = counts["other_segments"] - sum(token not in labels for token, _ in usable)
    for pos in range(0, len(usable), 96):
        rows = usable[pos:pos + 96]
        for (token, _), predicted in zip(rows, source.predict_many([span for _, span in rows])):
            if token in labels:
                per_class[token]["correct"] += int(predicted.sign == token)
                per_class[token]["accepted"] += int(predicted.sign is not None)
                counts["supported_correct"] += predicted.sign == token
                counts["supported_accepted"] += predicted.sign is not None
            else:
                counts["other_rejected"] += predicted.sign is None
    return {**counts, "per_class": per_class}


def score_key(result):
    return ((result["uncut"]["word_error_rate"] + result["paused"]["word_error_rate"]) / 2,
            -(result["uncut"]["exact_matches"] + result["paused"]["exact_matches"]))


def freeze(splits):
    clips = load_clips(splits, "validation")
    x, y = calibration_data(clips)
    architectures = {}
    options = [{"cutoff": cutoff, "window": window, "step": 6, "agreement": agreement, "transitions": transition}
               for cutoff, window, agreement, transition in product((0.50, 0.63, 0.76), (18, 26), (2, 3), (False, True))]
    for name in ARCHITECTURES:
        experts = load_experts(name)
        calibration = fit_experts(experts, x, y)
        recognizer = RoutedRecognition(experts, calibration, 0.0)
        cases = prepare_cases(clips, set(recognizer.labels))
        cache = ReusedScores(recognizer)
        populate(cache, cases, options)
        candidates = [(candidate, run_cases(cache, cases, candidate)) for candidate in options]
        settings, development = min(candidates, key=lambda item: score_key(item[1]))
        architectures[name] = {"checkpoints": {e.name: e.digest for e in experts}, "calibration": calibration,
                               "settings": settings, "development": development}
        print(name, settings, score_key(development), flush=True)
    winner = min(architectures, key=lambda name: score_key(architectures[name]["development"]))
    write_json(ROUTER, {"selected": winner, "architectures": architectures,
                        "benchmark_manifest_sha256": sha256(DATA / "manifest.json")})
    print("Frozen architecture:", winner, flush=True)


def final_test(splits, output):
    frozen = json.loads(ROUTER.read_text())
    if sha256(DATA / "manifest.json") != frozen["benchmark_manifest_sha256"]:
        raise ValueError("The benchmark manifest was changed after development selection")
    clips = load_clips(splits, "test")
    outcomes = {}
    for name, variant in frozen["architectures"].items():
        experts = load_experts(name)
        if {expert.name: expert.digest for expert in experts} != variant["checkpoints"]:
            raise ValueError("Checkpoint hashes differ from the frozen profile")
        settings = variant["settings"]
        recognizer = RoutedRecognition(experts, variant["calibration"], 0.0)
        cases = prepare_cases(clips, set(recognizer.labels))
        cache = ReusedScores(recognizer)
        populate(cache, cases, [settings])
        scores = run_cases(cache, cases, settings, record=True)
        recognizer.cutoff = settings["cutoff"]
        scores["annotated_segments"] = clip_scores(recognizer, clips, set(recognizer.labels))
        timings = []
        for _, spans in clips[:8]:
            for _, span in spans:
                if valid_window(span):
                    window = resample(span)
                    start = perf_counter()
                    recognizer.predict(window)
                    timings.append((perf_counter() - start) * 1000)
        scores["inference_ms"] = {"median": float(np.median(timings)), "p95": float(np.quantile(timings, 0.95)),
                                  "windows": len(timings)}
        outcomes[name] = {"settings": settings, "development": variant["development"], "test": scores}
        print(name, {key: (scores[key]["exact_matches"], scores[key]["word_error_rate"]) for key in ("uncut", "paused")},
              flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"selected_before_test": frozen["selected"], "test_clips": len(clips),
                        "test_source_signers": len({r["signer_id"] for r in splits["splits"]["test"]}),
                        "protocol": "Épée v0.4 held-out streams and paused concatenations of timed segments",
                        "revision": splits["revision"], "architectures": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    splits = json.loads((DATA / "manifest.json").read_text())
    if args.action == "freeze":
        if ROUTER.exists():
            parser.error("Preserve the frozen automatic decoder profile before fitting another")
        freeze(splits)
    else:
        if args.report.exists():
            parser.error("Supply a new report path to preserve the earlier evaluation")
        final_test(splits, args.report)
