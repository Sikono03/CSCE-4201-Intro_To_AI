"""Freeze a paused-sign operating point, then score it on held-out data."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from dataset import load_labels, write_json
from landmarks import FEATURES
from predict import Predictor
from research_data import load_partition, validate_groups
from research_experiment import read_json, sha
from sentence_rules import refine
from sequence_mode import SegmentRecognizer


# Elicitation targets for this benchmark, not assumptions about unrestricted ASL.
PROMPTS = (
    ("I want water.", ("ME", "WANT1", "WATER"), "I want water."),
    ("I need help.", ("ME", "NEED", "HELP"), "I need help."),
    ("I love you.", ("ME", "LOVE", "YOU"), "I love you."),
    ("I am hungry.", ("ME", "HUNGRY"), "I am hungry."),
    ("I am thirsty.", ("ME", "THIRSTY"), "I am thirsty."),
    ("I like food.", ("ME", "LIKE", "FOOD"), "I like food."),
    ("I am going home.", ("ME", "GO", "HOME"), "I go home."),
    ("I am going to school.", ("ME", "GO", "SCHOOL"), "I go to school."),
    ("Please help me.", ("PLEASE", "HELP", "ME"), "Please help me."),
    ("I don't understand.", ("ME", "NOTUNDERSTAND"), "I do not understand."),
    ("Where is my home?", ("WHERE", "MY", "HOME"), "Where is my home?"),
    ("I am happy.", ("ME", "HAPPY"), "I am happy."),
    ("Thank you for your help.", ("THANKYOU", "YOUR", "HELP"), "Thank you for your help."),
    ("Hello, how are you?", ("HELLO", "HOW", "YOU"), "Hello, how are you?"),
    ("I need food.", ("ME", "NEED", "FOOD"), "I need food."),
)


class CachedPredictor:
    """Reuse model scores when validation compares multiple thresholds."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.cache = {}

    def predict(self, sequence, threshold):
        key = sequence.tobytes()
        if key not in self.cache:
            self.cache[key] = self.predictor.predict(sequence, 0)
        prediction = self.cache[key]
        return replace(prediction, sign=prediction.candidate if prediction.confidence >= threshold else None)


def segment_predictions(predictor, labels, frames, settings):
    live = SegmentRecognizer(predictor, labels, **settings)
    accepted = []
    for vector in frames:
        token = live.update(vector, bool(np.any(vector[99:])))
        if token is not None:
            accepted.append(token)
    token = live.finish()
    if token is not None:
        accepted.append(token)
    return accepted


def paused_stream(clips):
    for clip in clips:
        yield from clip
        yield from np.zeros((12, FEATURES), dtype=np.float32)


def edits(reference, predicted):
    """Levenshtein alignment. A diagonal wins ties before deletion then insertion."""
    previous = [(j, 0, 0, j) for j in range(len(predicted) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(predicted, 1):
            cost, subs, dels, ins = previous[j - 1]
            change = int(expected != actual)
            diagonal = (cost + change, subs + change, dels, ins)
            cost, subs, dels, ins = previous[j]
            deletion = (cost + 1, subs, dels + 1, ins)
            cost, subs, dels, ins = current[j - 1]
            insertion = (cost + 1, subs, dels, ins + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda item: item[0]))
        previous = current
    _, subs, dels, ins = previous[-1]
    return {"substitutions": subs, "deletions": dels, "insertions": ins}


def summarize(examples):
    totals = Counter()
    for item in examples:
        totals.update(item["edits"])
    references = sum(len(item["reference"]) for item in examples)
    totals.update({key: 0 for key in ("substitutions", "deletions", "insertions")})
    mistakes = sum(totals.values())
    return {
        "streams": len(examples), "reference_tokens": references,
        "exact_matches": sum(item["reference"] == item["actual"] for item in examples),
        "word_error_rate": mistakes / references if references else None,
        "word_accuracy": 1 - (totals["substitutions"] + totals["deletions"]) / references if references else None,
        "edits": dict(totals),
    }


def load_inputs(data, run, other):
    selection = read_json(run / "selection.json")
    model = run / f"{selection['winner']}.keras"
    for path, key in ((model, "model_sha256"), (data / "manifest.json", "manifest_sha256"),
                      (data / "labels.json", "labels_sha256")):
        if sha(path) != selection[key]:
            raise ValueError(f"Frozen run hash mismatch for {path}")
    labels = load_labels(data / "labels.json")
    manifest = read_json(data / "manifest.json")
    unknown = read_json(other / "manifest.json")
    validate_groups({s: manifest["splits"][s] + unknown["splits"][s] for s in manifest["splits"]})
    other_labels = load_labels(other / "labels.json")
    if not set(labels).isdisjoint(other_labels):
        raise ValueError("The unknown-gloss benchmark includes supported labels")
    return Predictor.load(model, data / "labels.json"), labels, manifest, other_labels, unknown, model


def isolated_checks(predictor, labels, x, y, unknown, settings):
    known_predictions = [segment_predictions(predictor, labels, paused_stream([clip]), settings) for clip in x]
    correct = sum([labels[target]] == actual for target, actual in zip(y, known_predictions))
    accepted = sum(bool(actual) for actual in known_predictions)
    rejected = sum(not segment_predictions(predictor, labels, paused_stream([clip]), settings) for clip in unknown)
    return {"known": len(x), "known_correct": correct, "known_accepted": accepted,
            "unknown": len(unknown), "unknown_rejected": rejected}


def freeze(predictor, labels, x, y, unknown):
    cache = CachedPredictor(predictor)
    candidates = []
    windows = ((12, 5), (8, 3), (6, 2))
    for threshold, agreement, (min_frames, stride) in product(
            (0.55, 0.65, 0.75, 0.85, 0.95), (1, 2), windows):
        settings = {"threshold": threshold, "agreement": agreement, "min_frames": min_frames, "stride": stride}
        counts = isolated_checks(cache, labels, x, y, unknown, settings)
        objective = (counts["known_correct"] / counts["known"] + counts["unknown_rejected"] / counts["unknown"]) / 2
        candidates.append({"settings": settings, "validation": counts, "objective": objective})
    winner = max(candidates, key=lambda row: (row["objective"], row["validation"]["known_correct"],
                                              row["settings"]["agreement"], row["settings"]["threshold"]))
    return winner, candidates


def prompts_report(predictor, labels, x, rows, settings):
    by_signer = {}
    for clip, row in zip(x, rows):
        by_signer.setdefault(row["signer"], {}).setdefault(row["label"], clip)
    reports, attempts = [], []
    for prompt, reference, expected in PROMPTS:
        missing = sorted(set(reference) - set(labels))
        examples = []
        if not missing:
            for clips in by_signer.values():
                if not all(token in clips for token in reference):
                    continue
                start = perf_counter()
                actual = segment_predictions(predictor, labels, paused_stream(clips[t] for t in reference), settings)
                examples.append({"reference": list(reference), "actual": actual, "english": refine(actual),
                                 "edits": edits(reference, actual), "compute_ms": (perf_counter() - start) * 1000})
        reports.append({"target": prompt, "reference": reference, "english_target": expected,
                        "missing_labels": missing, "attempts": examples})
        attempts.extend(examples)
    return reports, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--data", type=Path, default=Path("data/research/vocabulary_landmarks"))
    parser.add_argument("--other", type=Path, default=Path("data/research/vocabulary_other_landmarks"))
    parser.add_argument("--run", type=Path, default=Path("data/research/vocabulary_run"))
    parser.add_argument("--report", type=Path, default=Path("results/vocabulary/sentences.json"))
    args = parser.parse_args()
    operating = args.run / "operating_point.json"
    if (args.action == "freeze" and operating.exists()) or (args.action == "evaluate" and args.report.exists()):
        parser.error("Output already exists. Preserve it and use a fresh output path or run.")
    predictor, labels, manifest, other_labels, other, model = load_inputs(args.data, args.run, args.other)
    split = "val" if args.action == "freeze" else "test"
    x, y = load_partition(args.data, split, manifest, labels)
    unknown, _ = load_partition(args.other, split, other, other_labels)
    if args.action == "freeze":
        winner, candidates = freeze(predictor, labels, x, y, unknown)
        write_json(operating, {"model_sha256": sha(model), "unknown_manifest_sha256": sha(args.other / "manifest.json"),
                              "winner": winner, "comparison": candidates})
        print(json.dumps(winner))
        return
    setting = read_json(operating)
    if setting["model_sha256"] != sha(model) or setting["unknown_manifest_sha256"] != sha(args.other / "manifest.json"):
        raise ValueError("Operating-point artifacts differ from the validation freeze")
    settings = setting["winner"]["settings"]
    counts = isolated_checks(predictor, labels, x, y, unknown, settings)
    reports, attempts = prompts_report(predictor, labels, x, manifest["splits"][split], settings)
    predictor.predict(x[0])
    timings = []
    for clip in x[:30]:
        start = perf_counter()
        predictor.predict(clip)
        timings.append((perf_counter() - start) * 1000)
    result = {
        "protocol": "Synthetic paused streams of independently recorded clips; clips can recur across prompts",
        "operating_point": setting["winner"], "validation_candidates": setting["comparison"],
        "isolated_segment_test": counts, "sequence_test": summarize(attempts),
        "english_target_matches": sum(item["english"] == report["english_target"]
                                      for report in reports for item in report["attempts"]),
        "english_outputs": sum(item["english"] is not None for item in attempts),
        "prompts": reports, "model_bytes": model.stat().st_size,
        "cpu_model_ms": {"median": median(timings), "p95": float(np.quantile(timings, 0.95))},
        "paused_stream_compute_ms_median": median(a["compute_ms"] for a in attempts) if attempts else None,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, result)
    print(json.dumps({k: result[k] for k in ("isolated_segment_test", "sequence_test", "cpu_model_ms")}))


if __name__ == "__main__":
    main()
