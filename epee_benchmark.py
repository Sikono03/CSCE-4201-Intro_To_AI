"""Evaluate the frozen paused-sign system on a limited cross-corpus diagnostic."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.request import urlopen

import numpy as np

from dataset import load_labels, write_json
from landmarks import normalize
from predict import Predictor
from research_experiment import sha
from sentence_eval import edits, segment_predictions, summarize
from sentence_rules import refine


REVISION = "9037c3f0278a900ac26eb4ba065a44d791d28f98"
BASE = f"https://huggingface.co/datasets/CLERC-DATA/epee/resolve/{REVISION}/"


def fetch(root, name, limit):
    file = root / name
    if not file.exists():
        with urlopen(BASE + name, timeout=25) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"Unexpected file size for {name}")
        file.parent.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(file)
    return file.read_bytes()


def select_examples(rows, supported):
    for row in rows:
        reference = ["ME" if label == "I" else label for label in row["gloss_sequence"].split(" | ")]
        if (len(reference) > 1 and set(reference) <= supported and row["hand_slots"] == "verified"
                and re.fullmatch(r"clerc_v04_[0-9]{4}", row["clip_id"])):
            yield row, reference


def convert(points):
    """Map the published 128 landmarks into available Holistic feature slots."""
    if points.ndim != 3 or points.shape[1:] != (128, 3) or not np.isfinite(points).all():
        raise ValueError("Unexpected Épée array; expected finite (frames, 128, 3) landmarks")
    raw = np.zeros((len(points), 75, 3), dtype=np.float32)
    raw[:, 11:33] = points[:, 42:64]
    raw[:, 33:75] = points[:, :42]
    return np.stack([normalize(frame) for frame in raw])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "evaluate"))
    parser.add_argument("--data", type=Path, default=Path("data/research/epee"))
    parser.add_argument("--run", type=Path, default=Path("data/research/vocabulary_run"))
    parser.add_argument("--report", type=Path, default=Path("results/vocabulary/epee_diagnostic.json"))
    args = parser.parse_args()
    labels_path = Path("research/labels_vocabulary.json")
    labels = load_labels(labels_path)
    metadata = args.data / "metadata.csv"
    if args.action == "fetch":
        fetch(args.data, "metadata.csv", 2_000_000)
    with metadata.open(encoding="utf-8", newline="") as handle:
        examples = list(select_examples(csv.DictReader(handle), set(labels)))
    if args.action == "fetch":
        for row, _ in examples:
            fetch(args.data, f"keypoints/{row['clip_id']}.npy", 2_000_000)
        print(f"Acquired {len(examples)} in-vocabulary multi-gloss streams")
        return
    if args.report.exists() or not examples:
        raise ValueError("Use a fresh report path and nonempty benchmark")
    selection = json.loads((args.run / "selection.json").read_text())
    operating = json.loads((args.run / "operating_point.json").read_text())
    model = args.run / f"{selection['winner']}.keras"
    digest = sha(model)
    if (digest != selection["model_sha256"] or digest != operating["model_sha256"]
            or sha(labels_path) != selection["labels_sha256"]):
        raise ValueError("Vocabulary model, labels, and operating point must match the frozen run")
    predictor = Predictor.load(model, labels_path)
    settings = operating["winner"]["settings"]
    result = []
    for row, reference in examples:
        capture = (args.data / "keypoints" / f"{row['clip_id']}.npy").read_bytes()
        frames = convert(np.load(io.BytesIO(capture), allow_pickle=False))
        if len(frames) != int(row["n_frames"]):
            raise ValueError("Native frames differ from published metadata")
        started = perf_counter()
        actual = segment_predictions(predictor, labels, frames, settings)
        result.append({"reference": reference, "actual": actual, "source_english": row["text_en"],
                       "english": refine(actual), "edits": edits(reference, actual),
                       "compute_ms": (perf_counter() - started) * 1000})
    report = {
        "source": "CLERC Épée v0.4 (CC BY-NC-SA 4.0)", "revision": REVISION,
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
        "protocol": "Uncut published keypoints; exact vocabulary coverage except pronoun I is mapped to ME",
        "signers": len({row["signer_id"] for row, _ in examples}), "settings": settings,
        "summary": summarize(result), "attempts": result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
