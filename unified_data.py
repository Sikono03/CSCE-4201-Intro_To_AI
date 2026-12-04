"""Select a new connected-signing benchmark without reopening the prior pilot."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from dataset import load_labels, write_json
from epee_benchmark import REVISION, fetch, select_examples


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/research/unified_epee"
VOCABULARY = ROOT / "research/labels_vocabulary.json"
FIVE = ROOT / "research/labels_citizen.json"
SPLITS = {"validation": ("ALPHA", "BRAVO", "ECHO"), "test": ("FOXTROT", "GOLF", "HOTEL")}
ALIASES = {"I": "ME", "THANK YOU": "THANKYOU"}


def glosses(row):
    return [ALIASES.get(token, token) for token in row["gloss_sequence"].split(" | ")]


def plan(rows, word_labels, previous_labels, limit=8):
    previous = [row for row, _ in select_examples(rows, previous_labels)]
    previous_signers = {row["signer_id"] for row in previous}
    used_phrases = {row["text_en"].strip().casefold() for row in previous}
    selection = {}
    for split, signers in SPLITS.items():
        if previous_signers.intersection(signers):
            raise ValueError("New benchmark overlaps a previously evaluated signer")
        selection[split] = []
        for signer in signers:
            candidates = [row for row in rows if row["signer_id"] == signer
                          and row["hand_slots"] == "verified"
                          and re.fullmatch(r"clerc_v04_[0-9]{4}", row["clip_id"])
                          and len(glosses(row)) <= 10]
            # Prefer lexical variety across the batch. Stable file order breaks ties.
            covered = set()
            for _ in range(limit):
                eligible = [row for row in candidates
                            if row["text_en"].strip().casefold() not in used_phrases
                            and sum(token in word_labels for token in glosses(row)) >= 2]
                if not eligible:
                    break
                row = max(eligible, key=lambda x: len((set(glosses(x)) & word_labels) - covered))
                used_phrases.add(row["text_en"].strip().casefold())
                covered.update(set(glosses(row)) & word_labels)
                selection[split].append(row)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    labels = set(load_labels(VOCABULARY))
    fetch(args.out, "metadata.csv", 2_000_000)
    with (args.out / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        selected = plan(list(csv.DictReader(handle)), labels | set(load_labels(FIVE)), labels)
    manifest = {"revision": REVISION, "splits": selected}
    path = args.out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Use a separate output directory for a different benchmark")
    write_json(path, manifest)
    clips = [row["clip_id"] for rows in selected.values() for row in rows]

    def download(clip_id):
        fetch(args.out, f"keypoints/{clip_id}.npy", 2_000_000)
        fetch(args.out, f"annotations/{clip_id}.json", 200_000)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, clips))
    print({split: len(rows) for split, rows in selected.items()})


if __name__ == "__main__":
    main()
