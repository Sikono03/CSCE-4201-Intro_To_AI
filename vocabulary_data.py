"""Acquire a bounded ASL Citizen word corpus without reusing the earlier test clips."""

import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from citizen_subset import GLOSSES, SPLITS, RangeReader, fetch_subset, select_rows, split_rows
from dataset import load_labels


LABELS = Path(__file__).resolve().parent / "research/labels_vocabulary.json"
DESTINATION = Path("data/research/vocabulary")
LIMITS = {"train": 40, "val": 15, "test": 20}
OTHER_LABELS = LABELS.with_name("labels_vocabulary_other.json")
OTHER_LIMITS = {"train": 2, "val": 5, "test": 5}


def vocabulary_plan(catalog, labels):
    if set(labels).intersection(GLOSSES):
        raise ValueError("Expanded evaluation glosses must be separate from the earlier five-class test")
    selection = select_rows(catalog, glosses=labels, limits=LIMITS)
    for split, rows in selection.items():
        for label in labels:
            if len({row["signer"] for row in rows if row["label"] == label}) < 2:
                raise ValueError(f"{split}: {label} needs at least two signers")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("catalog", "fetch", "fetch-other"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    labels = load_labels(LABELS)
    with ZipFile(RangeReader()) as archive:
        catalog = {split: split_rows(archive, split) for split in SPLITS}
        if args.action == "fetch-other":
            fetch_subset(archive, args.out or DESTINATION.with_name("vocabulary_other"),
                         catalog, glosses=load_labels(OTHER_LABELS), limits=OTHER_LIMITS)
            return
        selection = vocabulary_plan(catalog, labels)
        for split, rows in selection.items():
            print(split, dict(sorted(Counter(row["label"] for row in rows).items())), flush=True)
        if args.action == "fetch":
            fetch_subset(archive, args.out or DESTINATION, catalog, glosses=labels, limits=LIMITS)


if __name__ == "__main__":
    main()
