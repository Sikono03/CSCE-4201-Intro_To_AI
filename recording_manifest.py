"""Convert a reviewed, signer-partitioned local recording CSV to a manifest."""

import argparse
import csv
from pathlib import Path

from dataset import load_labels, write_json
from research_data import SPLITS, validate_groups


def make_manifest(rows, labels):
    splits = {split: [] for split in SPLITS}
    for row in rows:
        if (row["split"] not in splits or row["label"] not in labels
                or not all(row[key] for key in ("path", "signer", "recording"))):
            raise ValueError("Every clip requires a known split, label, path, signer, and original recording ID")
        splits[row["split"]].append({key: row[key] for key in ("path", "label", "signer", "recording")})
    validate_groups(splits)
    for split, clips in splits.items():
        if {row["label"] for row in clips} != set(labels):
            raise ValueError(f"{split}: missing one or more required labels")
    return {"source": "Consented project recordings", "splits": splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", default="data/labels.json")
    args = parser.parse_args()
    if args.csv.parent.resolve() != args.out.parent.resolve() or args.out.exists():
        parser.error("Place the new manifest beside the CSV and use a fresh output filename")
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        manifest = make_manifest(csv.DictReader(handle), load_labels(args.labels))
    write_json(args.out, manifest)


if __name__ == "__main__":
    main()
