"""Check whether the public SignAlphaSet video archive overlaps the course clips."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from dataset import load_labels, write_json


def compare(source, course, labels):
    with ZipFile(source) as full, ZipFile(course) as subset:
        original = {Path(name).name: sha256(subset.read(name)).hexdigest()
                    for name in subset.namelist() if name.endswith(".avi")}
        grouped = defaultdict(list)
        matched = []
        for name in full.namelist():
            path = Path(name)
            if path.suffix.lower() != ".avi" or path.parent.name not in labels:
                continue
            digest = sha256(full.read(name)).hexdigest()
            grouped[path.parent.name].append(digest)
            if original.get(path.name) == digest:
                matched.append(path.name)
        counts = {
            label: {"members": len(grouped[label]), "unique": len(set(grouped[label])),
                    "additional_unique": len(set(grouped[label]) - set(original.values()))}
            for label in labels
        }
        return {"course_members": len(original), "byte_identical_named_matches": len(matched),
                "classes": counts, "signer_metadata_members": [
                    name for name in full.namelist()
                    if Path(name).suffix.lower() in {".csv", ".json", ".tsv", ".xlsx", ".txt"}
                ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--original", default="archive_fastzip.zip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.archive, args.original, load_labels("data/labels.json"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print("Byte-identical matches:", result["byte_identical_named_matches"])


if __name__ == "__main__":
    main()
