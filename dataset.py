"""Validate the inherited arrays and prepare an independent recording split."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from landmarks import FEATURES, SEQ_LEN, extract_video, make_holistic


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_labels(path):
    labels = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(labels, list) or len(labels) < 2
            or any(not isinstance(label, str) or not label.strip() for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Expected an ordered JSON list of unique nonempty labels")
    return labels


def load_split(directory, split, labels, *, allow_empty=False):
    directory = Path(directory)
    x = np.load(directory / f"{split}_X.npy", allow_pickle=False)
    y = np.load(directory / f"{split}_y.npy", allow_pickle=False)
    if x.ndim != 3 or x.shape[1:] != (SEQ_LEN, FEATURES) or len(x) == 0:
        raise ValueError(f"{split}: expected nonempty (N, {SEQ_LEN}, {FEATURES}), got {x.shape}")
    if x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"{split}: nonfinite or non-floating landmarks")
    with np.errstate(over="ignore"):
        x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all() or (not allow_empty and np.any(~np.any(x, axis=(1, 2)))):
        raise ValueError(f"{split}: empty landmarks or values outside float32 range")
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= len(labels)):
        raise ValueError(f"{split}: expected one valid integer label per sequence")
    return x, y.astype(np.int64, copy=False)


def sample_digest(sequence):
    return hashlib.sha256(np.ascontiguousarray(sequence, dtype="<f4").tobytes()).hexdigest()


def audit(directory, labels, inherited=False):
    directory = Path(directory)
    splits = ("train", "val", "test") if inherited or (directory / "val_X.npy").is_file() else ("train", "test")
    report = {"splits": {}, "shared_recordings": {}, "duplicate_sequences": [],
              "signer_ids_available": False}
    digests = defaultdict(list)
    recordings = defaultdict(set)
    manifest_path = directory / "recordings.json"
    manifest = json.loads(manifest_path.read_text()) if not inherited else None
    if manifest is not None:
        report["excluded"] = manifest.get("excluded", [])
        report["archive_sha256"] = manifest.get("archive_sha256")
    for split in splits:
        x, y = load_split(directory, split, labels, allow_empty=inherited)
        if inherited:
            files = sorted((directory / split).glob("*/*.npy"))
            if len(files) != len(x):
                raise ValueError(f"{split}: per-clip array count differs from aggregate")
            rows = []
            for i, file in enumerate(files):
                if labels[y[i]] != file.parent.name or not np.array_equal(x[i], np.load(file, allow_pickle=False)):
                    raise ValueError(f"{split}: aggregate row {i} does not match {file}")
                recording = file.stem.removesuffix("_a").removesuffix("_b")
                rows.append({"recording": recording, "label": file.parent.name})
        else:
            rows = manifest["splits"][split]
            if len(rows) != len(x):
                raise ValueError(f"{split}: recording manifest length mismatch")
        for i, row in enumerate(rows):
            if row["label"] != labels[y[i]]:
                raise ValueError(f"{split}: unexpected label at row {i}")
            digest = sample_digest(x[i])
            if not inherited and row["landmark_sha256"] != digest:
                raise ValueError(f"{split}: landmark digest mismatch for {row['recording']}")
            recordings[row["recording"]].add(split)
            if "video_sha256" in row:
                recordings[row["video_sha256"]].add(split)
            digests[digest].append({"split": split, "recording": row["recording"]})
        hand_frames = np.count_nonzero(np.any(x[..., 99:], axis=2), axis=1)
        empty = ~np.any(x, axis=(1, 2))
        counts = np.bincount(y, minlength=len(labels))
        report["splits"][split] = {
            "X_shape": list(x.shape), "y_shape": list(y.shape),
            "class_counts": dict(zip(labels, counts.tolist())),
            "missing_classes": [label for label, count in zip(labels, counts) if count == 0],
            "empty_sequences": int(empty.sum()),
            "empty_recordings": [row["recording"] for row, absent in zip(rows, empty) if absent],
            "invalid_labels": 0, "nonfinite_values": 0,
            "no_hand_sequences": int(np.count_nonzero(hand_frames == 0)),
            "hand_frames_min": int(hand_frames.min()), "hand_frames_max": int(hand_frames.max()),
        }
    report["duplicate_sequences"] = [rows for rows in digests.values() if len(rows) > 1]
    report["shared_recordings"] = {key: sorted(value) for key, value in recordings.items() if len(value) > 1}
    if not inherited:
        if report["shared_recordings"] or report["duplicate_sequences"]:
            raise ValueError("Recording overlap or exact duplicate landmarks")
        if report["splits"]["train"]["missing_classes"]:
            raise ValueError("Training split must include all configured labels")
    return report


def prepare(archive, output, labels):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as clips, TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        staged = work / "split"
        staged.mkdir()
        with Path(archive).open("rb") as source:
            manifest = {"archive_sha256": hashlib.file_digest(source, "sha256").hexdigest(),
                        "splits": {}, "excluded": []}
        video_hashes = {}
        for split, clip_no in (("train", 1), ("test", 2)):
            sequences, rows, indices = [], [], []
            for index, label in enumerate(labels):
                name = f"{label}_clip{clip_no}.avi"
                if Path(name).name != name:
                    raise ValueError(f"Invalid archive clip name {name}")
                if clips.namelist().count(name) != 1:
                    raise ValueError(f"Expected exactly one archive member named {name}")
                raw = clips.read(name)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in video_hashes:
                    original_name, original_label = video_hashes[digest]
                    if original_label != label:
                        raise ValueError(f"Conflicting labels on identical videos {original_name} and {name}")
                    manifest["excluded"].append({"recording": name, "label": label,
                                                 "identical_to": original_name, "video_sha256": digest})
                    print(f"Excluded {name}, identical to {original_name}", flush=True)
                    continue
                video_hashes[digest] = (name, label)
                path = work / name
                path.write_bytes(raw)
                with make_holistic(static=False) as tracker:
                    sequence = extract_video(path, tracker)
                path.unlink()
                if sequence is None:
                    raise ValueError(f"Could not decode {name}")
                sequences.append(sequence)
                indices.append(index)
                rows.append({"recording": name, "label": label, "video_sha256": digest,
                             "landmark_sha256": sample_digest(sequence)})
                print(f"{split} {name}", flush=True)
            np.save(staged / f"{split}_X.npy", np.stack(sequences))
            np.save(staged / f"{split}_y.npy", np.asarray(indices, dtype=np.int64))
            manifest["splits"][split] = rows
        write_json(staged / "recordings.json", manifest)
        audit(staged, labels)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit"))
    parser.add_argument("--archive", default="archive_fastzip.zip")
    parser.add_argument("--data", default="data/recording_split")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--inherited", action="store_true")
    parser.add_argument("--report")
    args = parser.parse_args()
    labels = load_labels(args.labels)
    if args.action == "prepare":
        prepare(args.archive, args.data, labels)
    report = audit(args.data, labels, args.inherited)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
