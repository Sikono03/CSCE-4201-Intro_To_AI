"""Extract and audit separately grouped ASL recordings for experiments."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset import load_labels, sample_digest, write_json
from landmarks import FEATURES, SEQ_LEN, extract_video, make_holistic


SPLITS = ("train", "val", "test")


def validate_groups(splits, *, require_signers=True):
    if set(splits) != set(SPLITS) or any(not splits[name] for name in SPLITS):
        raise ValueError("Expected nonempty train, validation, and test partitions")
    seen = {key: {} for key in ("path", "video_sha256", "landmark_sha256", "recording", "signer")}
    for name in SPLITS:
        for row in splits[name]:
            path = row["path"]
            if Path(path).is_absolute() or ".." in Path(path).parts or not path:
                raise ValueError(f"Invalid local recording path: {path}")
            if require_signers and not row.get("signer"):
                raise ValueError("Signer identifiers required for this experiment")
            for key, registry in seen.items():
                value = row.get(key)
                if not value:
                    continue
                previous = registry.setdefault(value, name)
                if previous != name:
                    raise ValueError(f"Cross-split {key} overlap")
    for key in ("path", "video_sha256", "landmark_sha256"):
        values = [row[key] for rows in splits.values() for row in rows if key in row]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key} in the experiment")


def extract_recording(path, tracking_frames=None):
    with make_holistic(static=False) as tracker:
        return extract_video(path, tracker, tracking_frames=tracking_frames)


def prepare(manifest_path, labels_path, destination, *, workers=1, tracking_frames=None):
    manifest_path, destination = Path(manifest_path), Path(destination)
    labels = load_labels(labels_path)
    source = json.loads(manifest_path.read_text())
    validate_groups(source["splits"])
    if destination.exists():
        raise FileExistsError(f"Use a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if workers < 1 or tracking_frames is not None and tracking_frames < 2:
        raise ValueError("Use at least one worker and two tracking frames")
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with TemporaryDirectory(dir=destination.parent) as staging, pool as executor:
        work = Path(staging) / "prepared"
        work.mkdir()
        prepared = {"source": source["source"], "splits": {}, "exclusions": []}
        if tracking_frames:
            prepared["tracking_frames_per_clip_at_most"] = tracking_frames
        plan = {split: [] for split in SPLITS}
        for split, rows in source["splits"].items():
            for row in rows:
                if row["label"] not in labels:
                    raise ValueError(f"Unrecognized label: {row['label']}")
                path = (manifest_path.parent / row["path"]).resolve()
                if not path.is_relative_to(manifest_path.parent.resolve()):
                    raise ValueError("Recording path escapes the manifest directory")
                with path.open("rb") as video:
                    digest = hashlib.file_digest(video, "sha256").hexdigest()
                plan[split].append({**row, "video_sha256": digest})
        validate_groups(plan)

        for split in SPLITS:
            sequences, targets, kept = [], [], []
            paths = (manifest_path.parent / row["path"] for row in plan[split])
            extract = partial(extract_recording, tracking_frames=tracking_frames)
            outputs = executor.map(extract, paths) if executor else map(extract, paths)
            for i, (row, sequence) in enumerate(zip(plan[split], outputs), 1):
                if sequence is None or not np.isfinite(sequence).all() or not np.any(sequence[:, 99:]):
                    prepared["exclusions"].append({"split": split, "label": row["label"],
                                                   "reason": "unreadable_or_no_usable_hand_landmarks"})
                else:
                    sequences.append(sequence)
                    targets.append(labels.index(row["label"]))
                    kept.append({**row, "landmark_sha256": sample_digest(sequence)})
                if i % 10 == 0 or i == len(plan[split]):
                    print(f"{split} {i}/{len(plan[split])} processed; {len(kept)} kept", flush=True)
            if set(targets) != set(range(len(labels))):
                raise ValueError(f"{split}: at least one class has no usable clips")
            np.savez_compressed(work / f"{split}.npz", x=np.stack(sequences), y=np.array(targets))
            prepared["splits"][split] = kept
        validate_groups(prepared["splits"])
        write_json(work / "manifest.json", prepared)
        write_json(work / "labels.json", labels)
        work.rename(destination)


def load_partition(root, split, manifest, labels):
    with np.load(Path(root) / f"{split}.npz", allow_pickle=False) as values:
        x, y = values["x"], values["y"]
    rows = manifest["splits"][split]
    if (x.shape != (len(rows), SEQ_LEN, FEATURES) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.shape != (len(rows),) or y.dtype.kind not in "iu" or set(y) != set(range(len(labels)))):
        raise ValueError(f"{split}: invalid prepared arrays or unsupported classes")
    for sample, target, row in zip(x, y, rows):
        if labels[target] != row["label"] or sample_digest(sample) != row["landmark_sha256"]:
            raise ValueError(f"{split}: prepared landmarks or labels differ from manifest")
    return x, y


def aggregate(manifest):
    return {
        "source": manifest["source"],
        "splits": {
            split: {
                "samples": len(rows), "signers": len({row["signer"] for row in rows}),
                "classes": dict(sorted(Counter(row["label"] for row in rows).items())),
            }
            for split, rows in manifest["splits"].items()
        },
        "exclusions": manifest.get("exclusions", []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/research/citizen/manifest.json")
    parser.add_argument("--labels", default="research/labels_citizen.json")
    parser.add_argument("--out", default="data/research/citizen_landmarks")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tracking-frames", type=int, help="track uniformly sampled source frames per clip")
    args = parser.parse_args()
    prepare(args.manifest, args.labels, args.out, workers=args.workers, tracking_frames=args.tracking_frames)
    print(json.dumps(aggregate(json.loads((Path(args.out) / "manifest.json").read_text())), indent=2))


if __name__ == "__main__":
    main()
