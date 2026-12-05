"""Extract signer-separated ASL-HG hand landmarks for the static letter expert."""

import argparse
import hashlib
from pathlib import Path
import re
import string
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

from paused_data import DATA


ALPHABET = tuple(letter for letter in string.ascii_uppercase if letter not in "JZ")
DIRECTORY = DATA / "asl_hg"
PARTITIONS = {"train": set(range(1, 7)), "val": {7, 8}, "test": {9, 10}}


def image_hand(image, tracker):
    height, width = image.shape[:2]
    border = round(.15 * max(height, width))
    padded = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT)
    found = tracker.process(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))
    hand = np.zeros((21, 3), dtype=np.float32)
    if found.multi_hand_landmarks:
        hand[:] = [(x.x, x.y, x.z) for x in found.multi_hand_landmarks[0].landmark]
    return hand


def extract(directory, split, samples=10):
    import pyarrow.parquet as parquet

    output = directory / f"{split}.npz"
    if output.exists():
        raise FileExistsError(output)
    source = directory / f"{'test' if split == 'test' else 'train'}.parquet"
    data, seen = [], set()
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=0, min_detection_confidence=.45) as tracker:
        for batch in parquet.ParquetFile(source).iter_batches(batch_size=128):
            frame = batch.to_pydict()
            for image, label, participant in zip(frame["image"], frame["label"], frame["participant_id"], strict=True):
                if label < 10 or string.ascii_uppercase[label - 10] not in ALPHABET:
                    continue
                token = string.ascii_uppercase[label - 10]
                match = re.fullmatch(r"P(\d+)_([A-Z]|[0-9])_(\d+)\.jpg", Path(image["path"]).name, re.I)
                if not match or participant != f"P{match[1]}" or token != match[2].upper():
                    raise ValueError("ASL-HG metadata differs from the original image filename")
                if int(match[1]) not in PARTITIONS[split] or int(match[3]) % (100 // samples):
                    continue
                digest = hashlib.sha256(image["bytes"]).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                rgb = cv2.imdecode(np.frombuffer(image["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
                if rgb is None:
                    raise ValueError(f"Unreadable ASL-HG image {image['path']}")
                hand = image_hand(rgb, tracker)
                data.append((hand, token, participant, digest))
    hands, labels, signers, hashes = zip(*data, strict=True)
    if set(labels) != set(ALPHABET) or len(set(hashes)) != len(hashes):
        raise ValueError("Alphabet cohort has missing classes or duplicate photos")
    np.savez_compressed(output, hands=np.stack(hands), labels=labels, signers=signers, digests=hashes)
    print(split, len(data), len(set(signers)), int(np.any(hands, axis=(1, 2)).sum()), flush=True)


def extract_training_videos(directory):
    """Read held frames from training-only SignAlphaSet letter recordings."""
    output = directory / "training_videos.npz"
    if output.exists():
        raise FileExistsError(output)
    hands, labels, video_hashes = [], [], set()
    with (ZipFile(DATA / "signalpha_archive.zip") as source, TemporaryDirectory(dir=directory) as temp,
          mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                  model_complexity=0, min_detection_confidence=.45) as tracker):
        for label in ALPHABET:
            for number in (3, 5, 8, 10):
                name = f"{label}_clip{number}.avi"
                payload = source.read(f"ASL_dynamic/{label}/{name}")
                digest = hashlib.sha256(payload).hexdigest()
                if digest in video_hashes:
                    continue
                video_hashes.add(digest)
                path = Path(temp) / name
                path.write_bytes(payload)
                camera = cv2.VideoCapture(str(path))
                try:
                    size = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
                    for fraction in (.40, .50, .60, .70):
                        camera.set(cv2.CAP_PROP_POS_FRAMES, round((size - 1) * fraction))
                        ok, frame = camera.read()
                        if ok and np.any(hand := image_hand(frame, tracker)):
                            hands.append(hand)
                            labels.append(label)
                finally:
                    camera.release()
    np.savez_compressed(output, hands=np.stack(hands), labels=labels, video_hashes=sorted(video_hashes))
    print("SignAlphaSet", len(video_hashes), "videos", len(hands), "detected frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=(*PARTITIONS, "training-videos"))
    parser.add_argument("--dir", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    if args.split == "training-videos":
        extract_training_videos(args.dir)
    else:
        extract(args.dir, args.split)
