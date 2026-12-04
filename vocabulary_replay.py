"""Build a local paused rehearsal from actual validation recordings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vocabulary_data import DESTINATION


def choose_clips(manifest, glosses):
    by_signer = {}
    for row in manifest["splits"]["val"]:
        by_signer.setdefault(row["signer"], {}).setdefault(row["label"], []).append(row["path"])
    for clips in by_signer.values():
        if all(len(clips.get(gloss, ())) >= glosses.count(gloss) for gloss in set(glosses)):
            return [clips[gloss].pop(0) for gloss in glosses]
    raise ValueError("No validation signer has a distinct recording for every requested token")


def make_replay(root, glosses, destination):
    if destination.exists():
        raise FileExistsError(f"Use a new replay path: {destination}")
    clips = choose_clips(json.loads((root / "manifest.json").read_text()), glosses)
    size = (640, 480)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    try:
        if not writer.isOpened():
            raise OSError("Could not open a local MP4 writer")
        gap = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        for clip in clips:
            path = (root / clip).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Validation clip path escapes the local corpus")
            capture = cv2.VideoCapture(str(path))
            seen = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    writer.write(cv2.resize(frame, size))
                    seen += 1
            finally:
                capture.release()
            if not seen:
                raise ValueError("A rehearsal clip could not be decoded")
            for _ in range(15):
                writer.write(gap)
    finally:
        writer.release()
    partial.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glosses", nargs="+")
    parser.add_argument("--corpus", type=Path, default=DESTINATION)
    parser.add_argument("--out", type=Path, default=Path("data/research/rehearsal.mp4"))
    args = parser.parse_args()
    if args.out.suffix != ".mp4":
        parser.error("Choose an MP4 output path")
    make_replay(args.corpus, args.glosses, args.out)
    print(f"Saved a local validation replay to {args.out}")


if __name__ == "__main__":
    main()
