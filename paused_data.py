"""Build full-rate webcam-equivalent landmark tracks for the paused decoder."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from demo_models import ROOT, sha256
from landmarks import FEATURES, make_holistic, process_frame


DATA = ROOT / "data/research"
DEVELOPMENT = DATA / "paused_development.npz"
FRESH = DATA / "paused_popsign.npz"
DEV_SOURCES = ("vocabulary", "citizen", "vocabulary_other")


@dataclass(frozen=True)
class Recording:
    label: str
    signer: str
    source: str
    digest: str
    fps: float
    frames: np.ndarray


def camera_input(frame, max_width=640):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    return cv2.resize(frame, (max_width, max(1, round(height * max_width / width))), interpolation=cv2.INTER_AREA)


def decode_recording(job, tracking_fps=None):
    filename, label, signer, source = job
    capture = cv2.VideoCapture(str(filename))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot decode source recording for {label}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        stride = max(1, ceil(round(fps, 2) / tracking_fps)) if tracking_fps else 1
        with make_holistic() as holistic:
            while True:
                if not capture.grab():
                    break
                if len(frames) % stride == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                    _, vector = process_frame(camera_input(frame), holistic)
                # Keep the recorder's original timeline for pause lengths.
                frames.append(vector)
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No readable frames for {label}")
    return Recording(label, signer, source, sha256(filename), float(fps), np.stack(frames))


def collect_development():
    jobs = []
    for source in DEV_SOURCES:
        directory = DATA / source
        manifest = json.loads((directory / "manifest.json").read_text())
        for row in manifest["splits"]["val"]:
            jobs.append((directory / row["path"], row["label"], row["signer"], source))
    return jobs


def collect_external(root):
    manifest = json.loads((root / "manifest.json").read_text())
    return [(root / row["path"], row["label"], row["signer"], "popsign")
            for row in manifest["clips"]]


def write_cache(destination, recordings, tracking_fps=None):
    if destination.exists():
        raise FileExistsError("Use a new path to preserve the existing recording cache")
    destination.parent.mkdir(exist_ok=True, parents=True)
    frames = np.concatenate([row.frames for row in recordings])
    offsets = np.cumsum([0] + [len(row.frames) for row in recordings])
    with NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as work:
        np.savez_compressed(work, frames=frames, offsets=offsets,
                            labels=[row.label for row in recordings], signers=[row.signer for row in recordings],
                            sources=[row.source for row in recordings], digests=[row.digest for row in recordings],
                            fps=[row.fps for row in recordings], tracking_fps=tracking_fps or 0.)
        pending = Path(work.name)
    pending.rename(destination)


def read_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        frames, offsets = archive["frames"], archive["offsets"]
        labels, signers, sources = (archive[key] for key in ("labels", "signers", "sources"))
        digests, fps = archive["digests"], archive["fps"]
    if (frames.ndim != 2 or frames.shape[1] != FEATURES or not np.isfinite(frames).all()
            or len(offsets) != len(labels) + 1 or offsets[0] != 0 or offsets[-1] != len(frames)
            or np.any(np.diff(offsets) < 1) or len(set(digests)) != len(digests)):
        raise ValueError("Invalid or duplicate paused recording data")
    return [Recording(str(label), str(signer), str(source), str(digest), float(rate), frames[start:stop])
            for label, signer, source, digest, rate, start, stop
            in zip(labels, signers, sources, digests, fps, offsets[:-1], offsets[1:], strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("development", "popsign"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--corpus", type=Path, default=DATA / "paused_popsign")
    parser.add_argument("--tracking-fps", type=float, help="track sampled frames and preserve the original timeline")
    args = parser.parse_args()
    if args.source == "development":
        jobs, destination = collect_development(), args.out or DEVELOPMENT
    else:
        if args.corpus != DATA / "paused_popsign" and not args.out:
            parser.error("Choose a separate output path for the additional corpus")
        jobs, destination = collect_external(args.corpus), args.out or FRESH
    if destination.exists():
        parser.error("The output already exists")
    if args.tracking_fps is not None and args.tracking_fps <= 0:
        parser.error("Tracking FPS must be positive")
    recordings = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(partial(decode_recording, tracking_fps=args.tracking_fps), jobs):
            recordings.append(item)
            if len(recordings) % 10 == 0 or len(recordings) == len(jobs):
                print(f"Processed {len(recordings)}/{len(jobs)}", flush=True)
    write_cache(destination, recordings, args.tracking_fps)
