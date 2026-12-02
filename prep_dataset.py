import argparse
import json
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2

EXTS = {".avi", ".mp4"}


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def write_frames(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to the dataset zip")
    ap.add_argument("--src", default="data/wlasl_extracted")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    if args.zip:
        print(f"Unzipping {args.zip} ...")
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(args.src)

    videos = sorted(
        p for p in Path(args.src).rglob("*") if p.suffix.lower() in EXTS
    )
    print(f"Found {len(videos)} videos")
    if not videos:
        raise SystemExit("No videos found.")

    counts = defaultdict(lambda: defaultdict(int))
    signs = set()
    for v in videos:
        m = re.match(r"^(.+)_clip(\d+)$", v.stem)
        if not m:
            print(f"  skipped (name not SIGN_clipN): {v.name}")
            continue
        sign, clip = m.group(1), int(m.group(2))
        signs.add(sign)
        if clip != 2:
            dst = Path(args.out, "train", sign, v.name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(v, dst)
            counts[sign]["train"] += 1
            continue
        frames, fps = read_frames(v)
        if len(frames) < 2:
            print(f"  skipped (too short): {v.name}")
            continue
        mid = len(frames) // 2
        write_frames(
            frames[:mid], Path(args.out, "val", sign, f"{v.stem}_a.avi"), fps
        )
        write_frames(
            frames[mid:], Path(args.out, "test", sign, f"{v.stem}_b.avi"), fps
        )
        counts[sign]["val"] += 1
        counts[sign]["test"] += 1

    Path("data").mkdir(exist_ok=True)
    with open("data/labels.json", "w") as f:
        json.dump(sorted(signs), f, indent=2)
    print(f"\n{'sign':<12}{'train':>7}{'val':>6}{'test':>6}")
    for s in sorted(signs):
        c = counts[s]
        print(f"{s:<12}{c['train']:>7}{c['val']:>6}{c['test']:>6}")


if __name__ == "__main__":
    main()