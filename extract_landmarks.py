import argparse
import json
from pathlib import Path

import numpy as np

from landmarks import FEATURES, SEQ_LEN, extract_video, make_holistic

VIDEO_EXTS = {".avi", ".mp4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--labels", default="data/labels.json")
    args = ap.parse_args()

    with open(args.labels) as f:
        labels = json.load(f)
    label_idx = {g: i for i, g in enumerate(labels)}

    for split in ["train", "val", "test"]:
        X, y = [], []
        vids = sorted(
            p for p in Path(args.raw, split).rglob("*")
            if p.suffix.lower() in VIDEO_EXTS
        )
        print(f"[{split}] {len(vids)} videos")
        for n, v in enumerate(vids, 1):
            gloss = v.parent.name
            out_file = Path(args.out, split, gloss, v.stem + ".npy")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            seq = None
            if out_file.exists():
                seq = np.load(out_file)
                if seq.shape != (SEQ_LEN, FEATURES):
                    seq = None  # stale file, recompute
            if seq is None:
                # fresh tracker per video
                with make_holistic(static=False) as h:
                    seq = extract_video(v, h, SEQ_LEN)
                if seq is None:
                    print(f"  skipped (unreadable): {v}")
                    continue
                np.save(out_file, seq)
            X.append(seq)
            y.append(label_idx[gloss])
            if n % 20 == 0:
                print(f"  {n}/{len(vids)}")
        if X:
            np.save(Path(args.out, f"{split}_X.npy"), np.stack(X))
            np.save(
                Path(args.out, f"{split}_y.npy"),
                np.array(y, dtype=np.int64),
            )
            print(f"[{split}] saved X={np.stack(X).shape}")


if __name__ == "__main__":
    main()