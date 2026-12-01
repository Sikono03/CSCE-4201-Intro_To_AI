import argparse, json
from pathlib import Path
import numpy as np
from landmarks import make_holistic, extract_video, SEQ_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--labels", default="data/labels.json")
    args = ap.parse_args()

    labels = json.load(open(args.labels))
    label_idx = {g: i for i, g in enumerate(labels)}

    for split in ["train", "val", "test"]:
        X, y = [], []
        vids = sorted(Path(args.raw, split).rglob("*.mp4"))
        print(f"[{split}] {len(vids)} videos")
        for n, v in enumerate(vids, 1):
            gloss = v.parent.name
            out_file = Path(args.out, split, gloss, v.stem + ".npy")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            if out_file.exists():
                seq = np.load(out_file)
            else:
                with make_holistic(static=False) as h:  # fresh tracker per video
                    seq = extract_video(v, h, SEQ_LEN)
                if seq is None:
                    print(f"  skipped (unreadable): {v}")
                    continue
                np.save(out_file, seq)
            X.append(seq); y.append(label_idx[gloss])
            if n % 20 == 0:
                print(f"  {n}/{len(vids)}")
        if X:
            np.save(Path(args.out, f"{split}_X.npy"), np.stack(X))
            np.save(Path(args.out, f"{split}_y.npy"), np.array(y, dtype=np.int64))
            print(f"[{split}] saved X={np.stack(X).shape}")


if __name__ == "__main__":
    main()