import argparse, json, shutil, zipfile
from collections import defaultdict
from pathlib import Path


def find_one(root, pattern):
    hits = list(Path(root).rglob(pattern))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="path to the dataset zip")
    ap.add_argument("--src", default="data/wlasl_extracted", help="extraction dir / unzipped dataset")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n-signs", type=int, default=15)
    ap.add_argument("--glosses", nargs="*", help="explicit list of glosses (overrides auto-pick)")
    args = ap.parse_args()

    if args.zip:
        print(f"Unzipping {args.zip} ...")
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(args.src)

    meta_path = find_one(args.src, "WLASL_v0.3.json") or find_one(args.src, "WLASL*.json")
    if meta_path is None:
        raise SystemExit("Could not find WLASL_v0.3.json inside the dataset.")
    videos = {p.stem: p for p in Path(args.src).rglob("*.mp4")}
    print(f"Found {len(videos)} videos, metadata: {meta_path}")

    meta = json.load(open(meta_path))
    # Only count instances whose video file actually exists (many WLASL links are dead)
    avail = {e["gloss"]: [i for i in e["instances"] if i["video_id"] in videos] for e in meta}

    if args.glosses:
        chosen = args.glosses
    else:
        ranked = sorted(avail, key=lambda g: len(avail[g]), reverse=True)
        chosen = ranked[: args.n_signs]
    print("Selected signs:", chosen)

    counts = defaultdict(lambda: defaultdict(int))
    for g in chosen:
        for inst in avail.get(g, []):
            split = inst["split"]  # WLASL provides train / val / test
            dst = Path(args.out) / split / g
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(videos[inst["video_id"]], dst / f"{inst['video_id']}.mp4")
            counts[g][split] += 1

    Path("data").mkdir(exist_ok=True)
    json.dump(sorted(chosen), open("data/labels.json", "w"), indent=2)
    print(f"\n{'sign':<15}{'train':>7}{'val':>6}{'test':>6}")
    for g in sorted(chosen):
        c = counts[g]
        print(f"{g:<15}{c['train']:>7}{c['val']:>6}{c['test']:>6}")


if __name__ == "__main__":
    main()