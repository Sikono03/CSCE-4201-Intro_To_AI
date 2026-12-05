"""Retrieve a small fresh test corpus by range from the official PopSign archives."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import tarfile
from urllib.error import HTTPError

from citizen_subset import RangeReader
from dataset import write_json
from paused_data import DATA


SOURCE = "https://signdata.cc.gatech.edu/data/popsign_v1_0/game"
DESTINATION = DATA / "paused_popsign"
# Source prompt mappings. "want" is left unscored because WANT1 specifies a variant.
GLOSSES = ("go", "hello", "home", "hungry", "like", "me", "no", "please",
           "school", "thankyou", "thirsty", "water", "yes", "apple", "bird")
MEMBER_LIMIT = 60
MAX_CLIP = 8 * 1024 * 1024
SIGNER_LIMIT = 6


def url(split, gloss):
    return f"{SOURCE}/{split}/{gloss}.tar"


def signer_key(value):
    return value.removeprefix("gtsignstudy")


def inventory(split, gloss, max_clip=MAX_CLIP, members=MEMBER_LIMIT, prefixed_only=False):
    try:
        reader = RangeReader(url(split, gloss))
    except HTTPError as error:
        if error.code == 404:
            return gloss, []
        raise
    items = {}
    with tarfile.open(fileobj=reader, mode="r:") as archive:
        for member in islice(archive, members):
            if not member.isfile() or not 0 < member.size <= max_clip:
                continue
            name = Path(member.name).name
            if prefixed_only and not name.startswith("gtsignstudy"):
                continue
            label = re.escape(gloss)
            match = re.fullmatch(rf"((?:gtsignstudy)?\w+\.\d+)-{label}-[\d_.-]+\.mp4", name)
            if not match:
                continue
            signer = signer_key(match[1])
            key = hashlib.sha256(f"4201/{name}".encode()).hexdigest()
            row = dict(label=gloss.upper(), signer=signer, path=f"videos/{name}",
                       offset=member.offset_data, size=member.size, order=key)
            if signer not in items or key < items[signer]["order"]:
                items[signer] = row
    return gloss, list(items.values())


def choose_groups(by_gloss, limit=SIGNER_LIMIT, excluded=()):
    counts = Counter(row["signer"] for gloss, rows in by_gloss.items()
                     if gloss not in {"apple", "bird", "cat", "dog"} for row in rows if row["signer"] not in excluded)
    signers = set(sorted(counts, key=lambda signer: (-counts[signer], signer))[:limit])
    if len(signers) < 3:
        raise ValueError("PopSign metadata did not provide enough independent recording IDs")
    return {gloss: [row for row in rows if row["signer"] in signers] for gloss, rows in by_gloss.items()}


def download(root, split, gloss, rows):
    if not rows:
        return
    reader = RangeReader(url(split, gloss))
    for row in sorted(rows, key=lambda clip: clip["offset"]):
        target = root / row["path"]
        if target.is_file() and target.stat().st_size == row["size"]:
            continue
        reader.seek(row["offset"])
        content = reader.read(row["size"])
        if len(content) != row["size"]:
            raise OSError("PopSign returned an incomplete member")
        partial = target.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(target)
    print(f"{gloss}: {len(rows)} clips", flush=True)


def acquire(root, *, split="test", limit=SIGNER_LIMIT, exclude=(), compact=False,
            unseen_negatives=False, prefixed_only=False):
    glosses = (*GLOSSES, "cat", "dog") if unseen_negatives else GLOSSES
    path = root / "manifest.json"
    if path.is_file():
        manifest = json.loads(path.read_text())
        if manifest["source"] != f"{SOURCE}/{split}":
            raise ValueError("The existing corpus was downloaded from a different split")
        selected = {gloss: [row for row in manifest["clips"] if row["label"].lower() == gloss]
                    for gloss in glosses}
    else:
        max_clip = 5 * 1024 * 1024 if compact else MAX_CLIP
        members = 100 if unseen_negatives else MEMBER_LIMIT
        with ThreadPoolExecutor(max_workers=5) as pool:
            files = pool.map(lambda gloss: inventory(split, gloss, max_clip, members, prefixed_only), glosses)
            selected = choose_groups(dict(files), limit, exclude)
        manifest = {"source": f"{SOURCE}/{split}", "license": "CC BY 4.0", "selection": "at most 1 clip per signer and sign",
                    "clips": [row for rows in selected.values() for row in sorted(rows, key=lambda r: r["signer"])]}
        (root / "videos").mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: download(root, split, *item), selected.items()))
    print(f"Fresh recordings: {len(manifest['clips'])}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--signers", type=int, default=SIGNER_LIMIT)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--compact", action="store_true", help="cap individual videos for the adaptation experiment")
    parser.add_argument("--unseen-negatives", action="store_true", help="include two additional unsupported animal signs")
    parser.add_argument("--prefixed-only", action="store_true", help="replicate the prefixed files used in the first acquisition")
    args = parser.parse_args()
    if args.out == DESTINATION and (args.split != "test" or args.exclude or args.compact or args.unseen_negatives):
        parser.error("Use a separate destination for additional splits")
    exclusions = {signer_key(row["signer"]) for path in args.exclude for row in json.loads(path.read_text())["clips"]}
    acquire(args.out, split=args.split, limit=args.signers, exclude=exclusions, compact=args.compact,
            unseen_negatives=args.unseen_negatives, prefixed_only=args.prefixed_only)
