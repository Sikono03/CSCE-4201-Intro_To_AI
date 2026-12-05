"""Acquire additional signer-separated PopSign clips for the word motion expert."""

from concurrent.futures import ThreadPoolExecutor
import json

from dataset import write_json
from paused_data import DATA
from popsign_holdout import SOURCE, download, inventory, signer_key


DIRECTORY = DATA / "focus_words"
GLOSSES = ("hungry", "thirsty", "hello", "water", "yes", "like", "no", "please")
PREVIOUS = ("paused_popsign", "paused_adapt_train", "paused_adapt_val", "paused_adapt_test")


def plan(inventories, excluded):
    permitted = {row["signer"] for rows in inventories.values() for row in rows} - set(excluded)
    priority = {row["signer"] for row in inventories["hungry"]} & {row["signer"] for row in inventories["thirsty"]}
    coverage = {signer: sum(any(row["signer"] == signer for row in rows) for rows in inventories.values())
                for signer in permitted}
    ordered = sorted(permitted, key=lambda signer: (signer not in priority, -coverage[signer], signer))
    if len(ordered) < 9 or len(priority & permitted) < 6:
        raise ValueError("Too few new signers with both target signs")
    groups = {"test": set(ordered[:4]), "val": set(ordered[4:7]), "train": set(ordered[7:15])}
    return {split: [row for rows in inventories.values() for row in rows if row["signer"] in signers]
            for split, signers in groups.items()}


def acquire():
    plan_path = DIRECTORY / "partitions.json"
    if plan_path.exists():
        groups = json.loads(plan_path.read_text())
    else:
        excluded = {signer_key(row["signer"]) for folder in PREVIOUS
                    for row in json.loads((DATA / folder / "manifest.json").read_text())["clips"]}
        with ThreadPoolExecutor(max_workers=6) as pool:
            inventories = dict(pool.map(lambda code: inventory("train", code, max_clip=6 * 1024 * 1024, members=145),
                                        GLOSSES))
        groups = plan(inventories, excluded)
        DIRECTORY.mkdir(parents=True)
        write_json(plan_path, groups)
    for split in ("train", "val", "test"):
        rows = groups[split]
        folder = DIRECTORY / split
        (folder / "videos").mkdir(exist_ok=True, parents=True)
        write_json(folder / "manifest.json", {"source": f"{SOURCE}/train", "license": "CC BY 4.0", "clips": rows})
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda code: download(folder, "train", code, [r for r in rows if r["label"].lower() == code]),
                          GLOSSES))
        print(split, len(rows), len({row["signer"] for row in rows}), flush=True)


if __name__ == "__main__":
    acquire()
