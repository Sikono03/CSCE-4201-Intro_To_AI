"""Retrieve individually annotated ASLLVD videos for local research use."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np

from alphabet_data import ALPHABET
from dataset import write_json
from demo_models import sha256
from landmarks import make_holistic, process_frame
from paused_data import DATA, Recording, camera_input, write_cache


DIRECTORY = DATA / "asllvd"
CATALOG = ("https://www.bu.edu/asllrp/"
           "dai-asllvd-BU_glossing_with_variations_HS_information-extended-urls-RU.xlsx")
WORDS = {"SORRY": "SORRY", "THIRSTY": "THIRSTY", "HUNGRY/WISH": "HUNGRY", "HELLO": "HELLO",
         "WATER": "WATER", "YES": "YES", "IX-1p": "ME"}
VALIDATION = {"Naomi", "Tyler"}
XML = {"": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def catalog(path):
    with ZipFile(path) as workbook:
        strings = ["".join(x.itertext()) for x in ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    for row in sheet.findall("sheetData/row", XML):
        cells = {col: c for c in row if (col := c.get("r").rstrip("0123456789")) in {"C", "D", "E", "L", "O", "P"}}
        if cells.keys() != {"C", "D", "E", "L", "O", "P"}:
            continue
        def value(col):
            node = cells[col].find("v", XML)
            return strings[int(node.text)] if cells[col].get("t") == "s" else node.text
        signer, gloss, variant = (value(c) for c in "CDE")
        if gloss not in WORDS and (gloss not in (*ALPHABET, "J", "Z") or gloss != variant.rstrip("+")):
            continue
        formula = cells["L"].find("f", XML)
        url = re.search(r'"(http://csr\.bu\.edu/[^"]+\.mov)"', formula.text or "") if formula is not None else None
        if url:
            key = hashlib.sha256(url[1].encode()).hexdigest()[:16]
            yield {"label": WORDS.get(gloss, gloss), "source_gloss": gloss,
                   "signer": signer, "path": f"videos/{key}.mov",
                   "url": "https://" + re.sub(r"/+", "/", url[1][len("http://"):]),
                   "source_frames": int(value("P")) - int(value("O")) + 1, "leading": min(50, int(value("O")))}


def download(path, url, limit):
    if path.is_file():
        return
    with urlopen(url, timeout=20) as response:
        payload = response.read(limit + 1)
    if not 1000 < len(payload) <= limit:
        raise ValueError("Unexpected download size for ASLLVD")
    staged = path.with_suffix(".partial")
    staged.write_bytes(payload)
    staged.rename(path)


def acquire(directory, split, pronoun_only=False):
    (directory / "videos").mkdir(exist_ok=True, parents=True)
    download(directory / "catalog.xlsx", CATALOG, 4 * 1024 * 1024)
    rows = list({r["path"]: r for r in catalog(directory / "catalog.xlsx")
                 if (r["signer"] in VALIDATION) == (split == "val") and (r["label"] == "ME") == pronoun_only}.values())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda row: download(directory / row["path"], row["url"], 8 * 1024 * 1024), rows))
    write_json(directory / f"{split}.json", {"source": "ASLLVD", "clips": rows})
    print(split, len(rows), len({row["signer"] for row in rows}), flush=True)


def track(job):
    path, row = job
    capture = cv2.VideoCapture(str(path))
    start = max(0, row["leading"] - 4)
    stop = row["leading"] + row["source_frames"] + 4
    frames = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        with make_holistic() as tracker:
            for index in range(start, stop):
                if not capture.grab():
                    break
                if (index - start) % 2:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    break
                # The archived movie stacks the synchronized front view above the side view.
                front = image[:image.shape[0] // 2 - 5]
                frames.append(process_frame(camera_input(front), tracker)[1])
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No usable frames in {path.name}")
    return Recording(row["label"], row["signer"], "asllvd", sha256(path), 30., np.stack(frames))


def extract(directory, split):
    output = directory / f"{split}.npz"
    if output.exists():
        raise FileExistsError(output)
    rows = json.loads((directory / f"{split}.json").read_text())["clips"]
    jobs = [(directory / row["path"], row) for row in rows]
    with ProcessPoolExecutor(max_workers=2) as pool:
        write_cache(output, list(pool.map(track, jobs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--pronoun-only", action="store_true")
    parser.add_argument("--dir", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    if args.extract:
        extract(args.dir, args.split)
    else:
        acquire(args.dir, args.split, args.pronoun_only)
