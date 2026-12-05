"""Read an official ASL Citizen ZIP by byte range, for local research use."""

import argparse
from collections import defaultdict, deque
import csv
import io
import json
from pathlib import Path
import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

URL = ("https://download.microsoft.com/download/b/8/8/"
       "b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip")
SPLITS = ("train", "val", "test")
GLOSSES = ("HELLO", "NO", "SORRY", "THANKYOU", "YES")
SEED = 4201
PER_CLASS = {"train": 40, "val": 15, "test": 20}


class RangeReader:
    """Seekable read-only ZIP input with a bounded read-ahead cache."""

    def __init__(self, url=URL):
        self.url = url
        request = Request(url, headers={"Range": "bytes=0-0"})
        with urlopen(request, timeout=30) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or not content_range.startswith("bytes 0-0/"):
                raise OSError("The archive server does not supply bounded byte ranges")
            self.size = int(content_range.split("/")[-1])
            self.etag = response.headers.get("ETag")
        self.position = 0
        self.start = 0
        self.cache = b""

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the ZIP start")
        self.position = position
        return position

    def read(self, size=-1):
        stop = min(self.size, self.size if size < 0 else self.position + size)
        if self.position >= stop:
            return b""
        if not self.start <= self.position <= stop <= self.start + len(self.cache):
            end = min(self.size, max(stop, self.position + 65536)) - 1
            # Refuse accidental full-file responses or oversized reads.
            if end - self.position >= 32 * 1024 * 1024:
                raise OSError("ZIP range exceeds the 32 MiB read cap")
            headers = {"Range": f"bytes={self.position}-{end}"}
            if self.etag:
                headers["If-Match"] = self.etag
            for attempt in range(3):
                try:
                    with urlopen(Request(self.url, headers=headers), timeout=30) as response:
                        expected = f"bytes {self.position}-{end}/{self.size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise OSError("The server did not return the requested ZIP byte range")
                        content = response.read(end - self.position + 2)
                    if len(content) != end - self.position + 1:
                        raise OSError("Incomplete ZIP byte range")
                    break
                except HTTPError as error:
                    if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                        raise
                except (URLError, TimeoutError):
                    if attempt == 2:
                        raise
                time.sleep(2 ** attempt)
            self.start, self.cache = self.position, content
        data = self.cache[self.position - self.start:stop - self.start]
        self.position = stop
        return data


def split_rows(archive, split):
    content = archive.read(f"ASL_Citizen/splits/{split}.csv").decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(content)))


def select_rows(by_split, glosses=GLOSSES, limits=PER_CLASS, seed=SEED):
    rng = random.Random(seed)
    signer_splits, all_videos = {}, set()
    selected = {}
    for split in SPLITS:
        groups = defaultdict(lambda: defaultdict(list))
        for row in by_split[split]:
            signer, video, gloss = (row[key].strip() for key in ("Participant ID", "Video file", "Gloss"))
            if (not signer or Path(video).name != video or not video.endswith(".mp4")
                    or video in all_videos or signer_splits.setdefault(signer, split) != split):
                raise ValueError("Official split metadata contains invalid identities or overlap")
            all_videos.add(video)
            if gloss in glosses:
                groups[gloss][signer].append(video)
        selected[split] = []
        for gloss in glosses:
            signers = sorted(groups[gloss])
            rng.shuffle(signers)
            for signer in signers:
                rng.shuffle(groups[gloss][signer])
            queue = deque(signers)
            for _ in range(limits[split]):
                if not queue:
                    break
                signer = queue.popleft()
                videos = groups[gloss][signer]
                selected[split].append({"path": f"videos/{videos.pop()}", "label": gloss, "signer": signer})
                if videos:
                    queue.append(signer)
            if not signers:
                raise ValueError(f"{split}: no official entries for {gloss}")
    return selected


def fetch_subset(archive, destination, by_split, *, glosses=GLOSSES, limits=PER_CLASS):
    destination = Path(destination)
    selection = select_rows(by_split, glosses=glosses, limits=limits)
    manifest = destination / "manifest.json"
    plan = {"source": "ASL Citizen v1.0", "seed": SEED, "splits": selection}
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("Existing manifest differs. Use a new directory.")
    (destination / "videos").mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(plan, indent=2) + "\n")
    for split, rows in selection.items():
        print(f"{split}: {len(rows)} planned clips, {len({row['signer'] for row in rows})} signers", flush=True)
        # Read nearby ZIP members together. This does not change split membership.
        names = sorted((row["path"] for row in rows), key=lambda name: archive.getinfo(f"ASL_Citizen/{name}").header_offset)
        for number, name in enumerate(names, 1):
            target = destination / name
            info = archive.getinfo(f"ASL_Citizen/{name}")
            if not target.is_file() or target.stat().st_size != info.file_size:
                payload = archive.read(info)
                staged = target.with_suffix(".partial")
                staged.write_bytes(payload)
                staged.replace(target)
            if number % 25 == 0 or number == len(names):
                print(f"{split}: {number}/{len(names)} available", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["catalog", "fetch"])
    parser.add_argument("--out", type=Path, default=Path("data/research/citizen"))
    args = parser.parse_args()
    with ZipFile(RangeReader()) as archive:
        catalog = {split: split_rows(archive, split) for split in SPLITS}
        if args.action == "fetch":
            fetch_subset(archive, args.out, catalog)
            return
        for split in SPLITS:
            rows = catalog[split]
            print(split, len(rows), {label: sum(row["Gloss"] == label for row in rows)
                                    for label in (*"ABCDEFGHI", *GLOSSES)})


if __name__ == "__main__":
    main()
