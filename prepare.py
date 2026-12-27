"""Keep one representative per pixel group, prioritizing the original test split."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from pipeline import DATA, ROOT, REPORT, CLASSES, SEED, decode, pixels, normalize

MANIFEST = ROOT / "split_v1.csv"
CACHE = ROOT / ".images.npy"


def check(rows):
    for key in ("pixels", "input_hash"):
        groups = [set(r[key] for r in rows if r["split"] == s) for s in ("fit", "val", "test")]
        if sum(map(len, groups)) != len(set.union(*groups)) or sum(map(len, groups)) != len(rows):
            raise ValueError(f"Duplicate {key} in the active split")
    for s in ("fit", "val", "test"):
        if {r["label"] for r in rows if r["split"] == s} != set(CLASSES):
            raise ValueError(f"Missing class in {s}")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def prepare():
    files = sorted((p for p in DATA.glob("*/*/*") if p.suffix.lower() in {".jpg", ".png", ".jpeg"}),
                   key=lambda p: p.relative_to(DATA).as_posix())
    if not files:
        raise FileNotFoundError(DATA)
    rows, seen = [], {}
    cache = np.lib.format.open_memmap(CACHE, mode="w+", dtype="uint8", shape=(len(files), 224, 224, 3))
    for i, path in enumerate(files):
        image = decode(path)
        arr = pixels(image)
        cache[i] = arr
        raw = digest(str(image.size).encode() + image.tobytes())
        resized = digest(arr.tobytes())
        label = path.parent.name
        if label not in CLASSES or path.parents[1].name not in ("Testing", "Training"):
            raise ValueError(path)
        duplicate = resized in seen
        if seen.setdefault(resized, label) != label:
            raise ValueError(f"Conflicting labels for {path}")
        split = "test" if path.parents[1].name == "Testing" else "fit"
        rows.append(dict(index=i, path=path.relative_to(DATA).as_posix(), label=label,
                         split="excluded" if duplicate else split, pixels=raw,
                         input_hash=resized, size=f"{image.width}x{image.height}"))
        if i % 1000 == 0:
            print(i, path, flush=True)
    cache.flush()
    pool = [r for r in rows if r["split"] == "fit"]
    _, valid = train_test_split(pool, test_size=.2, random_state=SEED, stratify=[r["label"] for r in pool])
    for r in valid:
        r["split"] = "val"
    check([r for r in rows if r["split"] != "excluded"])
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    REPORT.mkdir(exist_ok=True)
    counts = {s: dict(Counter(r["label"] for r in rows if r["split"] == s))
              for s in ("fit", "val", "test", "excluded")}
    print(counts)
    (REPORT / "counts.json").write_text(json.dumps(counts, indent=2))


def dataset(split):
    with MANIFEST.open() as f:
        active = [r for r in csv.DictReader(f) if r["split"] != "excluded"]
    check(active)
    rows = [r for r in active if r["split"] == split]
    if not rows:
        raise ValueError(split)
    x = np.load(CACHE, mmap_mode="r")
    return x, rows, np.array([CLASSES.index(r["label"]) for r in rows])


def batches(x, rows, batch=32):
    for i in range(0, len(rows), batch):
        part = rows[i:i+batch]
        images = x[[int(r["index"]) for r in part]]
        if any(digest(a.tobytes()) != r["input_hash"] for a, r in zip(images, part)):
            raise ValueError("Cache mismatch. Run prepare.py again.")
        yield normalize(images)


if __name__ == "__main__":
    prepare()
