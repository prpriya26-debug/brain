"""Review the original MRI folders before training."""
import csv
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from pipeline import CLASSES, DATA, REPORT, decode
from prepare import MANIFEST


def explore():
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(12, 4), layout="constrained")
    for label, ax in zip(CLASSES, axes):
        row = next(r for r in rows if r["label"] == label and r["split"] == "fit")
        ax.imshow(decode(DATA / row["path"]))
        ax.set_title(label)
        ax.axis("off")
    fig.savefig(REPORT / "samples.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for offset, name in [(-.18, "Training"), (.18, "Testing")]:
        part = [r for r in rows if r["path"].startswith(name + "/")]
        sizes = Counter(r["size"] for r in part)
        counts = Counter(r["label"] for r in part)
        print(name, counts, len(sizes), "resolutions", sizes.most_common(3))
        bars = ax.bar(np.arange(4)+offset, [counts[c] for c in CLASSES], .36, label=name)
        ax.bar_label(bars, padding=2)
    ax.set_xticks(range(4), CLASSES)
    ax.set(ylabel="Images", title="Class counts in the original folders", ylim=(0, 1900))
    ax.legend(ncol=2)
    fig.savefig(REPORT / "distribution.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    explore()
