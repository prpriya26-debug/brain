"""Evaluate both H5 checkpoints in the saved split order."""
import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from pipeline import CLASSES, MODELS, NAMES, REPORT, load_checkpoint, predict
from prepare import MANIFEST, batches, dataset, digest


def evaluate(model, name, split):
    images, rows, y = dataset(split)
    predict(model, next(batches(images, rows)))  # warm-up outside timing
    start = perf_counter()
    scores = np.concatenate([predict(model, batch) for batch in batches(images, rows)])
    elapsed = perf_counter() - start
    labels = scores.argmax(axis=1)
    metrics = classification_report(y, labels, labels=range(len(CLASSES)),
                                    target_names=CLASSES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, labels, labels=range(len(CLASSES)))
    if matrix.sum() != len(y) or not np.isclose(matrix.trace()/len(y), metrics["accuracy"]):
        raise ValueError("Inconsistent confusion matrix")
    metrics.update(macro_f1=metrics["macro avg"]["f1-score"],
                   min_recall=min(metrics[c]["recall"] for c in CLASSES),
                   ms_per_image=elapsed * 1000 / len(y), matrix=matrix.tolist(),
                   size_mib=(MODELS / f"{name}.h5").stat().st_size / 2**20)
    print(split, name, "accuracy", metrics["accuracy"], "macro F1", metrics["macro_f1"], flush=True)
    if split == "test":
        print(classification_report(y, labels, target_names=CLASSES, zero_division=0, digits=4))
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(NAMES[name])
        fig.savefig(REPORT / f"{name}_matrix.png", dpi=140)
        plt.close(fig)
    return metrics


def evaluate_both():
    models = {}
    for key in NAMES:
        path = MODELS / f"{key}.h5"
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["split_sha256"] != digest(MANIFEST.read_bytes()):
            raise ValueError("Model and split versions differ. Use the matching split_v1.csv.")
        models[key] = load_checkpoint(path)
    val = {key: evaluate(model, key, "val") for key, model in models.items()}
    # Choose before test evaluation. Macro F1 gives each category equal weight.
    selected = max(val, key=lambda key: (val[key]["macro_f1"], val[key]["min_recall"], val[key]["accuracy"]))
    (REPORT / "selection.json").write_text(json.dumps(dict(selected=selected, validation=val), indent=2))
    test = {key: evaluate(model, key, "test") for key, model in models.items()}
    (REPORT / "test.json").write_text(json.dumps(test, indent=2))
    return selected, test


if __name__ == "__main__":
    evaluate_both()
