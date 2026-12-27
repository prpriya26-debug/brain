"""Train the two classifiers without using the test split for model selection."""
import csv
import json
import platform
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras as k
from tensorflow.keras import layers as L

from pipeline import MODELS, REPORT, CLASSES, SEED, NAMES, SIZE
from prepare import dataset, batches, MANIFEST, digest

INPUT = (*SIZE, 3)


def augmentation():
    # The transformed view is only generated for the fitting partition.
    return k.Sequential([
        L.RandomFlip("horizontal_and_vertical"),
        L.RandomRotation(.04, fill_mode="nearest"),
        L.RandomTranslation(.06, .06, fill_mode="nearest"),
        L.RandomZoom(.08, fill_mode="nearest"),
        L.RandomBrightness(.12, value_range=(0., 1.)),
    ])


def cnn():
    # Downsample inside the checkpoint to keep CPU training inexpensive.
    net = k.Sequential([k.Input(INPUT), L.Resizing(64, 64)], name="custom_cnn")
    for width in (16, 32, 64):
        net.add(L.Conv2D(width, 3, padding="same", use_bias=False))
        net.add(L.BatchNormalization())
        net.add(L.Activation("relu"))
        net.add(L.MaxPooling2D())
    net.add(L.Flatten())
    net.add(L.Dense(96, activation="relu"))
    net.add(L.Dropout(.4))
    net.add(L.Dense(len(CLASSES), activation="softmax"))
    return net


def backbone():
    base = k.applications.MobileNetV2(weights="imagenet", include_top=False,
                                     input_shape=INPUT, pooling="avg")
    base.trainable = False
    # External inputs stay in [0,1]. MobileNetV2 receives [-1,1].
    return k.Sequential([k.Input(INPUT), L.Rescaling(2., offset=-1.), base], name="features")


def head():
    return k.Sequential([k.Input((1280,)), L.BatchNormalization(), L.Dropout(.3),
                         L.Dense(128, activation="relu"), L.Dropout(.35),
                         L.Dense(len(CLASSES), activation="softmax")], name="classifier")


def history_plot(name):
    with (REPORT / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        for prefix, title in [("", "Fitting"), ("val_", "Validation")]:
            ax.plot(range(1, len(rows)+1), [float(r[prefix+metric]) for r in rows], "o-", label=title)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.suptitle(NAMES[name])
    fig.savefig(REPORT / f"{name}.png", dpi=140)
    plt.close(fig)


def fit(name, net, x, y, val, epochs, lr, features=None):
    path = REPORT / f"{name}.best.keras"
    net.compile(k.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        k.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        k.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
        k.callbacks.CSVLogger(REPORT / f"{name}.csv"),
    ]
    hist = net.fit(x, y, validation_data=val, epochs=epochs, batch_size=48,
                   callbacks=callbacks, verbose=2).history
    winner = k.models.load_model(path, compile=False)
    best = int(np.argmin(hist["val_loss"]))
    full = winner if features is None else k.Sequential([k.Input(INPUT), features, winner])
    target = MODELS / f"{name}.h5"
    full.save(target, include_optimizer=False)
    meta = dict(classes=CLASSES, seed=SEED, epoch=best+1, val_loss=hist["val_loss"][best],
                val_accuracy=hist["val_accuracy"][best], split_sha256=digest(MANIFEST.read_bytes()),
                python=platform.python_version(), packages={p: version(p) for p in
                ["tensorflow", "keras", "numpy", "pillow", "scikit-learn"]})
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    history_plot(name)
    print(name, meta, flush=True)


def extract(net, split, augment=False):
    x, rows, y = dataset(split)
    views = [False, True] if augment else [False]
    transform = augmentation()
    outputs = []
    for view in views:
        for i, batch in enumerate(batches(x, rows)):
            if view:
                batch = transform(batch, training=True)
            outputs.append(np.asarray(net(batch, training=False)))
            if i % 25 == 0:
                print(split, "augmented" if view else "original", i*32, flush=True)
    return np.concatenate(outputs), np.tile(y, len(views))


def train_cnn():
    # Use identical downsampling for cached fitting images and the exported model.
    net = cnn()
    resizer = net.layers[0]
    x, y = extract(resizer, "fit")
    val = extract(resizer, "val")
    aug = augmentation()
    views = np.concatenate([np.asarray(aug(x[i:i+48], training=True)) for i in range(0, len(x), 48)])
    small = k.Sequential([k.Input((64, 64, 3)), *net.layers[1:]], name="cnn_blocks")
    resize = k.Sequential([k.Input(INPUT), L.Resizing(64, 64)], name="resize")
    fit("custom_cnn", small, np.concatenate([x, views]), np.tile(y, 2), val, 12, .001, resize)


def train_transfer():
    frozen = backbone()
    x, y = extract(frozen, "fit", augment=True)
    val = extract(frozen, "val")
    fit("transfer_model", head(), x, y, val, 18, .001, frozen)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["both", *NAMES], default="both")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    for name, run in zip(NAMES, (train_cnn, train_transfer)):
        if args.model in ("both", name):
            k.utils.set_random_seed(SEED)
            run()
