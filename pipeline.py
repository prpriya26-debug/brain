"""Shared label order, image decoding and inference contract."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BRAIN_DATA", ROOT / "data"))
MODELS = ROOT / "models"
REPORT = ROOT / "results"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SIZE = (224, 224)
SEED = 4207
NAMES = {"custom_cnn": "Custom CNN", "transfer_model": "MobileNetV2"}


def decode(source):
    with Image.open(source) as im:
        if im.format not in ("JPEG", "PNG") or im.width * im.height > 16_000_000:
            raise ValueError("Use a JPEG or PNG of at most 16 megapixels.")
        im.load()
        return im.convert("RGB")


def pixels(image):
    return np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.NEAREST))


def normalize(array):
    return np.asarray(array, dtype=np.float32) / 255.0


def preprocess_image(image):
    return normalize(pixels(image))[None, ...]


def load_checkpoint(path):
    from tensorflow import keras
    path = Path(path)
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(f"Missing checkpoint or Git LFS pointer: {path.name}. Run git lfs pull.")
    if json.loads(path.with_suffix(".json").read_text())["classes"] != CLASSES:
        raise ValueError("Checkpoint label order does not match the app.")
    try:
        model = keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise ValueError(f"Cannot read {path.name}. Check the file and install requirements.txt (Keras 3.14.1).") from exc
    if model.input_shape[1:] != (*SIZE, 3) or model.output_shape[-1] != len(CLASSES):
        raise ValueError("Unexpected checkpoint dimensions.")
    return model


def predict(model, x):
    scores = np.asarray(model(x, training=False))
    if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid model output.")
    return scores
