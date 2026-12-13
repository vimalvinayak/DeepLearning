"""CIFAR-10 image prediction: check the upload, prepare it exactly like the training data, predict."""
import base64
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

import config
from services.model_loader import get_model


class InvalidImageError(ValueError):
    """The upload can't be used. The message is safe to show to the user."""


def check_file_type(filename: str) -> None:
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in config.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_IMAGE_EXTENSIONS))
        raise InvalidImageError(f"Please upload an image file ({allowed}).")


def load_image(image_bytes: bytes) -> Image.Image:
    """Open the upload in memory (never saved to disk) as a 3-channel RGB image."""
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as err:
        raise InvalidImageError("This file could not be read as an image.") from err


def preprocess(image: Image.Image) -> np.ndarray:
    """Same steps as training: 32x32, RGB, pixels scaled to 0-1, batch of one -> shape (1, 32, 32, 3)."""
    resized = image.resize(config.CIFAR_IMAGE_SIZE)
    pixels = np.asarray(resized, dtype="float32") / 255.0
    return np.expand_dims(pixels, axis=0)


def top_predictions(probabilities: np.ndarray, k: int) -> list[dict]:
    """The k most likely classes, highest first, e.g. [{"label": "cat", "confidence": 0.87}, ...]."""
    best = np.argsort(probabilities)[::-1][:k]
    return [{"label": config.CIFAR_CLASSES[i], "confidence": float(probabilities[i])} for i in best]


def make_preview(image: Image.Image) -> str:
    """Small PNG copy of the upload as a data URL, so the page can show it without saving a file."""
    preview = image.copy()
    preview.thumbnail(config.PREVIEW_SIZE)
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def predict_image(filename: str, image_bytes: bytes) -> dict:
    """Full flow: validate -> open -> preprocess -> predict. Returns predictions + a preview image."""
    check_file_type(filename)
    image = load_image(image_bytes)
    model = get_model(config.CIFAR_MODEL_PATH)
    probabilities = model.predict(preprocess(image), verbose=0)[0]
    return {"predictions": top_predictions(probabilities, config.TOP_K), "preview": make_preview(image)}
