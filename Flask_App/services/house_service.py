"""Boston house price prediction: read the 12 form values, check them, predict."""
import math

import numpy as np

import config
from services.model_loader import get_model


class InvalidHouseInputError(ValueError):
    """A form value is missing or wrong. The message is safe to show to the user."""


def parse_value(feature: config.Feature, raw) -> float:
    """Turn one form value (a string) into a valid number, or explain what is wrong."""
    text = str(raw if raw is not None else "").strip()
    if not text:
        raise InvalidHouseInputError(f"'{feature.label}' is required.")
    try:
        value = float(text)
    except ValueError:
        raise InvalidHouseInputError(f"'{feature.label}' must be a number.") from None
    if not math.isfinite(value) or value < 0:
        raise InvalidHouseInputError(f"'{feature.label}' must be zero or a positive number.")
    return value


def parse_features(form) -> list[float]:
    """All 12 values in TRAINING column order (a wrong order would give wrong prices with no error)."""
    return [parse_value(feature, form.get(feature.name)) for feature in config.HOUSE_FEATURES]


def predict_price(form) -> int:
    """Predicted price in dollars. Scaling happens inside the model (Normalization layer)."""
    features = np.array([parse_features(form)], dtype="float32")   # shape (1, 12)
    model = get_model(config.BOSTON_MODEL_PATH)
    price_in_thousands = float(model.predict(features, verbose=0)[0][0])
    return max(0, round(price_in_thousands * 1000))                # a price can't be negative
