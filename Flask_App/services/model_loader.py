"""Loads each Keras model ONCE and reuses it: loading takes seconds, predicting takes milliseconds."""
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's info messages in the console

import keras  # noqa: E402  (imported after the setting above on purpose)


@lru_cache(maxsize=None)
def get_model(path: Path):
    """Return the model saved at `path`. The first call loads it; later calls reuse the same object."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return keras.models.load_model(str(path))
