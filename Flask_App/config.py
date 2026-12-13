"""All app settings in one place: model paths, upload rules, class names and form fields."""
from pathlib import Path
from typing import NamedTuple

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CIFAR_MODEL_PATH = MODELS_DIR / "cifar10_cnn.keras"
BOSTON_MODEL_PATH = MODELS_DIR / "boston_price.keras"

# ---- Image upload rules ----
MAX_UPLOAD_MB = 5
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# ---- CIFAR-10 (same order as training: index 0 = airplane ... 9 = truck) ----
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
CIFAR_IMAGE_SIZE = (32, 32)   # the model was trained on 32x32 colour images
TOP_K = 3                     # show the 3 most likely classes
PREVIEW_SIZE = (256, 256)     # small copy of the upload shown on the page


# ---- Boston house price: the 12 inputs, in the SAME ORDER as training (column B was dropped) ----
class Feature(NamedTuple):
    name: str       # column name used in training
    label: str      # plain-English label shown on the form
    example: float  # typical value (training median), pre-filled on the form


HOUSE_FEATURES = [
    Feature("CRIM", "Crime rate per person", 0.27),
    Feature("ZN", "Land zoned for large lots (%)", 0.0),
    Feature("INDUS", "Business (non-retail) land (%)", 9.69),
    Feature("CHAS", "Next to the river (1 = yes, 0 = no)", 0),
    Feature("NOX", "Air pollution (NOx level)", 0.538),
    Feature("RM", "Average rooms per house", 6.2),
    Feature("AGE", "Homes built before 1940 (%)", 78.5),
    Feature("DIS", "Distance to job centres", 3.14),
    Feature("RAD", "Highway access index", 5),
    Feature("TAX", "Property tax per $10,000", 330),
    Feature("PTRATIO", "Pupils per teacher", 19.1),
    Feature("LSTAT", "Lower-income residents (%)", 11.4),
]
