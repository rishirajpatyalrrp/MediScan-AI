"""Inference: validate an uploaded image, preprocess it, predict, explain."""
import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import config
from src.gradcam import explain_array, load_model
from src.preprocessing import array_to_pil, get_eval_transform

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.5          # decision threshold (validation-tuned value was ~0.498)
MIN_SIDE = 64            # reject tiny images
MAX_PIXELS = 25_000_000  # reject huge images (decompression-bomb guard)
ALLOWED_FORMATS = {"PNG", "JPEG"}

_model = None


class InvalidImageError(ValueError):
    """Raised when an upload is not an acceptable chest X-ray image file."""


def get_model():
    """Load the trained model once and reuse it."""
    global _model
    if _model is None:
        _model = load_model(DEVICE)
    return _model


def validate_and_load(data: bytes, filename: str) -> np.ndarray:
    """Check an upload and return it as a 2D uint8 grayscale array."""
    if len(data) == 0:
        raise InvalidImageError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidImageError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")

    ext = Path(filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}"
        )

    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                       # checks the file is not corrupt
        img = Image.open(io.BytesIO(data))   # re-open: verify() consumes the image
    except Exception as err:  # noqa: BLE001
        raise InvalidImageError("The file is not a valid image.") from err

    if img.format not in ALLOWED_FORMATS:    # check real content, not just the name
        raise InvalidImageError(f"Image content is {img.format}, expected PNG or JPEG.")
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise InvalidImageError(f"Image is too small ({w}x{h}).")
    if w * h > MAX_PIXELS:
        raise InvalidImageError(f"Image is too large ({w}x{h}).")

    return np.array(img.convert("L"))


def predict_array(gray: np.ndarray) -> dict:
    """Run the model on a grayscale array."""
    model = get_model()
    tensor = get_eval_transform()(array_to_pil(gray)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()
    names = config.CLASS_NAMES
    return {
        "predicted_class": names[1] if prob >= THRESHOLD else names[0],
        "pattern_probability": prob,
        "probabilities": {names[0]: 1 - prob, names[1]: prob},
        "model_version": config.MODEL_VERSION,
    }


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def explain_image(gray: np.ndarray) -> dict:
    """Grad-CAM result: probability plus original and overlay images (base64 PNG)."""
    prob, base, _cam, overlay = explain_array(get_model(), gray, DEVICE)
    return {
        "pattern_probability": prob,
        "original_png_b64": _png_b64(base),
        "overlay_png_b64": _png_b64(overlay),
        "note": "Highlighted regions are model attention, not proof of disease location.",
    }


if __name__ == "__main__":
    # Demo: python -m src.predict
    from src.dataset import load_split
    from src.preprocessing import read_dicom

    row = load_split("test").iloc[0]
    sample = config.OUTPUTS_DIR / "sample_upload.png"
    Image.fromarray(read_dicom(row["path"])).save(sample)
    data = sample.read_bytes()

    gray = validate_and_load(data, "sample_upload.png")
    print("Actual label:", int(row["label"]), "(1 = pattern present)")
    print("Prediction  :", predict_array(gray))

    bad_cases = [
        ("notes.txt", b"hello"),
        ("fake.png", b"this is not an image"),
        ("huge.png", data + b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024)),
    ]
    for name, content in bad_cases:
        try:
            validate_and_load(content, name)
        except InvalidImageError as err:
            print(f"Rejected {name}: {err}")