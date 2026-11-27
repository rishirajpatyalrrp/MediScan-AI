"""Tests for upload validation (invalid file handling)."""
import io

import numpy as np
import pytest
from PIL import Image

import config
from src.predict import InvalidImageError, validate_and_load


def image_bytes(size=(128, 128), fmt="PNG"):
    arr = np.random.default_rng(1).integers(0, 256, size, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def test_valid_png_loads_as_grayscale():
    gray = validate_and_load(image_bytes(), "x.png")
    assert gray.ndim == 2
    assert gray.shape == (128, 128)


def test_valid_jpeg_loads():
    assert validate_and_load(image_bytes(fmt="JPEG"), "x.jpg").ndim == 2


def test_empty_file_rejected():
    with pytest.raises(InvalidImageError, match="empty"):
        validate_and_load(b"", "x.png")


def test_wrong_extension_rejected():
    with pytest.raises(InvalidImageError, match="Unsupported"):
        validate_and_load(image_bytes(), "x.txt")


def test_fake_image_rejected():
    with pytest.raises(InvalidImageError, match="not a valid image"):
        validate_and_load(b"this is not an image", "x.png")


def test_wrong_content_type_rejected():
    buf = io.BytesIO()
    Image.new("L", (128, 128)).save(buf, format="GIF")
    with pytest.raises(InvalidImageError, match="expected PNG or JPEG"):
        validate_and_load(buf.getvalue(), "x.png")


def test_tiny_image_rejected():
    with pytest.raises(InvalidImageError, match="too small"):
        validate_and_load(image_bytes(size=(16, 16)), "x.png")


def test_oversize_file_rejected():
    big = image_bytes() + b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024)
    with pytest.raises(InvalidImageError, match="larger"):
        validate_and_load(big, "x.png")