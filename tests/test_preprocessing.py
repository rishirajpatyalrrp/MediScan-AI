"""Unit tests for image preprocessing."""
import numpy as np
import torch

import config
from src.preprocessing import array_to_pil, get_eval_transform, get_train_transform


def make_gray(size=300):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (size, size), dtype=np.uint8)


def test_array_to_pil_makes_rgb():
    img = array_to_pil(make_gray())
    assert img.mode == "RGB"
    assert img.size == (300, 300)


def test_eval_transform_shape_and_type():
    out = get_eval_transform()(array_to_pil(make_gray()))
    assert out.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert out.dtype == torch.float32


def test_train_transform_shape():
    out = get_train_transform()(array_to_pil(make_gray()))
    assert out.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)


def test_eval_transform_is_deterministic():
    img = array_to_pil(make_gray())
    transform = get_eval_transform()
    assert torch.equal(transform(img), transform(img))


def test_normalised_values_are_in_expected_range():
    out = get_eval_transform()(array_to_pil(make_gray()))
    assert out.min().item() >= -2.2
    assert out.max().item() <= 2.7