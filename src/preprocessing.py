"""Image loading and preprocessing for MediScan AI.

Turns a DICOM (or ordinary image) into the tensor DenseNet121 expects:
3 channels, 224x224, normalised with ImageNet statistics.
"""
import numpy as np
import pydicom
from PIL import Image
from torchvision import transforms

import config

# DenseNet121 was pretrained on ImageNet, so we normalise the same way.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_dicom(path) -> np.ndarray:
    """Read a DICOM file and return a 2D uint8 array (0-255)."""
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array

    # MONOCHROME1 means 0 = white; flip it so 0 = black like normal X-rays.
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr

    # Most files here are already uint8; rescale only if they are not.
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = arr - arr.min()
        if arr.max() > 0:
            arr = arr / arr.max() * 255.0
        arr = arr.astype(np.uint8)
    return arr


def array_to_pil(arr: np.ndarray) -> Image.Image:
    """Grayscale array -> 3-channel PIL image (the pretrained model wants RGB)."""
    return Image.fromarray(arr).convert("RGB")


def get_train_transform() -> transforms.Compose:
    """Training transform: mild augmentation. Used on TRAINING data only."""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            config.IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)
        ),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform() -> transforms.Compose:
    """Validation / test / inference transform: no randomness."""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


if __name__ == "__main__":
    # Quick demo: run with  python -m src.preprocessing
    first = next((config.DATA_DIR / "rsna" / "stage_2_train_images").glob("*.dcm"))
    pil = array_to_pil(read_dicom(first))
    print("PIL image size :", pil.size, "mode:", pil.mode)

    t_train = get_train_transform()(pil)
    t_eval = get_eval_transform()(pil)
    print("Train tensor   :", tuple(t_train.shape), t_train.dtype)
    print("Eval tensor    :", tuple(t_eval.shape), t_eval.dtype)
    print(f"Eval value range: {t_eval.min():.2f} to {t_eval.max():.2f}")