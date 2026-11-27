"""RSNA dataset: patient table, leakage-free splits, and a PyTorch Dataset."""
import logging
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

import config
from src.preprocessing import array_to_pil, read_dicom

logger = logging.getLogger(__name__)

RSNA_DIR = config.DATA_DIR / "rsna"
IMG_DIR = RSNA_DIR / "stage_2_train_images"
SPLITS_DIR = config.DATA_DIR / "splits"


def build_patient_table() -> pd.DataFrame:
    """One row per patient: patientId, label (0/1), path to the DICOM file."""
    labels = pd.read_csv(RSNA_DIR / "stage_2_train_labels.csv")

    # A patient can have several box rows; label is 1 if ANY row has Target = 1.
    table = labels.groupby("patientId")["Target"].max().reset_index()
    table.columns = ["patientId", "label"]
    table["path"] = [str(IMG_DIR / f"{p}.dcm") for p in table["patientId"]]

    # Handle missing images: drop rows whose file does not exist.
    exists = [Path(p).exists() for p in table["path"]]
    missing = len(table) - sum(exists)
    if missing:
        logger.warning("Dropping %d patients with no image file", missing)
    return table[exists].reset_index(drop=True)


def make_splits(seed: int = config.RANDOM_SEED):
    """70% train / 15% validation / 15% test, stratified by label.

    The table has ONE ROW PER PATIENT, so splitting rows = splitting patients.
    No patient can appear in two splits (no data leakage).
    """
    table = build_patient_table()
    train, temp = train_test_split(
        table, test_size=0.30, stratify=table["label"], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=seed
    )

    # Safety check: no patient in more than one split.
    ids = [set(df["patientId"]) for df in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "Leakage!"

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLITS_DIR / "train.csv", index=False)
    val.to_csv(SPLITS_DIR / "val.csv", index=False)
    test.to_csv(SPLITS_DIR / "test.csv", index=False)
    return train, val, test


def load_split(name: str) -> pd.DataFrame:
    """Load a saved split ('train', 'val' or 'test') so every script uses the same one."""
    return pd.read_csv(SPLITS_DIR / f"{name}.csv")


def compute_pos_weight(train_df: pd.DataFrame) -> float:
    """Weight for the rare positive class: (#negatives / #positives).

    Used in BCEWithLogitsLoss(pos_weight=...) so mistakes on pneumonia cases
    count more. Computed from TRAINING data only.
    """
    pos = int((train_df["label"] == 1).sum())
    neg = int((train_df["label"] == 0).sum())
    return neg / pos


class RSNADataset(Dataset):
    """Returns (image_tensor, label) for one patient."""

    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        # Handle invalid/corrupt images: log it and fall back to the next sample.
        for attempt in range(5):
            row = self.df.iloc[(idx + attempt) % len(self.df)]
            try:
                img = array_to_pil(read_dicom(row["path"]))
                return self.transform(img), torch.tensor(float(row["label"]))
            except Exception as err:  # noqa: BLE001
                logger.warning("Could not read %s: %s", row["path"], err)
        raise RuntimeError("Too many unreadable images in a row")


if __name__ == "__main__":
    # Demo: python -m src.dataset
    from torch.utils.data import DataLoader

    from src.preprocessing import get_eval_transform

    train, val, test = make_splits()
    for name, df in [("train", train), ("val", val), ("test", test)]:
        share = df["label"].mean() * 100
        print(f"{name:5s}: {len(df):6d} patients, {share:.1f}% positive")

    print(f"\npos_weight (from train only): {compute_pos_weight(train):.2f}")

    loader = DataLoader(RSNADataset(train, get_eval_transform()), batch_size=8)
    images, labels = next(iter(loader))
    print("\nOne batch:", tuple(images.shape), tuple(labels.shape))
    print("Labels   :", labels.tolist())