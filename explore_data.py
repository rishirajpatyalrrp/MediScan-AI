"""Phase 2: quick exploration of the RSNA labels (no model, no images yet)."""
import pandas as pd

import config

RSNA_DIR = config.DATA_DIR / "rsna"

labels = pd.read_csv(RSNA_DIR / "stage_2_train_labels.csv")
info = pd.read_csv(RSNA_DIR / "stage_2_detailed_class_info.csv")

print("Rows in labels file      :", len(labels))
print("Unique patients (labels) :", labels["patientId"].nunique())
print("Rows in class info file  :", len(info))

# One row per patient: the label is 1 if ANY of their rows has Target = 1
patients = labels.groupby("patientId")["Target"].max().reset_index()
print("\n--- Patient-level Target ---")
print(patients["Target"].value_counts())
print((patients["Target"].value_counts(normalize=True) * 100).round(1).astype(str) + " %")

# Detailed class per patient, compared with Target
info_unique = info.drop_duplicates("patientId")
merged = patients.merge(info_unique, on="patientId")
print("\n--- Detailed class vs Target ---")
print(pd.crosstab(merged["class"], merged["Target"]))

# Do image files match the labels?
dcm_files = list((RSNA_DIR / "stage_2_train_images").glob("*.dcm"))
print("\nDICOM files on disk      :", len(dcm_files))