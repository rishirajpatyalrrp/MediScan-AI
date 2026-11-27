"""Phase 2: view one negative and one positive X-ray, with the bounding box."""
import matplotlib

matplotlib.use("Agg")  # save to a file instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd
import pydicom
from matplotlib.patches import Rectangle

import config

RSNA_DIR = config.DATA_DIR / "rsna"
IMG_DIR = RSNA_DIR / "stage_2_train_images"

labels = pd.read_csv(RSNA_DIR / "stage_2_train_labels.csv")
neg = labels[labels["Target"] == 0].iloc[0]
pos = labels[labels["Target"] == 1].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, row, title in zip(axes, [neg, pos], ["Target 0", "Target 1"]):
    ds = pydicom.dcmread(IMG_DIR / f"{row.patientId}.dcm")
    img = ds.pixel_array
    print(
        f"{title}: shape={img.shape}, dtype={img.dtype}, "
        f"min={img.min()}, max={img.max()}, "
        f"modality={ds.Modality}, photometric={ds.PhotometricInterpretation}"
    )
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

    if row.Target == 1:  # draw every box for this patient
        for _, b in labels[labels["patientId"] == row.patientId].iterrows():
            ax.add_patch(
                Rectangle((b.x, b.y), b.width, b.height,
                          fill=False, edgecolor="red", linewidth=2)
            )

config.OUTPUTS_DIR.mkdir(exist_ok=True)
out = config.OUTPUTS_DIR / "sample_xrays.png"
plt.tight_layout()
plt.savefig(out, dpi=100)
print("Saved:", out)