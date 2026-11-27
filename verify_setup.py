"""Phase 1 sanity check: confirms libraries import and reports GPU status."""
import sys

import torch
import torchvision
import numpy
import cv2
import fastapi
import streamlit
import sqlalchemy
import pydicom
import pytorch_grad_cam  # installed via the 'grad-cam' package
from torchvision import models

print(f"Python        : {sys.version.split()[0]}")
print(f"PyTorch       : {torch.__version__}")
print(f"Torchvision   : {torchvision.__version__}")
print(f"NumPy         : {numpy.__version__}")
print(f"OpenCV        : {cv2.__version__}")
print(f"FastAPI       : {fastapi.__version__}")
print(f"Streamlit     : {streamlit.__version__}")
print(f"SQLAlchemy    : {sqlalchemy.__version__}")
print(f"pydicom       : {pydicom.__version__}")
print("grad-cam      : imported OK")

print("\n--- Hardware ---")
if torch.cuda.is_available():
    print(f"CUDA available: YES -> {torch.cuda.get_device_name(0)}")
    device = "cuda"
else:
    print("GPU available : NO (training will run on CPU)")
    device = "cpu"

print("\n--- Model smoke test ---")
model = models.densenet121(weights=None)  # builds the architecture, no download
x = torch.randn(1, 3, 224, 224)
model = model.to(device).eval()
with torch.no_grad():
    out = model(x.to(device))
print(f"DenseNet121 forward pass OK on {device}, output shape: {tuple(out.shape)}")
print("\nSetup verified.")
