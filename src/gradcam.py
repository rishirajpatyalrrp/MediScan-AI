"""Grad-CAM: shows which image regions influenced the model's prediction.

NOTE: highlighted regions are model attention, NOT proof of disease location.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from src.model import build_model
from src.preprocessing import array_to_pil, get_eval_transform, read_dicom


def load_model(device):
    """Load the best trained model in evaluation mode."""
    ckpt = torch.load(config.MODELS_DIR / "best_model.pth", map_location=device)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def compute_gradcam(model, tensor, device):
    """tensor: preprocessed (3, 224, 224) image.

    Returns (probability, cam) where cam is a 224x224 array scaled to 0-1.
    """
    model.eval()
    x = tensor.unsqueeze(0).to(device).requires_grad_(True)

    with torch.enable_grad():
        feats = model.features(x)                          # last feature maps (1, 1024, 7, 7)
        pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
        logit = model.classifier(pooled)[0, 0]             # the pneumonia-pattern logit
        grads = torch.autograd.grad(logit, feats)[0]       # d(logit) / d(feature maps)

    weights = grads.mean(dim=(2, 3), keepdim=True)         # importance of each feature map
    cam = F.relu((weights * feats).sum(dim=1))[0]          # weighted sum, positives only
    cam = cam.detach().cpu().numpy()
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = cv2.resize(cam, (config.IMAGE_SIZE, config.IMAGE_SIZE))
    return torch.sigmoid(logit).item(), cam


def overlay_heatmap(image_rgb, cam, alpha=0.4):
    """Blend a colour heatmap onto a 224x224x3 uint8 image."""
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * image_rgb + alpha * heat)


def explain_array(model, gray, device):
    """gray: 2D uint8 X-ray array. Returns (probability, base_image, cam, overlay)."""
    pil = array_to_pil(gray)
    tensor = get_eval_transform()(pil)
    prob, cam = compute_gradcam(model, tensor, device)
    base = np.array(pil.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
    return prob, base, cam, overlay_heatmap(base, cam)


if __name__ == "__main__":
    # Demo: python -m src.gradcam
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.dataset import load_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    test = load_split("test")
    rows = list(test[test["label"] == 1].head(2).itertuples()) + \
           list(test[test["label"] == 0].head(2).itertuples())

    fig, axes = plt.subplots(2, len(rows), figsize=(3.2 * len(rows), 6.8))
    for col, r in enumerate(rows):
        prob, base, cam, over = explain_array(model, read_dicom(r.path), device)
        actual = "pattern present" if r.label == 1 else "no pattern"
        print(f"Case {col + 1}: actual = {actual:15s} | P(pneumonia pattern) = {prob:.2f}")
        axes[0, col].imshow(base)
        axes[0, col].set_title(f"Actual: {actual}", fontsize=9)
        axes[1, col].imshow(over)
        axes[1, col].set_title(f"P(pattern) = {prob:.2f}", fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    fig.suptitle("Grad-CAM: model attention, not proof of disease location", fontsize=11)
    fig.tight_layout()
    out = config.OUTPUTS_DIR / "gradcam_demo.png"
    fig.savefig(out, dpi=110)
    print("Saved:", out)