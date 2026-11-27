"""Phase 4: final evaluation on the held-out TEST split (run once)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

import config
from src.dataset import RSNADataset, load_split
from src.evaluate import compute_metrics, predict_loader
from src.model import build_model
from src.preprocessing import get_eval_transform


def make_loader(name):
    df = load_split(name)
    return DataLoader(RSNADataset(df, get_eval_transform()),
                      batch_size=64, shuffle=False, num_workers=4)


def show(title, m):
    print(f"\n{title} (threshold {m['threshold']:.3f})")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "sensitivity", "specificity"]:
        print(f"  {k:12s}: {m[k]:.4f}")
    print("  confusion matrix [[TN, FP], [FN, TP]]:", m["confusion_matrix"])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(config.MODELS_DIR / "best_model.pth", map_location=device)
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded model from epoch {ckpt['epoch']} (val AUC {ckpt['val_auc']:.4f})")

    # 1) choose the decision threshold on VALIDATION data only (Youden's J)
    _, yv, pv = predict_loader(model, make_loader("val"), device)
    fpr_v, tpr_v, thr_v = roc_curve(yv, pv)
    threshold = float(thr_v[np.argmax(tpr_v - fpr_v)])
    print(f"Threshold chosen on validation: {threshold:.3f}")

    # 2) evaluate the TEST split
    _, yt, pt = predict_loader(model, make_loader("test"), device)
    m_default = compute_metrics(yt, pt, 0.5)
    m_tuned = compute_metrics(yt, pt, threshold)
    show("TEST results, default threshold", m_default)
    show("TEST results, validation-tuned threshold", m_tuned)

    # 3) save metrics for the app
    fpr, tpr, _ = roc_curve(yt, pt)
    step = max(len(fpr) // 200, 1)
    out = {
        "model_version": config.MODEL_VERSION,
        "best_epoch": ckpt["epoch"],
        "val_auc": ckpt["val_auc"],
        "test_size": int(len(yt)),
        "tuned_threshold": threshold,
        "test_default_threshold": m_default,
        "test_tuned_threshold": m_tuned,
        "roc_curve": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
    }
    with open(config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    # 4) plots
    names = config.CLASS_NAMES
    cm = np.array(m_tuned["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], names, rotation=15)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(config.OUTPUTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {m_default['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUTS_DIR / "roc_curve.png", dpi=120)
    plt.close(fig)

    with open(config.OUTPUTS_DIR / "history.json") as f:
        hist = json.load(f)
    epochs = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [h["train_loss"] for h in hist], label="train loss")
    ax.plot(epochs, [h["val_loss"] for h in hist], label="validation loss")
    ax.axvline(ckpt["epoch"], color="gray", linestyle=":", label="best epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUTS_DIR / "training_curves.png", dpi=120)
    plt.close(fig)
    print("\nSaved metrics.json and 3 plots in outputs/")


if __name__ == "__main__":
    main()