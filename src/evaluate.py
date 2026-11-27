"""Prediction loop and classification metrics."""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """All metrics from true labels and predicted probabilities."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:  # only one class present (can happen on tiny subsets)
        auc = float("nan")

    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,  # = recall
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


@torch.no_grad()
def predict_loader(model, loader, device, criterion=None):
    """Run the model over a DataLoader.

    Returns (average_loss_or_None, true_labels, probabilities).
    """
    model.eval()
    use_amp = device.type == "cuda"
    probs, targets = [], []
    total_loss, seen = 0.0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images).squeeze(1)
        logits = logits.float()
        if criterion is not None:
            total_loss += criterion(logits, labels).item() * len(labels)
        seen += len(labels)
        probs.extend(torch.sigmoid(logits).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / seen if criterion is not None else None
    return avg_loss, np.array(targets), np.array(probs)