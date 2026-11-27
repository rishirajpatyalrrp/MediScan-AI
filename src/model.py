"""DenseNet121 transfer-learning model for pneumonia-pattern detection."""
import torch
import torch.nn as nn
from torchvision import models


def build_model(pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """DenseNet121 with a new 1-logit classification head.

    pretrained=True loads ImageNet weights (downloaded once, then cached).
    """
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)

    in_features = model.classifier.in_features  # 1024 for DenseNet121
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),           # regularisation: reduces overfitting
        nn.Linear(in_features, 1),     # ONE output: the pneumonia-pattern logit
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze the feature extractor (everything except the head)."""
    for param in model.features.parameters():
        param.requires_grad = trainable


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Demo: python -m src.model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=True).to(device)

    total, trainable = count_parameters(model)
    print(f"All layers trainable : {trainable:,} of {total:,}")

    set_backbone_trainable(model, False)
    total, trainable = count_parameters(model)
    print(f"Backbone frozen      : {trainable:,} of {total:,}")

    model.eval()
    x = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
    print(f"\nInput  shape: {tuple(x.shape)}")
    print(f"Output shape: {tuple(logits.shape)}  (one logit per image)")
    print(f"Probabilities: {[round(p, 3) for p in probs.flatten().tolist()]}")
    print("(random weights in the head, so these numbers mean nothing yet)")
    