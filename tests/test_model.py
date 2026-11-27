"""Model construction and checkpoint-loading tests."""
import pytest
import torch

import config
from src.model import build_model, count_parameters, set_backbone_trainable

CKPT = config.MODELS_DIR / "best_model.pth"


def test_model_output_shape():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_freezing_backbone_leaves_only_head_trainable():
    model = build_model(pretrained=False)
    set_backbone_trainable(model, False)
    assert count_parameters(model)[1] == 1025


@pytest.mark.skipif(not CKPT.exists(), reason="trained model file not present")
def test_trained_checkpoint_loads():
    ckpt = torch.load(CKPT, map_location="cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    assert ckpt["image_size"] == config.IMAGE_SIZE
    assert len(ckpt["class_names"]) == 2