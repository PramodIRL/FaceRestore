"""Tests for loading checkpoints and running inference."""
import numpy as np
import torch

import inpaint.inpainter as inpainter_module
from inpaint.inpainter import Inpainter, make_inpainter


class FakeNet(torch.nn.Module):
    """Stands in for InpaintNet: records how it was built, outputs 0.5 everywhere."""
    built_with = {}

    def __init__(self, **kwargs):
        super().__init__()
        FakeNet.built_with = kwargs

    def load_state_dict(self, state_dict, strict=True):
        return None

    def forward(self, x, mask):
        return torch.full_like(x, 0.5), mask


def load_with(monkeypatch, state_dict):
    monkeypatch.setattr(inpainter_module.torch, 'load', lambda *a, **k: dict(state_dict))
    monkeypatch.setattr(inpainter_module, 'InpaintNet', FakeNet)
    make_inpainter('any-path.pth')
    return FakeNet.built_with


def test_finetuned_checkpoint_uses_renormalisation(monkeypatch):
    built = load_with(monkeypatch, {'bottleneck_attention.gamma': 0, 'down_blocks.2.bn.weight': 0})
    assert built == {'bn': True, 'use_renorm': True}


def test_legacy_checkpoint_without_attention_skips_renormalisation(monkeypatch):
    built = load_with(monkeypatch, {'module.down_blocks.0.pconv.conv.weight': 0})
    assert built == {'bn': False, 'use_renorm': False}


def test_visible_pixels_are_kept_and_only_the_hole_is_filled():
    image = np.random.rand(3, 8, 8).astype(np.float32)
    mask = np.ones_like(image)
    mask[:, 2:5, 2:5] = 0

    result = Inpainter(FakeNet())(image * mask, mask)
    assert np.allclose(result[mask == 1], (image * mask)[mask == 1])
    assert np.allclose(result[mask == 0], 0.5)


def test_without_a_model_the_hole_is_white():
    image = np.zeros((3, 4, 4), dtype=np.float32)
    mask = np.ones_like(image)
    mask[:, 0, 0] = 0
    assert Inpainter(None)(image, mask)[:, 0, 0].tolist() == [1.0, 1.0, 1.0]
