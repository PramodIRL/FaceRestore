"""Tests for the partial convolution layer and the network's shapes."""
import torch

from inpaint.module import InpaintNet, _PartialConv2d


def test_partial_conv_ignores_pixels_under_the_hole():
    torch.manual_seed(0)
    layer = _PartialConv2d(3, 8, kernel_size=3, padding=1)
    mask = torch.ones(1, 3, 16, 16)
    mask[:, :, 4:12, 4:12] = 0
    x = torch.rand(1, 3, 16, 16)
    x_changed = x.clone()
    x_changed[:, :, 4:12, 4:12] = 99.0   # garbage where the hole is

    out, _ = layer(x, mask)
    out_changed, _ = layer(x_changed, mask)
    assert torch.allclose(out, out_changed)


def test_partial_conv_shrinks_the_hole():
    layer = _PartialConv2d(3, 8, kernel_size=3, padding=1)
    mask = torch.ones(1, 3, 16, 16)
    mask[:, :, 4:12, 4:12] = 0

    _, new_mask = layer(torch.rand(1, 3, 16, 16), mask)
    holes_before = (mask[0, 0] == 0).sum()
    holes_after = (new_mask[0, 0] == 0).sum()
    assert new_mask.shape == (1, 8, 16, 16)
    assert holes_after < holes_before


def test_network_keeps_image_shape():
    model = InpaintNet(bn=True).eval()
    x = torch.rand(1, 3, 256, 256)
    mask = torch.ones_like(x)
    mask[:, :, 100:150, 100:150] = 0
    with torch.no_grad():
        out, _ = model(x * mask, mask)
    assert out.shape == (1, 3, 256, 256)
