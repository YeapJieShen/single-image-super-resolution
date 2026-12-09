"""Behavior tests for YChannelProcessor — Y extract + aligned-LR Cb/Cr stitch."""

import pytest
import torch

from sisr.colorspace import rgb_to_ycbcr, ycbcr_to_rgb
from sisr.processors import SRProcessor, YChannelProcessor


def test_y_channel_processor_is_srprocessor():
    assert isinstance(YChannelProcessor(), SRProcessor)


def test_y_channel_model_channels_is_1():
    assert YChannelProcessor().model_channels == 1


def test_y_channel_output_range_is_unit():
    assert YChannelProcessor().output_range == (0.0, 1.0)


def test_y_channel_output_colorspace_is_y():
    assert YChannelProcessor().output_colorspace == "Y"


def test_y_channel_extract_returns_single_y_channel():
    """extract returns Y of the LR in YCbCr (shape [B,1,H,W])."""
    p = YChannelProcessor()
    lr = torch.rand(2, 3, 8, 8)
    out = p.extract(lr)
    assert out.shape == (2, 1, 8, 8)
    expected = rgb_to_ycbcr(lr)[:, 0:1]
    assert torch.allclose(out, expected, atol=1e-6)


def test_y_channel_reconstruct_same_size_roundtrips_to_lr():
    """Feeding the LR's own Y back through reconstruct recovers the original RGB."""
    p = YChannelProcessor()
    lr = torch.rand(2, 3, 16, 16)
    sr_y = rgb_to_ycbcr(lr)[:, 0:1]
    out = p.reconstruct(sr_y, lr)
    assert out.shape == (2, 3, 16, 16)
    # sisr.colorspace's BT.601 coefficients are full-precision (see its tests),
    # so the forward/inverse matrices are near-perfect inverses (worst-case ~1.4e-6).
    assert torch.allclose(out, lr, atol=2e-6)


def test_y_channel_reconstruct_stitches_the_aligned_lr_chroma_unresampled():
    """The Y passes through and the Cb/Cr are the (already SR-grid) LR's, untouched."""
    p = YChannelProcessor()
    lr_aligned = torch.rand(2, 3, 32, 32)
    sr_y = torch.rand(2, 1, 32, 32)
    out = p.reconstruct(sr_y, lr_aligned)
    expected = ycbcr_to_rgb(torch.cat([sr_y, rgb_to_ycbcr(lr_aligned)[:, 1:]], dim=1))
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("lr_hw", [(8, 8), (40, 40)])
def test_y_channel_reconstruct_rejects_lr_off_the_sr_grid(lr_hw):
    """Resampling inside the stitch cannot tell a crop from a resize, so it refuses."""
    with pytest.raises(ValueError, match="on the SR grid"):
        YChannelProcessor().reconstruct(torch.rand(1, 1, 32, 32), torch.rand(1, 3, *lr_hw))
