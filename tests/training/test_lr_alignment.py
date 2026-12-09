"""The pipeline brings LR onto the SR grid before any ``reconstruct`` sees it."""

import functools

import numpy as np
import pytest
import torch
import torchvision.transforms.functional as TF

from sisr.colorspace import rgb_to_ycbcr
from sisr.models.espcn import ESPCN
from sisr.models.srcnn import SRCNN
from sisr.processors import RGBProcessor, YChannelProcessor
from sisr.training import SREvalConfig, SRLightning, SRTrainingConfig
from sisr.utils.imresize import resize_float

_SRCNN_KW = {"num_filters": (4, 4), "kernel_sizes": (9, 1, 5)}


class _CentreCropOracle(SRCNN):
    """A perfect valid-padded pre_upsampled model: the centre of its input, 12 px smaller."""

    def forward(self, x):
        return TF.center_crop(x, [x.shape[-2] - 12, x.shape[-1] - 12])


class _ConstantYOracle(ESPCN):
    """A native_lr model whose Y is a flat 0.5 at ``scale`` x the input."""

    def forward(self, x):
        return torch.full((x.shape[0], 1, x.shape[-2] * 3, x.shape[-1] * 3), 0.5)


def _lit(model, processor=None, scale=2):
    return SRLightning(
        model=model,
        processor=processor or YChannelProcessor(),
        training_config=SRTrainingConfig(scale=scale),
        eval_config=SREvalConfig(crop_border=0),
        optimizer=functools.partial(torch.optim.SGD, lr=1e-4),
    )


def _smooth(h, w, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.interpolate(
        torch.rand(1, 3, h // 8, w // 8, generator=g), size=(h, w), mode="bilinear"
    )


def test_pre_upsampled_valid_padding_crops_lr_chroma_not_rescales_it():
    """BUG-3: a perfect valid-padded Y model must score near-perfect RGB, not ~15 dB."""
    lit = _lit(_CentreCropOracle(**_SRCNN_KW, num_channels=1, padding=0))
    hr = _smooth(96, 96)
    with torch.no_grad():
        sr_rgb, hr_cropped = lit.predict_rgb(hr, hr)
    assert sr_rgb.shape[-2:] == (84, 84)
    psnr = 10 * torch.log10(1 / ((sr_rgb - hr_cropped) ** 2).mean())
    assert psnr > 100


def test_native_lr_chroma_is_matlab_bicubic_of_the_lr():
    """BUG-11: native_lr Cb/Cr follow MATLAB imresize (a=-0.5), not torch bicubic (a=-0.75)."""
    lit = _lit(_ConstantYOracle(scale=3), scale=3)
    g = torch.Generator().manual_seed(0)
    lr = 0.4 + 0.2 * torch.rand(1, 3, 12, 10, generator=g)  # low saturation: no RGB clamp
    with torch.no_grad():
        _, sr_rgb = lit._forward_lr(lr)
    got = rgb_to_ycbcr(sr_rgb)[0, 1:].permute(1, 2, 0).double().numpy()
    lr_cbcr = rgb_to_ycbcr(lr)[0, 1:].permute(1, 2, 0).double().numpy()
    np.testing.assert_allclose(got, resize_float(lr_cbcr, (36, 30)), rtol=0, atol=2e-6)


def test_native_lr_output_off_the_lr_grid_raises():
    class _Odd(ESPCN):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, x.shape[-2] * 2 + 1, x.shape[-1] * 2)

    with pytest.raises(ValueError, match="whole multiple"):
        _lit(_Odd(scale=2))._forward_lr(torch.rand(1, 3, 8, 8))


def test_pre_upsampled_output_larger_than_lr_raises():
    class _Grow(SRCNN):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, x.shape[-2] + 2, x.shape[-1] + 2)

    with pytest.raises(ValueError, match="larger than its LR"):
        _lit(_Grow(**_SRCNN_KW, num_channels=1))._forward_lr(torch.rand(1, 3, 8, 8))


def test_reconstruct_that_changes_hw_raises():
    """The _forward_sr docstring relies on reconstruct preserving H/W; it is enforced."""

    class _Shrinking(RGBProcessor):
        def reconstruct(self, sr_model_out, lr_rgb):
            return sr_model_out[..., 1:, :]

    lit = _lit(SRCNN(**_SRCNN_KW, num_channels=3, padding="same"), processor=_Shrinking())
    with pytest.raises(ValueError, match="preserve the model output's H/W"):
        lit._forward_lr(torch.rand(1, 3, 8, 8))
