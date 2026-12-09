"""Y-channel processor: extract Y from LR, stitch SR-Y with the aligned LR's Cb/Cr."""

from typing import Literal

import torch

from sisr.colorspace import rgb_to_ycbcr, ycbcr_to_rgb

from .base import SRProcessor


def stitch_y(full_y: torch.Tensor, lr_rgb: torch.Tensor) -> torch.Tensor:
    """RGB from a full-range Y plane and ``lr_rgb``'s Cb/Cr, both on the same pixel grid.

    A pure colour stitch: ``lr_rgb`` must already be aligned to ``full_y``'s grid
    (:meth:`~sisr.training.lightning_module.SRLightning._forward_lr` does that), since
    resampling here could not tell a crop from a resize.

    Raises:
        ValueError: If ``lr_rgb`` and ``full_y`` differ in spatial size.
    """
    if lr_rgb.shape[-2:] != full_y.shape[-2:]:
        raise ValueError(
            f"stitch_y needs lr_rgb on the SR grid: lr_rgb is {tuple(lr_rgb.shape[-2:])}, "
            f"the Y plane {tuple(full_y.shape[-2:])}. Align LR first (centre-crop for "
            f"pre_upsampled, MATLAB bicubic resize for native_lr)."
        )
    return ycbcr_to_rgb(torch.cat([full_y, rgb_to_ycbcr(lr_rgb)[:, 1:]], dim=1))


class YChannelProcessor(SRProcessor):
    """Y-channel processor.

    ``extract`` returns the Y channel of the LR (converted to YCbCr).
    ``reconstruct`` stitches the SR-Y output with the Cb/Cr of ``lr_rgb``, which
    the pipeline has already brought onto the SR grid (see :func:`stitch_y`).
    """

    def extract(self, lr_rgb: torch.Tensor) -> torch.Tensor:
        """Return the Y channel of lr_rgb, converted to YCbCr."""
        return rgb_to_ycbcr(lr_rgb)[:, 0:1]

    def reconstruct(self, sr_y: torch.Tensor, lr_rgb: torch.Tensor) -> torch.Tensor:
        """Stitch sr_y with the SR-grid-aligned LR's Cb/Cr, then convert back to RGB."""
        return stitch_y(sr_y, lr_rgb)

    @property
    def model_channels(self) -> int:
        """Number of model IO channels — 1 (Y)."""
        return 1

    @property
    def output_range(self) -> tuple[float, float]:
        """Model output range — ``(0.0, 1.0)``, unscaled Y."""
        return (0.0, 1.0)

    @property
    def output_colorspace(self) -> Literal["RGB", "YCbCr", "Y"]:
        """Model output colorspace — Y."""
        return "Y"
