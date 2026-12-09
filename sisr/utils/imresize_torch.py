"""MATLAB-``imresize`` bicubic on batched tensors, for GPU-side resizes in the pipeline.

The tensor twin of :func:`sisr.utils.imresize.resize_float`: the same per-axis weights and
mirror-folded indices from :func:`~sisr.utils.imresize._contributions` (a=-0.5, kernel widened
by ``1/scale`` on a downscale, which is MATLAB's antialiasing), no rounding between passes and
no clamp. Separate from :mod:`sisr.utils.imresize` so that module stays torch-free. Computes in
the input's dtype and device, so it runs on MPS (no float64) and matches ``resize_float`` to
float32 precision.
"""

import torch

from .imresize import _contributions


def resize_tensor(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """MATLAB-``imresize``-compatible bicubic resize of ``(..., H, W)`` to ``(..., *size)``.

    Args:
        image: Float tensor whose last two dims are ``(H, W)``.
        size: Target ``(height, width)``.

    Returns:
        Tensor of the same dtype/device with the last two dims ``size``. Not clamped: a bicubic
        overshoot survives, as in ``resize_float``.
    """
    in_h, in_w = image.shape[-2], image.shape[-1]
    out_h, out_w = size
    if (in_h, in_w) == (out_h, out_w):
        return image
    passes = [(out_h / in_h, -2, in_h, out_h), (out_w / in_w, -1, in_w, out_w)]
    passes.sort(key=lambda p: p[0])  # smaller-factor axis first, as imresize.m does
    out = image
    for scale, axis, in_len, out_len in passes:
        weights, indices = _contributions(in_len, out_len, scale)
        w = torch.from_numpy(weights.copy()).to(device=out.device, dtype=out.dtype)
        idx = torch.from_numpy(indices.copy()).to(out.device)
        # Elementwise multiply-and-sum, not einsum/bmm, so autocast and TF32 cannot lower precision.
        if axis == -2:
            out = (w[:, :, None] * out[..., idx, :]).sum(-2)
        else:
            out = (w * out[..., idx]).sum(-1)
    return out
