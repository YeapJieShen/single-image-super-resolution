"""resize_tensor: the batched-tensor twin of resize_float (MATLAB imresize, a=-0.5)."""

import numpy as np
import pytest
import torch

from sisr.utils.imresize import resize_float
from sisr.utils.imresize_torch import resize_tensor


@pytest.mark.parametrize(
    ("in_hw", "out_hw"),
    [
        ((8, 8), (16, 16)),
        ((7, 9), (21, 27)),
        ((6, 5), (24, 20)),
        ((24, 18), (8, 6)),  # downscale: MATLAB's antialiasing kernel widening
        ((9, 9), (9, 9)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_resize_tensor_matches_resize_float(in_hw, out_hw, dtype):
    x = torch.rand(2, 3, *in_hw, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    out = resize_tensor(x.to(dtype), out_hw)
    assert out.shape == (2, 3, *out_hw) and out.dtype == dtype
    for b in range(2):
        ref = resize_float(x[b].permute(1, 2, 0).numpy(), out_hw)
        got = out[b].permute(1, 2, 0).double().numpy()
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 if dtype == torch.float64 else 1e-6)


def test_resize_tensor_differs_from_torch_bicubic():
    """The point of it: torch's bicubic is a=-0.75, MATLAB's a=-0.5."""
    x = torch.rand(1, 1, 16, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    torch_bicubic = torch.nn.functional.interpolate(x, size=(48, 48), mode="bicubic")
    assert (resize_tensor(x, (48, 48)) - torch_bicubic).abs().max() > 1e-2


def test_resize_tensor_keeps_float32_under_autocast():
    x = torch.rand(2, 1, 13, 17, dtype=torch.float32)
    expected = resize_tensor(x, (39, 51))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = resize_tensor(x, (39, 51))
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-6)
