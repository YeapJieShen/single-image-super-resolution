"""The one owner of "which scale": normalising a scale value and resolving a run's scales.

A *run* may train at one scale or several (``training_config.scale: [2, 3, 4]``); a
*model* may or may not be :attr:`~sisr.models.base.SRModel.scale_conditioned` (take
``scale=`` in ``forward``). The two are independent -- VDSR trains at several scales
without being scale-conditioned -- so every question about scale is answered here,
from the run, never from the model's flag.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .training.lightning_module import SRLightning


def as_scales(scale: int | Sequence[int]) -> tuple[int, ...]:
    """Normalise a ``scale`` value to a non-empty tuple of distinct positive ints.

    The one normaliser for the ``int | list[int]`` spelling: a single factor, or several
    for multi-scale training, in the order given.

    Raises:
        ValueError: If it is empty, holds a non-positive or non-int entry, or repeats one.
    """
    scales = (scale,) if isinstance(scale, int) else tuple(scale)
    if (
        not scales
        or any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in scales)
        or len(set(scales)) != len(scales)
    ):
        raise ValueError(f"scale must be a positive int or a list of distinct ones; got {scale!r}.")
    return scales


def run_scales(module: "SRLightning") -> tuple[int, ...]:
    """The run's upscaling factors: ``training_config.scale``, else the model's ``scale`` hparam.

    The single implementation of that fallback, shared by the crop border, the
    input-contract check, artifact provenance, export and predict.

    Returns:
        The factors in the order configured, or ``()`` when neither source states one.
        A model hparam is free-form and not otherwise type-checked, so its entries are
        coerced with ``int()`` first.
    """
    scale = module.training_config.scale
    if scale is None:
        scale = module.model.hparams.get("scale")
        if scale is None:
            return ()
        scale = [int(s) for s in scale] if isinstance(scale, list | tuple) else int(scale)
    return as_scales(scale)


def run_scale(module: "SRLightning", why: str) -> int:
    """The run's one upscaling factor.

    Args:
        module: The Lightning module whose run is asked about.
        why: What needed the scale, for the error message.

    Raises:
        ValueError: If no scale is available, or the run has several: what needs *one*
            scale (a crop border, an artifact filename) cannot be answered.
    """
    scales = run_scales(module)
    if not scales:
        raise ValueError(
            f"{why}, but no scale is available: set training_config.scale, or use a "
            f"model that declares a 'scale' hparam."
        )
    if len(scales) > 1:
        raise ValueError(
            f"{why}, but this run trains at several scales {list(scales)} and has no single "
            f"one. Pick a scale explicitly."
        )
    return scales[0]


def predict_scale(module: "SRLightning") -> int:
    """The scale ``predict`` (and export) runs at, whatever the model's input contract.

    ``eval_config.predict_scale`` when set, else the run's only scale. It drives both the
    bicubic upsample of a ``pre_upsampled`` model and the ``scale=`` handed to a
    :attr:`~sisr.models.base.SRModel.scale_conditioned` one, so the two cannot disagree.

    A multi-scale run without ``predict_scale`` is refused rather than defaulted: there
    is no HR at predict time to read the scale from, and any default (first, largest)
    would silently return a different size than the user may expect.

    Raises:
        ValueError: If ``predict_scale`` is set but is not one of the run's scales; if the
            run has several scales and ``predict_scale`` is unset; or if no scale is
            available at all.
    """
    chosen = module.eval_config.predict_scale
    scales = run_scales(module)
    if chosen is None:
        if len(scales) > 1:
            raise ValueError(
                f"This run trains at scales {list(scales)}; predict has no HR to read the "
                f"scale from, so set model.eval_config.init_args.predict_scale to one of them."
            )
        return run_scale(module, "predict needs a scale")
    if scales and chosen not in scales:
        raise ValueError(
            f"model.eval_config.init_args.predict_scale={chosen} is not one of the run's "
            f"scales {list(scales)}; the model was never trained at it."
        )
    return chosen
