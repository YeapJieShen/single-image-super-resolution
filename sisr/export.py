"""Bare-model ONNX export.

Exports ``module.model`` **without** the processor, so the graph matches
:meth:`SRLightning.forward`, which is itself model-only. Deliberate: a consumer
is expected to have ``sisr`` importable and call ``processor.extract`` /
``reconstruct`` itself.

**What that means per processor:**

- :class:`~sisr.processors.RGBProcessor` (SRResNet): both are identity, so the
  bare graph is already end-to-end LR-RGB -> SR-RGB.
- :class:`~sisr.processors.RGBSignedOutputProcessor`: the same graph emits
  ``[-1, 1]``; the consumer applies ``(out + 1) / 2``. Input side unchanged.
- :class:`~sisr.processors.YChannelProcessor` (SRCNN) and
  :class:`~sisr.processors.StudioYChannelProcessor` (VDSR, DRCN; studio-range Y in and out):
  **Y -> Y only.**
  Rebuilding RGB needs the LR image's Cb/Cr on the SR grid (MATLAB-bicubic resized for a
  native-LR model, centre-cropped for a pre-upsampled one), which this omits -- a non-Python
  consumer must reimplement that chroma path.

The graph carries the same provenance metadata as the checkpoint sinks, one
field per ``metadata_props`` entry rather than one blob, because Netron renders
per-field props as a readable table. That map is string->string, so non-strings
are JSON-encoded.

**Scale.** A graph serves one scale: the one :func:`~sisr.scales.predict_scale`
resolves, so export and ``sisr predict`` agree. A multi-scale run must set
``eval_config.predict_scale``. ``io.scale`` records that one scale as an int,
never the run's list.

Requires the ``export`` extra. The import is gated inside :func:`to_onnx`, so
even ``import sisr.export`` stays free of the dependency until it is invoked.
"""

from __future__ import annotations

import warnings
from os import PathLike
from typing import TYPE_CHECKING

import torch

from . import artifacts
from .models.base import SRModelOutput, unwrap_primary
from .scales import predict_scale

if TYPE_CHECKING:
    from .training import SRLightning

_EXTRA_HINT = (
    "ONNX export requires the optional 'export' extra: "
    "pip install '.[export]' (or: python -m uv pip install '.[export]')."
)


def _require_onnx() -> None:
    """Raise a clear ``ImportError`` if ``onnx`` is not installed."""
    try:
        import onnx  # noqa: F401
    except ImportError as e:
        raise ImportError(f"onnx is not installed. {_EXTRA_HINT}") from e


class _PrimaryOnly(torch.nn.Module):
    """Traces only a model's primary output, whichever return shape it uses.

    ``torch.onnx.export``'s legacy tracer accepts only tensors (or plain
    tuples/lists/dicts of them) as outputs -- a model returning
    :class:`~sisr.models.base.SRModelOutput` cannot be traced directly
    (``RuntimeError: ... unsupported type``). ``to_onnx`` only wraps a model
    in this when it actually returns a record (see the ``wraps_output``
    probe below), so every existing bare-tensor export is completely
    untouched -- this shim's cosmetic cost (initializer names in the traced
    graph gain a ``wrapped.`` prefix) is paid only when unwrapping is
    actually needed.
    """

    def __init__(self, wrapped: torch.nn.Module, scale: int | None = None):
        super().__init__()
        self.wrapped = wrapped
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.wrapped(x) if self.scale is None else self.wrapped(x, scale=self.scale)
        return unwrap_primary(out)


def to_onnx(
    module: SRLightning,
    file_path: str | PathLike,
    *,
    ckpt_path: str | PathLike | None = None,
    input_sample: torch.Tensor | None = None,
    opset_version: int = 17,
) -> None:
    """Export ``module.model`` (the bare SR model) to ONNX with dynamic H/W.

    Traces the wrapped model alone — see the module docstring for why the
    processor is excluded and what that means for SRCNN consumers. The
    exported graph accepts arbitrary spatial dimensions (``dynamic_axes`` on
    height/width) because real images vary in H/W independently of
    ``training_config.example_input_shape``: that field is a representative
    dummy shared by several fixed-shape uses (TensorBoard graph, ModelSummary
    FLOPs, the compile warm-up, and this function's own default
    ``input_sample``), none of which constrain inference spatial dims.

    Args:
        module: An :class:`~sisr.training.SRLightning` instance (e.g. built
            from YAML by :class:`~sisr.cli.SRLightningCLI`). Only
            ``module.model`` is traced.
        file_path: Destination ``.onnx`` file path.
        ckpt_path: Optional path to a Lightning checkpoint. When given, its
            ``state_dict`` is loaded into ``module`` before export — use this
            to export trained weights rather than ``module``'s current
            (e.g. freshly initialized) ones. Loaded with ``weights_only=True``.
        input_sample: Dummy input tensor for tracing, shape ``(1, C, H, W)``.
            Defaults to ``torch.zeros(1, *module.training_config.example_input_shape)``.
        opset_version: ONNX opset to target. Defaults to ``17`` — a floor
            broadly supported by onnxruntime and TensorRT's ``trtexec``, not
            the newest opset torch happens to default to.

    Raises:
        ImportError: If ``onnx`` is not installed (see the ``export`` extra).
        ValueError: If ``input_sample`` is omitted and
            ``module.training_config.example_input_shape`` is unset; or if the
            scale cannot be resolved (see :func:`~sisr.scales.predict_scale`:
            a multi-scale run needs ``eval_config.predict_scale``).
    """
    _require_onnx()

    global_step: int | None = None
    batch_step: int | None = None
    epoch: int | None = None
    monitor: str | None = None
    monitor_value: float | None = None
    if ckpt_path is not None:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        module.load_state_dict(checkpoint["state_dict"])
        # Carry the source checkpoint's own provenance forward when present (only
        # populated on checkpoints saved after SRLightning.on_save_checkpoint shipped;
        # absent on older ones, in which case these stay None).
        global_step = checkpoint.get("global_step")
        epoch = checkpoint.get("epoch")
        ckpt_training = checkpoint.get("sisr_meta", {}).get("training", {})
        # The batch axis has no top-level key of its own -- Lightning writes only
        # `global_step` there -- so it comes from the sisr envelope, and is absent
        # (None) on any checkpoint written before that field existed.
        batch_step = ckpt_training.get("batch_step")
        monitor = ckpt_training.get("monitor")
        monitor_value = ckpt_training.get("monitor_value")

    if input_sample is None:
        shape = module.training_config.example_input_shape
        if shape is None:
            raise ValueError(
                "to_onnx needs a dummy input to trace the graph: pass "
                "input_sample explicitly, or set "
                "module.training_config.example_input_shape."
            )
        input_sample = torch.zeros(1, *shape)
    scale = predict_scale(module)

    model = module.model
    # A scale-conditioned model is one graph per scale: trace the resolved one. A
    # pre-upsampled model's graph is scale-free, but io.scale still tells the consumer
    # what to upsample by, so it records the same resolved scale.
    fixed_scale = scale if model.scale_conditioned else None
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            probe = (
                model(input_sample)
                if fixed_scale is None
                else model(input_sample, scale=fixed_scale)
            )
            wraps_output = isinstance(probe, SRModelOutput)
        trace_target = (
            _PrimaryOnly(model, fixed_scale) if wraps_output or fixed_scale is not None else model
        )
        with warnings.catch_warnings():
            # dynamo=False (the legacy TorchScript exporter) is deliberate: torch's
            # newer torch.export-based path needs `onnxscript`, outside the
            # `export` extra's onnx+onnxruntime scope (see pyproject.toml). Both
            # warnings below are expected consequences of that choice, not export
            # defects — the DeprecationWarning is the legacy exporter announcing
            # itself, and the TracerWarning is `clamp_output`'s constant-False
            # default branch (SRModel.forward's direct-call convenience, never
            # taken from this call site) being recorded as a Python bool, not a
            # tensor, so it can never diverge across export vs. real inference.
            # Not filtered by `module=`: torch.onnx.export's own DeprecationWarning
            # uses stacklevel=2, so warnings attributes it to *this* call site, not
            # torch.onnx — scoping to this narrow `with` block is what keeps the
            # ignore from hiding anything else.
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            torch.onnx.export(
                trace_target,
                (input_sample,),
                str(file_path),
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input": {2: "height", 3: "width"},
                    "output": {2: "height", 3: "width"},
                },
                opset_version=opset_version,
                dynamo=False,
            )
    finally:
        model.train(was_training)

    _write_metadata_props(
        module,
        file_path,
        scale=scale,
        global_step=global_step,
        batch_step=batch_step,
        epoch=epoch,
        monitor=monitor,
        monitor_value=monitor_value,
    )


def _write_metadata_props(
    module: SRLightning,
    file_path: str | PathLike,
    *,
    scale: int,
    global_step: int | None,
    batch_step: int | None,
    epoch: int | None,
    monitor: str | None,
    monitor_value: float | None,
) -> None:
    """Stamp the shared provenance metadata onto the just-exported ONNX file.

    Loads the model ``torch.onnx.export`` just wrote, adds one
    ``metadata_props`` entry per top-level :func:`~sisr.training.metadata.build_metadata`
    field, and re-saves in place. ``metadata_props`` is ``string -> string`` only, so
    ``str`` fields (``format``, ``created``) are stored as-is and every other
    (dict-valued) field is JSON-encoded — per-field rather than one opaque blob, so a
    tool like Netron renders them as a readable table.

    ``io.scale`` is narrowed to the one scale the graph serves: a multi-scale run's
    metadata lists every scale, but this file holds a single-scale graph.

    Args:
        module: The :class:`~sisr.training.SRLightning` instance that was exported.
        file_path: Path to the ``.onnx`` file just written by ``torch.onnx.export``.
        scale: The scale the graph was exported at.
        global_step: Forwarded to :func:`~sisr.training.metadata.build_metadata`.
        batch_step: Forwarded to :func:`~sisr.training.metadata.build_metadata`.
        epoch: Forwarded to :func:`~sisr.training.metadata.build_metadata`.
        monitor: Forwarded to :func:`~sisr.training.metadata.build_metadata`.
        monitor_value: Forwarded to :func:`~sisr.training.metadata.build_metadata`.
    """
    import onnx

    from .training.metadata import build_metadata

    meta = build_metadata(
        module,
        global_step=global_step,
        batch_step=batch_step,
        epoch=epoch,
        monitor=monitor,
        monitor_value=monitor_value,
    )
    meta["io"]["scale"] = scale
    if "crop_border_by_scale" in meta["io"]:
        meta["io"]["crop_border_by_scale"] = {str(scale): scale}
    onnx_model = onnx.load(str(file_path))
    for key, value in artifacts.encode_metadata(meta).items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(onnx_model, str(file_path))
