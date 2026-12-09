"""Tests for sisr.export.to_onnx.

Skips cleanly when the optional `onnx` / `onnxruntime` extra is absent, so the
suite stays green for contributors who don't install `.[export]`. The CI
`onnx-export` job in `.github/workflows/test.yml` installs the extra so these
tests actually run somewhere.
"""

import json
import sys

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

from sisr.export import to_onnx  # noqa: E402
from sisr.models.base import SRModelOutput, unwrap_primary  # noqa: E402
from sisr.models.srcnn import SRCNN, SRCNNTrainingConfig  # noqa: E402
from sisr.models.srresnet import SRResNet, SRResNetTrainingConfig  # noqa: E402
from sisr.processors import RGBProcessor, YChannelProcessor  # noqa: E402
from sisr.training import SRLightning  # noqa: E402


def _make_srcnn_module(example_input_shape: tuple[int, ...] | None) -> SRLightning:
    """Tiny Y-channel SRCNN — small enough to trace/export quickly."""
    model = SRCNN(num_channels=1, num_filters=(8, 4), kernel_sizes=(5, 1, 3), padding=0)
    training_config = SRCNNTrainingConfig(example_input_shape=example_input_shape, scale=2)
    return SRLightning(model=model, processor=YChannelProcessor(), training_config=training_config)


def _make_srresnet_module(example_input_shape: tuple[int, ...] | None) -> SRLightning:
    """Tiny RGB SRResNet (x4) — small enough to trace/export quickly."""
    model = SRResNet(
        scale=4,
        in_out_channels=3,
        hidden_channel=8,
        kernel_sizes=(9, 3, 9),
        num_residual_blocks=2,
        padding="same",
    )
    training_config = SRResNetTrainingConfig(example_input_shape=example_input_shape)
    return SRLightning(model=model, processor=RGBProcessor(), training_config=training_config)


def _run_ort(onnx_path, x: torch.Tensor) -> np.ndarray:
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {"input": x.numpy()})
    return out


@pytest.mark.parametrize(
    ("make_module", "export_shape", "sizes"),
    [
        (_make_srcnn_module, (1, 48, 48), [(48, 48), (30, 70)]),
        (_make_srresnet_module, (3, 16, 16), [(16, 16), (20, 28)]),
    ],
    ids=["srcnn", "srresnet"],
)
def test_to_onnx_parity_and_dynamic_axes(tmp_path, make_module, export_shape, sizes):
    """Exported graph matches torch eager at the export size AND a different one.

    The second (different) size in `sizes` is the load-bearing assertion for
    `dynamic_axes`: a fixed-shape export would only pass the first.
    """
    module = make_module(export_shape)
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path)

    model = module.model
    model.eval()
    channels = export_shape[0]
    for h, w in sizes:
        x = torch.rand(1, channels, h, w)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = _run_ort(onnx_path, x)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)


def test_to_onnx_requires_example_input_shape_or_input_sample():
    """No input_sample and no training_config.example_input_shape -> ValueError."""
    model = SRCNN(num_channels=1, num_filters=(8, 4), kernel_sizes=(5, 1, 3), padding=0)
    module = SRLightning(model=model, processor=YChannelProcessor())

    with pytest.raises(ValueError, match="example_input_shape"):
        to_onnx(module, "unused.onnx")


def test_to_onnx_accepts_explicit_input_sample(tmp_path):
    """An explicit input_sample bypasses the training_config.example_input_shape seam."""
    model = SRCNN(num_channels=1, num_filters=(8, 4), kernel_sizes=(5, 1, 3), padding=0)
    module = SRLightning(
        model=model, processor=YChannelProcessor(), training_config=SRCNNTrainingConfig(scale=2)
    )
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path, input_sample=torch.zeros(1, 1, 24, 24))

    model.eval()
    x = torch.rand(1, 1, 40, 40)
    with torch.no_grad():
        expected = model(x).numpy()
    actual = _run_ort(onnx_path, x)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)


def test_to_onnx_ckpt_path_loads_weights_before_export(tmp_path):
    """ckpt_path's state_dict is loaded into the module before tracing."""
    module = _make_srcnn_module(example_input_shape=(1, 32, 32))
    trained = _make_srcnn_module(example_input_shape=(1, 32, 32))
    with torch.no_grad():
        for p in trained.model.parameters():
            p.add_(1.0)
    assert not torch.equal(module.model.feat[0].weight, trained.model.feat[0].weight)

    ckpt_path = tmp_path / "trained.ckpt"
    torch.save({"state_dict": trained.state_dict()}, ckpt_path)

    onnx_path = tmp_path / "model.onnx"
    to_onnx(module, onnx_path, ckpt_path=ckpt_path)

    # The live module itself now carries the checkpoint's weights...
    assert torch.equal(module.model.feat[0].weight, trained.model.feat[0].weight)

    # ...and so does the exported graph.
    trained.model.eval()
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        expected = trained.model(x).numpy()
    actual = _run_ort(onnx_path, x)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("was_training", [True, False])
def test_to_onnx_restores_training_mode(tmp_path, was_training):
    """model.training is restored after export, whatever it was before."""
    module = _make_srcnn_module(example_input_shape=(1, 16, 16))
    module.model.train(was_training)

    to_onnx(module, tmp_path / "model.onnx")

    assert module.model.training is was_training


def test_to_onnx_leaves_a_train_mode_batchnorm_model_untouched(tmp_path):
    """Exporting must not change the model it exports. A freshly built or loaded module
    is in train mode, where any forward updates BatchNorm running stats -- so the
    export's own forwards must run in eval mode, and the graph must carry the weights
    the module held before export."""
    module = _make_srresnet_module(example_input_shape=(3, 16, 16))
    module.model.train()
    before = {k: v.clone() for k, v in module.model.state_dict().items()}
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path)

    after = module.model.state_dict()
    assert [k for k in before if not torch.equal(before[k], after[k])] == []
    reference = _make_srresnet_module(example_input_shape=(3, 16, 16)).model
    reference.load_state_dict(before)
    reference.eval()
    x = torch.rand(1, 3, 20, 28, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = reference(x).numpy()
    np.testing.assert_allclose(_run_ort(onnx_path, x), expected, atol=1e-4, rtol=1e-3)


def test_to_onnx_missing_onnx_raises_import_error_with_extra_hint(monkeypatch):
    """Simulates `onnx` missing (sys.modules poisoning) -> ImportError mentioning the extra."""
    monkeypatch.setitem(sys.modules, "onnx", None)
    module = _make_srcnn_module(example_input_shape=(1, 16, 16))

    with pytest.raises(ImportError, match=r"\[export\]"):
        to_onnx(module, "unused.onnx")


# ---------------------------------------------------------------------------
# metadata_props (provenance)
# ---------------------------------------------------------------------------


def test_to_onnx_writes_metadata_props(tmp_path):
    """Every top-level build_metadata field lands as its own metadata_props
    entry — per-field, not one opaque blob, so Netron renders a table.
    str fields are stored as-is; every other field is JSON-encoded."""
    module = _make_srcnn_module(example_input_shape=(1, 16, 16))
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path)

    onnx_model = onnx.load(str(onnx_path))
    props = {p.key: p.value for p in onnx_model.metadata_props}
    assert set(props.keys()) == {
        "format",
        "kind",
        "created",
        "versions",
        "model",
        "processor",
        "criterion",
        "io",
        "eval_config",
        "training",
    }
    assert props["format"] == "sisr-meta-v2"  # stored as-is: already a str
    assert props["kind"] == "sr_model"  # stored as-is: already a str

    model_field = json.loads(props["model"])
    assert model_field["class_path"] == "sisr.models.srcnn.model.SRCNN"
    assert model_field["init_args"] == {
        "num_channels": 1,
        "num_filters": [8, 4],
        "kernel_sizes": [5, 1, 3],
        "padding": 0,
        "eval_padding": None,
        "eval_padding_mode": "replicate",
    }

    io_field = json.loads(props["io"])
    assert io_field["input"] == "pre_upsampled"
    assert io_field["input_channels"] == 1
    assert io_field["output_range"] == [0.0, 1.0]
    assert io_field["output_colorspace"] == "Y"

    training_field = json.loads(props["training"])
    assert training_field == {
        "global_step": None,
        "batch_step": None,
        "epoch": None,
        "monitor": None,
        "monitor_value": None,
    }


def test_to_onnx_metadata_props_carry_ckpt_provenance_forward(tmp_path):
    """When ckpt_path is given, the source checkpoint's own global_step/epoch/
    sisr_meta.training (monitor, monitor_value) are carried into the exported
    graph's metadata_props rather than left blank."""
    module = _make_srcnn_module(example_input_shape=(1, 16, 16))
    ckpt_path = tmp_path / "trained.ckpt"
    torch.save(
        {
            "state_dict": module.state_dict(),
            "global_step": 999,
            "epoch": 3,
            "sisr_meta": {"training": {"monitor": "psnr/val/RGB", "monitor_value": 31.2}},
        },
        ckpt_path,
    )
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path, ckpt_path=ckpt_path)

    onnx_model = onnx.load(str(onnx_path))
    props = {p.key: p.value for p in onnx_model.metadata_props}
    training_field = json.loads(props["training"])
    assert training_field == {
        "global_step": 999,
        "batch_step": None,
        "epoch": 3,
        "monitor": "psnr/val/RGB",
        "monitor_value": 31.2,
    }


def test_to_onnx_metadata_props_skip_cleanly_without_ckpt_sisr_meta(tmp_path):
    """A ckpt_path saved before sisr_meta existed (no 'sisr_meta' key) must not
    crash export — training fields simply stay None."""
    module = _make_srcnn_module(example_input_shape=(1, 16, 16))
    ckpt_path = tmp_path / "old_style.ckpt"
    torch.save({"state_dict": module.state_dict()}, ckpt_path)
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path, ckpt_path=ckpt_path)

    onnx_model = onnx.load(str(onnx_path))
    props = {p.key: p.value for p in onnx_model.metadata_props}
    training_field = json.loads(props["training"])
    assert training_field["monitor"] is None
    assert training_field["monitor_value"] is None
    assert training_field["global_step"] is None


class _RecordWrappingSRCNN(SRCNN):
    """See tests/training/test_lightning_module.py's twin -- proves the
    traced ONNX graph is indifferent to which return shape the model uses."""

    def forward(self, x):
        primary = super().forward(x)
        return SRModelOutput(primary=primary, extras={"echo": primary + 1.0})


def test_to_onnx_exports_only_the_primary_when_the_model_returns_a_record(tmp_path):
    """A model returning SRModelOutput must export identically to one
    returning a bare tensor -- to_onnx traces only the primary field."""
    model = _RecordWrappingSRCNN(
        num_channels=1, num_filters=(8, 4), kernel_sizes=(5, 1, 3), padding=0
    )
    training_config = SRCNNTrainingConfig(example_input_shape=(1, 32, 32), scale=2)
    module = SRLightning(
        model=model, processor=YChannelProcessor(), training_config=training_config
    )
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path)

    model.eval()
    x = torch.rand(1, 1, 40, 40)
    with torch.no_grad():
        expected = model(x).primary.numpy()
    actual = _run_ort(onnx_path, x)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize(
    ("make_module", "example_input_shape"),
    [
        (_make_srcnn_module, (1, 32, 32)),
        (_make_srresnet_module, (3, 32, 32)),
    ],
    ids=["srcnn", "srresnet"],
)
def test_to_onnx_plain_model_initializer_names_have_no_wrapped_prefix(
    tmp_path, make_module, example_input_shape
):
    """A plain-tensor model's export must take the untouched code path: none
    of its initializer names in the exported graph gain the "wrapped." prefix
    _PrimaryOnly would add. (The tracer also emits ordinary onnx::-prefixed
    constant initializers that aren't state_dict entries at all, so a full
    state_dict-subset check isn't the right stronger assertion here.)"""
    module = make_module(example_input_shape=example_input_shape)
    onnx_path = tmp_path / "model.onnx"

    to_onnx(module, onnx_path)

    onnx_model = onnx.load(str(onnx_path))
    initializer_names = {init.name for init in onnx_model.graph.initializer}

    wrapped_names = {name for name in initializer_names if name.startswith("wrapped.")}
    assert not wrapped_names


def test_to_onnx_exports_a_real_drcn_with_its_recursions_unrolled(tmp_path):
    """The shipped record-returning model, not a stand-in: the exported graph
    must reproduce DRCN's ensemble output, whatever the input size."""
    from sisr.models.drcn import DRCN, DRCNTrainingConfig

    torch.manual_seed(0)
    model = DRCN(in_out_channels=1, features=8, recursions=3)
    with torch.no_grad():
        model.ensemble.copy_(torch.tensor([0.5, 0.3, 0.1, 0.4]))
    module = SRLightning(
        model=model,
        processor=YChannelProcessor(),
        training_config=DRCNTrainingConfig(example_input_shape=(1, 16, 16), scale=2),
    )
    onnx_path = tmp_path / "drcn.onnx"

    to_onnx(module, onnx_path)

    model.eval()
    for size in [(16, 16), (20, 24)]:
        x = torch.rand(1, 1, *size)
        with torch.no_grad():
            expected = model(x).primary.numpy()
        np.testing.assert_allclose(_run_ort(onnx_path, x), expected, atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# multi-scale runs: one graph per scale, the predict scale
# ---------------------------------------------------------------------------


def _make_mdsr_module(predict_scale: int | None) -> SRLightning:
    from sisr.models.mdsr import MDSR, MDSREvalConfig, MDSRTrainingConfig

    torch.manual_seed(0)
    return SRLightning(
        model=MDSR(scale=[2, 3, 4], features=8, num_blocks=1),
        processor=RGBProcessor(),
        training_config=MDSRTrainingConfig(scale=[2, 3, 4], example_input_shape=(3, 8, 8)),
        eval_config=MDSREvalConfig(ssim_channels=[], predict_scale=predict_scale),
    )


def _make_vdsr_module(predict_scale: int | None) -> SRLightning:
    from sisr.models.vdsr import VDSR, VDSREvalConfig, VDSRTrainingConfig

    return SRLightning(
        model=VDSR(depth=3, features=4),
        processor=YChannelProcessor(),
        training_config=VDSRTrainingConfig(scale=[2, 3, 4], example_input_shape=(1, 8, 8)),
        eval_config=VDSREvalConfig(ssim_channels=[], predict_scale=predict_scale),
    )


def _onnx_io(onnx_path) -> dict:
    props = {p.key: p.value for p in onnx.load(str(onnx_path)).metadata_props}
    return json.loads(props["io"])


def test_to_onnx_traces_a_scale_conditioned_run_at_its_predict_scale(tmp_path):
    """BUG-6: MDSR trained at [2, 3, 4] with predict_scale=4 exports the x4 graph and
    records 4, not the first scale's graph labelled with the whole list."""
    module = _make_mdsr_module(predict_scale=4)
    onnx_path = tmp_path / "mdsr.onnx"

    to_onnx(module, onnx_path)

    x = torch.rand(1, 3, 6, 10)
    module.model.eval()
    with torch.no_grad():
        expected = unwrap_primary(module.model(x, scale=4)).numpy()
    out = _run_ort(onnx_path, x)
    assert out.shape[-2:] == (24, 40)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-3)
    io_field = _onnx_io(onnx_path)
    assert io_field["scale"] == 4
    assert io_field["crop_border_by_scale"] == {"4": 4}


def test_to_onnx_records_a_pre_upsampled_runs_predict_scale(tmp_path):
    """BUG-6: VDSR's graph is scale-free, so io.scale is what the consumer must
    upsample by -- the predict scale, as one int."""
    onnx_path = tmp_path / "vdsr.onnx"

    to_onnx(_make_vdsr_module(predict_scale=4), onnx_path)

    assert _onnx_io(onnx_path)["scale"] == 4


@pytest.mark.parametrize("make_module", [_make_mdsr_module, _make_vdsr_module])
def test_to_onnx_refuses_a_multi_scale_run_without_a_predict_scale(tmp_path, make_module):
    """Like predict: no scale is guessed for a run with several."""
    onnx_path = tmp_path / "model.onnx"

    with pytest.raises(ValueError, match=r"model\.eval_config\.init_args\.predict_scale"):
        to_onnx(make_module(predict_scale=None), onnx_path)
    assert not onnx_path.exists()
