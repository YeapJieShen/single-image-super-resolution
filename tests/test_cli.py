"""CLI tests: in-process config resolution.

Every assertion resolves a config via ``SRLightningCLI(args=..., run=False)`` (see
``_resolve``) or via a synchronous ``--help`` invocation — nothing spawns a
subprocess, so nothing pays the torch + lightning cold-import cost per test. The
installed ``sisr`` console script itself is smoke-tested in ``build.yml`` instead
(a packaging concern, not something every test run needs to re-pay for).
"""

import copy
import sys
import warnings
from pathlib import Path

import lightning
import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from sisr import artifacts
from sisr.scales import predict_scale

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "templates" / "config.srcnn.template.yaml"
SRRESNET_TEMPLATE = REPO_ROOT / "templates" / "config.srresnet.template.yaml"
SRGAN_TEMPLATE = REPO_ROOT / "templates" / "config.srgan.template.yaml"
ESRGAN_TEMPLATE = REPO_ROOT / "templates" / "config.esrgan.template.yaml"
MDSR_TEMPLATE = REPO_ROOT / "templates" / "config.mdsr.template.yaml"

_ignore_random_vgg = pytest.mark.filterwarnings("ignore:.*randomly initialised.*:UserWarning")


def _offline_args(template_path: Path, tmp_path: Path) -> list[str]:
    """Extra ``--config`` overlay a template needs to resolve off a training box.

    Only the two GAN templates (SRGAN, ESRGAN) need one; every other template resolves as shipped.
    Written as an overlay rather than ``--key=null`` because jsonargparse coerces
    a ``null`` CLI value for a ``str | None`` field to the *string* ``'None'``,
    which is exactly the silent-wrong-value class these two settings guard.

    ``init_from`` points at a golden ``.safetensors`` under the gitignored ``experiments/``
    tree — present on a training box, absent in CI and in every worktree.
    ``criterion.weights`` would otherwise download ~548 MB of VGG19 weights just
    to resolve a config; ``null`` builds a random VGG (and warns).
    """
    if template_path.name == ESRGAN_TEMPLATE.name:
        criterion: dict = {
            "class_path": "sisr.losses.WeightedSumLoss",
            "init_args": {
                "terms": {
                    "vgg": {
                        "class_path": "sisr.losses.VGG19FeatureLoss",
                        "init_args": {"layer": "vgg54", "before_activation": True, "weights": None},
                    },
                    "l1": {"class_path": "torch.nn.L1Loss"},
                },
                "weights": {"vgg": 1.0, "l1": 0.01},
            },
        }
    elif template_path.name == SRGAN_TEMPLATE.name:
        criterion = {
            "class_path": "sisr.losses.VGG19FeatureLoss",
            "init_args": {"layer": "vgg54", "weights": None},
        }
    else:
        return []
    overlay = tmp_path / "gan_offline_overlay.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "init_args": {
                        "training_config": {"init_args": {"init_from": None}},
                        "criterion": criterion,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return ["--config", str(overlay)]


SUBCLASS_MODE_CONFIG = """
optimizer:
  class_path: torch.optim.Adam
  init_args:
    lr: 1.0e-4
model:
  class_path: sisr.training.SRLightning
  init_args:
    model:
      class_path: sisr.models.srresnet.SRResNet
      init_args:
        scale: 4
    processor:
      class_path: sisr.processors.RGBSignedOutputProcessor
    training_config:
      class_path: sisr.models.srresnet.SRResNetTrainingConfig
      init_args:
        example_input_shape: [3, 24, 24]
    eval_config:
      class_path: sisr.models.srresnet.SRResNetEvalConfig
data:
  train_dataset:
    class_path: sisr.datasets.native_lr.TrainDataset
    init_args:
      img_dir: IMG_DIR
      scale: 4
      hr_crop_size: 96
  val_dataset:
    class_path: sisr.datasets.native_lr.ValidationDataset
    init_args:
      img_dir: IMG_DIR
      scale: 4
trainer:
  accelerator: cpu
  devices: 1
  logger: false
  enable_checkpointing: false
"""


def _resolve(*args: str):
    """Resolve a config fully in-process via ``SRLightningCLI(run=False)``.

    No subprocess, no CUDA: jsonargparse merges the YAML + CLI overrides +
    dataclass defaults and instantiates the classes, but never runs a training
    loop. ``--trainer.accelerator=cpu --trainer.devices=1`` is appended because
    ``run=False`` instantiates the Trainer, and both shipped templates request
    CUDA — the override lets resolution succeed on any machine without touching
    the model/processor/config fields the tests assert on.
    """
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    # LightningCLI warns when both `args=` and sys.argv[1:] are set (it sees pytest's
    # own argv); the strict global filterwarnings=error would turn that into a failure.
    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        # Two framework-internal warnings only fire on this in-process path and would
        # trip the strict "error" filter, so suppress them locally: jsonargparse's
        # DeprecationWarning (lightning's deprecated add_instantiator call), and "GPU
        # available but not used" (run=False + forced accelerator=cpu, harmless).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            return SRLightningCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                save_config_kwargs={"overwrite": True},
                args=[*args, "--trainer.accelerator=cpu", "--trainer.devices=1"],
                run=False,
            )
    finally:
        sys.argv = saved_argv


def test_subclass_mode_accepts_a_class_path_model_block(tmp_path):
    """A YAML naming its Lightning module by class_path builds that module.

    Guards the whole point of subclass mode: before it, model_class was fixed
    and no config could select a different module.
    """
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        SUBCLASS_MODE_CONFIG.replace("IMG_DIR", str(tmp_path).replace("\\", "/")),
        encoding="utf-8",
    )
    # See _resolve's comment: LightningCLI warns when both args= and pytest's own
    # sys.argv are set, which the strict global filterwarnings=error would fail on.
    # SUBCLASS_MODE_CONFIG also carries no seed_everything: (unlike the shipped
    # templates), so Lightning's own "No seed found" UserWarning needs the same
    # local suppression.
    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            warnings.filterwarnings("ignore", message="No seed found.*")
            cli = SRLightningCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                run=False,
                args=["--config", str(cfg)],
            )
    finally:
        sys.argv = saved_argv
    assert isinstance(cli.model, SRLightning)
    optimizer = cli.model.optimizer([torch.zeros(1, requires_grad=True)])
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_srcnn_config_resolves_in_process():
    """SRCNN template resolves to the paper-faithful model/processor/config
    classes — resolved in-process (no subprocess).

    Ports the class-wiring assertions of the old subprocess ``--print_config``
    test. ``cli.config`` is the same merged config ``--print_config`` dumps, so
    these assert on resolved objects rather than on dumped YAML text.
    """
    from sisr.models.srcnn import SRCNN, SRCNNEvalConfig, SRCNNTrainingConfig
    from sisr.processors import YChannelProcessor

    cli = _resolve("--config", str(TEMPLATE))
    m = cli.model
    assert isinstance(m.model, SRCNN)
    assert isinstance(m.processor, YChannelProcessor)
    assert isinstance(m.training_config, SRCNNTrainingConfig)
    assert isinstance(m.eval_config, SRCNNEvalConfig)
    assert m.eval_config.crop_border == 3  # inherited-default check
    assert m.eval_config.ssim_impl == "wang"  # inherited-default check
    # The authors' prototxt: reconstruction weights learn 10x slower than the other
    # two layers', and every bias learns 10x slower than the base rate. The nested
    # form also proves jsonargparse resolves layer_lrs' float-or-pair union.
    assert m.training_config.layer_lrs == [[1.0e-4, 1.0e-5], [1.0e-4, 1.0e-5], [1.0e-5, 1.0e-5]]
    # Top-level optimizer block linked from YAML.
    assert cli.config.optimizer.class_path == "torch.optim.SGD"
    # The removed model_colorspace field must not reappear.
    assert not hasattr(m, "model_colorspace")
    assert not hasattr(m.eval_config, "model_colorspace")


def test_srresnet_config_resolves_in_process():
    """SRResNet template resolves to the paper-faithful model/processor/config
    classes + the random-crop dataset specs — resolved in-process (no subprocess).
    Ports the class-wiring assertions of the old subprocess --print_config test."""
    from sisr.models.srresnet import (
        SRResNet,
        SRResNetEvalConfig,
        SRResNetTrainingConfig,
    )
    from sisr.processors import RGBSignedOutputProcessor

    cli = _resolve("--config", str(SRRESNET_TEMPLATE))
    m = cli.model
    assert isinstance(m.model, SRResNet)
    # The template ships the paper's [-1, 1] HR/target range.
    assert isinstance(m.processor, RGBSignedOutputProcessor)
    assert isinstance(m.training_config, SRResNetTrainingConfig)
    assert isinstance(m.eval_config, SRResNetEvalConfig)
    assert m.eval_config.crop_border == 4  # inherited-default check
    assert m.eval_config.ssim_impl == "daala"  # inherited-default check
    # Dataset specs stay plain {class_path, init_args} dicts (materialized lazily
    # in SRDataModule.setup), so assert on the resolved raw config.
    assert cli.config.data.train_dataset["class_path"] == "sisr.datasets.native_lr.TrainDataset"
    assert cli.config.data.val_dataset["class_path"] == "sisr.datasets.native_lr.ValidationDataset"
    assert cli.config.data.train_dataset["init_args"]["hr_crop_size"] == 96
    # The removed model_colorspace field must not reappear anywhere.
    assert not hasattr(m, "model_colorspace")
    assert not hasattr(m.eval_config, "model_colorspace")


@_ignore_random_vgg
def test_srgan_template_parses_and_builds(tmp_path: Path):
    """The YAML path is the whole point; constructing the module in Python proves
    nothing about it. A prior arc shipped a composite-loss feature whose only
    tests built it in Python, leaving the YAML wiring — the deliverable —
    unguarded.

    The nested discriminator/discriminator_optimizer blocks are the part most
    likely to break: they are nested under ``model.init_args`` rather than
    top-level precisely because a second ``add_optimizer_args(link_to=...)``
    would target an argument ``SRLightning`` does not have, so nothing else in
    the repo exercises that shape.
    """
    from sisr.losses import AdversarialLoss, VGG19FeatureLoss
    from sisr.models.srgan import SRDiscriminator, SRGANEvalConfig, SRGANTrainingConfig
    from sisr.models.srresnet import SRResNet
    from sisr.processors import RGBSignedOutputProcessor
    from sisr.training import SRGANLightning

    cli = _resolve("--config", str(SRGAN_TEMPLATE), *_offline_args(SRGAN_TEMPLATE, tmp_path))

    m = cli.model
    assert isinstance(m, SRGANLightning)
    assert isinstance(m.model, SRResNet)
    assert isinstance(m.processor, RGBSignedOutputProcessor)
    assert isinstance(m.discriminator, SRDiscriminator)
    assert isinstance(m.adversarial_loss, AdversarialLoss)
    assert isinstance(m.training_config, SRGANTrainingConfig)
    assert isinstance(m.eval_config, SRGANEvalConfig)
    # Ledig's phi_5,4 content loss, with no total-variation term: TV at 2e-8 is
    # scoped in the paper to SRResNet-VGG22, not to the GAN variants.
    assert isinstance(m.criterion, VGG19FeatureLoss)
    assert m.criterion.layer == "vgg54"
    assert m.training_config.adversarial_weight == pytest.approx(1e-3)
    # The discriminator's dense head fixes its input size, so the train crop has
    # to agree with it or the first step is a raw Linear shape error.
    assert m.discriminator.hparams["hr_input_size"] == 96
    assert cli.config.data.train_dataset["init_args"]["hr_crop_size"] == 96
    # The nested optimizer block really produces a discriminator optimizer —
    # OptimizerCallable resolution off a nested key, not off a linked top-level one.
    opt_d = m.discriminator_optimizer(m.discriminator.parameters())
    assert isinstance(opt_d, torch.optim.Adam)
    assert opt_d.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert {id(p) for group in opt_d.param_groups for p in group["params"]} == {
        id(p) for p in m.discriminator.parameters()
    }
    # ...and the top-level lr_scheduler: key still links into the GAN module under
    # subclass mode, which is what carries the paper's second training phase.
    opt_g = m.optimizer(m.model.parameters())
    assert isinstance(m.lr_scheduler(opt_g), torch.optim.lr_scheduler.MultiStepLR)
    # ...and the nested discriminator_lr_scheduler decays the critic in step with
    # the generator — Ledig et al.'s one schedule describes the SRGAN networks as
    # a whole, not the generator alone.
    assert isinstance(m.discriminator_lr_scheduler(opt_d), torch.optim.lr_scheduler.MultiStepLR)


def test_srgan_template_ships_the_papers_full_two_phase_schedule():
    """Ledig trains 1e5 generator iterations at 1e-4, then 1e5 more at 1e-5.

    This module takes two optimizer steps per batch, so 2e5 iterations is
    ``max_steps: 400000`` *global steps*, while the decay milestone is in BATCHES —
    ``SRGANLightning`` steps its schedulers by hand, once per batch. Shipping half
    the schedule, or the full length with the scheduler commented out, reproduces
    neither phase of the paper.

    ``val_check_interval`` is in batches too (Lightning keys it on
    ``total_batch_idx`` whenever ``check_val_every_n_epoch`` is null, which this
    template sets), so 5000 there is the same 10000-global-step cadence the
    checkpoint callbacks fire on.

    The discriminator must decay on the same schedule as the generator: Ledig et
    al.'s sentence describes the SRGAN networks as a whole, and a critic left at
    1e-4 for the whole second phase while the generator drops to 1e-5 is a
    standard way to saturate the generator's adversarial gradient.
    """
    with SRGAN_TEMPLATE.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert data["trainer"]["max_steps"] == 400000
    assert data["trainer"]["check_val_every_n_epoch"] is None
    assert data["trainer"]["val_check_interval"] == 5000
    assert data["lr_scheduler"]["class_path"].endswith("MultiStepLR")
    assert data["lr_scheduler"]["init_args"]["milestones"] == [100000]
    assert data["lr_scheduler"]["init_args"]["gamma"] == pytest.approx(0.1)
    d_scheduler = data["model"]["init_args"]["discriminator_lr_scheduler"]
    assert d_scheduler["class_path"].endswith("MultiStepLR")
    assert d_scheduler["init_args"]["milestones"] == [100000]
    assert d_scheduler["init_args"]["gamma"] == pytest.approx(0.1)


@_ignore_random_vgg
def test_srgan_template_resolves_without_the_init_from_artifact(tmp_path: Path):
    """Instantiating the model is what every subcommand does — ``validate``/``test``/
    ``export --ckpt_path`` included — so reading ``init_from`` at construction made
    all of them depend on the gitignored golden ``.safetensors``. This resolves the shipped
    template with ``init_from`` pointed at a file that does not exist: it must build,
    because nothing here is fitting.
    """
    overlay = tmp_path / "missing_init_from.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "init_args": {
                        "training_config": {
                            "init_args": {"init_from": str(tmp_path / "absent.safetensors")}
                        },
                        "criterion": {
                            "class_path": "sisr.losses.VGG19FeatureLoss",
                            "init_args": {"layer": "vgg54", "weights": None},
                        },
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    cli = _resolve("--config", str(SRGAN_TEMPLATE), "--config", str(overlay))

    assert cli.model.training_config.init_from == str(tmp_path / "absent.safetensors")


def test_srgan_template_ships_a_real_init_from_path():
    """The template's own init_from is exercised nowhere else — the test above
    overrides it to a missing path so it can run without the gitignored
    experiments/ tree. Assert the shipped value at least names a bare-weights
    artifact, which is the one kind SRGANLightning's setup accepts."""
    with SRGAN_TEMPLATE.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    init_from = data["model"]["init_args"]["training_config"]["init_args"]["init_from"]
    assert init_from.endswith(artifacts.SUFFIX)
    # Names a generator, not the sibling discriminator file and not a .ckpt --
    # both of which SRGANLightning's setup refuses, with different messages.
    assert Path(init_from).name.startswith("SRResNet_")


@_ignore_random_vgg
def test_dotted_override_keeps_the_config_subclass(tmp_path: Path):
    """A dotted CLI override sets its field and changes nothing else.

    jsonargparse treats a pure dataclass as a *closed* type by default, which
    made a dotted override rebuild the whole field from its **bare annotation**.
    The outcome then depended on how the module's ``__init__`` typed the
    argument, which is not a distinction any user could predict:

    * ``training_config`` is annotated ``SRGANTrainingConfig | None`` — the bare
      annotation already **is** the subclass, so nothing was lost.
    * ``eval_config`` is annotated ``SREvalConfig | None`` on the base module, so
      overriding any field on it dropped back to the base class and took every
      subclass-only default with it: ``perceptual_metrics`` emptied (the only
      metric family an adversarial run can be judged by) and ``ssim_impl``
      flipped ``'daala'`` → ``'wang'``, renumbering SSIM against a different
      convention with nothing logged.

    ``SRLightningCLI.__init__`` now re-enables subclasses for both config
    families, so both halves behave the same way. Each half is asserted on a
    field the base class either lacks or defaults differently — that, not the
    overridden value, is what says no rebuild happened. A jsonargparse release
    that changes the merge in either direction fails this test rather than
    silently producing a differently-scored experiment.
    """
    from sisr.models.srgan import SRGANEvalConfig, SRGANTrainingConfig
    from sisr.training import SREvalConfig

    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "init_args": {
                        "training_config": {
                            "init_args": {"init_from": str(tmp_path / "absent.safetensors")}
                        },
                        "criterion": {
                            "class_path": "sisr.losses.VGG19FeatureLoss",
                            "init_args": {"layer": "vgg54", "weights": None},
                        },
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    args = ["--config", str(SRGAN_TEMPLATE), "--config", str(overlay)]

    kept = _resolve(*args, "--model.init_args.training_config.adversarial_weight=0.5").model
    assert isinstance(kept.training_config, SRGANTrainingConfig)
    assert kept.training_config.adversarial_weight == pytest.approx(0.5)
    # Both are absent from the base class or default differently there, so their
    # survival is what says no rebuild happened.
    assert kept.training_config.init_from == str(tmp_path / "absent.safetensors")
    assert kept.training_config.example_input_shape == (3, 24, 24)

    kept_eval = _resolve(*args, "--model.init_args.eval_config.crop_border=0").model
    assert isinstance(kept_eval.eval_config, SRGANEvalConfig)
    assert type(kept_eval.eval_config) is not SREvalConfig
    assert kept_eval.eval_config.crop_border == 0
    # Both are subclass-only defaults the override never names: on the base class
    # they are [] and 'wang', so their survival is what says no rebuild happened.
    assert kept_eval.eval_config.perceptual_metrics == ["lpips", "dists"]
    assert kept_eval.eval_config.ssim_impl == "daala"


def test_dotted_override_keeps_a_base_annotated_training_config_subclass():
    """The ``training_config`` half of the same fix, on a template that can see it.

    SRGAN annotates ``training_config`` with its own subclass, so rebuilding the
    field from the annotation is a no-op there and that template cannot tell
    whether the fix applies to ``SRTrainingConfig`` at all. ``SRLightning``
    annotates it ``SRTrainingConfig | None``, and the SRResNet template fills it
    with ``SRResNetTrainingConfig``, so this is the configuration where the
    second entry in ``subclasses_enabled`` is load-bearing.

    ``scale`` and ``init_strategy`` exist only on the subclass — on a rebuilt
    base ``SRTrainingConfig`` the attribute access itself would raise.
    """
    from sisr.models.srresnet import SRResNetTrainingConfig

    m = _resolve(
        "--config",
        str(SRRESNET_TEMPLATE),
        "--model.init_args.training_config.example_input_shape=[3,32,32]",
    ).model
    assert isinstance(m.training_config, SRResNetTrainingConfig)
    assert m.training_config.example_input_shape == (3, 32, 32)
    assert m.training_config.scale == 4
    assert m.training_config.init_strategy == "default"


def test_composite_criterion_resolves_through_the_real_cli(tmp_path: Path):
    """The paper's SRResNet-VGG22 recipe (Ledig et al. §3.4: a VGG22 content
    term plus total variation at 2e-8, no pixel term) resolved from YAML through
    the real CLI, not constructed in Python.

    WeightedSumLoss(terms: dict[str, torch.nn.Module]) with per-term nested
    class_path/init_args relies on one specific jsonargparse capability that
    every other composite test bypasses by building objects directly. This is
    the one test that would catch a jsonargparse regression, a typo'd
    class_path in the README/templates, or a terms/weights rename.

    weights: null on the VGG term keeps this offline (random-init VGG) and
    fires the "randomly initialised" UserWarning at instantiation time, which
    the strict filterwarnings=error config would otherwise turn into a failure.
    """
    from sisr.losses import TotalVariationLoss, VGG19FeatureLoss, WeightedSumLoss

    overlay = {
        "model": {
            "criterion": {
                "class_path": "sisr.losses.WeightedSumLoss",
                "init_args": {
                    "terms": {
                        "vgg22": {
                            "class_path": "sisr.losses.VGG19FeatureLoss",
                            "init_args": {"layer": "vgg22", "weights": None},
                        },
                        "tv": {"class_path": "sisr.losses.TotalVariationLoss"},
                    },
                    "weights": {"vgg22": 1.0, "tv": 2.0e-8},
                },
            }
        }
    }
    overlay_path = tmp_path / "criterion_overlay.yaml"
    # sort_keys=False: yaml.safe_dump's default alphabetical sort would reorder
    # "terms" (tv before vgg22), and describe()'s order follows insertion order.
    overlay_path.write_text(yaml.safe_dump(overlay, sort_keys=False))

    with pytest.warns(UserWarning, match="randomly initialised"):
        cli = _resolve("--config", str(SRRESNET_TEMPLATE), "--config", str(overlay_path))

    criterion = cli.model.criterion
    assert isinstance(criterion, WeightedSumLoss)
    assert isinstance(criterion.terms["vgg22"], VGG19FeatureLoss)
    assert isinstance(criterion.terms["tv"], TotalVariationLoss)
    assert criterion.weights == {"vgg22": pytest.approx(1.0), "tv": pytest.approx(2.0e-8)}
    assert criterion.describe() == "1*vgg22 + 2e-08*tv"


def test_test_subcommand_help_exposes_ckpt_path_in_process(capsys, monkeypatch):
    """`test --help` documents --ckpt_path and --data.test_datasets.

    run=True + args=['test','--help'] parses in-process and exits after printing
    help (SystemExit) — no cold subprocess, no class instantiation. sys.argv is
    blanked so LightningCLI doesn't warn (→ error under the strict filter) about
    seeing both args= and pytest's own argv."""
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        SRLightningCLI(
            model_class=SRLightning,
            datamodule_class=SRDataModule,
            subclass_mode_model=True,
            auto_configure_optimizers=False,
            save_config_kwargs={"overwrite": True},
            args=["test", "--help"],
            run=True,
        )
    out = capsys.readouterr().out
    assert "--ckpt_path" in out
    assert "--data.test_datasets" in out


def test_export_subcommand_help_exposes_its_args_in_process(capsys, monkeypatch):
    """`export --help` documents --output_path, --ckpt_path, --opset_version.

    trainer_class is left at SRLightningCLI's default (_ExportTrainer) —
    building this parser never calls sisr.export.to_onnx's body (only inspects
    _ExportTrainer.export's signature), so it needs no onnx/onnxruntime install.
    """
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    monkeypatch.setattr(sys, "argv", sys.argv[:1])
    with pytest.raises(SystemExit):
        SRLightningCLI(
            model_class=SRLightning,
            datamodule_class=SRDataModule,
            subclass_mode_model=True,
            auto_configure_optimizers=False,
            save_config_kwargs={"overwrite": True},
            args=["export", "--help"],
            run=True,
        )
    out = capsys.readouterr().out
    assert "--output_path" in out
    assert "--ckpt_path" in out
    assert "--opset_version" in out


def test_export_subcommand_runs_end_to_end_in_process(tmp_path):
    """`sisr export --config ... --output_path ...` produces a real ONNX file.

    Exercises the full subcommand wiring (_ExportTrainer.export -> to_onnx)
    against the shipped SRCNN template, whose dataset dirs need not exist —
    export never calls SRDataModule.setup(). Skips cleanly without the
    optional onnx/onnxruntime extra.
    """
    pytest.importorskip("onnx")
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    output_path = tmp_path / "srcnn.onnx"
    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            # eval_padding lowers to an onnx::Slice the folder declines to fold.
            # An optimization notice, not a correctness one -- the graph is exported.
            warnings.filterwarnings("ignore", message="Constant folding - Only steps=1.*")
            SRLightningCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                save_config_kwargs={"overwrite": True},
                args=[
                    "export",
                    "--config",
                    str(TEMPLATE),
                    "--output_path",
                    str(output_path),
                    "--trainer.accelerator=cpu",
                    "--trainer.devices=1",
                ],
            )
    finally:
        sys.argv = saved_argv

    assert output_path.is_file()


def test_optimizer_lr_override_in_process():
    """Top-level --optimizer.init_args.lr override surfaces in the resolved config."""
    cli = _resolve("--config", str(TEMPLATE), "--optimizer.init_args.lr=5e-3")
    assert cli.config.optimizer.init_args.lr == pytest.approx(0.005)


def test_dataset_cli_override_fails_loudly_instead_of_silently_ignored():
    """--data.train_dataset.init_args.crops_per_image=8 must not silently no-op.

    jsonargparse treats `data.train_dataset` as an opaque `dict[str, Any]`, so a
    dotted CLI override targeting a nested `init_args` key lands as a stray
    sibling key next to `class_path`/`init_args` instead — `instantiate_class`
    never sees it, and the constructed dataset silently keeps
    crops_per_image=1. SRDataModule must reject the malformed spec loudly at
    construction (during `instantiate_classes()`, i.e. CLI resolution here)
    instead of quietly building the wrong dataset.
    """
    with pytest.raises(ValueError, match="crops_per_image"):
        _resolve(
            "--config",
            str(SRRESNET_TEMPLATE),
            "--data.train_dataset.init_args.crops_per_image=8",
        )


def test_dataset_whole_dict_cli_override_colliding_with_config_fails_loudly():
    """--data.train_dataset='{...}' colliding with the template's own
    train_dataset (--config already sets one) must not crash with
    jsonargparse's raw, unactionable AttributeError ('dict' object has no
    attribute 'init_args'). SRLightningCLI.parse_arguments must convert that
    into an actionable SystemExit instead.
    """
    with pytest.raises(SystemExit, match="already has a class_path"):
        _resolve(
            "--config",
            str(SRRESNET_TEMPLATE),
            '--data.train_dataset={"class_path": "sisr.datasets.native_lr.TrainDataset", '
            '"init_args": {"img_dir": "data/DIV2K_train_HR", "scale": 4, "hr_crop_size": 96, '
            '"crops_per_image": 8, "use_tqdm": true, "cache_dir": ".lmdb_cache/DIV2K_train_HR"}}',
        )


def test_dataset_whole_init_args_cli_override_colliding_with_config_fails_loudly():
    """--data.train_dataset.init_args='{...}' hits the same jsonargparse crash
    (a whole-dict CLI value merged against an already-dict prev_val the
    template set) and must also fail loudly with an actionable SystemExit."""
    with pytest.raises(SystemExit, match="already has a class_path"):
        _resolve(
            "--config",
            str(SRRESNET_TEMPLATE),
            '--data.train_dataset.init_args={"crops_per_image": 8}',
        )


def test_dataset_whole_dict_override_without_prior_config_value_still_works():
    """Regression: --data.predict_dataset='{...}' must keep working when
    neither shipped template sets predict_dataset — there is no prior dict
    value to collide with, so jsonargparse's merge never hits the
    prev_val.init_args crash. This is the documented `sisr predict` workflow
    (SRDataModule.predict_dataloader's own error message tells users to set
    data.predict_dataset exactly this way). A blanket pre-scan that rejects
    every whole-dict dataset override regardless of a prior value would break
    this working case — the guard must only intercept an actual collision.
    """
    cli = _resolve(
        "--config",
        str(SRRESNET_TEMPLATE),
        '--data.predict_dataset={"class_path": "sisr.datasets.predict.PredictDataset", '
        '"init_args": {"img_dir": "data/Set5_HR"}}',
    )
    assert cli.config.data.predict_dataset["class_path"] == "sisr.datasets.predict.PredictDataset"
    assert cli.config.data.predict_dataset["init_args"]["img_dir"] == "data/Set5_HR"


def test_matmul_precision_accepted_in_process():
    """--matmul_precision=medium overrides the template's shipped 'high' default."""
    cli = _resolve("--config", str(TEMPLATE), "--matmul_precision=medium")
    assert cli.config.matmul_precision == "medium"


def test_matmul_precision_template_default_is_high_in_process():
    """The shipped templates set matmul_precision: high (TF32 on Ampere+) by default."""
    cli = _resolve("--config", str(TEMPLATE))
    assert cli.config.matmul_precision == "high"


def test_matmul_precision_rejects_invalid_in_process():
    """Invalid matmul_precision is rejected by the Literal validator during parse
    (SystemExit from jsonargparse), before any class is instantiated."""
    with pytest.raises(SystemExit):
        _resolve("--config", str(TEMPLATE), "--matmul_precision=bogus")


def test_trainer_benchmark_template_default_is_true_in_process():
    """cuDNN autotuning rides on Lightning's own trainer.benchmark, not a custom key.

    Trainer(benchmark=...) already assigns torch.backends.cudnn.benchmark and
    coordinates it with trainer.deterministic; a separate top-level key would
    bypass that coordination.
    """
    cli = _resolve("--config", str(TEMPLATE))
    assert cli.config.trainer.benchmark is True
    assert not hasattr(cli.config, "cudnn_benchmark")


# In-process unit tests for SRLightningCLI.before_instantiate_classes. Subprocess
# tests above cover argparse wiring; these cover the hook's branching logic so it
# shows up in line coverage.
def _make_cli_stub(subcommand: str | None, matmul_precision: str | None):
    """Build an SRLightningCLI instance bypassing __init__ for direct hook testing."""
    from types import SimpleNamespace

    from sisr.cli import SRLightningCLI

    cli = SRLightningCLI.__new__(SRLightningCLI)
    cli.subcommand = subcommand
    cli.config = (
        {subcommand: SimpleNamespace(matmul_precision=matmul_precision)} if subcommand else {}
    )
    return cli


def test_before_instantiate_classes_calls_torch_setter(monkeypatch):
    """When matmul_precision is set, torch.set_float32_matmul_precision is called with it."""
    import torch

    calls: list[str] = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda p: calls.append(p))

    _make_cli_stub(subcommand="fit", matmul_precision="medium").before_instantiate_classes()

    assert calls == ["medium"]


def test_before_instantiate_classes_skips_when_unset(monkeypatch):
    """When matmul_precision is None, torch.set_float32_matmul_precision is NOT called."""
    import torch

    calls: list[str] = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda p: calls.append(p))

    _make_cli_stub(subcommand="fit", matmul_precision=None).before_instantiate_classes()

    assert calls == []


def test_before_instantiate_classes_skips_when_no_subcommand(monkeypatch):
    """The hook returns early when self.subcommand is None (e.g., --help)."""
    import torch

    calls: list[str] = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda p: calls.append(p))

    _make_cli_stub(subcommand=None, matmul_precision="medium").before_instantiate_classes()

    assert calls == []


TEMPLATE_PATHS = sorted((REPO_ROOT / "templates").glob("config.*.template.yaml"))
assert TEMPLATE_PATHS, "No templates found — check REPO_ROOT"


@pytest.mark.parametrize("template_path", TEMPLATE_PATHS, ids=[p.name for p in TEMPLATE_PATHS])
def test_template_yaml_parses(template_path: Path):
    """Every template YAML file must be valid YAML and have required keys."""
    with template_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict), f"{template_path} did not parse as a mapping"
    assert "trainer" in data and "model" in data and "data" in data


@_ignore_random_vgg
@pytest.mark.parametrize("template_path", TEMPLATE_PATHS, ids=[p.name for p in TEMPLATE_PATHS])
def test_template_disables_default_hp_metric(template_path: Path, tmp_path: Path):
    """Each shipped template must disable TensorBoard's hp_metric: -1 placeholder.

    Resolved in-process: cli.config is the same merged config --print_config would
    dump, so an inherited/overridden default is honored (checking the raw YAML
    would miss that)."""
    cli = _resolve("--config", str(template_path), *_offline_args(template_path, tmp_path))
    loggers = cli.config.trainer.logger
    tb = next(logger for logger in loggers if str(logger.class_path).endswith("TensorBoardLogger"))
    assert tb.init_args.default_hp_metric is False, (
        f"{template_path.name} does not disable the hp_metric placeholder. "
        f"Add `default_hp_metric: false` under the TensorBoardLogger init_args."
    )


# ---------------------------------------------------------------------------
# Template lifecycle: fit -> test -> predict -> export on every shipped template
# ---------------------------------------------------------------------------

# Per architecture, the smallest init_args that still build the template's network.
_TINY_MODEL_ARGS: dict[str, dict] = {
    "sisr.models.drcn.DRCN": {"features": 4, "recursions": 2},
    "sisr.models.edsr.EDSR": {"features": 4, "num_blocks": 1},
    "sisr.models.espcn.ESPCN": {"filters": [4, 4]},
    "sisr.models.esrgan.RRDBNet": {"features": 4, "growth": 4, "num_blocks": 1},
    "sisr.models.mdsr.MDSR": {"features": 4, "num_blocks": 1},
    "sisr.models.srcnn.SRCNN": {"num_filters": [4, 4]},
    "sisr.models.srresnet.SRResNet": {"hidden_channel": 4, "num_residual_blocks": 1},
    "sisr.models.vdsr.VDSR": {"depth": 3, "features": 4},
}
# A multi-scale template predicts at a non-first scale, so a stage that silently
# falls back to the first scale is caught.
_MULTI_SCALE_PREDICT_SCALE = 3
# Known bugs per template, with the exceptions they raise; each fix removes its entry.
_TEMPLATE_BUGS: dict[str, tuple[tuple[type[Exception], ...], list[str]]] = {}


def _lifecycle_param(template_path: Path) -> object:
    marks: tuple[pytest.MarkDecorator, ...] = ()
    if template_path.name in _TEMPLATE_BUGS:
        raises, reasons = _TEMPLATE_BUGS[template_path.name]
        marks = (pytest.mark.xfail(raises=raises, reason="; ".join(reasons), strict=True),)
    return pytest.param(template_path, id=template_path.name, marks=marks)


def _tiny_template(template_path: Path, tmp_path: Path) -> Path:
    """Write ``template_path`` as shipped, but on tiny synthetic data, a tiny model and CPU.

    Beyond sizes, paths and run length, it only sets what an offline 1-step run
    needs: no perceptual metrics, a checkpoint every step, a ``predict_scale`` for a
    multi-scale run, and a predict dataset plus writer. Every component (datasets,
    processor, criterion, callbacks, loggers, schedulers) stays the template's own.
    """
    rng = np.random.default_rng(seed=0)
    hr_dir, lr_dir = tmp_path / "hr", tmp_path / "lr"
    hr_dir.mkdir()
    lr_dir.mkdir()
    # 144 is divisible by every shipped scale and holds the largest crop (ESRGAN's 128).
    for i in range(2):
        arr = rng.integers(0, 256, size=(144, 144, 3), dtype=np.uint8)
        Image.fromarray(arr).save(hr_dir / f"img_{i}.png")
    Image.fromarray(rng.integers(0, 256, size=(12, 12, 3), dtype=np.uint8)).save(lr_dir / "lr.png")

    config = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    module = config["model"]["init_args"]
    module["model"]["init_args"].update(_TINY_MODEL_ARGS[module["model"]["class_path"]])
    eval_config = module["eval_config"].setdefault("init_args", {})
    # lpips needs the [perceptual] extra and both metrics download weights.
    eval_config["perceptual_metrics"] = []
    if isinstance(module["training_config"]["init_args"].get("scale"), list):
        eval_config["predict_scale"] = _MULTI_SCALE_PREDICT_SCALE

    data = config["data"]
    for spec in [data["train_dataset"], data["val_dataset"], *data["test_datasets"].values()]:
        spec["init_args"]["img_dir"] = str(hr_dir)
        if "cache_dir" in spec["init_args"]:
            spec["init_args"]["cache_dir"] = str(tmp_path / ".lmdb_cache")
        if "use_tqdm" in spec["init_args"]:
            spec["init_args"]["use_tqdm"] = False
    data["train_dataloader_kwargs"] = {"batch_size": 2, "num_workers": 0}
    data["val_dataloader_kwargs"] = {"batch_size": 1, "num_workers": 0}
    data["predict_dataset"] = {
        "class_path": "sisr.datasets.predict.PredictDataset",
        "init_args": {"img_dir": str(lr_dir)},
    }

    trainer = config["trainer"]
    trainer.update(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        val_check_interval=1,
        num_sanity_val_steps=0,
        benchmark=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    for logger in trainer["logger"]:
        logger["init_args"]["save_dir"] = str(tmp_path / "experiments")
    for callback in trainer["callbacks"]:
        if "every_n_train_steps" in callback.get("init_args", {}):
            callback["init_args"]["every_n_train_steps"] = 1
    trainer["callbacks"].append(
        {
            "class_path": "sisr.training.SRPredictionWriter",
            "init_args": {"output_dir": str(tmp_path / "predictions")},
        }
    )

    config_path = tmp_path / template_path.name
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


@_ignore_random_vgg
# The templates point TensorBoard and CSV at one shared log dir by design.
@pytest.mark.filterwarnings("ignore:Experiment logs directory .* exists and is not empty.*")
# TensorBoardLogger(log_graph=True) traces the graph with the deprecated torch.jit.trace.
@pytest.mark.filterwarnings("ignore:`torch.jit.trace[a-z_]*` is deprecated.*:FutureWarning")
# SRCNN's eval_padding lowers to an onnx::Slice the folder declines to fold.
@pytest.mark.filterwarnings("ignore:Constant folding - Only steps=1.*:UserWarning")
@pytest.mark.parametrize("template_path", [_lifecycle_param(p) for p in TEMPLATE_PATHS])
def test_template_lifecycle(template_path: Path, tmp_path: Path):
    """Every shipped template survives fit -> test -> predict -> export end to end.

    The parse/resolve tests above never run a template, so a wiring bug between
    components (a stage the template's model or data contract breaks) shipped unseen.
    """
    config = ["--config", str(_tiny_template(template_path, tmp_path))]
    config += _offline_args(template_path, tmp_path)

    _run_cli(["fit", *config])
    ckpt = ["--ckpt_path", str(sorted(tmp_path.rglob("*.ckpt"))[0])]
    _run_cli(["test", *config, *ckpt])
    cli = _run_cli(["predict", *config, *ckpt])

    scale = predict_scale(cli.model)
    (prediction,) = (tmp_path / "predictions").glob("*.png")
    with Image.open(prediction) as image:
        assert image.size == (12 * scale, 12 * scale)

    onnx = pytest.importorskip("onnx")
    onnxruntime = pytest.importorskip("onnxruntime")
    onnx_path = tmp_path / "model.onnx"
    _run_cli(["export", *config, *ckpt, "--output_path", str(onnx_path)])

    props = onnx.load(str(onnx_path)).metadata_props
    meta = artifacts.decode_metadata({p.key: p.value for p in props})
    assert meta["io"]["scale"] == scale
    channels = cli.model.training_config.example_input_shape[0]
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {"input": np.zeros((1, channels, 12, 12), dtype=np.float32)})
    out_scale = 1 if cli.model.model.input_contract == "pre_upsampled" else scale
    assert out.shape[-2:] == (12 * out_scale, 12 * out_scale)


# ---------------------------------------------------------------------------
# --ckpt_path round trip (real checkpoint, not fast_dev_run — which disables
# checkpointing entirely and so never exercises this)
# ---------------------------------------------------------------------------


def _run_cli(args: list[str]):
    """Run SRLightningCLI in-process for the given args, restoring sys.argv after.

    Mirrors ``_resolve``'s argv save/restore, but with ``run=True`` (the
    default) so the subcommand actually executes — needed here since the
    checkpoint round trip requires a real ``fit`` and a real second parse of
    ``--ckpt_path`` through ``LightningCLI._parse_ckpt_path``, not just config
    resolution. Returns the constructed ``SRLightningCLI`` so a caller can
    inspect ``.model`` as resolved *after* any ``--ckpt_path`` hyperparameter
    merge — ``_resolve``'s ``run=False`` path can't observe that merge at all,
    since ``_parse_ckpt_path`` no-ops when no subcommand was set up.
    """
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            warnings.filterwarnings(
                "ignore", category=lightning.pytorch.utilities.warnings.PossibleUserWarning
            )
            return SRLightningCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                save_config_callback=None,
                args=args,
            )
    finally:
        sys.argv = saved_argv


def _build_srcnn_checkpoint(tiny_rgb_image_dir: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Run a real (non-``fast_dev_run``) one-step ``fit`` and return (config_path, ckpt_path).

    ``fast_dev_run`` disables checkpointing entirely, so a real ``ModelCheckpoint``
    with ``every_n_train_steps=1`` is wired in instead to guarantee a ``.ckpt`` file
    after exactly one training step over the tiny fixture images.
    """
    ckpt_dir = tmp_path / "checkpoints"
    config = {
        "model": {
            "class_path": "sisr.training.SRLightning",
            "init_args": {
                "model": {
                    "class_path": "sisr.models.srcnn.SRCNN",
                    "init_args": {
                        "num_channels": 3,
                        "num_filters": [64, 32],
                        "kernel_sizes": [9, 1, 5],
                        "padding": 0,
                        "eval_padding": None,
                        "eval_padding_mode": "replicate",
                    },
                },
                "processor": {"class_path": "sisr.processors.RGBProcessor"},
                "training_config": {
                    "class_path": "sisr.training.SRTrainingConfig",
                    "init_args": {"scale": 2},
                },
                "eval_config": {
                    "class_path": "sisr.training.SREvalConfig",
                    "init_args": {"crop_border": 0},
                },
            },
        },
        # Without this the CLI warns "No seed found", which the strict warning
        # filter makes fatal -- and only when no earlier test has seeded the
        # process, so the test passed in a full run and failed on its own.
        "seed_everything": 42,
        # momentum=0.9 is load-bearing: it gives every optimizer's `state` dict a
        # non-empty momentum_buffer, which the resume test's vacuity guard requires
        # (see the `assert all(o["state"] ...)` in _assert_resume_restored_step_and_weights).
        "optimizer": {
            "class_path": "torch.optim.SGD",
            "init_args": {"lr": 1.0e-4, "momentum": 0.9},
        },
        "data": {
            "train_dataset": {
                "class_path": "sisr.datasets.pre_upsampled.TrainDataset",
                "init_args": {
                    "img_dir": str(tiny_rgb_image_dir),
                    "subimg_size": 33,
                    "stride": 14,
                    "scale": 2,
                    "use_tqdm": False,
                    "cache_dir": str(tmp_path / ".lmdb_cache"),
                },
            },
            "val_dataset": {
                "class_path": "sisr.datasets.pre_upsampled.ValidationDataset",
                "init_args": {"img_dir": str(tiny_rgb_image_dir), "scale": 2},
            },
            "train_dataloader_kwargs": {"batch_size": 2, "num_workers": 0},
            "val_dataloader_kwargs": {"batch_size": 1, "num_workers": 0},
        },
        "trainer": {
            "max_epochs": 1,
            "max_steps": 1,
            "limit_train_batches": 1,
            "limit_val_batches": 1,
            "num_sanity_val_steps": 0,
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "default_root_dir": str(tmp_path),
            "callbacks": [
                {
                    "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "init_args": {
                        "dirpath": str(ckpt_dir),
                        "filename": "sr-test",
                        "every_n_train_steps": 1,
                        "save_top_k": -1,
                    },
                }
            ],
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    _run_cli(["fit", "--config", str(config_path)])

    ckpt_files = sorted(ckpt_dir.glob("*.ckpt"))
    assert ckpt_files, "fit did not write a checkpoint"
    return config_path, ckpt_files[-1]


def _build_srresnet_checkpoint(tiny_rgb_image_dir: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Run a real one-step SRResNet fit and return (config_path, ckpt_path).

    Mirrors ``_build_srcnn_checkpoint``, but over SRResNet's native-LR pipeline
    and its ``SRResNetEvalConfig`` — the only shipped eval_config subclass with
    a subclass-only default (``ssim_impl='daala'``), which is what
    ``test_ckpt_path_preserves_eval_config_subclass_identity`` needs to observe.
    """
    ckpt_dir = tmp_path / "checkpoints"
    config = {
        "model": {
            "class_path": "sisr.training.SRLightning",
            "init_args": {
                "model": {
                    "class_path": "sisr.models.srresnet.SRResNet",
                    "init_args": {
                        "scale": 2,
                        "in_out_channels": 3,
                        "hidden_channel": 4,
                        "kernel_sizes": [3, 3, 3],
                        "num_residual_blocks": 1,
                        "padding": "same",
                    },
                },
                "processor": {"class_path": "sisr.processors.RGBProcessor"},
                "training_config": {
                    "class_path": "sisr.models.srresnet.SRResNetTrainingConfig",
                    "init_args": {"scale": 2},
                },
                "eval_config": {"class_path": "sisr.models.srresnet.SRResNetEvalConfig"},
            },
        },
        "optimizer": {"class_path": "torch.optim.SGD", "init_args": {"lr": 1.0e-4}},
        "data": {
            "train_dataset": {
                "class_path": "sisr.datasets.native_lr.TrainDataset",
                "init_args": {
                    "img_dir": str(tiny_rgb_image_dir),
                    "scale": 2,
                    "hr_crop_size": 24,
                    "use_tqdm": False,
                    "cache_dir": str(tmp_path / ".lmdb_cache"),
                },
            },
            "val_dataset": {
                "class_path": "sisr.datasets.native_lr.ValidationDataset",
                "init_args": {"img_dir": str(tiny_rgb_image_dir), "scale": 2},
            },
            "train_dataloader_kwargs": {"batch_size": 2, "num_workers": 0},
            "val_dataloader_kwargs": {"batch_size": 1, "num_workers": 0},
        },
        "trainer": {
            "max_epochs": 1,
            "max_steps": 1,
            "limit_train_batches": 1,
            "limit_val_batches": 1,
            "num_sanity_val_steps": 0,
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "default_root_dir": str(tmp_path),
            "callbacks": [
                {
                    "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "init_args": {
                        "dirpath": str(ckpt_dir),
                        "filename": "sr-test",
                        "every_n_train_steps": 1,
                        "save_top_k": -1,
                    },
                }
            ],
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    _run_cli(["fit", "--config", str(config_path)])

    ckpt_files = sorted(ckpt_dir.glob("*.ckpt"))
    assert ckpt_files, "fit did not write a checkpoint"
    return config_path, ckpt_files[-1]


def test_ckpt_path_round_trips_a_real_checkpoint(tiny_rgb_image_dir: Path, tmp_path: Path):
    """Regression: `--ckpt_path` must reload a checkpoint this project actually writes.

    Before the fix, ``SRLightning.__init__`` overwrote ``self._hparams`` with a
    '/'-flattened dict (built for clean TensorBoard HParams columns).
    ``LightningCLI._parse_ckpt_path`` reads the checkpoint's ``hyper_parameters``
    verbatim and re-parses it as CLI options (``model.<key>``), so a key like
    ``training_config/example_input_shape/0`` became an unparseable option name
    and every ``--ckpt_path`` invocation (fit resume, validate, test, export)
    raised ``SystemExit`` with "Parsing of ckpt_path hyperparameters failed!".

    Reloads the freshly-written checkpoint via ``validate --ckpt_path`` — the
    same code path ``fit`` (resume), ``test``, and ``export`` all share.
    """
    config_path, ckpt_path = _build_srcnn_checkpoint(tiny_rgb_image_dir, tmp_path)

    # Confirms the actual root cause is fixed, not just that nothing raised below:
    # hyper_parameters keys must not use the '/' TensorBoard-flattening separator,
    # which jsonargparse can't parse back as a CLI option name.
    raw = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    saved_hparams = raw["hyper_parameters"]
    assert saved_hparams, "checkpoint has no hyper_parameters"
    assert not any("/" in k for k in saved_hparams), (
        f"hyper_parameters keys must not contain '/': {list(saved_hparams)}"
    )

    # The actual regression: before the fix, this raised SystemExit from
    # LightningCLI._parse_ckpt_path failing to parse the '/'-keyed hparams.
    _run_cli(["validate", "--config", str(config_path), "--ckpt_path", str(ckpt_path)])


def test_ckpt_path_reloads_a_legacy_flattened_checkpoint(tiny_rgb_image_dir: Path, tmp_path: Path):
    """Regression: `--ckpt_path` must also reload checkpoints saved *before* the fix.

    This project already has long training runs whose only checkpoints predate
    the fix — resuming or testing them must keep working, not just newly-written
    checkpoints. Fabricates that scenario by taking a real checkpoint this branch
    writes and rewriting its ``hyper_parameters`` back into the pre-fix
    '/'-flattened shape (what ``SRLightning.__init__`` used to save, including the
    incidental ``processor``/``criterion`` entries), then reloads it exactly as
    ``sisr test``/``fit --ckpt_path`` would.
    """
    from sisr.training.lightning_module import SRLightning

    config_path, ckpt_path = _build_srcnn_checkpoint(tiny_rgb_image_dir, tmp_path)

    raw = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    legacy_hparams = SRLightning._flatten_hparams(raw["hyper_parameters"])
    legacy_hparams["processor"] = "RGBProcessor"
    legacy_hparams["criterion"] = "MSELoss"
    raw["hyper_parameters"] = legacy_hparams
    torch.save(raw, ckpt_path)

    # Must not raise — this is exactly the legacy-checkpoint scenario --ckpt_path failed on.
    _run_cli(["validate", "--config", str(config_path), "--ckpt_path", str(ckpt_path)])


def test_ckpt_path_preserves_eval_config_subclass_identity(
    tiny_rgb_image_dir: Path, tmp_path: Path
):
    """`--ckpt_path` reload must keep `eval_config`'s subclass, not just its values.

    A regression here would revert to instantiating the field's bare annotation
    type (base ``SREvalConfig``) from the checkpoint's stored dict instead of
    merging onto the class the config file already selected
    (``SRResNetEvalConfig``) — the two assertions below can fail independently:
    the reloaded object's *class*, a subclass-only *default* the checkpoint's
    stored dict never mentions at all, and a stored value that differs from the
    one ``--config`` resolves to.

    That third assertion is what makes the other two non-vacuous: ``--config``
    alone already selects ``SRResNetEvalConfig`` and already yields
    ``ssim_impl='daala'``, so both checkpoints below have their stored
    ``crop_border`` rewritten to 7 — a value nothing in the config produces (the
    class default is 4). Deleting the merge entirely leaves 4 behind and fails.

    ``_parse_ckpt_path`` merges the reconstructed ``training_config``/
    ``eval_config`` dict through the *subcommand's own* parser
    (``self._parser(subcommand)``) onto the already-resolved
    ``model.init_args.eval_config`` namespace, whose ``class_path`` is already
    ``SRResNetEvalConfig`` from ``--config``. That merge fills in the given keys
    as ``init_args`` overrides on the class already selected, so a subclass-only
    default the checkpoint's dict doesn't mention (``ssim_impl``, demonstrated
    here since it's the field this arc added) still applies. Routing the same
    merge through the top-level, subcommand-dispatching parser instead forces
    jsonargparse to re-validate the whole subclass spec from scratch and fall
    back to the field's bare annotation type — the base class, wrong default.
    """
    # Pre-fix RED is a construction-time SystemExit ("model, processor"
    # required), raised before either assertion below runs — structural, not
    # untried: `model` is Union-typed and required with no fallback, so any
    # un-nested override hits it before ever reaching eval_config's resolution.
    from sisr.models.srresnet import SRResNetEvalConfig

    config_path, ckpt_path = _build_srresnet_checkpoint(tiny_rgb_image_dir, tmp_path)

    # Simulates a checkpoint saved before `ssim_impl` existed: the field simply
    # isn't a key in its stored eval_config dict (dataclasses.asdict at save
    # time wouldn't have produced one yet) — SRResNetEvalConfig's own
    # ssim_impl='daala' default must still apply on reload, not the base's
    # 'wang'.
    raw = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    current_hparams = {k: dict(v) for k, v in raw["hyper_parameters"].items()}
    current_hparams["eval_config"]["crop_border"] = 7
    legacy_hparams = {k: dict(v) for k, v in current_hparams.items()}
    del legacy_hparams["eval_config"]["ssim_impl"]

    legacy_ckpt_path = tmp_path / "legacy.ckpt"
    torch.save({**raw, "hyper_parameters": legacy_hparams}, legacy_ckpt_path)
    current_ckpt_path = tmp_path / "current.ckpt"
    torch.save({**raw, "hyper_parameters": current_hparams}, current_ckpt_path)

    cli = _run_cli(["validate", "--config", str(config_path), "--ckpt_path", str(legacy_ckpt_path)])
    assert isinstance(cli.model.eval_config, SRResNetEvalConfig)
    assert cli.model.eval_config.ssim_impl == "daala"
    assert cli.model.eval_config.crop_border == 7

    # A checkpoint saved by the current code carries `ssim_impl` explicitly
    # (dataclasses.asdict includes every current field) — confirms identity
    # holds for the ordinary round trip too, not just the missing-key case above.
    cli = _run_cli(
        ["validate", "--config", str(config_path), "--ckpt_path", str(current_ckpt_path)]
    )
    assert isinstance(cli.model.eval_config, SRResNetEvalConfig)
    assert cli.model.eval_config.ssim_impl == "daala"
    assert cli.model.eval_config.crop_border == 7


def _resolve_with_ckpt(subcommand: str, *args: str):
    """Resolve ``subcommand`` through ``_parse_ckpt_path`` without running it.

    ``_resolve``'s ``run=False`` never reaches ``_parse_ckpt_path``; a real run
    needs data. Overriding ``_run_subcommand`` keeps the full parse, checkpoint
    merge and instantiation, and skips only the ``Trainer`` call.
    """
    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    class _ParseOnlyCLI(SRLightningCLI):
        def _run_subcommand(self, subcommand: str) -> None:
            pass

    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            return _ParseOnlyCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                save_config_callback=None,
                args=[
                    subcommand,
                    *args,
                    "--trainer.accelerator=cpu",
                    "--trainer.devices=1",
                    "--trainer.logger=false",
                ],
            )
    finally:
        sys.argv = saved_argv


@pytest.mark.parametrize("subcommand", ["fit", "validate", "test", "predict", "export"])
def test_ckpt_path_hparams_rank_below_config_and_cli(subcommand: str, tmp_path: Path):
    """Regression (BUG-2): precedence is CLI > ``--config`` > checkpoint hparams.

    ``LightningCLI._parse_ckpt_path`` merged the checkpoint over the parsed
    config, so a stored ``self_ensemble=False`` / ``predict_scale=None`` beat
    both the YAML and explicit flags: EDSR+ silently reported plain EDSR, and
    MDSR ``predict`` from a checkpoint could not choose a scale.

    The stored checkpoint differs from every layer above it, so each assertion
    names the layer that must win: ``round_to_uint8`` (set by the template),
    ``self_ensemble`` (set by an overlay ``--config``), ``predict_scale`` (set
    by the overlay and again on the CLI), and ``crop_border`` (set by no one,
    so the checkpoint fills it).
    """
    cli = _resolve("--config", str(MDSR_TEMPLATE))
    hparams = {key: dict(value) for key, value in cli.model.hparams.items()}
    hparams["eval_config"].update(
        round_to_uint8=False, self_ensemble=False, predict_scale=2, crop_border=7
    )
    ckpt_path = tmp_path / "mdsr.ckpt"
    torch.save({"hyper_parameters": hparams}, ckpt_path)
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "init_args": {
                        "eval_config": {"init_args": {"self_ensemble": True, "predict_scale": 3}}
                    }
                }
            }
        )
    )
    base = ["--config", str(MDSR_TEMPLATE), "--ckpt_path", str(ckpt_path)]

    eval_config = _resolve_with_ckpt(subcommand, *base).model.eval_config
    assert (eval_config.round_to_uint8, eval_config.self_ensemble) == (True, False)
    assert (eval_config.predict_scale, eval_config.crop_border) == (2, 7)

    eval_config = _resolve_with_ckpt(subcommand, *base, "--config", str(overlay)).model.eval_config
    assert (eval_config.self_ensemble, eval_config.predict_scale) == (True, 3)
    assert eval_config.crop_border == 7

    eval_config = _resolve_with_ckpt(
        subcommand,
        *base,
        "--config",
        str(overlay),
        "--model.init_args.eval_config.init_args.predict_scale=4",
    ).model.eval_config
    assert (eval_config.self_ensemble, eval_config.predict_scale) == (True, 4)
    assert eval_config.crop_border == 7
    assert type(eval_config).__name__ == "MDSREvalConfig"


_DEVICE_STATS = "lightning.pytorch.callbacks.DeviceStatsMonitor"


@pytest.mark.parametrize("subcommand", ["fit", "test"])
@pytest.mark.parametrize(
    "case", ["cli_append_list_absent", "cli_append_list_present", "two_configs_yaml_append"]
)
def test_ckpt_path_applies_list_appends_once(subcommand: str, case: str, tmp_path: Path):
    """Regression: with ``--ckpt_path`` every ``+=`` / ``key+:`` append lands once.

    ``_parse_ckpt_path`` re-parses the user's args so they outrank the
    checkpoint. Re-parsing onto the first parse's result applied each append
    twice whenever no ``--config`` reset the list first, and Lightning rejects
    duplicate stateful callbacks. The model-side list (``psnr_channels``, unset
    by the config) starts from the checkpoint's value and gets ``Y`` once.
    """
    cli = _resolve("--config", str(MDSR_TEMPLATE))
    hparams = {key: dict(value) for key, value in cli.model.hparams.items()}
    hparams["eval_config"].update(psnr_channels=["RGB"])
    ckpt_path = tmp_path / "mdsr.ckpt"
    torch.save({"hyper_parameters": hparams}, ckpt_path)
    template = yaml.safe_load(MDSR_TEMPLATE.read_text())
    n_template_callbacks = len(template["trainer"]["callbacks"])
    channels_arg = "--model.init_args.eval_config.init_args.psnr_channels+=Y"

    if case == "cli_append_list_present":
        configs = [MDSR_TEMPLATE]
        extra = [f"--trainer.callbacks+={_DEVICE_STATS}", channels_arg]
        expected_callbacks = n_template_callbacks + 1
    else:
        del template["trainer"]["callbacks"]
        no_callbacks = tmp_path / "no_callbacks.yaml"
        no_callbacks.write_text(yaml.safe_dump(template))
        configs = [no_callbacks]
        expected_callbacks = 1
        if case == "cli_append_list_absent":
            extra = [f"--trainer.callbacks+={_DEVICE_STATS}", channels_arg]
        else:
            overlay = tmp_path / "overlay.yaml"
            overlay.write_text(
                yaml.safe_dump(
                    {
                        "trainer": {"callbacks+": [{"class_path": _DEVICE_STATS}]},
                        "model": {
                            "init_args": {"eval_config": {"init_args": {"psnr_channels+": ["Y"]}}}
                        },
                    }
                )
            )
            configs.append(overlay)
            extra = []

    config_args = [arg for path in configs for arg in ("--config", str(path))]
    cli = _resolve_with_ckpt(subcommand, *config_args, "--ckpt_path", str(ckpt_path), *extra)

    names = [type(callback).__name__ for callback in cli.trainer.callbacks]
    assert names.count("DeviceStatsMonitor") == 1
    assert len(cli.config[subcommand].trainer.callbacks) == expected_callbacks
    assert len(cli.config[subcommand].config) == len(configs)
    assert cli.model.eval_config.psnr_channels == ["RGB", "Y"]


def test_reconstruct_ckpt_hparams_unflattens_legacy_keys():
    """Legacy '/'-flattened hyper_parameters reconstruct into nested
    training_config/eval_config dicts, lists restored from their '0'/'1'/...
    index encoding; model/*, processor, criterion, and _instantiator (never part
    of the loadable contract) are dropped."""
    from sisr.cli import _reconstruct_ckpt_hparams

    legacy = {
        "training_config/example_input_shape/0": 3,
        "training_config/example_input_shape/1": 24,
        "training_config/example_input_shape/2": 24,
        "training_config/init_strategy": "default",
        "eval_config/crop_border": 4,
        "eval_config/psnr_channels/0": "RGB",
        "eval_config/psnr_channels/1": "YCbCr",
        "model/scale": 4,
        "model/kernel_sizes/0": 9,
        "processor": "RGBSignedOutputProcessor",
        "criterion": "MSELoss",
        "_instantiator": "lightning.pytorch.cli.instantiate_module",
    }
    assert _reconstruct_ckpt_hparams(legacy) == {
        "training_config": {"example_input_shape": [3, 24, 24], "init_strategy": "default"},
        "eval_config": {"crop_border": 4, "psnr_channels": ["RGB", "YCbCr"]},
    }


def test_reconstruct_ckpt_hparams_passes_through_current_nested_format():
    """The current (post-fix) nested hyper_parameters format round-trips unchanged."""
    from sisr.cli import _reconstruct_ckpt_hparams

    nested = {
        "training_config": {"layer_lrs": None, "init_strategy": "paper"},
        "eval_config": {"crop_border": 3, "psnr_channels": ["RGB", "Y"]},
    }
    assert _reconstruct_ckpt_hparams(nested) == nested


def _capture_on_train_start(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Patch ``SRLightning.on_train_start`` to record restored state, before any
    further training runs in the resumed ``fit``.

    ``on_train_start`` fires after both weight restore and
    ``restore_training_state()`` (optimizers, schedulers, ``global_step``) have
    already run, so it observes the restored state directly rather than a
    from-scratch run's downstream effect after further steps.

    Returns:
        dict with keys ``"global_step"`` (int), ``"state_dict"`` (model
        weights), ``"optimizers"`` (list of optimizer state dicts), and
        ``"lr_schedulers"`` (list of scheduler state dicts).
    """
    from sisr.training.lightning_module import SRLightning

    restored: dict[str, object] = {}
    original = SRLightning.on_train_start

    def capture(self):
        restored["global_step"] = self.trainer.global_step
        restored["state_dict"] = copy.deepcopy(self.state_dict())
        restored["optimizers"] = [copy.deepcopy(o.state_dict()) for o in self.trainer.optimizers]
        restored["lr_schedulers"] = [
            copy.deepcopy(c.scheduler.state_dict()) for c in self.trainer.lr_scheduler_configs
        ]
        return original(self)

    monkeypatch.setattr(SRLightning, "on_train_start", capture)
    return restored


def _assert_resume_restored_step_and_weights(
    restored: dict[str, object], raw_checkpoint: dict, ckpt_step: int
) -> None:
    """Shared assertions for both the SRCNN and SRGAN resume tests.

    Verifies that resume restores global_step, model weights, optimizer state,
    and scheduler state from the checkpoint. A resume that restarts from scratch
    (ignoring any of these) fails one or more assertions.

    Args:
        restored: The dict ``_capture_on_train_start`` returned.
        raw_checkpoint: ``torch.load(ckpt_path, weights_only=True, ...)`` of the
            checkpoint the resumed ``fit`` was given.
        ckpt_step: The checkpoint's own ``global_step`` (``raw_checkpoint["global_step"]``).
    """
    assert restored["global_step"] == ckpt_step, (
        f"resume must restore Trainer.global_step from the checkpoint "
        f"({ckpt_step}), not reset it -- got {restored['global_step']}."
    )
    saved_state_dict = raw_checkpoint["state_dict"]
    for key, value in saved_state_dict.items():
        assert torch.equal(restored["state_dict"][key], value), (
            f"{key} differs from the checkpoint's saved value at the start of the "
            f"resumed fit -- resume must reload weights, not reinitialise them."
        )
    saved_optimizers = raw_checkpoint["optimizer_states"]
    restored_optimizers = restored["optimizers"]
    assert len(restored_optimizers) == len(saved_optimizers), (
        f"optimizer count mismatch: checkpoint has {len(saved_optimizers)}, "
        f"restored has {len(restored_optimizers)}."
    )
    assert all(o["state"] for o in saved_optimizers), (
        "checkpoint optimizer state is empty; fixture must give every optimizer "
        "non-empty state (momentum) or the optimizer check is vacuous."
    )
    for i, (saved_opt, restored_opt) in enumerate(
        zip(saved_optimizers, restored_optimizers, strict=True)
    ):
        torch.testing.assert_close(
            restored_opt,
            saved_opt,
            rtol=0,
            atol=0,
            msg=f"optimizer {i} differs from checkpoint state",
        )
    saved_lr_schedulers = raw_checkpoint["lr_schedulers"]
    restored_lr_schedulers = restored["lr_schedulers"]
    assert len(restored_lr_schedulers) == len(saved_lr_schedulers), (
        f"lr_scheduler count mismatch: checkpoint has {len(saved_lr_schedulers)}, "
        f"restored has {len(restored_lr_schedulers)}."
    )
    assert all(s["last_epoch"] > 0 for s in saved_lr_schedulers), (
        "checkpoint scheduler is at last_epoch=0 (never stepped); fixture must "
        "step every scheduler at least once or the scheduler check is vacuous."
    )
    for i, (saved_sched, restored_sched) in enumerate(
        zip(saved_lr_schedulers, restored_lr_schedulers, strict=True)
    ):
        torch.testing.assert_close(
            restored_sched,
            saved_sched,
            rtol=0,
            atol=0,
            msg=f"lr_scheduler {i} differs from checkpoint state",
        )


# Resuming into the same checkpoint dirpath the first fit call already populated
# is exactly what a real resume does in production and is harmless here — silence
# the resulting benign UserWarning rather than route the resumed run to a second
# dirpath, which would be less faithful to how --ckpt_path resume is actually used.
@pytest.mark.filterwarnings("ignore:Checkpoint directory .* exists and is not empty.:UserWarning")
def test_fit_resume_via_ckpt_path_is_not_just_validate_test(
    tiny_rgb_image_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression: ``fit --ckpt_path`` (resume) shares the same broken code path as
    ``validate``/``test``/``export`` — ``_parse_ckpt_path`` runs unconditionally for
    every subcommand — and this project runs 1M-step jobs that resume from
    checkpoints, so resume specifically must keep working, not just fresh eval runs.

    Beyond "does not raise": asserts the restored ``Trainer.global_step`` reflects
    the checkpoint's own step (not reset to 0), that every weight is
    byte-identical to the checkpoint's saved ``state_dict``, and that optimizer
    state is restored at the moment training resumes (SRCNN has no scheduler)
    -- so a resume that silently restarts from scratch (fresh loop/step state,
    or a reinitialised model) fails this test instead of passing it merely
    because the CLI call didn't raise.

    Also pins BUG-2's precedence on resume: the stored ``crop_border`` loses to
    the config's, and the stored ``init_std``, which the config leaves unset,
    is kept.
    """
    config_path, built_ckpt_path = _build_srcnn_checkpoint(tiny_rgb_image_dir, tmp_path)
    raw = torch.load(built_ckpt_path, weights_only=True, map_location="cpu")
    ckpt_step = raw["global_step"]
    raw["hyper_parameters"]["eval_config"]["crop_border"] = 5
    raw["hyper_parameters"]["training_config"]["init_std"] = 0.5
    ckpt_path = tmp_path / "resume.ckpt"
    torch.save(raw, ckpt_path)

    # A fresh cache_dir for the resumed run: reusing the first run's LMDB cache_dir
    # from a second Trainer in the same process trips a Windows file-lock/rebuild
    # race in LMDBCache (its still-open write env blocks the new readonly open) —
    # unrelated to this regression, so sidestep it rather than fight it here.
    resume_config = yaml.safe_load(config_path.read_text())
    resume_config["data"]["train_dataset"]["init_args"]["cache_dir"] = str(
        tmp_path / ".lmdb_cache_resume"
    )
    resume_config_path = tmp_path / "config_resume.yaml"
    resume_config_path.write_text(yaml.safe_dump(resume_config))

    restored = _capture_on_train_start(monkeypatch)

    # --trainer.max_steps=ckpt_step + 1 forces the resumed run past the
    # checkpoint's already-reached step, proving training actually continues.
    cli = _run_cli(
        [
            "fit",
            "--config",
            str(resume_config_path),
            "--ckpt_path",
            str(ckpt_path),
            f"--trainer.max_steps={ckpt_step + 1}",
        ]
    )

    _assert_resume_restored_step_and_weights(restored, raw, ckpt_step)
    assert cli.trainer.global_step > ckpt_step
    assert cli.model.eval_config.crop_border == 0
    assert cli.model.training_config.init_std == 0.5


def _build_srgan_checkpoint(tiny_rgb_image_dir: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Run a real SRGAN fit to global_step=4 and return (config_path, ckpt_path).

    Covers the resume path SRCNN/SRResNet cannot: two optimizers (generator,
    discriminator) and their own hand-stepped schedulers under manual
    optimization (``SRGANLightning.automatic_optimization = False``).
    ``criterion`` is plain ``MSELoss`` (never ``VGG19FeatureLoss``) so this stays
    offline, and ``training_config.init_from=None`` so no pretrained artifact is
    required. ``eval_config.perceptual_metrics=[]`` overrides SRGAN's
    ``['lpips', 'dists']`` default, which would need the optional ``[perceptual]``
    extra and pretrained backbones -- neither has anything to do with resume.
    ``discriminator.hr_input_size=16`` matches ``hr_crop_size`` (must
    be a positive multiple of 16 -- ``SRDiscriminator``'s own constraint) and
    fits inside the 36x36 fixture images. ``drop_last=True`` on the train loader
    is load-bearing: with 3 fixture images and batch_size=2, an undropped
    trailing size-1 batch reaches the discriminator's final BatchNorm at
    ``(1, 512, 1, 1)`` and raises "Expected more than 1 value per channel" --
    unrelated to this test's regression, so sidestepped by never producing that
    batch, exactly like the LMDB cache_dir side-step in the SRCNN helper above.
    """
    ckpt_dir = tmp_path / "checkpoints"
    config = {
        "model": {
            "class_path": "sisr.training.SRGANLightning",
            "init_args": {
                "model": {
                    "class_path": "sisr.models.srresnet.SRResNet",
                    "init_args": {
                        "scale": 2,
                        "in_out_channels": 3,
                        "hidden_channel": 4,
                        "kernel_sizes": [3, 3, 3],
                        "num_residual_blocks": 1,
                        "padding": "same",
                    },
                },
                "processor": {"class_path": "sisr.processors.RGBSignedOutputProcessor"},
                "discriminator": {
                    "class_path": "sisr.models.srgan.SRDiscriminator",
                    "init_args": {"in_channels": 3, "hr_input_size": 16},
                },
                "training_config": {
                    "class_path": "sisr.models.srgan.SRGANTrainingConfig",
                    "init_args": {"scale": 2, "init_from": None},
                },
                "eval_config": {
                    "class_path": "sisr.models.srgan.SRGANEvalConfig",
                    "init_args": {"perceptual_metrics": []},
                },
                "discriminator_optimizer": {
                    "class_path": "torch.optim.SGD",
                    "init_args": {"lr": 1.0e-4, "momentum": 0.9},
                },
                "discriminator_lr_scheduler": {
                    "class_path": "torch.optim.lr_scheduler.StepLR",
                    "init_args": {"step_size": 1, "gamma": 0.5},
                },
            },
        },
        "seed_everything": 42,
        "optimizer": {
            "class_path": "torch.optim.SGD",
            "init_args": {"lr": 1.0e-4, "momentum": 0.9},
        },
        "lr_scheduler": {
            "class_path": "torch.optim.lr_scheduler.StepLR",
            "init_args": {"step_size": 1, "gamma": 0.5},
        },
        "data": {
            "train_dataset": {
                "class_path": "sisr.datasets.native_lr.TrainDataset",
                "init_args": {
                    "img_dir": str(tiny_rgb_image_dir),
                    "scale": 2,
                    "hr_crop_size": 16,
                    "use_tqdm": False,
                    "cache_dir": str(tmp_path / ".lmdb_cache"),
                },
            },
            "val_dataset": {
                "class_path": "sisr.datasets.native_lr.ValidationDataset",
                "init_args": {"img_dir": str(tiny_rgb_image_dir), "scale": 2},
            },
            "train_dataloader_kwargs": {"batch_size": 2, "num_workers": 0, "drop_last": True},
            "val_dataloader_kwargs": {"batch_size": 1, "num_workers": 0},
        },
        "trainer": {
            # -1, not 1: SRGAN takes 2 optimizer steps per batch (d then g), so
            # max_steps (not max_epochs) must be the only stop condition, or a
            # resumed run that legitimately needs a second batch hits
            # `max_epochs` first and never advances past the checkpoint's step.
            # max_steps=4 ensures the checkpoint's LR schedulers are at last_epoch=1,
            # not fresh (last_epoch=0), so the resume test can verify scheduler state
            # was actually restored.
            "max_epochs": -1,
            "max_steps": 4,
            "limit_train_batches": 2,
            "limit_val_batches": 1,
            "num_sanity_val_steps": 0,
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "default_root_dir": str(tmp_path),
            "callbacks": [
                {
                    "class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                    "init_args": {
                        "dirpath": str(ckpt_dir),
                        "filename": "sr-test",
                        "every_n_train_steps": 1,
                        "save_top_k": -1,
                    },
                }
            ],
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    _run_cli(["fit", "--config", str(config_path)])

    ckpt_files = sorted(ckpt_dir.glob("*.ckpt"))
    assert ckpt_files, "fit did not write a checkpoint"
    return config_path, ckpt_files[-1]


@pytest.mark.filterwarnings("ignore:Checkpoint directory .* exists and is not empty.:UserWarning")
@pytest.mark.filterwarnings("ignore:Using ModelCheckpoint with manual optimization.*:UserWarning")
def test_srgan_fit_resume_via_ckpt_path_restores_step_and_weights(
    tiny_rgb_image_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression: the SRCNN resume test above cannot catch a bug specific to
    manual optimization's resume path -- two optimizers (generator,
    discriminator) and their hand-stepped schedulers (``SRGANLightning`` sets
    ``automatic_optimization = False`` and steps schedulers itself in
    ``on_train_batch_end``, see gan_module.py) -- since it never exercises that
    path at all.

    Asserts the same properties as the SRCNN test: restored ``global_step``,
    model weights, optimizer states (including momentum buffers), and scheduler
    states all match the checkpoint. A resume that ignores optimizers or
    schedulers (e.g., a refactor that only restores ``restore_model``) fails
    the assertions.
    """
    config_path, ckpt_path = _build_srgan_checkpoint(tiny_rgb_image_dir, tmp_path)
    raw = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    ckpt_step = raw["global_step"]

    resume_config = yaml.safe_load(config_path.read_text())
    resume_config["data"]["train_dataset"]["init_args"]["cache_dir"] = str(
        tmp_path / ".lmdb_cache_resume"
    )
    resume_config_path = tmp_path / "config_resume.yaml"
    resume_config_path.write_text(yaml.safe_dump(resume_config))

    restored = _capture_on_train_start(monkeypatch)

    cli = _run_cli(
        [
            "fit",
            "--config",
            str(resume_config_path),
            "--ckpt_path",
            str(ckpt_path),
            f"--trainer.max_steps={ckpt_step + 1}",
        ]
    )

    _assert_resume_restored_step_and_weights(restored, raw, ckpt_step)
    assert cli.trainer.global_step > ckpt_step


def test_ckpt_path_reload_survives_subclass_mode(tmp_path, monkeypatch):
    """--ckpt_path must still seed model config after the subclass-mode move.

    _parse_ckpt_path injects the checkpoint's hyper_parameters as CLI options.
    In subclass mode those options live one level deeper (model.init_args.*):
    un-nested, the injected dict lands on `model` itself, which is Union-typed
    and required under subclass mode, so jsonargparse can't resolve it and
    raises SystemExit outright rather than quietly falling back.

    ``--ckpt_path`` is only a recognized option under subcommand-based parsing
    (``run=True``, the default) — ``run=False`` has no ``ckpt_path`` argument
    at all, so this reload can't be observed through ``_resolve``'s pattern.
    ``Trainer.validate`` is stubbed to a no-op so the subcommand completes
    without needing real data: hparams are already merged into ``cli.model``
    by the time ``instantiate_classes`` finishes, before ``validate`` runs.
    """
    import functools

    from sisr.cli import SRLightningCLI
    from sisr.training import SRDataModule, SRLightning

    # jsonargparse derives --ckpt_path/--verbose from Trainer.validate's signature
    # (add_method_arguments), so the stub must preserve it — functools.wraps sets
    # __wrapped__, which inspect.signature follows by default.
    @functools.wraps(lightning.pytorch.Trainer.validate)
    def _noop_validate(*args, **kwargs):
        return None

    monkeypatch.setattr(lightning.pytorch.Trainer, "validate", _noop_validate)

    # Every stored value here is one the resolved config does NOT produce, in a
    # field the config leaves unset (the checkpoint ranks below the config):
    # SRResNetEvalConfig's crop_border default is 4 and init_std's is 0.01.
    # Storing the config's own values instead would make the assertions below
    # pass with the whole merge deleted.
    ckpt = tmp_path / "fake.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "training_config": {"init_std": 0.5},
                "eval_config": {"crop_border": 7},
            }
        },
        ckpt,
    )
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        SUBCLASS_MODE_CONFIG.replace("IMG_DIR", str(tmp_path).replace("\\", "/")),
        encoding="utf-8",
    )
    # See _resolve's comment: LightningCLI warns when both args= and pytest's own
    # sys.argv are set, and Lightning's own "No seed found" fires since
    # SUBCLASS_MODE_CONFIG carries no seed_everything: — both need local
    # suppression under the strict global filterwarnings=error.
    saved_argv = sys.argv
    sys.argv = saved_argv[:1]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="GPU available but not used.*")
            warnings.filterwarnings("ignore", message="No seed found.*")
            cli = SRLightningCLI(
                model_class=SRLightning,
                datamodule_class=SRDataModule,
                subclass_mode_model=True,
                auto_configure_optimizers=False,
                save_config_callback=None,
                args=["validate", "--config", str(cfg), "--ckpt_path", str(ckpt)],
            )
    finally:
        sys.argv = saved_argv
    assert cli.model.eval_config.crop_border == 7
    assert cli.model.training_config.init_std == 0.5


def test_cli_supplies_the_project_progress_bar_by_default():
    """The callback is useless unwired: Lightning installs its own bar unless
    something replaces it, so the truncated run name would survive in every
    existing config."""
    from sisr.cli import SRLightningCLI
    from sisr.training.callbacks import SRProgressBar

    out = SRLightningCLI._with_default_progress_bar(None, [])
    assert [type(cb) for cb in out] == [SRProgressBar]


def test_cli_progress_bar_default_yields_to_a_configured_one():
    """It must NOT be supplied unconditionally. Trainer raises for two progress
    bars, and LightningCLI._instantiate_trainer merges trainer_defaults by
    APPENDING -- so wiring it that way would turn any config naming its own
    progress bar into a hard startup failure rather than an override."""
    from lightning.pytorch.callbacks import TQDMProgressBar

    from sisr.cli import SRLightningCLI
    from sisr.training.callbacks import SRProgressBar

    mine = TQDMProgressBar()
    # declared in the config's trainer.callbacks
    assert SRLightningCLI._with_default_progress_bar([mine], []) == []
    # or assembled by Lightning separately
    assert SRLightningCLI._with_default_progress_bar(None, [mine]) == [mine]
    # a project bar the user configured explicitly also counts
    theirs = SRProgressBar(metrics=["psnr"])
    assert SRLightningCLI._with_default_progress_bar([theirs], []) == []


def test_cli_progress_bar_default_keeps_other_callbacks():
    """Only the progress bar is defaulted; nothing else is touched."""
    from lightning.pytorch.callbacks import LearningRateMonitor

    from sisr.cli import SRLightningCLI
    from sisr.training.callbacks import SRProgressBar

    lr = LearningRateMonitor()
    out = SRLightningCLI._with_default_progress_bar(None, [lr])
    assert out[0] is lr
    assert isinstance(out[1], SRProgressBar)


def test_cli_progress_bar_default_respects_enable_progress_bar_false():
    """Trainer refuses a progress-bar callback outright when the bar is
    disabled, so a default injected regardless breaks every run that turns it
    off. Caught by the existing suite, not by this test -- which is why the
    test exists now."""
    from sisr.cli import SRLightningCLI

    assert SRLightningCLI._with_default_progress_bar(None, [], enable_progress_bar=False) == []
