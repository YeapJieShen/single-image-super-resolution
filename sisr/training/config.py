"""Per-architecture training and evaluation configuration dataclasses.

Split by lifecycle: ``SRTrainingConfig`` controls ``cli fit`` (per-Conv2d LRs,
paper-init knobs, the TensorBoard graph's example input); ``SREvalConfig``
controls validation/test scoring only (border exclusion, metric colorspaces).

Per-architecture defaults live in subclasses next to the model code (e.g.
``sisr.models.srcnn.SRCNNTrainingConfig``); YAML picks one via ``class_path``
on ``model.training_config`` / ``model.eval_config``. ``AdversarialTrainingConfig``
is the one exception: a training-paradigm base, not tied to one architecture,
so it lives here directly.

The model's training colorspace is not a field here — it is the choice of
processor (see ``sisr.processors``).

``validate_against`` / ``psnr_keys`` / ``ssim_keys`` are the config half of the
correlated-field validation seam: ``num_channels`` (model) and ``class_path``
(processor) live in sibling objects no single ``__post_init__`` can see across,
so the cross-object check runs once both exist, orchestrated by
``SRLightning.__init__``.
"""

from dataclasses import dataclass, field
from typing import Literal

import torch

from ..metrics.perceptual import PERCEPTUAL_METRICS
from ..models.base import SRModel
from ..processors.base import SRProcessor
from ..scales import as_scales

# Maps a colorspace to its sub-channel names, expanded only when separate_psnr=True;
# single-channel entries map to () so a bare channel name is itself a legal
# psnr_channels/ssim_channels entry. Doubles as the allowlist for both metric
# families, so PSNR and SSIM cannot diverge on which names are legal.
_CHANNEL_SUBNAMES: dict[str, tuple[str, ...]] = {
    "RGB": ("R", "G", "B"),
    "YCbCr": ("Y", "Cb", "Cr"),
    "R": (),
    "G": (),
    "B": (),
    "Y": (),
    "Cb": (),
    "Cr": (),
}


@dataclass
class SRTrainingConfig:
    """How to train the SR model — affects optimizer setup and weight init.

    Args:
        layer_lrs: Absolute per-``Conv2d`` LRs, one entry per ``Conv2d`` in
            module-traversal order. ``None`` (default) uses the optimizer's
            base ``lr`` uniformly. Only valid where every trainable parameter
            lives in a ``Conv2d`` — no BatchNorm / PReLU;
            ``SRLightning.configure_optimizers`` raises ``ValueError``
            otherwise. An entry is either a **float**, applying to that
            layer's weight *and* bias together, or a
            ``[weight_lr, bias_lr]`` **pair** splitting them — which is what
            a Caffe prototxt's two per-layer ``param`` blocks express, and
            the only way to state a bias schedule that differs from its
            layer's weight schedule. LRs are absolute either way, so there
            is no base rate to be relative to.

        example_input_shape: One sample's shape *excluding* batch (e.g.
            ``(1, 33, 33)``). Sets ``example_input_array`` so TensorBoard can
            capture the graph, and gives :meth:`validate_against` a probe.

        init_strategy: ``'paper'`` runs ``SRModel.reset_parameters`` from
            ``SRLightning``'s constructor; ``'default'`` uses PyTorch's.
            Subclasses pin a paper-faithful default.

        init_mean: Gaussian mean for ``init_strategy='paper'``. **Not
            paper-derived** — this base has no single paper; architectures with
            one override it.

        init_std: Gaussian std for ``init_strategy='paper'``. Not paper-derived
            either — see ``init_mean``.

        scale: The model's upscaling factor, for provenance metadata and for
            cross-checking the model's own ``scale`` hparam. **Required for any
            run that writes an artifact** on an architecture carrying no
            ``scale`` hparam: :func:`~sisr.training.metadata.build_metadata`
            refuses rather than record a null, because a file handed to a
            stranger must state the factor — for a pre-upsampled architecture
            it is what they resize the input by. Deliberately not inferred from
            the datamodule: that attribute is outside the ``SRDataset``
            contract (``PredictDataset`` has none), whereas per-paper knobs
            already live here.

            **A list trains one model at several scales**, for a
            :attr:`~sisr.models.base.SRModel.scale_conditioned` or ``pre_upsampled``
            model; a one-element list is
            the same as that int and is normalised to it, so a single-scale
            config behaves identically however it is spelled.

        compile_backend: A ``torch._dynamo`` backend to compile the
            training-mode forward with; ``None`` (default) trains eager. **Only
            ``training_step`` is compiled** — validation/test/predict stay eager,
            which the widely varying benchmark image sizes require. An
            unrecognized name raises at ``SRLightning`` construction; a
            recognized name with a missing toolchain (e.g. ``'inductor'``
            without Triton) would fail on first call, so
            ``SRLightning.on_fit_start`` forces it early with a warm-up forward
            rather than crash mid-run. Measured: ``'inductor'`` is the only
            backend that pays, by a mid-teens percent; ``'cudagraphs'`` is
            within noise (it captures the forward only) and ``'aot_eager'`` is
            slower; on SRCNN eager wins outright. **No backend is bit-identical
            to eager on SRResNet**, so a compiled run does not reproduce an
            eager one. Staying at ``None`` is the standing recommendation.

        compile_mode: ``torch.compile``'s ``mode``, applied alongside
            ``compile_backend``. ``None`` (default) leaves inductor on its own
            default. **Requires ``compile_backend='inductor'``** — ``mode`` is
            an inductor setting, and torch forwards it to any other backend as
            a keyword its compiler does not accept, failing on the first
            compiled call; this refuses at construction instead. An
            unrecognized mode raises there too, from torch. **Which mode wins
            does not hold across precisions**: ``'max-autotune'`` beat
            ``'reduce-overhead'`` under bf16 and lost under fp32 — measure per
            configuration, never assume.

        scale_clip_with_lr: When ``True``, ``SRLightning.configure_gradient_clipping``
            clips gradients to ``gradient_clip_val / current_lr`` instead of the trainer's
            raw ``gradient_clip_val`` — so the gradient bound widens as the LR decays,
            and the update ``lr · g`` stays bounded by the threshold (VDSR's adjustable
            gradient clipping). ``Trainer(gradient_clip_val=..., gradient_clip_algorithm=...)``
            stays the one place the threshold itself is set; this only changes what it scales by.
            Default ``False`` is Lightning's own unscaled behavior, unchanged. Reads the *first*
            optimizer param group's ``lr`` — the uniform-LR case this flag is meant for;
            combining it with ``layer_lrs`` (per-``Conv2d`` param groups) is unsupported and
            untested. **Manual optimization refuses this flag outright** —
            ``SRGANLightning`` raises at construction if it is set, because Lightning never
            calls ``configure_gradient_clipping`` under manual optimization at all, so the
            flag would otherwise be silently accepted and silently do nothing.
    """

    layer_lrs: list[float | list[float]] | None = None
    example_input_shape: tuple[int, ...] | None = None
    init_strategy: Literal["default", "paper"] = "default"
    init_mean: float = 0.0
    init_std: float = 0.01
    scale: int | list[int] | None = None
    compile_backend: str | None = None
    compile_mode: str | None = None
    scale_clip_with_lr: bool = False

    def __post_init__(self) -> None:
        """Reject a compile mode that nothing will apply, and values that mean nothing.

        Every check here names the YAML key to fix, matching
        :class:`SREvalConfig`'s style. They exist because each of these fields
        reached something that accepted it silently: a negative ``scale``
        resolves ``eval_config.crop_border`` to a negative border and scores
        uncropped, a negative ``layer_lrs`` entry trains that layer in the
        wrong direction, and ``init_strategy`` dispatches on ``== "paper"``, so
        any other spelling means "default" with nothing saying so.

        ``init_mean`` is deliberately unconstrained -- a negative mean is a
        legitimate gaussian.

        Raises:
            ValueError: If ``compile_mode`` is set without
                ``compile_backend='inductor'``; if ``scale`` is set and is not
                a positive int (or a list of distinct ones); if any ``layer_lrs`` entry (or
                either half of a ``[weight_lr, bias_lr]`` pair) is not positive; if
                ``init_std`` is not positive; or if ``init_strategy`` is
                neither ``'default'`` nor ``'paper'``.
        """
        if isinstance(self.scale, list):
            if not self.scale:
                raise ValueError(
                    "training_config.scale is an empty list; give a scale or several. Fix "
                    "model.training_config.init_args.scale in your YAML."
                )
            if len(self.scale) == 1:
                self.scale = self.scale[0]
            elif len(set(map(repr, self.scale))) != len(self.scale):
                raise ValueError(
                    f"training_config.scale lists a scale twice: {self.scale!r}. "
                    "Fix model.training_config.init_args.scale in your YAML."
                )
        for scale in self.scale if isinstance(self.scale, list) else [self.scale]:
            if scale is not None and (
                not isinstance(scale, int) or isinstance(scale, bool) or scale < 1
            ):
                raise ValueError(
                    f"training_config.scale must be a positive int (or a list of them); got "
                    f"{scale!r} ({type(scale).__name__}). "
                    "It is not only provenance: for an architecture that declares no `scale` "
                    "hparam of its own (SRCNN, deliberately -- it is resolution-preserving) "
                    "nothing else checks it, and eval_config.crop_border derives from it, so a "
                    "non-positive scale becomes a non-positive border and the metric is "
                    "computed on the uncropped image. Fix model.training_config.init_args.scale "
                    "in your YAML."
                )

        if self.layer_lrs is not None:
            for i, lr in enumerate(self.layer_lrs):
                pair = [lr] if isinstance(lr, int | float) else list(lr)
                if any(v <= 0 for v in pair):
                    raise ValueError(
                        f"training_config.layer_lrs[{i}]={lr!r} must be positive "
                        "(every entry, and both halves of a [weight_lr, bias_lr] pair). "
                        "These are absolute learning rates handed straight to the optimizer: "
                        "a negative one ascends the loss for that layer and a zero freezes it "
                        "silently. Only the list's LENGTH is checked when the optimizer is "
                        "built. Fix model.training_config.init_args.layer_lrs in your YAML."
                    )

        if self.init_std <= 0:
            raise ValueError(
                f"training_config.init_std must be positive; got {self.init_std}. "
                "It reaches torch.nn.init.normal_ as the gaussian's standard deviation. "
                "(init_mean is unconstrained -- a negative mean is legitimate.) "
                "Fix model.training_config.init_args.init_std in your YAML."
            )

        if self.init_strategy not in ("default", "paper"):
            raise ValueError(
                f"training_config.init_strategy must be 'default' or 'paper'; got "
                f"{self.init_strategy!r}. The dispatch tests `== 'paper'`, so any other "
                "spelling -- 'Paper' included -- silently selects PyTorch's default init "
                "while the config reads as though the paper's runs. This is a "
                "paper-reproduction framework, so that difference is the whole point of the "
                "field. The Literal annotation is enforced by jsonargparse at the CLI and by "
                "nothing in Python, so a directly-constructed config had no guard at all. "
                "Fix model.training_config.init_args.init_strategy in your YAML."
            )

        if self.compile_mode is not None and self.compile_backend != "inductor":
            raise ValueError(
                f"compile_mode={self.compile_mode!r} needs compile_backend='inductor'; got "
                f"compile_backend={self.compile_backend!r}. `mode` is an inductor setting: "
                "with no backend nothing is compiled and the mode is dead config, and with "
                "another backend torch passes `mode` to a compiler function that does not "
                "take it, which fails on the first compiled call rather than at startup."
            )

    def validate_against(self, model: SRModel, processor: SRProcessor) -> None:
        """Validate this config against the model/processor it will pair with.

        Universal checks: ``self.scale`` must agree with the model's ``'scale'``
        hparam when both exist (as sets, so an int and a one-scale list agree and a list
        must match the model's list) (either absent skips, rather than guessing); and
        when ``example_input_shape`` is set its channel dimension must equal
        ``processor.model_channels`` and a ``no_grad`` forward of the real
        model must succeed. The probe exercises the actual ``nn.Module``, so it
        cannot go stale as the architecture evolves.

        Subclasses add architecture-specific correlation checks so a mismatched
        pairing raises an actionable message *before* it would surface as a raw
        shape mismatch from this probe; they call ``super()`` to keep these.

        Args:
            model: The constructed :class:`~sisr.models.base.SRModel`.
            processor: The :class:`~sisr.processors.base.SRProcessor` paired
                with ``model``.

        Raises:
            ValueError: If ``self.scale`` disagrees with the model's ``scale``
                hparam, or ``example_input_shape``'s channel dimension does not
                match ``processor.model_channels``.
        """
        if self.scale is not None and "scale" in model.hparams:
            model_scale = model.hparams["scale"]
            mine = set(as_scales(self.scale))
            theirs = set(as_scales(model_scale))
            if mine != theirs:
                raise ValueError(
                    f"training_config.scale={self.scale} does not match "
                    f"model.hparams['scale']={model_scale}. Fix training_config.scale "
                    f"or the model's scale hyperparameter — they must agree."
                )

        if self.example_input_shape is None:
            return
        channels = self.example_input_shape[0]
        if channels != processor.model_channels:
            raise ValueError(
                f"training_config.example_input_shape has {channels} channel(s) "
                f"(position 0), but {type(processor).__name__}.model_channels="
                f"{processor.model_channels}. Fix example_input_shape[0] or pick "
                f"a processor whose model_channels matches the model's actual "
                f"input/output channel count."
            )
        dummy = torch.zeros(1, *self.example_input_shape)
        with torch.no_grad():
            model(dummy)


@dataclass
class AdversarialTrainingConfig(SRTrainingConfig):
    """Generic training defaults for an adversarially-trained generator.

    Any adversarial training paradigm (SRGAN's non-saturating GAN, a future
    relativistic-average one, ...) subclasses this rather than a specific
    architecture's training config, so these fields are validated by a shared
    contract instead of by inheriting an unrelated architecture's own
    hyperparameter names (e.g. SRResNet's ``in_out_channels`` correlation
    check, which a non-SRResNet generator would not have).

    Args:
        init_from: Bare-weights ``.safetensors`` to initialise the generator
            from. Ledig et al.'s SRGAN starts an adversarial run from an
            MSE-trained generator; unset trains from scratch, which tests and
            smoke runs use.

        adversarial_weight: Weight on the generator's adversarial term;
            ``1e-3`` is Ledig's SRGAN value. Total is
            ``content + adversarial_weight * adversarial``, where content is
            whatever ``criterion`` the module was given.

        d_steps_per_g_step: Goodfellow's ``k``. ``1`` is Ledig's alternation.

    Raises:
        ValueError: If ``d_steps_per_g_step`` is below 1, or
            ``adversarial_weight`` is negative.
    """

    init_from: str | None = None
    adversarial_weight: float = 1e-3
    d_steps_per_g_step: int = 1

    def __post_init__(self) -> None:
        """Reject settings this training mode cannot honour.

        ``super()`` first: an override that skips it leaves the base class's
        ``compile_mode``/``compile_backend`` guard dead for every subclass.

        Raises:
            ValueError: If ``d_steps_per_g_step`` is below 1, if
                ``adversarial_weight`` is negative, or for anything the
                inherited validation rejects.
        """
        super().__post_init__()
        if self.d_steps_per_g_step < 1:
            raise ValueError(f"d_steps_per_g_step must be >= 1; got {self.d_steps_per_g_step}.")
        if self.adversarial_weight < 0:
            raise ValueError(
                f"adversarial_weight must be >= 0; got {self.adversarial_weight}. "
                "The generator minimises `content + adversarial_weight * adversarial`, so a "
                "negative weight inverts the adversarial term and trains the generator to "
                "look MORE fake to the discriminator. Zero is legitimate -- it is the "
                "content-only ablation. Fix "
                "model.training_config.init_args.adversarial_weight in your YAML."
            )


@dataclass
class SREvalConfig:
    """How to compute validation/test metrics — affects scoring only, not training.

    Args:
        crop_border: Border pixels excluded on each edge before PSNR / SSIM.
            **``None`` means the SR field's convention: the model's own
            ``scale``**, resolved once by ``SRLightning`` at construction — the
            SRCNN authors' released demo code shaves exactly ``scale`` per side.
            An explicit int is an intent and always wins, ``0`` included. The
            base default stays ``0``; the per-architecture subclasses use
            ``None``, so their border can no longer be right at one scale and
            silently wrong at another.

        psnr_channels: Colorspaces or bare single channels PSNR is reported
            for.  Supported values are ``'RGB'``, ``'YCbCr'``, and any
            individual channel name (``'R'``, ``'G'``, ``'B'``, ``'Y'``,
            ``'Cb'``, ``'Cr'``).  Multiple entries are allowed (e.g.
            ``['RGB', 'Y']`` produces ``psnr/val/RGB`` and ``psnr/val/Y`` —
            the paper-comparable Y-only metric, without YCbCr's
            three-channel aggregate diluting it with smoother chroma planes).
            ``Y``/``Cb``/``Cr``/``YCbCr`` are scored in BT.601 studio range
            (the literature's convention); ``RGB``/``R``/``G``/``B`` are
            unaffected.

        separate_psnr: When ``True``, also reports PSNR for each individual
            channel within each requested colorspace (e.g. ``'RGB'`` adds
            ``psnr/val/R`` / ``psnr/val/G`` / ``psnr/val/B`` alongside
            the aggregate ``psnr/val/RGB``).

        ssim_channels: Colorspaces or bare single channels SSIM is reported
            for. Same allowlist and studio-range treatment as
            ``psnr_channels``; no ``separate_ssim`` counterpart to
            ``separate_psnr`` exists because per-channel R/G/B or Cb/Cr SSIM
            has no established convention to reproduce. Defaults to
            ``['RGB', 'Y']`` (not just ``['RGB']`` like ``psnr_channels``) so
            the paper-comparable Y-SSIM ships out of the box — unlike PSNR,
            RGB-SSIM cannot be corrected to Y-SSIM after the fact by a
            constant offset, so there is no reason to gate it behind an
            architecture-specific subclass.

        ssim_impl: Which SSIM to compute. ``'wang'`` (default) is the
            field-standard fixed 11x11 gaussian, sigma 1.5 — what
            ``torchmetrics``, MATLAB and BasicSR compute, and therefore what
            most SR papers report. ``'daala'`` is the daala package's
            resolution-adaptive variant (sigma scales with image height), the
            convention Ledig et al. actually used; see :mod:`sisr.metrics.ssim`.
            Switching is **in place** — the ``ssim/...`` metric names do not
            change, so a figure is comparable only to one computed under the
            same setting. The value is recorded in ``hparams`` and in every
            artifact's ``sisr_meta`` so any checkpoint can be traced back.

        perceptual_metrics: Perceptual metrics to report: the paired ``'lpips'`` and
            ``'dists'``, and the no-reference ``'niqe'``, ``'ma'`` and ``'pi'`` (see
            :mod:`sisr.metrics.perceptual`). Empty by default, so an architecture
            that never asks for them logs exactly the tags it logged before. All are
            lower-is-better except ``'ma'``, and none has a colorspace
            decomposition, so each gets its own tag family (``lpips/val``,
            ``niqe/val``, ...) rather than a key under the PSNR/SSIM scheme. All but
            ``'dists'`` require the ``[perceptual]`` extra.

        lpips_net: LPIPS backbone — ``'alex'`` (default, and what the SR
            literature usually reports), ``'vgg'`` or ``'squeeze'``. **A LPIPS
            figure is comparable only to one computed under the same backbone**,
            exactly as an SSIM figure is comparable only within one
            ``ssim_impl``. Recorded in ``hparams`` and in every artifact's
            ``sisr_meta``, so any number can be traced back. Ignored by DISTS.

        self_ensemble: Test-time "x8" self-ensemble — average the model's output over its 8
            dihedral (flip/rotation) transforms of the input, each inverse-transformed back
            before averaging (see :mod:`sisr.training.self_ensemble`). Applied only at test
            and predict time — :meth:`~sisr.training.lightning_module.SRLightning.predict_step`,
            and the *test*-stage hook of
            :class:`~sisr.training.callbacks.BenchmarkImageLogger` — never during training or
            validation-during-fit, so a run's per-step cost is unchanged regardless of this
            setting. Costs 8x the forward-pass compute wherever it does apply. Default
            ``False``: byte-identical to today's single pass.

        predict_scale: Which of the run's scales ``predict`` runs at, whatever the
            model's input contract: the bicubic upsample of a ``pre_upsampled`` model
            (VDSR) and the ``scale=`` of a
            :attr:`~sisr.models.base.SRModel.scale_conditioned` one (MDSR) both use it
            (see :func:`sisr.scales.predict_scale`). Prediction has no HR to read the
            scale from, so it is required when the run lists several scales; a
            single-scale run defaults to its one scale. Must be one of the run's
            scales.

        round_to_uint8: Round each scored plane to 8-bit levels (``floor(x * 255 + 0.5)``,
            ties away from zero) on **both** SR and HR before PSNR, as the MATLAB evaluation of
            VDSR, DRCN (both write an 8-bit PNG and re-read it), EDSR and MDSR (uint8 images)
            does; the SRCNN template sets it too. PSNR only: SSIM and the perceptual metrics
            read the unrounded tensors. Default ``False``: every value unchanged.

        grey_plane_scoring: Score a single-channel image on its raw plane, as the MATLAB
            evaluation of DRCN, VDSR and MDSR does (Set14's ``bridge``; the EDSR paper's row
            scores it through RGB, so the EDSR template leaves this off), instead of promoting
            it to RGB and scoring studio-range Y (which compresses errors by 219/255,
            +1.3219 dB). Greyness is the **file mode**, reported per image by the eval
            dataset's ``yield_is_grey=True`` third element -- never inferred from pixel
            values, since an RGB file with equal channels (Set14's ``man``) is colour to
            MATLAB. Scoring raises if this is on and the dataset yields no flag. Affects the
            ``Y`` channel of the ``Y``/``YCbCr`` keys only. Default ``False``.
    """

    crop_border: int | None = 0
    psnr_channels: list[str] = field(default_factory=lambda: ["RGB"])
    separate_psnr: bool = False
    ssim_channels: list[str] = field(default_factory=lambda: ["RGB", "Y"])
    ssim_impl: Literal["wang", "daala"] = "wang"
    perceptual_metrics: list[str] = field(default_factory=list)
    lpips_net: Literal["alex", "vgg", "squeeze"] = "alex"
    self_ensemble: bool = False
    predict_scale: int | None = None
    round_to_uint8: bool = False
    grey_plane_scoring: bool = False

    def __post_init__(self) -> None:
        """Validate all channel/metric fields at construction.

        Covers ``crop_border``, ``psnr_channels``, ``ssim_channels``,
        ``ssim_impl``, ``perceptual_metrics`` and ``lpips_net``.

        Raises:
            ValueError: If ``predict_scale`` is neither ``None`` nor a positive int; if
                ``crop_border`` is negative (``None`` and ``0`` are
                both legitimate, and mean different things); if any entry of
                either channel field is not a
                supported colorspace or single-channel name (see
                ``_CHANNEL_SUBNAMES``), if ``ssim_impl`` is not ``'wang'`` or
                ``'daala'``, if any entry of ``perceptual_metrics`` is not a
                supported metric (see ``PERCEPTUAL_METRICS``), or if
                ``lpips_net`` is not ``'alex'``, ``'vgg'`` or ``'squeeze'``.
        """
        if self.predict_scale is not None and (
            not isinstance(self.predict_scale, int)
            or isinstance(self.predict_scale, bool)
            or self.predict_scale < 1
        ):
            raise ValueError(
                f"SREvalConfig.predict_scale must be None or a positive int; got "
                f"{self.predict_scale!r}. Fix model.eval_config.init_args.predict_scale."
            )
        if self.crop_border is not None and self.crop_border < 0:
            raise ValueError(
                f"SREvalConfig.crop_border must be None or >= 0; got {self.crop_border}. "
                "`None` is the sentinel meaning 'derive the border from the model's scale', "
                "so a negative value is exactly what someone reaches for to mean 'auto' -- "
                "and it does not mean that: the slice guard treats anything <= 0 as 'no "
                "crop', so a negative border silently scores the FULL image and produces a "
                "number comparable to no published result. Fix "
                "model.eval_config.init_args.crop_border in your YAML."
            )

        valid = tuple(_CHANNEL_SUBNAMES)
        for field_name in ("psnr_channels", "ssim_channels"):
            invalid = [c for c in getattr(self, field_name) if c not in valid]
            if invalid:
                raise ValueError(
                    f"SREvalConfig.{field_name} entries must be one of "
                    f"{list(valid)}; got unsupported {invalid}. Fix "
                    f"model.eval_config.init_args.{field_name} in your YAML."
                )
        for flag in ("round_to_uint8", "grey_plane_scoring"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(
                    f"SREvalConfig.{flag} must be a bool; got {getattr(self, flag)!r}. Fix "
                    f"model.eval_config.init_args.{flag} in your YAML."
                )
        if self.ssim_impl not in ("wang", "daala"):
            raise ValueError(
                f"SREvalConfig.ssim_impl must be 'wang' or 'daala'; got "
                f"{self.ssim_impl!r}. Fix model.eval_config.init_args.ssim_impl "
                f"in your YAML."
            )
        unsupported = [m for m in self.perceptual_metrics if m not in PERCEPTUAL_METRICS]
        if unsupported:
            raise ValueError(
                f"SREvalConfig.perceptual_metrics entries must be one of "
                f"{sorted(PERCEPTUAL_METRICS)}; got unsupported {unsupported}. Fix "
                f"model.eval_config.init_args.perceptual_metrics in your YAML."
            )
        if self.lpips_net not in ("alex", "vgg", "squeeze"):
            raise ValueError(
                f"SREvalConfig.lpips_net must be 'alex', 'vgg' or 'squeeze'; got "
                f"{self.lpips_net!r}. Fix model.eval_config.init_args.lpips_net."
            )

    @property
    def psnr_keys(self) -> list[str]:
        """Ordered PSNR metric keys this config requests.

        For each entry in ``psnr_channels`` (in order), per-channel keys are
        emitted first when ``separate_psnr`` is ``True``, followed by the
        entry itself — e.g. ``psnr_channels=['RGB']`` with
        ``separate_psnr=True`` yields ``['R', 'G', 'B', 'RGB']``. Bare
        single-channel entries (e.g. ``'Y'``) have no sub-channels to expand
        (``_CHANNEL_SUBNAMES['Y'] == ()``), so they always contribute
        exactly one key regardless of ``separate_psnr``.

        This is the seam consumed by ``SRLightning`` (val metric logging /
        HParams registration) and ``BenchmarkImageLogger`` (benchmark PSNR
        key selection) — the single place the key set and its order are
        derived, so the two consumers cannot disagree.

        Returns:
            Ordered list of PSNR keys, e.g. ``['RGB', 'Y']`` or
            ``['R', 'G', 'B', 'RGB', 'Y', 'Cb', 'Cr', 'YCbCr']``.
        """
        keys: list[str] = []
        for cs in self.psnr_channels:
            if self.separate_psnr:
                keys.extend(_CHANNEL_SUBNAMES[cs])
            keys.append(cs)
        return keys

    @property
    def ssim_keys(self) -> list[str]:
        """Ordered SSIM metric keys this config requests.

        Mirrors ``psnr_keys`` over ``ssim_channels`` instead, minus the
        ``separate_psnr`` expansion step — there is no ``separate_ssim``,
        so each entry contributes exactly itself, in order.

        This is the seam consumed by ``SRLightning`` (val metric logging /
        HParams registration / checkpoint-monitor validation) and
        ``BenchmarkImageLogger`` (benchmark SSIM key selection), same as
        ``psnr_keys``.

        Returns:
            Ordered list of SSIM keys, e.g. ``['RGB', 'Y']``.
        """
        return list(self.ssim_channels)

    @property
    def perceptual_keys(self) -> list[str]:
        """Ordered perceptual metric names this config requests.

        The single derivation of the perceptual key list, mirroring
        ``psnr_keys`` / ``ssim_keys`` — consumed by ``SRLightning`` (validation
        logging, HParams registration), ``BenchmarkImageLogger`` (test-set
        scoring) and the checkpoint-monitor validator, so the three cannot
        disagree about which tags exist.

        Returns:
            e.g. ``['lpips', 'dists']``, or ``[]`` when none are requested.
        """
        return list(self.perceptual_metrics)
