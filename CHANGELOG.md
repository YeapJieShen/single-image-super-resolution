# Changelog

Notable changes to this project, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Versioning will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once a
release is tagged. Nothing is released yet: the project is pre-1.0 and every entry below
sits under **Unreleased**. Until a version is cut, any part of the API may change without
notice.

## [Unreleased]

### Added

- **Seven more architectures, each with a template and, where the authors released weights, a
  data-gated parity test**: ESPCN (#313), DRCN (#316), VDSR (#319), ESRGAN with the PSNR-stage
  weights ported (#320), EDSR and EDSR+ (#321), MDSR and MDSR+ (#324). See
  [`docs/models.md`](docs/models.md) for each one's parity status.
- **Multi-scale training** (#318): one model trained at several scales
  (`training_config.scale: [2, 3, 4]`), validated once per scale with `/x{scale}` tags.
- **Self-ensemble at test and predict time** (#310): `eval_config.self_ensemble`, which makes
  EDSR+ and MDSR+.
- **No-reference perceptual metrics NIQE, Ma and PI** (#314), with a native NIQE port.
- **A studio-range Y processor** (#325), `StudioYChannelProcessor`, for the networks the MATLAB
  authors trained on studio luma (VDSR, DRCN); a separate class from the full-range one.
- **Per-paper evaluation switches** (#326): `eval_config.round_to_uint8`,
  `eval_config.grey_plane_scoring`, and `float_degrade` / `clamp_input_luma` on the pre-upsampled
  validation dataset. Each paper template sets what its MATLAB does; all default off.
- **A model output record and `LossWeightScheduler`** (#312), for multi-output models and
  scheduled loss-term weights; **an opt-in LR-scaled gradient clipping** (#309).
- **MLflow as an opt-in second sink** (#328): the `[mlflow]` extra, benchmark strips and
  per-image scalars on the same step as TensorBoard, and an opt-in model registry.
- **Urban100 in the benchmark sets** (#311), verified byte-exact against the MATLAB originals.

- **`sisr/artifacts.py`, one owner for the distributable weights artifact** — save, load,
  metadata encoding, the compatibility check a reader runs before trusting a file, and the
  filename stem. The checkpoint callback, `sisr export` and the CLI all go through it, so
  the three cannot disagree about what an artifact is. It sits at the top level rather than
  under `training/` because exporting and loading a published file are not training.
- **Multi-GPU (DDP) correctness across the metric path.** Validation and test metrics
  reduce across ranks, so a multi-process run reports the metric over the whole dataset
  instead of over whichever shard rank zero happened to hold. The datamodule owns the
  training `DistributedSampler`, and the run refuses to start rather than let Lightning
  inject a second one alongside it. **Evaluation loaders are deliberately never sharded**:
  `DistributedSampler` pads the last shard by *repeating* samples, which would quietly
  double-count images in a published figure.
- **A two-process test harness**, so distributed code paths are provable on a
  single-GPU machine — gloo over spawned CPU processes, asserting both that a reduced
  metric agrees across ranks and that an unreduced one does not.
- **SRResNet** and **SRCNN**, both fully wired — model, dataset pipeline, config
  dataclasses, and an experiment template each.
- **SRGAN** (`sisr/models/srgan/`, `sisr/training/gan_module.py`) — the SRResNet
  generator trained adversarially against an `SRDiscriminator` critic. `SRGANLightning`
  drives both optimizers under manual optimization, `AdversarialLoss` supplies the
  non-saturating objective over the critic's logits, and the shipped template reproduces
  SRGAN-VGG54. The generator initialises from an MSE-trained SRResNet's bare weights, the
  paper's recipe, and refuses any weights file whose architecture, processor, output
  range or scale disagrees with the run loading it. `trainer.global_step` counts
  optimizer steps, so it advances twice per batch here and nowhere else — see [`docs/configuration.md`](docs/configuration.md#-step-axis-two-counters-different-units).
- **Subclass-mode CLI** — the top-level `model:` block may now name its Lightning module
  with `class_path`/`init_args`, which is how a config selects `SRGANLightning` instead
  of `SRLightning`. Existing configs that set `model:` fields directly keep resolving
  against the default `SRLightning`; the shipped templates were re-nested to match the
  new form.
- **Perceptual metrics** (`sisr/metrics/perceptual.py`) — LPIPS and DISTS, selected by
  `SREvalConfig.perceptual_metrics` and logged as `lpips/val` / `dists/val` and per
  benchmark set. Empty by default, so every existing architecture logs exactly the tags
  it logged before. They exist because an adversarial objective makes PSNR and SSIM worse
  by design; neither substitutes for the paper's MOS study. `lpips_net` selects the LPIPS
  backbone, and a figure is comparable only to one computed under the same backbone.
- **`[perceptual]` extra** — `pip install '.[perceptual]'` for LPIPS, which torchmetrics
  gates on the `lpips` package. DISTS needs nothing beyond torchvision and ships in core.
- **Rolling last-N checkpoints** — `SRCheckpoint` and `SRWeightsCheckpoint` with
  `monitor_metric: null` keep the last `keep_last` saves by step, which Lightning cannot
  express through `save_top_k` alone. A metric-monitored "best" is the wrong artifact for
  an adversarial run. When a monitor *is* set, its direction is now validated too, so a
  lower-is-better metric left at the default `mode='max'` is refused at setup instead of
  keeping the worst model of the run.
- **`sisr` console script** over a single `LightningCLI` entrypoint, with `fit`, `test`,
  `predict` and `export` subcommands. One self-contained YAML drives an experiment.
- **Pluggable losses** (`sisr/losses/`): `CharbonnierLoss`, `TotalVariationLoss`,
  `VGG19FeatureLoss`, `VGG16FeatureLoss` and `WeightedSumLoss`, selectable and combinable
  from YAML. L1 and MSE need no wrapper — `torch.nn.L1Loss` already works as a criterion.
- **daala-methodology SSIM** (`sisr/metrics/ssim.py`) behind `SREvalConfig.ssim_impl`, the
  convention Ledig et al. used, verified against daala's own C implementation.
  `SRResNetEvalConfig` defaults to it; everything else stays on the field-standard fixed
  11×11 gaussian.
- **Vendored byte-exact MATLAB `imresize`** (`sisr/utils/imresize.py`, MIT) as the sole LR
  degradation, verified byte-identical to real MATLAB output across the benchmark sets.
- **ONNX export** (`sisr/export.py`) behind the `[export]` extra, with dynamic spatial
  axes and provenance written into `metadata_props`.
- **Provenance metadata** (`sisr/training/metadata.py`) — one builder feeding checkpoints,
  bare weight files, and ONNX exports, so the three cannot drift.
- **`SRWeightsCheckpoint`** — distributable optimizer-free `.safetensors` weights,
  roughly a third the size of a full checkpoint. `attribute` picks which component gets
  saved, with matching provenance, so a GAN run can hand out the generator and retain the
  critic in separate files. Under DDP only rank zero writes.
- **LR-only prediction path** — `PredictDataset`, `predict_step`, and `SRPredictionWriter`.
- **LMDB HR caching** shared by both architectures, with an advisory build lock so
  concurrent builds do not duplicate work.
- **`SRProgressBar`** — a progress bar showing the whole run name and only the metric
  families asked for, instead of Lightning's truncated version string and every
  `prog_bar=True` metric regardless of relevance.

### Changed

- **BREAKING — `SRModel.multi_scale` is renamed `scale_conditioned`**, with no alias: it means
  "`forward` takes `scale=`" (only MDSR), not "trains at several scales" (VDSR does that too).
  A custom model that set `multi_scale = True` must set `scale_conditioned = True`.
- **BREAKING — `sisr.scales` owns scale resolution** (`as_scales`, `run_scales`, `run_scale`,
  `predict_scale`); `SRLightning.resolved_scale` / `resolved_scales` and
  `sisr.datasets.base.as_scales` are removed.
- **BREAKING — the pipeline aligns LR to the SR grid before `SRProcessor.reconstruct`.**
  `SRLightning._forward_lr` centre-crops LR to the output size for a pre-upsampled model and
  MATLAB-bicubic resizes it (`sisr.utils.imresize_torch.resize_tensor`) for a native-LR one.
  `stitch_y` no longer resamples and raises on LR off the SR grid; a direct caller must pass
  aligned LR. A `reconstruct` that changes H/W now raises. RGB/Cb/Cr metrics and saved images of
  native-LR Y models (the ESPCN template) shift slightly.
- **Dataset modules are named by the contract they implement** (#307):
  `sisr.datasets.pre_upsampled` and `sisr.datasets.native_lr`.
- **`SRGANLightning` is built on a reusable adversarial interface** (#308), so another
  adversarial model needs no new training loop.
- **`sisr.training.callbacks` is a package** (#327), one module per concern, with the same public
  import path; docstrings state the current contract rather than the fix history.
- **SRCNN caches the LR plane and upsamples each training patch at load** (#317), cutting the
  DIV2K-800 working set; training scales must be odd or a power of two.
- **The README is a front page**; models, losses, SRGAN mechanics, overrides and weights policy
  moved to `docs/`.

Three of these break existing setups. Nothing is released yet, so they break no version
— but they do break anyone tracking `main`, which is why they are called out.

- **BREAKING — distributable weights are `.safetensors`, and `.pt` is removed.** The
  provenance metadata rides in the safetensors header, so a file states its own
  architecture, scale, colorspace and output range and a reader can refuse a mismatch
  before loading. `torch.load` is no longer on any read path for a published artifact,
  which removes the pickle-execution surface entirely rather than relying on
  `weights_only=True` being left on. **Existing `.pt` files cannot be read**, and there is
  no converter in the tree by decision — regenerate them by retraining.
- **BREAKING — artifact and checkpoint filenames say what the model is.**
  `SRResNet_x4_RGB_16B64F_s1000000.safetensors` names the architecture, the scale, the
  colorspace, the variant and the step, so a file is identifiable without opening it.
  Every `SRModel` subclass now has to supply a `variant_tag`.
- **BREAKING — config keys name their own unit.** `log_every_n_steps` appeared twice in
  every template with two different meanings: the trainer's metric-flush cadence, and a
  diagnostic callback's sampling cadence. This project's own are now `every_n_batches`
  (`GradNormLogger`, `WeightHistogramLogger`) and `every_n_val_runs`
  (`BenchmarkImageLogger`). That follows Lightning's convention rather than breaking it —
  its callbacks already name the unit — and copying a *trainer* argument name onto a
  *callback* was the deviation. Lightning's own names cannot change, so the residual
  asymmetry stays: `max_steps` and `every_n_train_steps` count optimizer steps and
  everything else counts batches, and a run now prints the conversion at start against its
  own numbers instead of relying on a warning comment nobody reads.
- **`example_input_shape` is optional.** It was hand-written under two different rules and
  then validated against the very tensor those rules describe; a value the code can check
  is a value the code can supply. An explicit value still wins and is still checked, so a
  config can state an intent and be told it is wrong. The templates keep an explicit one
  because they are also the input to `sisr export`, which never sees training data and has
  nothing to derive from.
- **Type checking is a required status check**, and the package ships a `py.typed`
  marker, so the annotations are a checked promise to downstream users rather than an
  internal convention. The modules exempted from it are now named one by one instead
  of matched by a glob that silently swallowed every module added beside them.
- **`LMDBCache.close()`** releases the read environment and lets the next access reopen
  it. Closing the object `get_env()` returns left the instance holding a dead handle.
- **Y-channel metrics are computed in BT.601 studio range**, matching MATLAB and the
  published SR literature. Figures produced before this read systematically low.
- **SR output is clamped to `[0, 1]` before scoring.**
- **Both train datasets share one architecture-neutral raw-HR cache.** Cache validity
  depends on the file manifest and a format tag only, so changing scale, crop size or
  stride needs no rebuild, and caching a dataset for one architecture serves the other.
- **Colorspace is chosen by composing an `SRProcessor`**, replacing a config string field.
- **Google-style docstrings are enforced** via ruff's pydocstyle rules.
- **`torchmetrics>=1.9` floor** (was `>=1.4`) — the version DISTS was verified present in
  on this project. Lowering it means testing the lower version, not guessing.
- **Every metric tag routes through one grammar's declared owner** instead of being
  assembled ad hoc at each call site.
- **Scale resolution is one code path, and it always returns an int** — the second
  resolution that could disagree with it is gone.
- **`_collect_batch`'s two guarded emissions are their own methods**, named for what
  each does rather than sharing one body.
- **`metadata.class_path` is public** — it already had a caller outside its module.
- **The HR cache checksum keys on file name and size only**, not content — now stated
  explicitly rather than left implicit.

### Fixed

- **`sisr predict` works for a multi-scale pre-upsampled run (the VDSR template).** It raised
  instead of upsampling by `eval_config.predict_scale`; the upsample and a scale-conditioned
  model's `scale=` now come from one resolver, and a `predict_scale` the run was not trained at
  is refused.
- **`sisr export` honours `eval_config.predict_scale` and records the scale it traced.** A
  multi-scale MDSR run was always exported at its first scale, while the file's `io.scale` listed
  every scale. Export now uses the same scale as `sisr predict`, refuses a multi-scale run without
  `predict_scale`, and writes `io.scale` as that one int.
- **Y-channel RGB of a valid-padded pre-upsampled model is no longer misregistered.** The LR
  chroma was squeezed into the smaller output instead of centre-cropped (a perfect model scored
  ~17 dB RGB PSNR); it is now cropped like HR.
- **Native-LR Y-channel chroma uses MATLAB's bicubic (a=-0.5)**, as the datasets and benchmark
  protocol do, not torch's (a=-0.75).
- **Schedulers step per optimizer step**, not per epoch (#304).
- **`sisr predict` upsamples the input for pre-upsampled models** (#298).
- **SRCNN rejects even kernel sizes**, which silently misaligned HR and SR (#297).
- **The adversarial batch-count log honours `d_steps_per_g_step`** (#299).
- **SRGAN checkpoints save scheduler state in step with `global_step`** (#302).
- **Benchmark image filenames are right on a partial last batch** (#303).
- **`sisr test` and `sisr validate` accept eval sets with `yield_is_grey: true`** (DRCN, MDSR, VDSR) (#336).

- **An SRCNN artifact recorded no scale**, so a published file could not say what it
  upscales. SRCNN takes an already-upsampled input, so its scale lives on the dataset
  rather than the model, and the metadata builder had nowhere to read it from. Writing an
  artifact that cannot state its own scale is now refused rather than written silently.
- **`--ckpt_path` could not reload any checkpoint this project had ever saved.**
- **`--ckpt_path` rebuilt an architecture's `eval_config` as the base class**, so every
  default the subclass had overridden reverted on reload — a resumed SRResNet run could
  monitor a different SSIM convention than a fresh run from the same YAML. The
  checkpoint's stored fields are now merged onto the class the config already selected,
  so subclass identity and subclass-only defaults both survive, including from
  checkpoints saved before a field existed. A dotted *command-line* override was a separate
  defect, since fixed: it now changes only the field it names (see
  [`docs/configuration.md`](docs/configuration.md#overriding-config-from-the-command-line)).
- **The LMDB cache could delete another process's in-progress build.** Deletion is now
  restricted to proven corruption; environmental failures raise instead.
- **A misspelled key inside a dataset spec's `init_args`** reported a bare `TypeError`
  naming the dataset class but not the config path that produced it. It now names the
  field, the offending key and the accepted ones.
- **Publishing a rebuilt cache could fail on a name collision** when an earlier trash
  sibling from the same process had outlived its best-effort cleanup, and reported it as
  though the cache were stale.
- **A cache build could wait on its lock forever.** The timeout only bounded waits on a
  holder confirmed alive. A sentinel whose pid was unreadable, or was this process's own
  after pid recycling, took neither that path nor the abandoned-lock takeover path while
  a heartbeat kept it looking fresh — so the waiter polled with no error, no progress and
  no further log line. Every wait path is now bounded by the same cap.
- **SRCNN's paper weight-init std** corrected to the published `0.001`.
- **`example_input_shape` pointed at the wrong size**, defeating compile warm-up and
  misreporting FLOPs.
- **A config value that silently produced an incomparable number is now rejected**
  rather than accepted and scored against a different convention than the paper's.
- **SRCNN's validation HR is modcropped**, matching the authors' degradation order.
- **An unbound VGG loss now refuses to compute** instead of silently assuming a
  `[0, 1]` input range.
- **SRResNet's padding is honoured everywhere**, and a padding value that cannot work
  is now rejected instead of silently misaligning HR and SR.
- **A failed LMDB write transaction is aborted** instead of left for the garbage
  collector to close.
- **`test_dataloader` now raises before `setup`** instead of reporting nothing to do.
- **Both train datasets degrade the whole image and only then extract
  sub-images/patches**, matching the authors' released degradation order — verified
  byte-exact against two external reference sets (357/357 of a MATLAB benchmark set,
  800/800 of DIV2K's own distributed LR).
- **A model rebuilds from its own artifact header** — SRCNN and SRResNet now accept
  the list-valued sequence hparams the header records, instead of refusing them.

### Removed

- **`opencv-python-headless`** and the `cv2` degradation backend, along with
  `resize_backend` and `blur_sigma`. MATLAB `imresize` is the only degradation path.
- **`albumentationsx`** — AGPL-3.0 is incompatible with this project's MIT licence, and
  its entire use was six primitives with no augmentation.

### Security

- **`torch>=2.6` floor**, excluding the `weights_only=True` bypass
  (GHSA-53q9-r3pm-6pq6 / CVE-2025-32434). See [SECURITY.md](SECURITY.md).

[Unreleased]: https://github.com/YeapJieShen/single-image-super-resolution/commits/main
