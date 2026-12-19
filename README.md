# xylax

A JAX- and Grain-native multimodal data pipeline library with a modality-neutral core and first-class computer vision,
acoustic, text, and vision+text recipes. `xylax` separates **JAX-free Grain + NumPy host ingestion** (`xylax.core`,
`xylax.vision.host`, `xylax.acoustic.host`, `xylax.text.host`, `xylax.multimodal.host`) from **pure-JAX device
execution** (`xylax.jax`, `xylax.vision.device`, `xylax.acoustic.device`) across CPU, single-GPU, multi-GPU, and
multi-host GPU/TPU topologies — with **zero `tensorflow`, `torch`, or `torchcodec`** in runtime dependencies.

**Why xylax?** The name comes from the *xylem*, the vascular tissue that draws raw water and minerals up from a plant's
roots and delivers them to every leaf. `xylax` plays the same role for training: it draws raw records from the soil of
your datasets (local files, Arrow snapshots, Hugging Face, TFDS), decodes and conditions them on the host, and delivers
ready batches to each accelerator, at a steady flow that keeps the device fed.

______________________________________________________________________

## Installation

xylax 2.0.0 supports Python 3.11–3.13. Install the base package from [PyPI](https://pypi.org/project/xylax/) or choose
the extras for your workload. The base package includes CPU JAX. For GPU or TPU, also install the appropriate JAX
accelerator plugin.

```bash
pip install "xylax>=2,<3"
# For vision workloads:
pip install "xylax[vision,hf]>=2,<3"
# or for audio workloads:
pip install "xylax[acoustic,hf]>=2,<3"
# or for standalone text / multimodal vision+text:
pip install "xylax[text]>=2,<3"
pip install "xylax[vision,text]>=2,<3"
```

| Extra / Layer       | Packages                                                                                                                     | Purpose                                                                                                                                                                      |
| :------------------ | :--------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base (`xylax`)      | `grain`, `numpy`, `pyarrow`, `jax`, `loguru`, `filelock`, `threadpoolctl`                                                    | Modality-neutral core, Grain host engine, Arrow IPC storage/cache/replay, zero-dependency pretokenized text, and pure-JAX runtime. Zero `tensorflow`, `torch`, `torchcodec`. |
| `[vision]`          | `pillow`, `opencv-python-headless`                                                                                           | `uint8` image decode with header guards, `timm`-parity crops, host CPU Pillow RA/TA, recorded dense geometry, OpenCV `restore_dense_scores`, and `2.0.0` vision corruptions. |
| `[acoustic]`        | `soundfile`, `soxr`                                                                                                          | Torch-free WAV/FLAC/OGG decoding (with 256 MiB / 67M-sample guard) and GIL-releasing `soxr` resampling.                                                                      |
| `[acoustic-ffmpeg]` | `av` (PyAV)                                                                                                                  | Optional torch-free demuxer for MP4/M4A/AAC/WebM/Opus audio containers.                                                                                                      |
| `[text]`            | `tokenizers`, `huggingface-hub`                                                                                              | Standalone Rust tokenization with cryptographic SHA-256 provenance, one tokenizer thread per worker, and zero `transformers`/`torch`/`PIL` dependencies.                     |
| `[hf]`              | `datasets`, `huggingface-hub`                                                                                                | Memory-mapped Hugging Face sources (`xylax.sources.from_hf` and `hf:` URIs, vision/audio/text/multimodal) with `Image`/`Audio` cast to `decode=False`; `shift:` downloads.   |
| `[tfds]`            | `tensorflow-datasets`, `array-record`                                                                                        | Optional `xylax.sources.from_tfds` / `tfds:` reader for prepared ArrayRecord TFDS splits (no runtime TensorFlow; `array-record` is skipped on Windows).                      |
| `[tfds-audio]`      | `[tfds]`, `tensorflow-cpu` (x86_64 Linux) or `tensorflow` (arm64)                                                            | TFDS `Audio` datasets (TFDS restores them only with TensorFlow): imported once in the main process, runs no TF op, sees no accelerator; workers stay TF-free.                |
| `[wilds]`           | `wilds`                                                                                                                      | Optional `wilds:` image classification sources (Camelyon17, FMoW, iWildCam, RxRx1); keeps `torch` confined to main-process manifest construction.                            |
| `[golden]`          | `torch`, `torchaudio`, `torchlibrosa`, `opencv-python-headless`                                                              | Opt-in external-oracle certification suite only. Declared conflicting with `[wilds]` in `[tool.uv] conflicts` so `uv sync --extra golden` uses `pytorch-cpu` wheels cleanly. |
| `[dev]`             | `pytest`, `datasets`, `huggingface-hub`, `tokenizers`, `pillow`, `opencv-python-headless`, `soundfile`, `soxr`, `matplotlib` | Test and example convenience extra mirroring the `dev` dependency group (without the lint tools) for `pip` users running the test suite or `examples/`.                      |

> Downstream `pip` users installing `xylax[golden]` should pass `--extra-index-url https://download.pytorch.org/whl/cpu`
> if CPU-only PyTorch wheels are desired, since `pip` does not read `[tool.uv.sources]`.

______________________________________________________________________

## Quickstart

A pipeline combines a **source** (a catalog URI or a Python builder such as `xylax.sources.from_folder`), a **spec**
(usually a built-in preset tuned with `.replace(...)`), and **`LoaderOptions`** (batch size, mode, seed, workers).
`xylax.load` compiles them into a `PipelineBundle` whose iterators yield JAX batches:

```python
import numpy as np
import xylax
from xylax.core import LoaderOptions
from xylax.sources import wrap
from xylax.vision import VisionClassificationSpec

rng = np.random.default_rng(42)
records = [
    {"image": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8), "label": i % 2}
    for i in range(3)
]
source = wrap(records, fingerprint="three-images-seed42-v1")
spec = VisionClassificationSpec.from_preset("cifar10").replace(num_classes=2)
options = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
bundle = xylax.load(source, spec, loader_options=options)

with bundle.iter_ready() as batches:
    first, last = batches
assert first["image"].shape == (2, 3, 32, 32)
assert last["padding_mask"].tolist() == [True, False]
```

This offline example uses `xylax[vision]`. The final batch contains one real row and one padded row. Use `mode="train"`
for stochastic augmentation and set `drop_remainder=False` if you need to keep the tail.
[docs/getting-started.md](docs/getting-started.md) explains the pieces, the fused `jax.jit` training loop, sharding, and
mid-epoch resume.

______________________________________________________________________

## Gallery

The figures below are rendered by the scripts in [examples/](examples/README.md#figures) from one CC0 photo and one CC0
audio clip, through the same `xylax.load` pipelines you train with.

|                         Training augmentations (five presets)                         |                   Segmentation views (semantic and panoptic)                   |
| :-----------------------------------------------------------------------------------: | :----------------------------------------------------------------------------: |
|    ![Image augmentations under five presets](docs/assets/vision-augmentations.jpg)    |       ![Segmentation preset views](docs/assets/vision-segmentation.jpg)        |
|                            **Scene condition corruptions**                            |                  **Acoustic frontends of every model family**                  |
| ![Scene condition corruptions at strengths 1 to 5](docs/assets/vision-conditions.jpg) | ![One clip through six acoustic frontends](docs/assets/acoustic-frontends.jpg) |

More in [vision.md](docs/concepts/vision.md) (DINOv2 crops, image corruptions) and
[acoustic.md](docs/concepts/acoustic.md) (spectrogram augmentations, audio corruptions).

______________________________________________________________________

## What's inside

| Feature                                                                                                             | Docs                                                                                                                                              | Examples                                                                                                                 |
| :------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------- |
| Sources: folders, CSV/TSV/JSONL manifests, in-memory data, Arrow/Parquet, Hugging Face, TFDS, any Python sequence   | [sources.md](docs/how-to/sources.md)                                                                                                              | [examples/sources/](examples/README.md#sources)                                                                          |
| Ready-made recipes for CIFAR, ImageNet, WILDS, SHIFT, Speech Commands, ESC-50, AudioSet, DCASE, ...                 | [datasets.md](docs/reference/datasets.md)                                                                                                         | [`popular_datasets.py`](examples/README.md#popular-datasets), [`shift_multitask.py`](examples/vision/shift_multitask.py) |
| Image classification, DINOv2, dense targets (semantic, panoptic, instances, depth, flow, camera), 40 vision presets | [vision.md](docs/concepts/vision.md)                                                                                                              | [`plot_augmentations.py`](examples/vision/plot_augmentations.py)                                                         |
| Audio decoding, pure-JAX frontends certified against reference models, 34 acoustic presets                          | [acoustic.md](docs/concepts/acoustic.md)                                                                                                          | [`plot_frontends.py`](examples/acoustic/plot_frontends.py)                                                               |
| Standalone text tokenization, long-doc windowing, UK-LEX builder, 4 text presets                                    | [text.md](docs/concepts/text.md)                                                                                                                  | [`uk_lex_and_text_classification.py`](examples/text/uk_lex_and_text_classification.py)                                   |
| Multimodal vision+text composition (`VisionTextSpec`), CLIP/SigLIP 2/BiomedCLIP, MM-IMDb, 4 multimodal presets      | [multimodal.md](docs/concepts/multimodal.md)                                                                                                      | [`vision_text_benchmarks.py`](examples/multimodal/vision_text_benchmarks.py)                                             |
| Versioned image and audio corruption benchmarks                                                                     | [vision.md §10](docs/concepts/vision.md#10-versioned-image-corruptions), [acoustic.md §8](docs/concepts/acoustic.md#8-audio-corruption-benchmark) | [`plot_corruptions.py`](examples/vision/plot_corruptions.py)                                                             |
| JAX training loops, multi-device sharding, deterministic mid-epoch resume                                           | [Getting started](docs/getting-started.md)                                                                                                        | [`equinox_training_loop.py`](examples/vision/equinox_training_loop.py)                                                   |
| Content-pinned inventories, stage caches, metadata sidecars                                                         | [inventory.md](docs/how-to/inventory.md)                                                                                                          | [`lars_local_inventory.py`](examples/vision/lars_local_inventory.py)                                                     |
| Preset catalog, preset hashes, executed-config records                                                              | [presets.md](docs/reference/presets.md)                                                                                                           |                                                                                                                          |
| DCASE 2025 Task 1 with split-leakage guards                                                                         | [dcase2025.md](docs/research/dcase2025.md)                                                                                                        | [`dcase2025_efficientat.py`](examples/acoustic/dcase2025_efficientat.py)                                                 |
| Custom URI schemes, corruptions, frontends; dataset statistics                                                      | [extending.md](docs/how-to/extending.md)                                                                                                          | [`custom_uri_scheme.py`](examples/sources/custom_uri_scheme.py)                                                          |

The full documentation index is [docs/index.md](docs/index.md), and
[docs/reference/api/index.md](docs/reference/api/index.md) maps every public module. Benchmarks are in
[benchmarks/README.md](benchmarks/README.md).

______________________________________________________________________

## Agent skill

With Xylax installed in your project, run `uvx library-skills --skill xylax --no-tool-skill` to use the skill from the
wheel. See [agent onboarding](https://docs.rhizome-labs.com/agent-skills.md) for the cross-library workflow and
installation through `npx`.

## Development and Releases

This project uses [devenv](https://devenv.sh/) (Nix-based, pinning Python 3.12) with `uv` for dependency management:

```bash
devenv shell                                  # enter the development environment
direnv allow                                  # approve automatic devenv activation once
uv sync                                       # install/update development dependencies
uv run pytest                                 # run default test suite (excludes golden)
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest \
    tests/test_device_prefetch_sharding.py    # 4-device sharding & 2-process multi-host tests
sh tests/doctor/test_lint.sh                  # Ruff (incl. TID251), mdformat, and strict ty check
sh tests/doctor/test_package_support.sh       # build & verify zero-TF/torch extras
```

`tests/test_examples.py` (part of the default suite) runs every example's `--help` and every offline example. After
changing something a docs figure shows, regenerate the figures with the `plot_*.py` scripts listed in
[examples/README.md](examples/README.md#figures).

CI runs `lint` (`sh tests/doctor/test_lint.sh`), `test` (the default `devenv test` suite, offline, plus the 4-device
sharding tests), Python 3.11–3.13 `package-support` checks, `sources-optional` (the Hugging Face and TFDS backends on
local fixtures), `sources-tfds-audio` (TFDS `Audio` datasets with TensorFlow), the scheduled or manual non-blocking
`live-sources` smoke tests against upstream catalogs, and the manual 38-test `golden` job
(`check_report.py --expected 38`). Tag pipelines publish wheels and sdists to [PyPI](https://pypi.org/project/xylax/)
via GitLab trusted publishing after `build:distribution` and `golden` pass. Before tagging, update `pyproject.toml`,
`src/xylax/__init__.py`, and `CHANGELOG.md`, and relock `uv.lock` with the CI-pinned `uv@0.11.16`.
