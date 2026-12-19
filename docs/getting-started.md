# Getting Started

Run a complete epoch on three in-memory images. You need Python 3.11–3.13 and the vision extra for this example. The
[installation guide](../README.md#installation) lists other modalities.

```bash
pip install "xylax[vision]>=2,<3"
```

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
assert first["image"].dtype == np.float32
assert last["padding_mask"].tolist() == [True, False]
```

The final row is synthetic padding. Exclude it from both the loss numerator and the example count. Keep the same source,
spec and options for the rest of this page. See the [tutorials](tutorials/index.md) for other modalities.

## The five pieces

```text
source ──► spec (preset) ──► LoaderOptions ──► xylax.load(...) ──► PipelineBundle ──► batches
```

- **Source:** where records come from. Either a catalog URI with `split=` (`"hf:uoft-cs/cifar10"`, `"wilds:fmow"`,
  `"shift:front"`) for data xylax downloads, or a `RecordSource` built from files you provide: `xylax.sources` builders
  (`from_folder`, `from_manifest`, `from_hf`, ...) and dataset builders such as `from_cityscapes` or `from_dcase2025`.
  Sources emit undecoded paths and bytes; see [sources.md](how-to/sources.md).
- **Spec:** what to do with each record. A frozen `PipelineSpec` dataclass, usually a built-in preset customized with
  `.replace(...)`: `VisionClassificationSpec`, `VisionDINOv2Spec`, `VisionDenseSpec`, `VisionPairedSegmentationSpec`,
  `AudioPreset`, `TextSpec`, or `VisionTextSpec`. Specs hold no seed and no mode; see
  [presets.md](reference/presets.md).
- **`LoaderOptions`:** how to run it: `global_batch_size`, `mode` (`"train"` or `"eval"`), `seed`, `num_workers`,
  `metadata_mode`, and buffer sizes.
- **`xylax.load(source, spec, *, split=None, loader_options, ...)`** checks that the source has the keys the spec needs,
  builds the host and device stages, and returns a `PipelineBundle`. It also takes `topology=`, `cache=`, `sidecar=`,
  `pre_filter=`, and `data_dir=`.
- **`PipelineBundle`:** an immutable compiled pipeline that holds no OS resources. Its iterators own the workers and
  close them when the `with` block exits.

Import `xylax.vision`, `xylax.acoustic`, `xylax.text`, or `xylax.multimodal` before resolving their presets, and
`xylax.vision` before its catalog URIs (`zenodo:`, `wilds:`, `shift:`). The `hf:` and `tfds:` catalogs are always
registered.

## Host and device stages

Every pipeline crosses one **host-to-device boundary**:

```mermaid
flowchart TD
    subgraph Host["Host: spawned Grain workers (JAX-free)"]
        Source["RecordSource<br/>Arrow IPC, mmap HF Arrow, local files and manifests,<br/>Zenodo, WILDS, SHIFT archives, ArrayRecord"]
        Index["Grain MapDataset<br/>Feistel shuffle, sentinel -1 tail pad,<br/>block-interleaved global-batch sharding"]
        Preprocess["host_preprocess<br/>(deterministic)"]
        Augment["host_augment<br/>(stochastic)"]
        Batch["Worker batching<br/>SharedMemoryArray leaves >= 64 KiB"]
        Source --> Index --> Preprocess --> Augment --> Batch
    end

    subgraph Device["Device: pure JAX"]
        DeviceStage["DeviceStage<br/>vision, acoustic, text, or multimodal op chain"]
        Model["JAX / Equinox model<br/>forward + backward step"]
        DeviceStage --> Model
    end

    Batch -- "single async one-way H2D<br/>(double-buffered DevicePrefetcher)" --> DeviceStage
    Model -. "dense eval only: compact logits D2H" .-> Restore["Host OpenCV restore_dense_scores /<br/>restore_dense_predictions"]
```

- **`host_preprocess`** is deterministic: decoding with header and size guards, format normalization, `soxr` resampling,
  eval views and fixed crops, eval-mode dense geometry, compact `int16` targets, Rust `tokenizers` / pre-tokenized
  packing into numeric `int32`/`bool` arrays, and host single/multi-label normalization.
- **`host_augment`** is stochastic: random crops, CPU Pillow RandAugment/TrivialAugment, train-mode dense geometry,
  corruptions, waveform augmentations, audio segmentation, and text candidate or random-window slicing.
- **Host-to-device transfer:** no strings cross worker IPC or the device boundary. Images cross as `uint8` (4× less PCIe
  traffic than `float32`), dense masks as 2-D `int16` index maps (`target_index_map`, or `mask_index_map` for
  instances), and text as compact `int32` `input_ids` / `bool` `attention_mask`.
- **`DeviceStage`** is pure JAX: photometric ops, normalization, `RandomErasing`, Mixup/CutMix and label smoothing for
  vision; the STFT, mel, log, and normalization frontend, SpecAugment, and batch mixing for audio; optional
  `PrepareLabelsOp` (one-hot / label smoothing) for text; and merged `vision -> text -> PrepareLabelsOp` ops for
  multimodal. The [vision](concepts/vision.md), [acoustic](concepts/acoustic.md), [text](concepts/text.md), and
  [multimodal](concepts/multimodal.md) guides list the exact op order.

What this buys you:

- **JAX-free workers.** `xylax.core`, `xylax.sources`, and the `host` packages import no `jax`, `jaxlib`, or `scipy`
  (enforced by Ruff `TID251` and subprocess tests). Spawned Grain workers lock JAX to CPU and assert that no GPU or TPU
  backend initialized.
- **Determinism across topologies.** Host transforms seed a `PCG64` generator from
  `(run_seed, epoch, view, global_record_index, repetition_index, op_index)`, and device ops fold the same coordinates
  into `bundle.run_key`. `num_workers=0`, worker processes, and a mid-epoch resume preserve per-record draws. Batch
  mixing also depends on the number of data shards unless you select `mixing_scope="global"`.
- **No cross-device collectives in mixing.** With the default `mixing_scope="per_device"`, Mixup, CutMix, and the audio
  mixers `vmap` over `[D, B_local, ...]` and draw Beta samples with a fixed-step sampler, so they emit no cross-device
  HLO collectives under `NamedSharding`.

## Iterating a bundle

A `PipelineBundle` exposes:

| Member                            | What it is                                                                                         |
| :-------------------------------- | :------------------------------------------------------------------------------------------------- |
| `iter_host(epoch=None, ...)`      | NumPy batches straight from the host stage (`uint8` images, raw waveforms, `int32` tokens).        |
| `iter_device(sharding=None, ...)` | The same batches placed on device, before `device_transform`.                                      |
| `iter_ready(epoch=None, key=...)` | Device batches with `device_transform` applied: what a model consumes.                             |
| `device_transform(batch, key)`    | The pure-JAX `DeviceStage`; call it inside your own `jax.jit` step.                                |
| `run_key`                         | The device RNG root key derived from `LoaderOptions.seed`.                                         |
| `cardinality`                     | Global batches per epoch.                                                                          |
| `host_schema` / `device_schema`   | The batch `BatchSchema` before and after `device_transform`.                                       |
| `describe()`                      | A text summary of the source, host and device stages, schemas, and topology.                       |
| `mode`, `spec`, `topology`        | The resolved inputs.                                                                               |
| `config`                          | The serializable `ExecutedConfig` (see [presets.md](reference/presets.md#executed-configuration)). |

All iterators are context managers. Every batch carries a boolean `padding_mask`: eval mode keeps every real example and
pads the last batch, and `count_real_examples(batch)` from `xylax.core` counts the real rows.

`iter_ready()` is the simplest route. For throughput, iterate `iter_device()` and call `device_transform` inside your
jitted step, so the augmentations fuse with the model:

```python
import jax
import jax.numpy as jnp


@jax.jit
def channel_sum(raw, run_key):
    ready = bundle.device_transform(raw, run_key)
    mask = ready["padding_mask"][:, None, None, None]
    return jnp.where(mask, ready["image"], 0).sum(axis=(0, 2, 3))


with bundle.iter_device() as batches:
    sums = [channel_sum(raw, bundle.run_key) for raw in batches]
assert len(sums) == 2 and sums[0].shape == (3,)
```

With `num_workers > 0` (the default is `4`), host transforms run in spawned Grain worker processes that re-import your
script, so keep loader construction and iteration under an `if __name__ == "__main__":` guard. Other snippets in the
documentation omit the guard for brevity.

## Checkpointing and mid-epoch resume

`xylax.load_replay_epoch(...)` returns a `ReplayEpoch(bundle, state, remaining_batches, remaining_examples)`. Advance
`state` after each committed step and store `state.to_json()` with your model checkpoint; passing the restored
`ReplayState` back resumes the stream at the next batch in $O(1)$:

```python
from xylax.core import ReplayState


def open_epoch(state=None):
    return xylax.load_replay_epoch(
        source, spec, loader_options=options, epoch=0, state=state
    )


epoch = open_epoch()
with epoch.bundle.iter_ready() as batches:
    next(batches)
    saved = epoch.state.with_next_batch(1).to_json()
    expected = next(batches)

resumed = open_epoch(ReplayState.from_json(saved))
with resumed.bundle.iter_ready() as batches:
    actual = next(batches)
np.testing.assert_array_equal(actual["image"], expected["image"])
np.testing.assert_array_equal(actual["padding_mask"], expected["padding_mask"])
```

[`equinox_training_loop.py`](../examples/vision/equinox_training_loop.py) is a complete Equinox loop that trains, stops
mid-epoch, and resumes bit-identically. Replay requires a source with verified provenance; the state format is in
[inventory.md](how-to/inventory.md#deterministic-epoch-replay).

## Topology and sharding

`topology=None` resolves to `xylax.jax.topology_from_jax()`: all active processes and local devices, one data shard per
device. Pass `topology_from_jax(mesh, data_axis="data")` to follow a `Mesh`, or build `TopologySpec(...)` from
`xylax.core` by hand (for host-only tests or custom launchers):

- `process_index` / `process_count`: this host's JAX process index and the number of processes (defaults `0` / `1`).
- `local_device_count`: devices on this host (default `1`).
- `data_shards`: global data-parallel shard count (default `process_count * local_device_count`).
- `dp_process_index` / `dp_process_count`: this host's data-parallel group and the number of groups (defaults
  `process_index` / `process_count`). Hosts that share data shards, such as model-parallel peers, share an index.

For example, use `TopologySpec(process_index=1, process_count=2, local_device_count=4)` on the second of two 4-GPU
hosts. Multi-process iteration needs an explicit `NamedSharding` in `iter_device()` / `iter_ready()`.

`iter_device(sharding=None, prefetch=None, epoch=None, validate_every_batch=False)` checks the first host batch against
`host_schema` (including the no-strings rule); `validate_every_batch=True` checks every batch. `sharding=None` picks a
single-device or 1-D data sharding on one host. `iter_ready()` takes the same options plus `key=None`, which defaults to
`bundle.run_key` when `device_transform` is stochastic.

## Workers and memory

`LoaderOptions` defaults to `num_workers=4` and `per_worker_buffer_size=2`, so host shared memory holds up to
`num_workers * per_worker_buffer_size` in-flight batches; only leaves of at least 64 KiB travel through `/dev/shm`.

- On Linux, a `/dev/shm` free-space check fails fast before workers start when the in-flight batches would not fit.
  Lower `num_workers`, `per_worker_buffer_size`, or `global_batch_size`, or enlarge `/dev/shm` (Docker `--shm-size`).
- `intra_op_threads` (default `None`) caps the BLAS/OpenMP, OpenCV, and PyArrow thread pools in each worker. `None`
  gives each worker `max(1, available_cpus // num_workers)` threads.
- `iter_device()` / `iter_ready()` keep up to `prefetch` batches on device (default `2` when `num_workers > 0`). Pass
  `prefetch=1` for large DINOv2 or 1024 px batches to cap accelerator memory.
- Sources are pickled once into each worker; see [sources.md](how-to/sources.md#workers-and-pytorch-datasets) for what
  cannot be pickled.

## Caching and metadata

- **Caches:** `cache=CachePolicy(path, max_bytes=..., max_examples=...)` stores the deterministic prefix of the host
  pipeline (or the audio frontend output) as Arrow IPC on local disk, so later epochs and runs skip decoding. With
  `cutpoint="auto"` xylax picks the deepest stage that does not freeze random augmentations. See
  [inventory.md](how-to/inventory.md#stage-typed-arrow-ipc-caches).
- **Metadata:** strings never reach the device. `LoaderOptions.metadata_mode` defaults to `"numeric_only"`, which keeps
  numeric metadata plus `row_id` and `view_id`. Join string metadata on the host with a `MetadataSidecar`, or inspect it
  with `bundle.iter_host(metadata_mode="full")`; see [inventory.md](how-to/inventory.md#metadata-sidecars).
- **Filtering:** `pre_filter=filter_by_metadata(fold=5)` (from `xylax.core.filters`) selects records by metadata before
  indexing, reading only the metadata columns. `global_record_index` then counts records of the filtered sequence.

## Debugging

- `print(bundle.describe())` shows the source provenance, every host and device op, and the batch schemas.
- `LoaderOptions(..., num_workers=0)` runs host transforms on the calling thread (`prefetch` defaults to `0`) and
  `iter_ready()` without `jax.jit`, so tracebacks and `breakpoint()` work and the random streams stay identical. Eager
  device ops are slow for heavy presets; wrap `bundle.device_transform` in `jax.jit` yourself when you only need
  synchronous host code.
- `bundle.iter_host()` returns NumPy batches you can plot directly. Specs with `normalize_image=False` and
  `permute_image=False` keep device outputs displayable too, as the [figure scripts](../examples/README.md#figures) do.

## Top-level API

`import xylax` loads no JAX until a runtime function is first used. It re-exports:

| Name                              | What it does                                                                                           |
| :-------------------------------- | :----------------------------------------------------------------------------------------------------- |
| `load(...)`                       | Compile a source, spec, and `LoaderOptions` into a `PipelineBundle`.                                   |
| `load_inventory(...)`             | Load an admitted inventory (post-admission `pre_filter` is forbidden).                                 |
| `load_replay_epoch(...)`          | Build or resume a `ReplayEpoch` from a `ReplayState`.                                                  |
| `admit_inventory(...)`            | Verify assets by SHA-256 and write an atomic Arrow IPC snapshot ([inventory.md](how-to/inventory.md)). |
| `open_inventory(...)`             | Open a verified snapshot without the original sources.                                                 |
| `compute_feature_stats(...)`      | Exact `float64` Welford statistics over an eval-mode bundle, optionally grouped by metadata.           |
| `create_corruption_datasets(...)` | Corruption benchmark bundles for `"vision"` or `"acoustic"`.                                           |
| `PipelineBundle` / `ReplayEpoch`  | The compiled pipeline and the replay result.                                                           |
| `sources`                         | The `xylax.sources` builders ([sources.md](how-to/sources.md)).                                        |
| `__version__`                     | The installed version.                                                                                 |

Option and spec types (`LoaderOptions`, `TopologySpec`, `CachePolicy`, `MetadataFilter`, `MetadataSidecar`,
`ReplayState`, ...) come from `xylax.core`, and `topology_from_jax` from `xylax.jax`. [api.md](reference/api/index.md)
maps every public module.
