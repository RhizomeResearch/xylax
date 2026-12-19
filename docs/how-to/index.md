# How-to guides

## Connect a dataset

Start with [source selection](sources.md#choosing-a-source). A folder or local release has an explicit root. A catalog
URI delegates storage to Xylax under `data_dir`. Once you can inspect one record, choose a
[preset](../reference/presets.md) and check the shape, dtype and meaning of each field.

## Scale a working loader

- [Filter before indexing and join metadata](inventory.md#metadata-sidecars) while keeping strings off device.
- [Cache a deterministic prefix](inventory.md#stage-typed-arrow-ipc-caches) to avoid decoding each epoch. Confirm that
  random augmentations still vary.
- [Capture an immutable inventory](inventory.md) when upstream assets can change.
- [Resume after interruption](inventory.md#deterministic-epoch-replay) from the next committed batch. Compare the
  resumed run to the uninterrupted [training loop](../../examples/vision/equinox_training_loop.py).

## Adapt a pipeline

[Extend Xylax](extending.md) with a dataset loader, a custom corruption or an acoustic frontend. Compute
[feature statistics](extending.md#dataset-statistics) using only the allowed split before sharing a normalization
recipe. For task-specific layouts, see the [dataset catalog](../reference/datasets.md).
