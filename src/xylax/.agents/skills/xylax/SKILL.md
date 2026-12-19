---
name: xylax
description: Use for Xylax sources, multimodal batches, preprocessing, sharding, augmentation and exact mid-epoch replay.
---

# Xylax pipelines

- Import the modality before resolving presets or URIs. Use catalog URIs for data managed under `data_dir`. Use a typed
  builder for a release already on disk. Check the
  [source guide](https://docs.rhizome-labs.com/libraries/xylax/how-to/sources.md) before mapping columns or selecting a
  split.
- Inspect `bundle.describe()` for the actual host and device schemas. `iter_ready()` already applies preprocessing. To
  fuse transforms with training, take `iter_device()` and call `bundle.device_transform(raw, bundle.run_key)` once
  inside the compiled step. Reserve a separate RNG stream for the model. Mixing can turn class IDs into soft targets.
- `padding_mask=True` marks real rows. Exclude padding from losses, metrics and retrieval galleries. In a
  `VisionTextSpec`, keep image and text together in one record. `attention_mask` selects tokens within a row. Configure
  labels on the composed spec and preserve pair IDs when gathering embeddings.
- For [exact replay](https://docs.rhizome-labs.com/libraries/xylax/how-to/inventory.md), checkpoint the next consumed
  batch position with the corresponding training state. Prefetched batches may be ahead. A worker-count change preserves
  record draws, but per-device mixing depends on the number of data shards. Check the source fingerprint, topology and
  mixing scope before restoring.

See the
[tested training loop](https://gitlab.com/rhizome-labs/public/xylax/-/blob/main/examples/vision/equinox_training_loop.py).
Use the `rhizome` skill for stack integration and permission-gated issue reports.
