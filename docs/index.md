# Xylax data pipelines

Start with a folder, a manifest or an in-memory sequence. Xylax combines a Grain host pipeline with pure-JAX device
transforms. A single loader can produce raw NumPy batches, device arrays before augmentation or model-ready batches.

## Choose a path

- **Build a training input.** [Run the offline quickstart](getting-started.md), choose a
  [modality tutorial](tutorials/index.md), then [connect your data](how-to/sources.md).
- **Compare methods.** Read the [execution contracts](concepts/index.md), pin the
  [source inventory](how-to/inventory.md) and run a [controlled experiment](research/index.md).
- **Look up a contract.** Find a dataset, preset, compatibility constraint or public import in the
  [reference](reference/index.md). Check [troubleshooting](troubleshooting.md) for common mismatches.

For complete programs, browse the [example catalog](../examples/README.md). The [how-to guides](how-to/index.md) cover
custom builders and transformations. Contributors can find [verification procedures](dev/index.md) and
[design specifications](designs/SITEMAP.md) in the source repository.
