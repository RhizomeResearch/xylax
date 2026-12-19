# From a record to a batch

A source supplies records by index. The spec describes the transforms. The loader compiles the spec with the source,
topology and options into a bundle. Use `bundle.describe()` to compare host and device schemas before writing a loss.

| Boundary        | What you get                                   | Typical use                                                                          |
| --------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| `iter_host()`   | NumPy arrays and optional full metadata        | Inspect decoded values and verify labels before device transfer.                     |
| `iter_device()` | Device arrays waiting for the device transform | Fuse `bundle.device_transform(batch, bundle.run_key)` into a compiled training step. |
| `iter_ready()`  | Model inputs after both stages                 | Establish a baseline or run evaluation.                                              |

Apply the device transform once. Keep the loader key separate from parameter initialization and dropout. Use
`padding_mask` to count real examples, including on the last evaluation batch. Sharding and repeated views can change
the number of examples each host sees. Aggregate valid counts along with loss sums.

## Pick the relevant contract

- [Vision](vision.md) covers image normalization, synchronized dense geometry, label mixing and multi-crop inputs.
- [Acoustics](acoustic.md) covers sample rates, segmentation, frontend parameters and output layouts.
- [Text](text.md) covers tokenization, window sampling and token-level attention masks.
- [Vision and text](multimodal.md) explains how one source and sampler preserve aligned branches.

For a concrete batch, run a [tutorial](../tutorials/index.md). For deterministic restarts, see
[inventories and replay](../how-to/inventory.md).
