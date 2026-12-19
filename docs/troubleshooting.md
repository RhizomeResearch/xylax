# Troubleshooting a pipeline

Reproduce the first failing batch with `num_workers=0` on one CPU. Inspect `bundle.describe()`, then compare a host
batch with the ready schema. Keep the seed and source fixed.

| Symptom                                    | First check                               | Action                                                                                                               |
| ------------------------------------------ | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Unknown dataset or preset                  | Has the modality been imported?           | Import the matching modality and use the [catalog](reference/datasets.md) to distinguish a URI from a local builder. |
| Strings reach device transfer              | Is full metadata enabled?                 | Inspect strings on the host or join a [metadata sidecar](how-to/inventory.md#metadata-sidecars) by ID.               |
| Labels have a class axis                   | Is mixing or smoothing enabled?           | Use a soft-target loss for training and compare with evaluation labels in the [vision guide](concepts/vision.md).    |
| Validation accuracy varies with batch size | Does the denominator include padded rows? | Sum correct predictions and real counts across shards using [the row mask](tutorials/images.md).                     |
| Text scores include padded tokens          | Is the example mask applied to tokens?    | Use [attention masks](tutorials/text.md) inside the encoder and the row mask for the loss.                           |
| Workers fail to start or queues stall      | Check shared memory and pickling.         | Reduce workers or buffers and follow the [memory guide](getting-started.md#workers-and-memory).                      |
| Replay or caching is refused               | Does the source have verified provenance? | Use a verified builder or [admit an inventory](how-to/inventory.md) and compare the saved execution settings.        |

When sharing a reproducer, include versions, options, expected and actual schemas, and a tiny synthetic record. Remove
private paths, credentials and dataset contents.
