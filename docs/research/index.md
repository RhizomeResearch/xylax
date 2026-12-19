# Research workflows

Begin by testing the data assumption behind the experiment. Keep a small deterministic fixture alongside each policy so
you can distinguish an input regression from a change in model quality.

- [Compare RandAugment with a matched baseline](augmentation.md) and verify record order, labels and replay.
- [Evaluate domain shift with DCASE 2025](dcase2025.md) and keep target data out of source-only statistics.
- [Check exact restart](../getting-started.md#checkpointing-and-mid-epoch-resume) before comparing long runs. A changed
  sample stream can confound a training ablation even with identical initial weights.
- [Pair vision and text](../tutorials/vision-text.md) before constructing retrieval targets. Record the grouping rule
  when the same image has multiple positives.

See [method references](references.md) for the connection between each fixture and its research setting.
