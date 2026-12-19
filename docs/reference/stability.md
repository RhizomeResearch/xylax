# Stability and evidence

Use the [public API map](api/index.md) to choose import paths. Internal modules can move independently of the documented
surface. Check the [release notes](../../CHANGELOG.md) and rerun a small input comparison before switching an existing
experiment to another release.

## What to pin

- **Input identity.** Record the source fingerprint and split or the admitted inventory digest. An arbitrary sequence
  wrapped without a fingerprint works for inspection, but cannot provide verified replay.
- **Preprocessing.** Store the [preset hash and executed configuration](presets.md). A preset alone does not capture
  source selection, worker configuration or data-parallel topology.
- **Sampling and mixing.** Record the seed, epoch, global batch size, mixing scope and topology. Changing worker counts
  preserves record-addressed randomness. Changing the data shard count can change per-device partners.
- **Progress.** Save the [next committed batch](../how-to/inventory.md#deterministic-epoch-replay) alongside optimizer
  state and model RNGs. Prefetch can read ahead of the last completed update.

## What compatibility tests prove

A declared preprocessing contract describes intended behavior. A frontend golden test compares a named recipe with a
pinned external implementation on a fixed input within a stated tolerance. A separate logits golden test would need a
verified checkpoint and outputs. A matching feature shape alone cannot establish either result.

Consult the [acoustic frontend table](presets.md#acoustic-frontend-contracts) and
[golden test procedures](../dev/golden-tests.md) for the applicable level, tolerances and dependencies. A CPU check
cannot qualify accelerator precision, multi-host performance or a new dataset release.
