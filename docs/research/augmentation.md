# Compare augmentation policies with matched draws

Does enabling RandAugment change the pixels while keeping the sampled examples and labels fixed? Use the vision extra on
one CPU device. Both runs keep the same training crop, seed, epoch and batch size. Mixing stays off, so labels remain
class IDs. The control still includes the shared training transforms.

```python
import numpy as np
import xylax
from xylax.core import LoaderOptions
from xylax.sources import wrap
from xylax.vision import VisionClassificationSpec

rng = np.random.default_rng(42)
records = [
    {"image": rng.integers(0, 256, (40, 40, 3), dtype=np.uint8), "label": i % 2}
    for i in range(8)
]
options = LoaderOptions(global_batch_size=4, mode="train", seed=17, num_workers=0)


def collect(policy):
    spec = VisionClassificationSpec(
        image_size=32, num_classes=2, augment_type=policy, normalize_image=False
    )
    bundle = xylax.load(wrap(records), spec, loader_options=options)
    with bundle.iter_ready(epoch=0) as batches:
        rows = list(batches)
    return {
        key: np.concatenate([np.asarray(row[key]) for row in rows])
        for key in ("global_record_index", "label", "image")
    }


control = collect("none")
treatment = collect("rand_augment")
repeat = collect("rand_augment")
for name in treatment:
    np.testing.assert_array_equal(treatment[name], repeat[name])
for name in ("global_record_index", "label"):
    np.testing.assert_array_equal(control[name], treatment[name])
np.testing.assert_array_equal(np.sort(control["global_record_index"]), np.arange(8))
changed = np.any(control["image"] != treatment["image"], axis=(1, 2, 3))
assert changed.any()
print("Images changed", changed.sum(), "of", len(changed))
```

This checks reproducibility and whether the policy has an effect. It cannot measure generalization. For an accuracy
experiment, replace the synthetic rows with a [pinned split](../how-to/inventory.md), initialize identical models for
each pair of runs and keep the number of updates fixed. Evaluate both on the same untouched validation records. Report
the paired accuracy differences across seeds, their uncertainty, and host time per batch. If you also enable
[mixup](references.md), treat it as a separate factor and inspect the new target distribution.
