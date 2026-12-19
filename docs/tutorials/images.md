# Map image predictions back to records

Install the vision extra. This example creates three images with one bright color channel each. A simple channel
classifier makes label errors visible without fitting a network. Run on one CPU device.

```python
import numpy as np
import xylax
from xylax.core import LoaderOptions
from xylax.sources import wrap
from xylax.vision import VisionClassificationSpec

records = []
for channel in range(3):
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[..., channel] = 255
    records.append({"image": pixels, "label": channel})

spec = VisionClassificationSpec.from_preset("cifar10").replace(
    num_classes=3, normalize_image=False
)
options = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
bundle = xylax.load(wrap(records), spec, loader_options=options)
predictions = {}
with bundle.iter_ready() as batches:
    for batch in batches:
        classes = batch["image"].mean(axis=(2, 3)).argmax(axis=1)
        for row in np.flatnonzero(batch["padding_mask"]):
            index = int(batch["global_record_index"][row])
            predictions[index] = int(classes[row])
assert predictions == {0: 0, 1: 1, 2: 2}
```

The global batch size is two. Padding gives both batches the same shape. In evaluation the three valid rows each
contribute once. For training, inspect `bundle.device_schema` again since label smoothing and mixing can produce dense
targets. The [training loop](../../examples/vision/equinox_training_loop.py) handles both kinds of targets and resumes
with the next batch.
