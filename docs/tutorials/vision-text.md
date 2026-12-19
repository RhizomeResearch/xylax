# Preserve image and text pairs through shuffling

Install the vision extra. A single record owns both branches. In this example the dominant channel encodes the same
class as the first token. Check both against the original record index after shuffling.

```python
import numpy as np
import xylax
from xylax.core import LoaderOptions
from xylax.multimodal import VisionTextSpec
from xylax.sources import wrap
from xylax.text import TextSpec, TokenizerConfig
from xylax.vision import VisionClassificationSpec

pairs = []
for i in range(6):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[..., i % 3] = 255
    pairs.append({"image": image, "input_ids": [1 + i % 3, 10 + i]})
spec = VisionTextSpec.from_branches(
    VisionClassificationSpec(image_size=32, normalize_image=False, augment_type="none"),
    TextSpec(tokenizer=TokenizerConfig.pretokenized(), max_length=4),
    labeled=False,
)
options = LoaderOptions(global_batch_size=2, mode="train", seed=17, num_workers=0)
bundle = xylax.load(wrap(pairs), spec, loader_options=options)
seen = []
with bundle.iter_ready(epoch=0) as batches:
    for batch in batches:
        ids = np.asarray(batch["global_record_index"])
        channels = batch["image"].mean(axis=(2, 3)).argmax(axis=1)
        np.testing.assert_array_equal(channels, ids % 3)
        np.testing.assert_array_equal(batch["input_ids"][:, 0], channels + 1)
        np.testing.assert_array_equal(batch["input_ids"][:, 1], ids + 10)
        seen.extend(ids.tolist())
assert sorted(seen) == list(range(6))
```

For retrieval, preserve an explicit group ID if several captions describe one image. A shuffled row number cannot
identify all positives in that case. Mask out padded records before building the gallery, and keep the token mask inside
the text encoder. See [branch composition](../concepts/multimodal.md) and the
[offline benchmark loaders](../../examples/multimodal/vision_text_benchmarks.py).
