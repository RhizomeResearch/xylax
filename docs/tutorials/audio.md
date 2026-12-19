# Check the acoustic input to a classifier

Install the acoustic extra. Start with one generated tone at each of two frequencies to verify sample rate, channel
order and labels before decoding a real corpus.

```python
import numpy as np
import xylax
from xylax.acoustic import AudioPreset
from xylax.core import LoaderOptions
from xylax.sources import wrap

time = np.arange(32000) / 32000
records = [
    {
        "waveform": np.sin(2 * np.pi * f * time).astype(np.float32),
        "sample_rate": 32000,
        "label": i,
    }
    for i, f in enumerate((220, 880))
]
spec = AudioPreset.from_preset("dcase2025_task1_efficientat_32k_1s")
options = LoaderOptions(global_batch_size=2, mode="eval", num_workers=0)
bundle = xylax.load(wrap(records), spec, loader_options=options)
with bundle.iter_ready() as batches:
    batch = next(batches)
features = np.asarray(batch["features"])
assert features.shape == (2, 1, 128, 100)
assert np.isfinite(features).all()
assert not np.array_equal(features[0], features[1])
```

The last two axes are **128 mel bins** and **100 frames**. A waveform model or an AST model has a different input
contract. Check the [acoustic presets](../reference/presets.md#acoustic-presets) before replacing the encoder. For
domain evaluation, [compute training statistics per device](../research/dcase2025.md) and freeze them before evaluating
another device.
