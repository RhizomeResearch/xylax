# Pack pre-tokenized classification records

The base install accepts integer IDs. Here the source already owns special tokens and Xylax right-pads to a static
length. Choose a padding ID that agrees with the encoder.

```python
import xylax
from xylax.core import LoaderOptions
from xylax.sources import wrap
from xylax.text import TextSpec, TokenizerConfig

source = wrap([{"input_ids": [7, 9], "label": 1}])
spec = TextSpec(
    tokenizer=TokenizerConfig.pretokenized(pad_token_id=0),
    max_length=4,
    labeled=True,
    num_classes=2,
)
bundle = xylax.load(
    source,
    spec,
    loader_options=LoaderOptions(global_batch_size=2, mode="eval", num_workers=0),
)
with bundle.iter_ready() as batches:
    batch = next(batches)
assert batch["input_ids"][0].tolist() == [7, 9, 0, 0]
assert batch["attention_mask"][0].tolist() == [True, True, False, False]
assert batch["padding_mask"].tolist() == [True, False]
```

Apply `attention_mask` within the first sequence and exclude the second row entirely when computing the score. For raw
documents, the [long-document example](../../examples/text/uk_lex_and_text_classification.py) builds a local tokenizer.
Review [truncation policies](../concepts/text.md) before using it on documents with decisive endings.
