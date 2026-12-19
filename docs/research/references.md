# Method references

These papers motivate the input contracts. The linked checks exercise preprocessing on small data. Published model
results depend on training and evaluation choices beyond those checks.

| Method                                                                                  | Input assumption to test                                                                                                                        |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| [RandAugment](https://arxiv.org/abs/1909.13719)                                         | Hold record order fixed while varying the policy in the [paired comparison](augmentation.md).                                                   |
| [mixup](https://arxiv.org/abs/1710.09412)                                               | Combine inputs and targets together. Inspect dense targets and partner selection in the [vision guide](../concepts/vision.md).                  |
| [DINOv2](https://arxiv.org/abs/2304.07193)                                              | Keep global and local crop counts and mask shapes consistent with the [self-supervised recipe](../reference/presets.md#self-supervised-vision). |
| [SpecAugment](https://arxiv.org/abs/1904.08779)                                         | Verify time and frequency axes with the [audio tutorial](../tutorials/audio.md) before applying feature masks.                                  |
| [CLIP](https://arxiv.org/abs/2103.00020) and [SigLIP](https://arxiv.org/abs/2303.15343) | Preserve image and text correspondence through [joint sampling](../tutorials/vision-text.md). Choose the loss and negative pool separately.     |
