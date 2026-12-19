# Design Specs Sitemap

Authoritative design specs for `xylax`. Each spec is named `0X-<topic>.md` and is updated in place as behavior evolves
with prior approval under [AGENTS.md](../../AGENTS.md).

When a contract changes, check the affected `EGM.md` files, [public guides](../index.md),
[CPU examples](../../examples/README.md) and [packaged skill](../../src/xylax/.agents/skills/xylax/SKILL.md) together.
Update the affected material in the same revision and run the [documentation checks](../dev/index.md). Link to the
current page or heading. Keep previous public URLs in [the redirect map](../redirects.json).

| Spec                                                     | Status      | Scope                                                                                                                       |
| -------------------------------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------- |
| [01-architecture.md](./01-architecture.md)               | Implemented | v2.0 Grain + NumPy host and pure-JAX device architecture: import firewall, host/device split, RNG, mixing, storage, replay. |
| [02-sources.md](./02-sources.md)                         | Implemented | Unified random-access, modality-neutral `xylax.sources` layer above `xylax.core`.                                           |
| [03-text-and-multimodal.md](./03-text-and-multimodal.md) | Implemented | First-class `xylax.text` (`xylax[text]`) and branch-composed `xylax.multimodal` (`VisionTextSpec`) pipelines and builders.  |
