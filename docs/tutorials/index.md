# Tutorials

Run the [first epoch](../getting-started.md) before adding your own data. Each tutorial uses deterministic local
records. Run its blocks in order in a fresh Python process.

| Workload                            | What to verify                                                                              |
| ----------------------------------- | ------------------------------------------------------------------------------------------- |
| [Image classification](images.md)   | Match every evaluation prediction to its original example, including a partial final batch. |
| [Acoustic classification](audio.md) | Check time and frequency axes against the model and keep source statistics separate.        |
| [Text classification](text.md)      | Verify the distinction between padding tokens and padded examples.                          |
| [Vision and text](vision-text.md)   | Keep images and tokens aligned through shuffling.                                           |

Use [the dataset catalog](../reference/datasets.md) to replace these records with a real split.
