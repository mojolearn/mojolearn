# Provenance of the segmentation metrics' options

What the options of `compute_dice` named below follow in meaning (`body.mojo`, `finish.mojo`, `fn_entry.mojo`). The arithmetic,
the launches and the fold orders are Mojolearn's own. No source code was copied, and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| `compute_dice`: the shape of the answer; what a side of one channel and `num_classes` mean, each side by its own channels; that one class is the number 1 whatever `include_background` is; that a one-hot `y_pred` is read as zero or not and a one-hot `y` by its own values; the value where `y` holds none of a class | The behaviour of MONAI's development branch, `monai/metrics/meandice.py` (`compute_dice`, `DiceHelper`), Apache-2.0, fetched 2026-12-30, read for behaviour only |

Of a one-hot side with fewer channels than classes MONAI checks nothing and indexes past its last channel; ours refuses it in
words.
