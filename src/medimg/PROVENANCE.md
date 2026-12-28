# Provenance of the segmentation metrics' options

What the options named below follow in meaning (`body.mojo`, `finish.mojo`, `fn_entry.mojo`). The arithmetic,
the launches and the fold orders are Mojolearn's own. No source code was copied, and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| `compute_dice`: the shape of the answer; what a side of one channel and `num_classes` mean, each side by its own channels; that one class is the number 1 whatever `include_background` is; that a one-hot `y_pred` is read as zero or not and a one-hot `y` by its own values; the value where `y` holds none of a class | The behaviour of MONAI's development branch, `monai/metrics/meandice.py` (`compute_dice`, `DiceHelper`), Apache-2.0, fetched 2026-12-30, read for behaviour only |
| `binary_fill_holes`: which way an origin moves the structure | SciPy 1.18.1, `scipy/ndimage/_morphology.py` (`binary_fill_holes`, `binary_dilation`), BSD-3-Clause, read for behaviour only |
| `compute_hausdorff_distance`, `compute_average_surface_distance`: that `spacing` is read by 'euclidean' only | MONAI's development branch, `monai/metrics/utils.py` (`get_surface_distance`), Apache-2.0, quoted for behaviour only |
| `demons_registration`: that values of `standard_deviations` past the image's dimension are not read and too few are refused (the order of ours is the array's, not SimpleITK's x, y, z) | SimpleITK's documentation, the conventions page (simpleitk.readthedocs.io), Apache-2.0, quoted for behaviour only |

`distance_metric` 'chessboard' and 'taxicab' are SciPy's two metrics of those names by their definitions, over the same edges as
'euclidean'.

Of a one-hot side with fewer channels than classes MONAI checks nothing and indexes past its last channel; ours refuses it in
words.
