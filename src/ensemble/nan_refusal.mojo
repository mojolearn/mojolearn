# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The RandomForest builders' NaN refusal, one string for the GPU bindings
(`ensemble/device_layout.mojo`'s device scan) and the CPU-only install
(`ensemble/host/rf_oracle.mojo`'s host scan). No code: importing it pulls
neither host threads nor device code into the importer."""

comptime RF_NAN_REFUSAL = (
    "X contains NaN, and this fit takes no missing values (a survival forest, criterion='absolute_error' on a"
    " random-threshold tree, or a fit route with no missing-value form). The random forests, the extra-trees"
    " estimators and the decision trees take NaN as a missing value with their other criteria; otherwise impute the"
    " missing values before the fit"
)
"""The NaN refusal of the tree fits that have no missing-value form (lane w1101: the binned builder takes a NaN,
ensemble/missing_side.mojo; lane w1101b: the random-threshold builder too, extratrees/impl/decisiontree/
batched_levelalgo/missing_draw.mojo; the random-threshold layout's absolute-error grower and the survival forest
refuse one in these words), host and GPU bindings alike. The forest member matches "this fit takes no missing
values"."""

comptime RF_NONFINITE_REFUSAL = (
    "X contains NaN or infinity; the forest has no missing-value arm"
)
"""The forest data session's refusal (NaN or infinity), host and GPU
bindings alike: the text of ensemble/device_finite.mojo
FOREST_NONFINITE_REFUSAL and of the public doors' TREES_NONFINITE
(bindings/trees_public_inputs_door.mojo), which the doors match on."""
