# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The RandomForest builders' NaN refusal, one string for the GPU bindings
(`ensemble/device_layout.mojo`'s device scan) and the CPU-only install
(`ensemble/host/rf_oracle.mojo`'s host scan). No code: importing it pulls
neither host threads nor device code into the importer."""

comptime RF_NAN_REFUSAL = (
    "X contains NaN, and this fit takes no missing values (criterion='absolute_error', several outputs, a survival"
    " forest, or a fit route with no missing-value form). RandomForestClassifier, RandomForestRegressor,"
    " DecisionTreeClassifier and DecisionTreeRegressor (splitter='best', one output, any criterion but"
    " 'absolute_error') take NaN as a missing value; otherwise impute the missing values before the fit"
)
"""The NaN refusal of the tree fits that have no missing-value form (lane w1101: the binned builder takes a NaN,
ensemble/missing_side.mojo; the absolute-error growers, the survival forest and the multi-output regressor's entry
refuse one in these words), host and GPU bindings alike."""

comptime RF_NONFINITE_REFUSAL = (
    "X contains NaN or infinity; the forest has no missing-value arm"
)
"""The forest data session's refusal (NaN or infinity), host and GPU
bindings alike: the text of ensemble/device_finite.mojo
FOREST_NONFINITE_REFUSAL and of the public doors' TREES_NONFINITE
(bindings/trees_public_inputs_door.mojo), which the doors match on."""
