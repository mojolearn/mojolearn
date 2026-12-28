# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random forest's optional parameter slots, read and refused once a fit: one body for the device's request
(ensemble/mojolearn_rf_run.mojo) and the CPU column's (ensemble/mojolearn_rf_host_run.mojo; lane w1078, 2026-12-28). No
device import, no state."""
from ensemble.best_first import max_leaf_nodes_refusal
from ensemble.forest_fit_request import ForestFitArgs

comptime N_RF_FIT_PARAMS = 16
"""`params` for both fit entry points, in this exact order -- the wrapper
names the same order in the same words:

     0  n_rows
     1  n_cols
     2  n_classes             (classifier only; MUST be 0 for the regressor)
     3  n_trees
     4  max_depth
     5  max_leaves            (-1 = unlimited, cuML's own sentinel)
     6  max_features_fraction (float in (0, 1]; the WRAPPER resolves
                               'sqrt'/'log2'/counts to a fraction, exactly
                               as cuML's python layer does)
     7  max_n_bins
     8  min_samples_leaf
     9  min_samples_split
    10  min_impurity_decrease (float)
    11  bootstrap             (0/1)
    12  max_samples           (float; ignored and reset to 1.0 by the implementation
                               when bootstrap is 0, `randomforest.cuh:304`)
    13  seed
    14  n_streams             (cuML's python default is 4; DEVIATION 117)
    15  max_batch_size        (cuML default 4096)
    16  min_weight_fraction_leaf  OPTIONAL (float in [0, 0.5]; scikit-
                               learn's; a 16-slot call is 0). Read by
                               `rf_classifier_fit*` (session included)
                               and `rf_regressor_fit*`; see
                               `rf_min_weight_fraction` below.
    17  max_leaf_nodes        OPTIONAL (int; scikit-learn's, -1 for None;
                               an 18-slot call carries slot 16 beside it).
                               Best-first growth: `rf_max_leaf_nodes`.

The split criterion is NOT a slot: it crosses as its own integer argument
(`criterion`, the `CRITERION` enumerator value from `decisiontree.mojo`)
so the two fit entry points can gate it by LABEL TYPE before the engine
sees it -- see DEVIATION 407 at `_check_criterion` of
ensemble/mojolearn_rf_run.mojo.
"""


def rf_params_len_ok(params: ForestFitArgs) raises -> Bool:
    """16 slots, 17 with `min_weight_fraction_leaf`, or 18 with `max_leaf_nodes` beside it."""
    var n = len(params)
    return n >= N_RF_FIT_PARAMS and n <= N_RF_FIT_PARAMS + 2


def rf_max_leaf_nodes(params: ForestFitArgs) raises -> Int:
    """Slot 17, scikit-learn's `max_leaf_nodes` (-1 for None): best-first growth to at most that many leaves
    (`DecisionTreeParams.max_leaf_nodes`); -1 for a call of 16 or 17 slots. Refused below 2 in scikit-learn's
    words. Read once per fit."""
    if len(params) <= N_RF_FIT_PARAMS + 1:
        return -1
    var v = params.i(N_RF_FIT_PARAMS + 1)
    if v != -1 and v < 2:
        raise Error(max_leaf_nodes_refusal(v))
    return v


def rf_min_weight_fraction(params: ForestFitArgs) raises -> Float64:
    """Slot 16, scikit-learn's `min_weight_fraction_leaf` (lane
    sk-kernels): 0 for a 16-slot call; refused outside [0, 0.5] in
    scikit-learn's words (its `_parameter_constraints`)."""
    if len(params) <= N_RF_FIT_PARAMS:
        return 0.0
    var f = params.f(N_RF_FIT_PARAMS)
    if not (f >= 0.0 and f <= 0.5):
        raise Error(
            "The 'min_weight_fraction_leaf' parameter must be a float in the"
            " range [0.0, 0.5]. Got " + String(f) + " instead."
        )
    return f
