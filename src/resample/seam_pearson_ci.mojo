# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BOOTSTRAP INTERVALS OF PEARSON'S r, ASKED OF THE RESAMPLERS (lane w816, 2026-12-24). pearsonr's confidence_interval
with a BootstrapMethod (x_prep/stats_measures_entry.mojo) lays its samples out as pairs and has them resampled by
resample/pearson_ci.mojo `pearson_bootstrap_intervals`, reached here ONCE PER CALL, so the statistics units compile no
resampling body.

In the single library the function here is that call. A split build stages capi/split/front/resample/seam_pearson_ci.mojo over
this file: the same name, one call of the meta unit (capi/split/unit_meta.mojo answers SEAM_PEARSON_CI), which holds the
resample table already. The two ends are the caller's host addresses, and so are the pairs, or a device address (`there`). Ids: core/seam_ids_u3.mojo."""
from core.msel_split_words import StBootstrap
from resample.pearson_ci import pearson_bootstrap_intervals


@always_inline
def seam_pearson_bootstrap_intervals(pairs: Int, low: Int, high: Int, level: Float64, d: Int, n: Int, how: StBootstrap,
                                     alternative: Int, there: Bool) raises -> Int:
    """`pearson_bootstrap_intervals` on the caller's words."""
    return pearson_bootstrap_intervals(pairs, low, high, level, d, n, how, alternative, there)
