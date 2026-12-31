# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""resample/seam_pearson_ci.mojo IN A SPLIT BUILD (lane w816, 2026-12-24; staged over it by tools/ops/capi_split.py, overlay
"resample/seam_pearson_ci.mojo", for the front and every unit): the same name, one call of the meta unit
(capi/split/unit_meta.mojo answers SEAM_PEARSON_CI with the direct call). Once per confidence_interval call with a
BootstrapMethod. The two ends are host addresses the caller holds past the call; the pairs lie there too, or on the device (`there`). Imports no resample module."""
from std.memory import bitcast
from core.msel_split_words import StBootstrap
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_META
from core.seam_ids_u3 import SEAM_PEARSON_CI


def seam_pearson_bootstrap_intervals(pairs: Int, low: Int, high: Int, level: Float64, d: Int, n: Int, how: StBootstrap,
                                     alternative: Int, there: Bool) raises -> Int:
    var addresses: List[Int] = [pairs, low, high]
    # the level goes as its bits, a word like the others (run r36: its address outlived the argument, and the unit read 0.0)
    var ints: List[Int] = [d, n, how.n_resamples, how.seed, how.method, alternative, how.batch, Int(bitcast[DType.int64](level)),
                           1 if there else 0]
    return split_unit_seam(SPLIT_UNIT_META, SEAM_PEARSON_CI, addresses, ints^)
