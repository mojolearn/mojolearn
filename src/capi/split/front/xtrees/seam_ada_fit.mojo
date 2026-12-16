# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""xtrees/seam_ada_fit.mojo IN A SPLIT BUILD (lane untangle3, 2026-12-09; staged over it by tools/ops/capi_split.py,
overlay "xtrees/seam_ada_fit.mojo", for the front and every unit): the same name, one call of the trees unit
(capi/split/unit_trees.mojo answers SEAM_META_ADA_FIT with the direct call `result[] = ada_fit_run(plan[])`) with the
caller's AdaFitPlan and AdaFitResult BY ADDRESS. Once per AdaBoost fit (the single form's note); the rounds loop runs in
the unit. Imports no trees module: the caller holds both values and names them again after the call."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_TREES
from core.seam_ids_u3 import SEAM_META_ADA_FIT


def seam_ada_fit_run(plan_at: Int, result_at: Int) raises:
    var addresses: List[Int] = [plan_at, result_at]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_TREES, SEAM_META_ADA_FIT, addresses, ints^)
