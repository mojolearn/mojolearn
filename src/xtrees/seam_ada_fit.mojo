# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ADABOOST FIT'S ROUNDS, HANDED OUT (lane untangle3, 2026-12-09; untangle2-meta-AUDIT.md section I, O2). The META
member's AdaBoost kind (ensemble/ensemble_member.mojo `_fit_ada`) builds the typed plan (xtrees/trees_ada_plan.mojo) and
runs the boosting rounds whole: xtrees/trees_ada_fit_run.mojo `ada_fit_run`, which holds the per-round loop and drives
the forest image's session and the forest member's rounds.

In the single library the function here is that call, inlined (@always_inline: the same call the caller made; the two
addresses are the caller's own locals, nothing allocated or copied). A split build stages
capi/split/front/xtrees/seam_ada_fit.mojo over this file: the same name, one call of the trees unit
(capi/split/unit_trees.mojo answers SEAM_META_ADA_FIT with the direct call) with the caller's plan and result BY
ADDRESS, so the meta unit compiles none of the forest member's run; the rounds run in the trees unit.

COST (Care): once per AdaBoost fit. The rounds loop, every round's fit, predict and step run inside `ada_fit_run`;
nothing is crossed per round, per row or per member. Ids: core/seam_ids_u3.mojo.
"""
from core.seam_ids_u3 import SEAM_META_ADA_FIT
from xtrees.trees_ada_plan import AdaFitPlan, AdaFitResult
from xtrees.trees_ada_fit_run import ada_fit_into


@always_inline
def seam_ada_fit_run(plan_at: Int, result_at: Int) raises:
    """`ada_fit_into(plan_at[], result_at[])`: the caller's AdaFitPlan at `plan_at` (rescaled in place, as the run
    does), its new AdaFitResult at `result_at` (written by the run; when it refuses, the rounds' warnings are in it). The
    caller names both again after the call."""
    var plan = MutPointer[AdaFitPlan, MutUntrackedOrigin](unsafe_from_address=plan_at)
    var result = MutPointer[AdaFitResult, MutUntrackedOrigin](unsafe_from_address=result_at)
    ada_fit_into(plan[], result[])
