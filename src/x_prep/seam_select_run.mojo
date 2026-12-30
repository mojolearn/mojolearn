# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META MEMBER'S RFE FIT, ASKED OF THE PREP STACK (lane seams, 2026-12-10; layer-ens-audit.md 'Owed': "the RFE fit
run behind a prep seam, once per RFE fit"; the rule-b edge ensemble/ensemble_member.mojo -> x_prep/prep_select_run.mojo).
The META member's RFE kind (ensemble/ensemble_member.mojo `_fit_rfe`) builds an `RfeFitPlan` (x_prep/rfe_fit_words.mojo,
a prep leaf) and runs RFE.fit's one body, x_prep/prep_select_run.mojo `rfe_fit_run` (the elimination rounds and the
final fit), here.

In the single library the function below is the direct call, inlined (@always_inline: the same call on the caller's
plan, its result moved into the caller's value). A split build stages capi/split/front/x_prep/seam_select_run.mojo
over this file: the same name, one call of the prep unit (SEAM_PREP_RFE_FIT, core/seam_ids_w3.mojo) with the plan's
and the result's addresses, so the meta image compiles no RFE RUN.

COST (Care): once per RFE fit (its rounds, member fits and programs run inside the call, as before); nothing per round
or row is added.
"""
from x_prep.rfe_fit_words import RfeFitPlan, RfeFitResult
from x_prep.prep_select_run import rfe_fit_into


@always_inline
def seam_rfe_fit_run(plan: Int, result: Int) raises:
    """x_prep/prep_select_run.mojo `rfe_fit_into` on the caller's RfeFitPlan at `plan` and new RfeFitResult at `result`
    (when it refuses, the rounds' warnings are in it)."""
    var request = MutPointer[RfeFitPlan, MutUntrackedOrigin](unsafe_from_address=plan)
    var fitted = MutPointer[RfeFitResult, MutUntrackedOrigin](unsafe_from_address=result)
    rfe_fit_into(request[], fitted[])
