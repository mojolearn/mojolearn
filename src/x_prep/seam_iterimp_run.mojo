# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META MEMBER'S ITERATIVEIMPUTER RUN, ASKED OF THE PREP STACK (lane seams, 2026-12-10; layer-ens-audit.md
'Owed': the rule-b edge ensemble/ensemble_member.mojo -> x_prep/meta_iterimp_run.mojo). The META member's ITERIMP kind
(ensemble/ensemble_member.mojo `_iterimp`) runs one FIT or TRANSFORM over the request box its caller, the
IterativeImputer owner (x_prep/meta_iterimp_owner.mojo), put in `MemberCall.params`; the box types and the run are the
prep stack's (x_prep/meta_iterimp_run.mojo). The member reaches them here: it hands the call's address (and, for a
TRANSFORM, its borrowed steps' address) and reads back the two box words it keeps (the GIL bits and whether an
estimator was supplied), so it names no box type.

In the single library the function below is the direct use, inlined (@always_inline): the same box reads and the same
`meta_iterimp_fit` / `meta_iterimp_transform` call as the member made, in the same order (the two words are written
before the run, as the member set `ii_gil` before it). A split build stages capi/split/front/x_prep/seam_iterimp_run.mojo
over this file: the same name, one call of the prep unit (SEAM_PREP_ITERIMP_RUN, core/seam_ids_w3.mojo), whose answer
(capi/split/unit_prep.mojo) is this single form's body.

COST (Care): once per IterativeImputer fit or transform of the META state (the RUN's rounds, features and rows run
inside it, as before); nothing per round, feature or row.
"""
from core.abi.abi_core import MemberCall, MEMBER_OP_FIT
from core.meta_iterimp_words import IterImpHeldStep
from x_prep.meta_iterimp_run import MetaIterImpFitBox, MetaIterImpApplyBox, meta_iterimp_fit, meta_iterimp_transform


@always_inline
def seam_meta_iterimp_run(operation: Int, call: Int, steps: Int, has_member: Bool, gil_at: Int,
                          member_at: Int) raises:
    """`operation` MEMBER_OP_FIT: the FIT box at the call's `params` (the caller checked `param_count`); its `gil` is
    written into the caller's Int at `gil_at` and its `has_member` (1 / 0) into the caller's Int at `member_at` first,
    then `meta_iterimp_fit`. Any other operation (MEMBER_OP_TRANSFORM, the caller's only other one):
    `meta_iterimp_transform` over the TRANSFORM box and the caller's List[IterImpHeldStep] at `steps` (read,
    borrowed), with `has_member`. (Audit seams: two word addresses, so the caller keeps them on its stack or in its
    slot; it allocated a two-word List per fit.)"""
    var c = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=call)
    if operation == MEMBER_OP_FIT:
        var box = MutPointer[MetaIterImpFitBox, MutUntrackedOrigin](unsafe_from_address=c[].params)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=gil_at)[] = box[].gil
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=member_at)[] = 1 if box[].has_member else 0
        meta_iterimp_fit(c, box)
        return
    var apply = MutPointer[MetaIterImpApplyBox, MutUntrackedOrigin](unsafe_from_address=c[].params)
    var held = MutPointer[List[IterImpHeldStep], MutUntrackedOrigin](unsafe_from_address=steps)
    meta_iterimp_transform(c, apply, held[], has_member)
