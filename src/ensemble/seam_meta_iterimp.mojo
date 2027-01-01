# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META MEMBER'S ITERATIVEIMPUTER KIND, HANDED TO ITS OWNER (lane untangle3, 2026-12-09; untangle-classical-AUDIT.md
F, O6: x_prep -> trees). The IterativeImputer owner of the prep stack (x_prep/meta_iterimp_owner.mojo) makes a
META_ITERIMP state of the META member at NEW (it names the member's entry) and, for a supplied estimator, lends that
state the held steps once per fit (`meta_iterimp_adopt`). It reaches both here instead of importing the META member.

In the single library each function here is the direct use, inlined (@always_inline: the same entry value; the same
call, the steps moved out of the caller's list into the callee as the caller's temporary was, nothing allocated). A split
build stages capi/split/front/ensemble/seam_meta_iterimp.mojo over this file: the same names, each one call of the meta
unit (capi/split/unit_meta.mojo answers 606-608), which compiles the META member.

COST (Care): once per IterativeImputer construction (the entry) and once per fit of a supplied estimator (the adopt);
nothing per row, per round or per feature. Ids: core/seam_ids_u3.mojo.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_u3 import SEAM_META_ENSEMBLE_ENTRY, SEAM_META_ITERIMP_ADOPT
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo
from core.abi.abi_core import MemberPlan  # lane w35-core: `seam_meta_iterimp_wrapped`
from ensemble.ensemble_member import ensemble_member_v2, meta_iterimp_adopt
from ensemble.ensemble_member import meta_plan_wrapped  # lane w35-core (id 608 in a split build)


@always_inline
def seam_ensemble_member_entry() raises -> NativeDescriptorCall:
    """ensemble/ensemble_member.mojo `ensemble_member_v2` (this library's compile of the META member)."""
    return ensemble_member_v2


@always_inline
def seam_meta_iterimp_adopt_at(state: Int, steps: Int, gil: Int) raises:
    """`meta_iterimp_adopt(state, steps^, gil)` with the caller's List[IterImpHeldStep] at `steps`, moved out (the
    caller's list is left empty)."""
    var held = MutPointer[List[IterImpHeldStep], MutUntrackedOrigin](unsafe_from_address=steps)
    var taken = List[IterImpHeldStep]()
    swap(taken, held[])
    meta_iterimp_adopt(state, taken^, gil)


@always_inline
def seam_meta_iterimp_wrapped(store: Int, mut foreign: Int) raises -> MemberPlan:
    """`meta_plan_wrapped(store, foreign)`: the IterativeImputer's own entry's one nested plan (lane w35-core;
    core/meta_iterimp_words.mojo II_OWNER_STORE), its foreign state H into `foreign` (0: none). Once per NEW."""
    return meta_plan_wrapped(store, foreign)
