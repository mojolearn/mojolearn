# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S CALL INTO THE META PLAN STORE FOR A FOREIGN NESTED META (lane meta-rest, wave 6; the form of
core/seam_nn_optim.mojo): core/member_meta_archive.mojo (the clone, pickle, model file and load of a meta-estimator)
asks which nested meta-estimators of a META plan the other Mojolearn library made, and which C state of that library
holds each one's settings (ensemble/ensemble_member.mojo `meta_plan_foreign`, the pairs lane meta-cross keeps on the
plan store entry). In the single library the direct call, inlined. A split build stages
capi/split/front/core/seam_meta_foreign.mojo over this file: the same name, the call made through the meta unit's entry
(core/split_unit.mojo SPLIT_OP_SEAM, id core/seam_ids_foreign.mojo SEAM_META_PLAN_FOREIGN), so the front compiles no
META member.

Its own module (not core/seam_meta.mojo): that module's two forms belong to another lane, and the archive is its one
caller. Called once per META node of a clone, save or pickle (`_save_named`, `_save_member`); a plan of any other family
answers at once with no lock (`meta_admit_handle`'s family compare): nothing on a fit, call or row path.
"""
from core.abi.abi_core import MemberPlan
from core.meta_words import meta_admit_handle
from ensemble.ensemble_member import meta_plan_foreign


@always_inline
def seam_meta_plan_foreign(plan: MemberPlan) raises -> List[Int]:
    """The pairs (nested index u, the other library's C state H) of the META plan store entry `plan` names (lane
    meta-cross: H is that library's unfitted copy of nested meta-estimator u, owned by the entry); empty for a plan of
    another family, an IterativeImputer plan that names no entry, or an entry holding none. An IterativeImputer's own
    entry (core/meta_iterimp_words.mojo II_OWNER_STORE) holds at most the pair (0, H) of its estimator: the imputer's
    `estimator` value is nested index 0. Once per META node of a save."""
    var handle = meta_admit_handle(plan)
    if handle == 0:
        return List[Int]()
    return meta_plan_foreign(handle)
