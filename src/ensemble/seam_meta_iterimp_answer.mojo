# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META UNIT'S ANSWER to the IterativeImputer owner's two seams (ensemble/seam_meta_iterimp.mojo's split form; ids
core/seam_ids_u3.mojo). A module of its own, imported only by the meta unit root (capi/split/unit_meta.mojo): it reads
the split request (core/split_unit.mojo), which the single library does not build, so it cannot sit in
ensemble/ensemble_member.mojo (the single library compiles that member). Once per IterativeImputer construction
(606) / per fit of a supplied estimator (607)."""
from core.split_unit import split_int
from core.seam_ids_u3 import SEAM_META_ENSEMBLE_ENTRY, SEAM_META_ITERIMP_ADOPT
from core.seam_ids_u3 import SEAM_META_ITERIMP_WRAPPED  # lane w35-core
from core.abi.abi_core import MemberPlan
from ensemble.ensemble_member import ensemble_member_v2, meta_iterimp_adopt
from ensemble.ensemble_member import meta_plan_wrapped  # lane w35-core
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo (rule b)


def meta_iterimp_seam_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is 606, 607 or 608 and was answered: 606 writes the code address of `ensemble_member_v2` into
    the caller's Int; 607 lends the caller's List[IterImpHeldStep] (moved out, as the single form does) to `state`; 608
    (lane w35-core, once per IterativeImputer NEW) assigns the imputer's own entry's one plan and foreign state."""
    if seam == SEAM_META_ENSEMBLE_ENTRY:
        var entry = ensemble_member_v2
        var code = Pointer(to=entry).unsafe_bitcast[Int]()[]
        _ = entry
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = code
        return True
    if seam == SEAM_META_ITERIMP_ADOPT:
        var held = MutPointer[List[IterImpHeldStep], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var taken = List[IterImpHeldStep]()
        swap(taken, held[])
        meta_iterimp_adopt(split_int(pp, np, 1), taken^, split_int(pp, np, 2))
        return True
    if seam == SEAM_META_ITERIMP_WRAPPED:
        # lane w35-core: the IterativeImputer's own entry's one plan into the caller's MemberPlan, its foreign state H
        # into the caller's Int
        var foreign = 0
        var plan = meta_plan_wrapped(split_int(pp, np, 1), foreign)
        MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = plan^
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = foreign
        return True
    return False
