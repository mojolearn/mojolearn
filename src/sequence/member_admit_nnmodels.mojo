# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NNMODELS UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of core/member_host_surface.mojo
for Mlp, Sequence and Cnn (X's rank and emptiness in `_buffer.as_f32_c`'s words, a rank-3 X by ABI 8's step count) and
the fitted shape of fam2g's five families, moved here unchanged (core/member_admit_linear.mojo's note). Family code (the
nnmodels unit's). Once per public call or shape read."""
from core.member_abi import MemberMatrix, MemberPlan
from core.member_families import MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN
from sequence.member_host_shape_fam2g import fam2g_host_shape
from sequence.xseq_steps import xseq_run_as_f32_check  # lane split-build round 2: moved there unchanged (model-free)
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_SHAPE, SEAM_HOST_SHAPE

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]


def nnmodels_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: the neural families' `xseq_run_as_f32_check`. True: the family's rule ran."""
    if family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN:
        var shape: List[Int] = [x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0]
        if x.steps > 0 and x.cols > 0 and x.cols % x.steps == 0:
            # a rank-3 X (ABI 8's step count, lane PASS2-WIRE): the door's (n, T, F) shape in its words
            shape = [x.rows if x.rows > 0 else 0, x.steps, x.cols // x.steps]
        xseq_run_as_f32_check(shape, 0, "X")
        return True
    return False


def nnmodels_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    """`member_host_shape` for Mlp, Sequence, Cnn, Forecast, ForecastSeq (lane fam2-g's reading)."""
    return fam2g_host_shape(plan, state)


def member_admit_nnmodels_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnmodels unit's answer to the front's admission and shape seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SHAPE:
        var ran = nnmodels_admit_shape(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0
        return True
    if seam == SEAM_HOST_SHAPE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))[] = (
            nnmodels_host_shape(plan[], seam_word(pp, np, 1), seam_word(pp, np, 2)))
        return True
    return False
