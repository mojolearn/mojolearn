# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROB UNIT'S ANSWER TO THE FRONT'S SCHEMA-FINISH SEAMS (lane untangle-front, 2026-12-09; asked by
capi/split/unit_prob.mojo `_answer`): the split form of core/seam_schema_finish.mojo sends the Gaussian-process kernel
and estimator finishes here (core/seam_ids_front.mojo layouts: addresses [words], ints [seam, kind]); each is answered
with the direct call the single form makes. Once per construction / set_params of such an estimator or kernel."""
from core.split_unit import split_int
from core.seam_ids_front import SEAM_FINISH_GP_KERNEL, SEAM_FINISH_GP
from gaussian_process.gp_schema import gp_kernel_schema_finish, gp_schema_finish

comptime _WordsAt = MutPointer[List[Float64], MutUntrackedOrigin]


def front_seam_prob_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is one of this unit's schema finishes (answered); False otherwise."""
    if seam == SEAM_FINISH_GP_KERNEL:
        gp_kernel_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    if seam == SEAM_FINISH_GP:
        gp_schema_finish(split_int(pp, np, 1), _WordsAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    return False
