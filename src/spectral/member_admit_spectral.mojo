# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECTRAL UNIT'S HOST ADMISSION (split unchanged out of cluster/member_admit_cluster.mojo by lane w1083,
2026-12-28: core/member_admit_linear.mojo's note): a precomputed affinity is a square matrix. Family code (the spectral
unit's). Once per public call."""
from core.member_abi import MemberMatrix, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM
from core.member_families import MEMBER_FAMILY_SPECTRAL
from spectral.spectral_admit import spectral_check_matrix_square
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_SETTINGS

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


def spectral_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                            settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """`member_host_admit_settings`: Spectral's precomputed affinity (a square matrix)."""
    if family == MEMBER_FAMILY_SPECTRAL:
        if precomputed and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
            spectral_check_matrix_square(x.rows, x.cols)


def member_admit_spectral_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The spectral unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SETTINGS:
        spectral_admit_settings(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[],
            _WP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 4) != 0, seam_word(pp, np, 5),
            seam_word(pp, np, 6))
        return True
    return False
