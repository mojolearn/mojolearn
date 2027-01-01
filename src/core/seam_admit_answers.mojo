# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A UNIT'S ANSWER TO THE FRONT'S ADMISSION SEAMS, ONE BODY A SEAM (audit w1083a, 2026-12-28): the request's addresses
and words read (core/seam_ids_b.mojo's layouts) and the unit's own admission called with them. The modules
`<family>/member_admit_*.mojo` each carried these reads as a copy of their own. Each now names its functions and compares
the seam itself (tools/ops/check_split_seams.py reads the comparison there). Inlined, and generic over the function, so
the call is the direct one it was. Once per public call."""
from core.abi.abi_core import MemberMatrix
from core.seam_words import seam_word

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


@always_inline
def seam_admit_shape_with[
    F: def(Int, Int, Int, MemberMatrix, String) raises -> Bool
](ref admit: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ADMIT_SHAPE: addresses [x, est, the caller's Int: 1 when the family's rule ran] | ints [seam, family, kind,
    operation]."""
    var ran = admit(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
        _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0


@always_inline
def seam_admit_value_with[
    F: def(Int, Int, Int, Int, MemberMatrix, MemberMatrix, MemberMatrix, Int, String, Bool) raises -> None
](ref admit: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ADMIT_VALUE: addresses [x, y, weights, est] | ints [seam, family, kind, kind mask, operation, classes,
    x deferred]."""
    admit(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
        _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
        _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
        _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)


@always_inline
def seam_admit_settings_with[
    F: def(Int, Int, Int, MemberMatrix, String, List[Float64], Bool, Int, Int) raises -> None
](ref admit: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ADMIT_SETTINGS: addresses [x, est, settings] | ints [seam, family, kind, operation, precomputed, mode, fitted
    n]."""
    admit(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
        _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[],
        _WP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 4) != 0, seam_word(pp, np, 5),
        seam_word(pp, np, 6))


@always_inline
def seam_admit_after_xy_with[
    F: def(Int, Int, Int, Int, MemberMatrix, MemberMatrix, String, List[Float64]) raises -> None
](ref admit: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ADMIT_AFTER_XY: addresses [x, y, est, settings] | ints [seam, family, kind, kind mask, operation]."""
    admit(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
        _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
        _SP(unsafe_from_address=seam_word(aa, na, 2))[], _WP(unsafe_from_address=seam_word(aa, na, 3))[])


@always_inline
def seam_admit_weights_with[
    F: def(Int, Int, MemberMatrix, Int) raises -> None
](ref admit: F, aa: Int, na: Int, pp: Int, np: Int) raises:
    """SEAM_ADMIT_WEIGHTS: addresses [weights] | ints [seam, family, kind, rows]."""
    admit(seam_word(pp, np, 1), seam_word(pp, np, 2),
        _MMP(unsafe_from_address=seam_word(aa, na, 0))[], seam_word(pp, np, 3))
