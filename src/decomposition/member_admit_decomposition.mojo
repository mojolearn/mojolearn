# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branches of
core/member_host_surface.mojo's admission and fitted-shape reading for PLS, Decomposition, XDecomp, Manifold, Cholesky
and Tsne (the XDecomp kit's empty-X words, PLS / XDecomp's value part and the ignored y's checks, PCA's whiten and
solver, Cholesky's fitted n, Tsne's sample floor after FIT_XY, the families' fitted shape), moved here unchanged
(core/member_admit_linear.mojo's note). Family code (the decomposition unit's). Once per public call or shape read."""
from core.member_abi import MemberMatrix, MemberPlan, MEMBER_OP_FIT
from core.member_families import (
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE,
)
from x_decomp.decomp_families_host_admit import (
    pls_host_admit, decomposition_host_admit, xdecomp_host_admit, tsne_host_after_fit_xy, cholesky_host_admit,
    manifold_ignored_y,
    decomp_families_host_shape, XDECOMP_HOST_KIND_DL, XDECOMP_HOST_KIND_ENVELOPE, XDECOMP_HOST_KIND_ALS,
)
from core.seam_words import seam_word
from core.seam_ids_b import (
    SEAM_ADMIT_SHAPE, SEAM_ADMIT_VALUE, SEAM_ADMIT_SETTINGS, SEAM_ADMIT_AFTER_XY, SEAM_HOST_SHAPE,
)

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]
comptime _WP = MutPointer[List[Float64], MutUntrackedOrigin]


def _xdecomp_kit(kind: Int) -> Bool:
    """The XDecomp kinds whose door admits X through the typed kit (its own empty words: kinds 9-14 and 20)."""
    return (kind >= XDECOMP_HOST_KIND_DL and kind <= XDECOMP_HOST_KIND_ENVELOPE) or kind == XDECOMP_HOST_KIND_ALS


def decomposition_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """`member_host_admit_shape`: the XDecomp kit kinds' own empty words. True: the family's rule ran (any other
    kind: the caller's generic empty-X test)."""
    if family == MEMBER_FAMILY_XDECOMP and _xdecomp_kit(kind):
        xdecomp_host_admit(kind, operation, x, est)
        return True
    return False


def decomposition_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix,
                              y: MemberMatrix, weights: MemberMatrix, classes: Int, est: String,
                              x_deferred: Bool) raises:
    """`member_host_admit`: PLS, XDecomp, Tsne."""
    if family == MEMBER_FAMILY_PLS:
        pls_host_admit(operation, x, y, est)
        return
    if family == MEMBER_FAMILY_XDECOMP:
        if not _xdecomp_kit(kind):
            xdecomp_host_admit(kind, operation, x, est)
        # Isomap / LLE / MDS / ClassicalMDS: the ignored y's checks right after X (old-python-core r2 F14)
        manifold_ignored_y(kind, family, operation, x.rows, y, est)
        return
    # Tsne (42): the ignored y's checks right after X (old-python-core r2 F14, the old pack's order); its sample floor
    # is made after the FIT_XY stage (`member_host_admit_after_xy`, afam1-e2 A12)
    if family == MEMBER_FAMILY_TSNE:
        manifold_ignored_y(kind, family, operation, x.rows, y, est)
        return


def decomposition_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                                 settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """`member_host_admit_settings`: Decomposition's PCA whiten (NEW word 5) and solver (word 4); Cholesky's solve
    against the fitted n. (`mode`, the route's, is the seam's: no family here reads it.)"""
    if family == MEMBER_FAMILY_DECOMPOSITION:
        var whiten = len(settings) > 5 and settings[5] != 0.0
        var solver = Int(settings[4]) if len(settings) > 4 else 0
        decomposition_host_admit(kind, operation, x, whiten, solver, est)
        return
    if family == MEMBER_FAMILY_CHOLESKY:
        cholesky_host_admit(operation, x, fitted_n)
        return


def decomposition_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix,
                                 y: MemberMatrix, est: String, settings: List[Float64]) raises:
    """`member_host_admit_after_xy`: Tsne's sample floor (afam1-e2 A12: Python admits X, resolves the route, THEN
    refuses fewer than 2 samples, before the fit_data parameters)."""
    if family == MEMBER_FAMILY_TSNE:
        if operation == MEMBER_OP_FIT:
            tsne_host_after_fit_xy(x)


def decomposition_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    """`member_host_shape`'s reading for PLS, Decomposition, XDecomp, Manifold, Cholesky, Tsne
    (`decomp_families_host_shape`: features, outputs, classes; `kind`, the schema kind, lays their scalars out)."""
    return decomp_families_host_shape(plan, state, kind)


def member_admit_decomposition_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The decomposition unit's answer to the front's admission and shape seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_SHAPE:
        var ran = decomposition_admit_shape(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 2))[] = 1 if ran else 0
        return True
    if seam == SEAM_ADMIT_VALUE:
        decomposition_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            seam_word(pp, np, 4), _MMP(unsafe_from_address=seam_word(aa, na, 0))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 1))[], _MMP(unsafe_from_address=seam_word(aa, na, 2))[],
            seam_word(pp, np, 5), _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    if seam == SEAM_ADMIT_SETTINGS:
        decomposition_admit_settings(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _SP(unsafe_from_address=seam_word(aa, na, 1))[],
            _WP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 4) != 0, seam_word(pp, np, 5),
            seam_word(pp, np, 6))
        return True
    if seam == SEAM_ADMIT_AFTER_XY:
        decomposition_admit_after_xy(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3),
            seam_word(pp, np, 4), _MMP(unsafe_from_address=seam_word(aa, na, 0))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 1))[], _SP(unsafe_from_address=seam_word(aa, na, 2))[],
            _WP(unsafe_from_address=seam_word(aa, na, 3))[])
        return True
    if seam == SEAM_HOST_SHAPE:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))[] = (
            decomposition_host_shape(plan[], seam_word(pp, np, 1), seam_word(pp, np, 2)))
        return True
    return False
