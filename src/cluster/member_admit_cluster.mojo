# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S HOST ADMISSION (lane split-seams-b, 2026-12-08): the branch of core/member_host_surface.mojo's
admission for MiniBatchKMeans and the XCluster family (finite X), moved here unchanged (core/member_admit_linear.mojo's
note). The other clustering families' branches stood here too until each got the module of the unit that holds it (lane
w1083: cluster/member_admit_neighbors.mojo, hdbscan/member_admit_density.mojo, spectral/member_admit_spectral.mojo).
Family code (the cluster unit's). Once per public call."""
from core.member_abi import MemberMatrix, MEMBER_F32
from core.member_families import MEMBER_FAMILY_XCLUSTER
from x_cluster.xcluster_admit import xcluster_check_finite
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_ADMIT_VALUE

comptime _MMP = MutPointer[MemberMatrix, MutUntrackedOrigin]
comptime _SP = MutPointer[String, MutUntrackedOrigin]


def cluster_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """`member_host_admit` for XCluster."""
    if family == MEMBER_FAMILY_XCLUSTER:
        if x.dense_host(MEMBER_F32):
            # `x_deferred`: MiniBatchKMeans' device scan (`member_host_x_deferred`), the door's `tested`
            xcluster_check_finite("X", x.data, x.rows * x.cols, x_deferred)


def member_admit_cluster_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The cluster unit's answer to the front's admission seams (core/seam_ids_b.mojo's layouts)."""
    if seam == SEAM_ADMIT_VALUE:
        cluster_admit_value(seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3), seam_word(pp, np, 4),
            _MMP(unsafe_from_address=seam_word(aa, na, 0))[], _MMP(unsafe_from_address=seam_word(aa, na, 1))[],
            _MMP(unsafe_from_address=seam_word(aa, na, 2))[], seam_word(pp, np, 5),
            _SP(unsafe_from_address=seam_word(aa, na, 3))[], seam_word(pp, np, 6) != 0)
        return True
    return False
