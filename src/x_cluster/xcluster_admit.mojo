# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_cluster member's X admission text in the core (lane fam1-d, 2026-12-06): MiniBatchKMeans, BisectingKMeans,
MeanShift, OPTICS and AffinityPropagation refuse a non-finite X (and explicit starting centers or seeds) BY NAME in
words that lived only in the Python adapter (bindings/cluster_fit_public_native_unpack.mojo:83 `_f32`: "mojolearn: "
+ name + " contains NaN or infinity"), here byte for byte so the C, R and Mojo callers of x_cluster/xcluster_member.mojo
are refused in the same words. The rows / counts / shapes checks of these fits already live in the core
(cluster/cluster_fit_door_run.mojo, mixture/mixture_door_run.mojo).

Cost: one parallel host scan per admitted array per fit (core/host_finite_scan.mojo `host_all_finite_f32`, row tasks
across the host's cores), the scan the door's admission makes; never per query. A member whose image tests X itself
(VARIANTS_CAP_DEVSCAN, bindings/member_xcluster_public_door.mojo:625) is not scanned again: the caller passes
`tested`.

THE PYTHON ADAPTER KEEPS ITS COPY FOR NOW (fam1-common.md: nothing under bindings/ changes in this pass): the Python
pass makes `_f32` raise `xcluster_nonfinite_text` and deletes its own string (one text)."""
from core.host_finite_scan import host_all_finite_f32


def xcluster_nonfinite_text(name: String) -> String:
    """The by-name refusal of a non-finite admitted array (`name`: "X", "init", "seeds")."""
    return "mojolearn: " + name + " contains NaN or infinity"


def xcluster_check_finite(name: String, address: Int, count: Int, tested: Bool) raises:
    """Refuse a NaN or an infinity in the `count` float32 words at `address`, unless `tested` (the member's image
    scans them on the device). Once per array per fit."""
    if tested or count <= 0:
        return
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count):
        raise Error(xcluster_nonfinite_text(name))
