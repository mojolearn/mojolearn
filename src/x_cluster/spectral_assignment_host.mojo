# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The existing host Spectral assignment entry, without Python envelopes."""
from x_cluster.spectral_assignment_api import SpectralAssignmentBackend
from x_cluster.entries import spectral_assign_entry
from x_cluster.host.host_ops import HostOps
from x_cluster.out import ClusterOut


struct SpectralAssignmentHost(SpectralAssignmentBackend):
    @staticmethod
    def execute(source: Int, count: Int, ints: List[Int], labels_there: Int) raises -> ClusterOut:
        if source < 0 or labels_there < 0:
            raise Error("Spectral assignment native ABI: the host image has no slots")
        var ops = HostOps()
        var out = spectral_assign_entry(ops, source, count, ints, 0)
        _ = ops^
        return out^
