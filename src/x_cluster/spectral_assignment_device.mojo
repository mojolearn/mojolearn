# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The existing device Spectral assignment entry, without Python envelopes."""
from x_cluster.spectral_assignment_api import SpectralAssignmentBackend
from x_cluster.device_ops import DeviceOps
from x_cluster.entries import spectral_assign_entry
from x_cluster.out import ClusterOut
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


struct SpectralAssignmentDevice(SpectralAssignmentBackend):
    @staticmethod
    def execute(source: Int, count: Int, ints: List[Int], labels_there: Int) raises -> ClusterOut:
        # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the assignment runs on
        # x_cluster/device_ops.mojo `x_cluster_ctx`, fixed at device 0; the generic entry
        # (x_cluster/spectral_assignment_api.mojo `spectral_assign_native_v1`) takes nothing.
        # (lane w1144) The embedding goes from the caller's words, or from a slot (a negative `source`), into the driver's
        # own buffer; it was copied into two host lists first.
        var hold = DeviceWorkHold(device_work_entry_root0())
        var ops = DeviceOps()
        var out = spectral_assign_entry(ops, source, count, ints, labels_there)
        _ = ops^
        hold.give()
        return out^
