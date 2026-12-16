# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The existing device Spectral assignment entry, without Python envelopes."""
from x_cluster.spectral_assignment_api import SpectralAssignmentBackend
from x_cluster.device_execution import cluster_device_execute
from x_cluster.entries import ENTRY_SPECTRAL_ASSIGN
from x_cluster.out import ClusterOut
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


struct SpectralAssignmentDevice(SpectralAssignmentBackend):
    @staticmethod
    def execute(source: Int, count: Int, ints: List[Int], floats: List[Float64]) raises -> ClusterOut:
        # THE DEVICE-WORK LOCK (lane pin-rest, core/device_work_lock.mojo DEVICE_WORK_ROOT0): the assignment runs on
        # x_cluster/device_ops.mojo `x_cluster_ctx`, fixed at device 0; the generic entry
        # (x_cluster/spectral_assignment_api.mojo `spectral_assign_native_v1`) takes nothing.
        var hold = DeviceWorkHold(device_work_entry_root0())
        var out = cluster_device_execute(ENTRY_SPECTRAL_ASSIGN, source, count, 0, 0, ints, floats)
        hold.give()
        return out^
