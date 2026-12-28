# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native descriptor over the unchanged x_cluster host numerical owner.
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_cluster.host.host_ops import HostOps
from hierarchy.cluster_descriptor_impl import (
    hierarchy_cluster_fit, hierarchy_cluster_nearest, hierarchy_cluster_distances,
)
from hierarchy.cluster_descriptor_schema import (
    HIERARCHY_CLUSTER_ABI, HIERARCHY_CLUSTER_MODE, HIERARCHY_CLUSTER_CAPABILITIES,
    HIERARCHY_CLUSTER_CAP_FIT, HIERARCHY_CLUSTER_CAP_DEVICE,
    HIERARCHY_CLUSTER_NEAREST, HIERARCHY_CLUSTER_DISTANCES,
    hierarchy_cluster_validate_call, hierarchy_cluster_validate_query,
)
from core.hostptr import read_f32, f32_ptr, i32_ptr
from std.memory import unsafe_memcpy
from core.shared_slot import SharedSlot


def hierarchy_cluster_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                                ff: Int, nf: Int, result: Int, context: Int,
                                sink: NativeDescriptorError) abi("C") -> Int:
    try:
        hierarchy_cluster_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var answer = 0
        if operation == HIERARCHY_CLUSTER_MODE:
            answer = GLOBAL_NUMERIC_MODE
        elif operation == HIERARCHY_CLUSTER_CAPABILITIES:
            answer = HIERARCHY_CLUSTER_CAP_FIT
        elif operation == HIERARCHY_CLUSTER_NEAREST or operation == HIERARCHY_CLUSTER_DISTANCES:
            # lane w735: the rows as the ops' first float slot (one copy of the caller's words, moved in)
            hierarchy_cluster_validate_query(a, p)
            if a[0] < 0:
                raise Error("hierarchy cluster provider: this image reads host X words (no fold X word)")
            var ops = HostOps()
            ops.f.append(read_f32(a[0], p[0] * p[2]))
            if operation == HIERARCHY_CLUSTER_NEAREST:
                var labels = hierarchy_cluster_nearest(ops, 0, a, p)
                unsafe_memcpy(dest=i32_ptr(a[3]), src=ops.i[labels].unsafe_ptr(), count=p[0])
            else:
                var dist = hierarchy_cluster_distances(ops, 0, a, p)
                unsafe_memcpy(dest=f32_ptr(a[2]), src=ops.f[dist].unsafe_ptr(), count=p[0] * p[1])
            _ = ops^
        else:
            # The same operations owner as x_cluster_call, including its
            # context, scratch ownership and synchronization on destruction.
            var ops = HostOps()
            hierarchy_cluster_fit(ops, a, p, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct HierarchyClusterHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(HIERARCHY_CLUSTER_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(hierarchy_cluster_host_v1)


# The extension image owns the table and name borrowed by PyCapsule.
comptime HIERARCHY_CLUSTER_HOST_API = SharedSlot[HierarchyClusterHostAPI, ("MojolearnHierarchyClusterHostAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnHierarchyClusterHostAPIFastV3")]
