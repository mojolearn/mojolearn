# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL METHODS PROVIDER TABLE OF THIS COLUMN, HANDED OUT (lane w7-core, 2026-12-12). The route rows that put the
kernel methods provider into a state's DeviceRoute name it here once: KernelRidge's row (kernel_methods/
member_route_rows_fam2b.mojo, its `entry`) and KernelPCA's (cluster/member_route_rows_fam2d.mojo, its `fourth`: the
pre-image map of fit_inverse_transform=True is KernelRidge's fit and predict run on the transformed rows, so it reuses
the provider's kernel matrix and solve instead of a second copy of either). In the single library this is the table
itself, inlined (@always_inline: the value the rows took from the import before, no call added).

SPLIT BUILD (lane w8-core): tools/ops/capi_units.json stages capi/split/front/kernel_methods/seam_km.mojo over this
file: the same name, asking the kernel unit for the table's address through core/split_unit.mojo SPLIT_OP_SEAM (id
core/seam_ids_map.mojo SEAM_KERNEL_KM_ENTRY, answered by kernel_methods/seam_km_answer.mojo), kept per section for
the process, so the cluster unit compiles no copy of the provider.

COST (Care): called once per route (a state's construction), never per call, row or iteration.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from kernel_methods.descriptor_host import km_host_v1
from kernel_methods.native_descriptor_dispatch import km_native_v1


@always_inline
def seam_km_table() raises -> NativeDescriptorCall:
    """The kernel methods provider table of this column (km_host_v1 / km_native_v1). Once per route."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var call: NativeDescriptorCall = km_host_v1
        return call
    else:
        var call: NativeDescriptorCall = km_native_v1
        return call
