# SPDX-License-Identifier: Apache-2.0
"""Typed export checks and the leaf copy, moved word for word from
bindings/forest_export_binding.mojo (re-exported there under the same names)."""
from std.memory import unsafe_memcpy


def validate_forest_export_counts(trees: Int, nodes: Int, outputs: Int) raises:
    if trees < 1 or trees >= 2147483647 or nodes < trees or outputs < 1:
        raise Error("invalid fitted forest export counts")
    if nodes > 2147483647 // outputs:
        raise Error("fitted forest export exceeds Int32 indexing bounds")


def validate_forest_export_destinations(offsets: Int, columns: Int,
    thresholds: Int, left: Int, leaves: Int) raises:
    # ABI output arrays all have four-byte scalar storage. Sizes must be
    # checked against the registry before any pointer is written.
    var addresses: List[Int] = [offsets, columns, thresholds, left, leaves]
    for address in addresses:
        if address <= 0 or address % 4 != 0:
            raise Error("invalid fitted forest export destination pointer")


def forest_export_counts_address(dst: List[Int]) raises -> Int:
    """XF_EXPORT_INTO's optional sixth destination (each node's training row count, int32 per node), 0 when the
    caller gave none (every caller before the node counts were kept). Once per export."""
    if len(dst) < 6 or dst[5] == 0:
        return 0
    if dst[5] < 0 or dst[5] % 4 != 0:
        raise Error("invalid fitted forest export destination pointer")
    return dst[5]


def copy_forest_export_leaves(values: List[Float32], address: Int,
                              offset: Int) raises:
    """One contiguous tree leaf-vector copy; no Float64/Python scalar detour."""
    if address <= 0 or address % 4 != 0 or offset < 0:
        raise Error("invalid fitted forest leaf export pointer or offset")
    var destination = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    if len(values):
        unsafe_memcpy(dest=destination + offset, src=values.unsafe_ptr(), count=len(values))
