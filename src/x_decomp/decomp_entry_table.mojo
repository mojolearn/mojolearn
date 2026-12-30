# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One x_decomp operation through the entry a route holds: x_decomp/descriptor_device.mojo `x_decomp_device_v1` or
x_decomp/descriptor_host.mojo `x_decomp_host_v1` (operations and layouts in x_decomp/descriptor_schema.mojo), named by
the family's route rows."""
from core.entry_table import EntryRef, entry_ref_call


def decomp_table_call(entry: EntryRef, operation: Int, addresses: List[Int], ints: List[Int],
                      floats: List[Float64]) raises -> Int:
    """One x_decomp operation (an `XD_*` code) through the resolved entry:
    one indirect call. The caller keeps every addressed buffer alive until the
    call returns."""
    return entry_ref_call(entry, operation, addresses, ints, floats)
