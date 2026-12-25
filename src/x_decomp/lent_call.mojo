# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE CALL OF THE LINEAR ALGEBRA GIVEN AN ARRAY WHERE IT LIES (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T2): what the linalg entry (gemm/linalg_fn_entry.mojo) and the decomposition entry (x_decomp/fn_entry.mojo) hold
for a call one of whose arrays has the schema's "device_read" and lies on the device.

  lent_inputs   which of the call's first two arrays lie there: DEVICE_ARRAY_BIT of their dtype words
  LentCall      the family's context lent to the session (XD_DEV_LEND) for the call, and the RESULT's fields made in device
                memory (core/device_fields.mojo). `finite` tests an array where it lies, `make` a float32 field, `give` the
                fields into the RESULT's list and the context back; a call that raises gives both back on its way out

CARE: a call given host arrays pays the two bit tests of `lent_inputs` and one test of their answer, and no table call. The
CPU library has no lent array: its answer is a constant. No state."""
from core.device_fields import DeviceFields
from core.device_write import on_device
from core.entry_table import EntryRef, entry_ref_call
from core.host_finite_scan import host_all_finite_f32_strided
from core.member_abi import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_shaped
from x_decomp.descriptor_schema import XD_DEV_LEND, XD_DEV_LENT_FILL, XD_DEV_LENT_FINITE


@always_inline
def lent_inputs(first: Int, second: Int, first_address: Int, second_address: Int) -> Int:
    """Bit 0: the array whose dtype word is `first` lies on the device; bit 1: `second`'s. An array of no element has no
    address and is never read."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    return (1 if on_device(first) and first_address != 0 else 0) | (2 if on_device(second) and second_address != 0 else 0)


struct LentCall(Movable):
    var table: EntryRef
    #: `lent_inputs`; 0: a call given host arrays, for which this value does nothing
    var there: Int
    var lent: Bool
    var made: DeviceFields

    def __init__(out self, table: EntryRef, there: Int) raises:
        self.table = table
        self.there = there
        self.lent = False
        self.made = DeviceFields(there != 0)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if there != 0:
                self.lent = entry_ref_call(table, XD_DEV_LEND, List[Int](), [1], List[Float64]()) != 0

    @always_inline
    def lies(self, which: Int) -> Bool:
        """Input `which` lies on the device."""
        return (self.there >> which) & 1 != 0

    def finite(self, which: Int, address: Int, count: Int) raises -> Bool:
        """Whether the count float32 words of input `which` are finite, tested where they lie (true for none)."""
        if count == 0:
            return True
        if self.lies(which):
            return entry_ref_call(self.table, XD_DEV_LENT_FINITE, List[Int](), [address, count], List[Float64]()) == 0
        return host_all_finite_f32_strided(address, count * 4, 4, 1, count)

    def make(mut self, mut fields: List[ResultArray], var name: String, shape: List[Int]) raises -> Int:
        """The float32 field `name` in device memory: its address. An empty one is a host field (address 0)."""
        var count = 1
        for axis in range(len(shape)):  # small-loop(the field's axes: at most 8)
            count *= shape[axis]
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if count > 0:
                return self.made.make(name^, MEMBER_F32, shape, 4 * count, len(fields))
        fields.append(result_shaped(name^, MEMBER_F32, shape, List[UInt8](length=8, fill=UInt8(0))))
        return 0

    def fill(self, address: Int, count: Int, value: Float32) raises:
        """`value` in count words of a made field."""
        _ = entry_ref_call(self.table, XD_DEV_LENT_FILL, List[Int](), [address, count], [Float64(value)])

    def give(mut self, mut fields: List[ResultArray]) raises:
        """The end of the call: the made fields moved into `fields`, each at its place, and the context back."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.made.give_into(fields)
            self._back()

    def _back(mut self) raises:
        if self.lent:
            self.lent = False
            _ = entry_ref_call(self.table, XD_DEV_LEND, List[Int](), [0], List[Float64]())

    def __deinit__(deinit self):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.lent:
                try:
                    _ = entry_ref_call(self.table, XD_DEV_LEND, List[Int](), [0], List[Float64]())
                except:
                    pass
