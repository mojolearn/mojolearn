# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANSWERS OF AN ESTIMATE GIVEN ITS SIGNAL ON THE DEVICE (lane w910, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T2): the Lomb-Scargle, multitaper, cross-spectral and covariance entries (signal/device/spectral_entry_device.mojo,
signal/device/cross_entry_device.mojo). Their outputs are buffers the call allocates before the entry runs; for a call
given an array on the device it allocates none and packs address 0 (core/function_call.mojo `_answered_there`), and the
entry answers a field of the output's name in the RESULT it mints:

  stay      an array the run's last launch writes: device memory of its own (core/device_lent.mojo `LentAnswers`), published
            by the run where a float word leaves it. Its bit is set in the word the runner reads (`there`).
  numbers   float64 numbers the host makes on every column (the kept frequencies, the tapers' weights): a host field.
  mint      the RESULT's handle, the entry's result word.

A buffer the caller gave for an output (a dst) is written as in any call. GPU libraries only. No state."""
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_F64, fn_item_bytes
from core.result_array import ResultArray, result_shaped
from core.result_store import result_mint


struct EstimateLent(Movable):
    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self):
        self.made = LentAnswers(True)
        self.fields = List[ResultArray]()

    def stay(mut self, address: Int, name: StaticString, dtype: Int, shape: List[Int], bit: Int,
             mut there: Int) raises -> Int:
        """Where the answer `name` is written: `address`, the buffer the call has for it, or a device field's own words, and
        then `bit` is set in `there`. An answer of no element is a host field with no word: address 0."""
        if address != 0:
            return address
        var count = 1
        for axis in range(len(shape)):  # small-loop(the answer's axes: at most 5)
            count *= shape[axis]
        if count == 0:
            self.fields.append(result_shaped(String(name), dtype, shape, List[UInt8](length=8, fill=UInt8(0))))
            return 0
        there |= bit
        return self.made.make(String(name), dtype, shape, count * fn_item_bytes(dtype), len(self.fields))

    def numbers(mut self, address: Int, name: StaticString, count: Int) -> Int:
        """Where `count` float64 numbers the host makes are written: `address`, or a host field `name`. The field's words keep
        their address while the list of fields grows."""
        if address != 0:
            return address
        var words = List[UInt8](length=max(8 * count, 8), fill=UInt8(0))
        var at = Int(words.unsafe_ptr())
        self.fields.append(result_shaped(String(name), FN_F64, [count], words^))
        return at

    def values(mut self, address: Int, name: StaticString, numbers: List[Float64]):
        """`numbers` with its values, for a list the entry has already."""
        var at = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.numbers(address, name, len(numbers)))
        for k in range(len(numbers)):  # small-loop(the kept frequencies, once per call)
            at[unsafe_offset=k] = numbers[k]

    def mint(mut self) raises -> Int:
        """The RESULT of the fields made, device and host; 0 when every output had a buffer."""
        self.made.give_into(self.fields)
        if len(self.fields) == 0:
            return 0
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        return result_mint(-1, fields^)
