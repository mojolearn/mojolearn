# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ARRAY OF A CALL IN THE WORD THE CALL COMPUTES IN (lane w1471a, 2027-01-02; `StepperGiven` of optimize/ivp_lent.mojo and the
Fourier transforms' own copy of it before): the one body of every function with a `dtype` whose schema lends its arrays as the
caller holds them, because the word is known to the entry and not to the core's admission.

WHAT A FLOAT32 CALL OF A FLOAT64 OR INTEGER ARRAY GETS is what the core's admission gives (core/function_call.mojo `_admit_view`),
by the same casts (core/admitted_input.mojo), one a call and not two: a float64 rounded, a value beyond float32's range refused in
the admission's words, a whole number through float64 (core/classical_cast.mojo). Inside a caller-held resident scope the copy is
the scope's (core/resident_kept.mojo `resident_conversion`), so a repeated call on the same array converts nothing.

CARE: once an array a call; an array already in the word pays three compares. Outside every scope a converted one pays one
named-slot probe and one atomic load. No state of its own: the scopes' table is a process-wide slot by its name, which a second
library that compiles this file shares. Unsafe memory operations: the typed views of the addresses a call lends."""
from max.gpu.host import DeviceBuffer
from core.admitted_input import ADMITTED_ALL_FINITE, admitted_cast_f32_words, admitted_cast_f64, admitted_f64_overflow_refuse
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.host_finite_scan import host_all_finite_f64
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_C128, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.resident_kept import resident_conversion, resident_conversion_made
from core.session_context import sequence_ctx

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
#: of `words_up`: operand 0 is lent, in the other width
comptime _OTHER_WIDTH = 1 | (1 << LENT_RECAST)


struct NumbersInWord[W: DType](Movable):
    """An array of the call in the word W (float32, or float64 as its 64 bits): itself where it holds that, else a copy made once
    where it lies, the host's over its workers, the device's by one launch. `address`: what the run reads; the value owns a copy of
    the call's own, so it is named again after the run."""

    var address: Int
    var home: List[Scalar[Self.W]]
    var there: List[DeviceBuffer[Self.W]]

    def __init__(out self, address: Int, count: Int, dtype_word: Int, cols: Int = 1) raises:
        """`count` real numbers, two for each of a complex array. `dtype_word`: the array's in the request, its MEMBER dtype with the
        device bit (an array on the device is float32, float64 or a complex one: the schemas lend no other). `cols`: the numbers
        of one entry of its first axis, which a refusal counts its column by."""
        comptime WIDE = Self.W == DType.uint64
        self.address = address
        self.home = List[Scalar[Self.W]]()
        self.there = List[DeviceBuffer[Self.W]]()
        var dtype = dtype_word & ~DEVICE_ARRAY_BIT
        var whole = dtype == MEMBER_I32 or dtype == MEMBER_I64
        var doubles = dtype == MEMBER_F64 or dtype == MEMBER_C128
        if address == 0 or count < 1 or (doubles == WIDE and not whole):
            return
        if on_device(dtype_word):
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
            else:
                self.there.append(words_up[Self.W](sequence_ctx(), address, count, _OTHER_WIDTH, 0))
                self.address = Int(self.there[0].unsafe_ptr())
            return
        var item = 8 if doubles or dtype == MEMBER_I64 else 4
        var kind = CAST_KIND_SIGNED if whole else CAST_KIND_FLOAT
        var target = MEMBER_F64 if WIDE else MEMBER_F32
        var kept = resident_conversion(address, count * item, dtype | (target << 8), count, 1, max(count * (8 if WIDE else 4), 8))
        var dst = kept.address
        if dst == 0:
            self.home = List[Scalar[Self.W]](unsafe_uninit_length=count)
            dst = Int(self.home.unsafe_ptr())
        self.address = dst
        if kept.found:  # the scope's copy holds these words already
            return
        var finite = True
        comptime if WIDE:
            admitted_cast_f64(address, item, item, count, 1, item, kind, _F64P(unsafe_from_address=dst))
            if kept.address != 0:  # (a kept copy records a real verdict: another function may ask it of the same one)
                finite = host_all_finite_f64(_F64P(unsafe_from_address=dst), count)
        else:
            var status = admitted_cast_f32_words(address, item, item, count, 1, item, kind, _F32P(unsafe_from_address=dst))
            if status >= 0:  # a value beyond float32's range: the cast once more by the array's own rows, for its column
                admitted_f64_overflow_refuse(
                    admitted_cast_f32_words(address, cols * item, item, count // cols, cols, item, kind, _F32P(unsafe_from_address=dst)))
            finite = status == ADMITTED_ALL_FINITE
        resident_conversion_made(kept, finite)
