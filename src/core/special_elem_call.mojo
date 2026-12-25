# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF THE ELEMENTWISE SPECIAL FUNCTIONS AFTER ITS ADMISSION, and the sizes both runs of it share (out of
core/special_elem_entry.mojo unchanged, lane w860, 2026-12-25): read by that entry, which makes the call and runs the kernels
of their own, and by core/special_group_run.mojo, which runs the families' (in a split library another unit's:
core/seam_special_groups.mojo). Words only: no launch, no state."""
from core.d64_words import D64, D64_ZERO
from core.fn_entry_kit import FN_F64
from core.special_elem_eval import SX_C128, SX_OPERANDS
from core.special_tails_eval import TAILS_PLAN_WORDS, TD_F32, TP_COUNT, TP_DTYPE, TP_OPS, TP_OP_WORDS

#: a grouped kernel's places for a result: one after the other in one device buffer, an address each on the host
comptime SPECIAL_PLACES = 4

#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime SPECIAL_HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime SPECIAL_WORK_PER_ELEMENT = 256
comptime SPECIAL_TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime SPECIAL_MAX_BLOCKS = 65535


struct SpecialCall(Movable):
    """One call after admission: the public code, the kernel, the plan's words, the operands' addresses by slot, the
    result's shape, dtype and element count, and multigammaln's (d - 1) / 2."""
    var op: Int
    var kernel: Int
    var plan: List[UInt64]
    var addresses: List[Int]
    var shape: List[Int]
    var dtype: Int
    var count: Int
    var bound: Float64
    #: the sum of a Gauss rule's weights
    var mass: D64
    #: the units a grouped kernel runs, where they are not the elements (a stacked one's: core/special_elem_wide.mojo); 0: they
    #: are
    var units: Int
    #: the entries an element has in each of a grouped kernel's four places for a result (0: none there)
    var widths: List[Int]
    #: the lent word (core/lent_operand.mojo): which operands lie on the device; 0 none
    var lent: Int

    def __init__(out self, op: Int, kernel: Int):
        self.lent = 0
        self.op = op
        self.bound = 0.0
        self.mass = D64_ZERO
        self.units = 0
        self.widths = List[Int](length=SPECIAL_PLACES, fill=0)
        self.kernel = kernel
        self.plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
        self.addresses = List[Int](length=SX_OPERANDS, fill=0)
        self.shape = List[Int]()
        self.dtype = FN_F64
        self.count = 1


def special_operand_bytes(call: SpecialCall, slot: Int) -> Int:
    """The lent bytes of the operand in `slot` (0 when it is a constant)."""
    if call.addresses[slot] == 0:
        return 0
    var at = TP_OPS + slot * TP_OP_WORDS
    var kind = Int(call.plan[at + TP_DTYPE])
    return Int(call.plan[at + TP_COUNT]) * (4 if kind == TD_F32 else (16 if kind == SX_C128 else 8))
