# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT THE DISTRIBUTIONS' SUMMARIES CHECK BY VALUE BEFORE A RUN, ONE BODY FOR A HOST ARRAY AND FOR ONE THAT LIES ON THE DEVICE (lane
w1279, 2026-12-31): interval's confidence, moment's order, rvs' scale and shape parameters (core/stats_dist_entry.mojo). A rule is a
few integer tests of a binary64 word, so the host's pass over a host array and the device's launch over a lent one refuse the same
values.

`RuleRuns` is the device's side: a launch an array, one word an array read back, one wait for all of them. No element of a lent array
comes to the host. A call over host arrays reaches none of it, and a CPU library compiles no launch.

No state: a second binary compiling this file holds nothing."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer
from core.cast_in import f32_to_f64_bits
from core.d64_words import D64, D64_ZERO, deq, dfloor, dge, dgt, dle, dlt, dneg, dw
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.words_up import TailsP

#: the rules: what breaks each
comptime CHECK_CONFIDENCE = 0  # outside [0, 1] (NaN passes, as SciPy's comparison lets it)
comptime CHECK_SHAPE = 1       # not positive, not finite or NaN
comptime CHECK_DF = 2          # not positive or NaN (Student's t takes an infinite df)
comptime CHECK_SCALE = 3       # negative or NaN
comptime CHECK_FINITE = 4      # not finite or NaN (a shape of any sign)
comptime CHECK_COUNTED = 5     # negative, not finite or NaN (a noncentrality, vonmises' kappa)
comptime CHECK_UNIT = 6        # outside [0, 1] or NaN (triang's c)
comptime CHECK_NUMBER = 7      # NaN (truncnorm's a and b, whose order the law's own domain reads)
comptime CHECK_RULES = 8
#: moment's order, the one rule with three answers (`order_fault`)
comptime CHECK_ORDER = CHECK_RULES

#: the largest order of `moment` (the recurrence's length; float64 moments overflow long before)
comptime DIST_ORDER_MAX = 10000
#: 2^53 and DIST_ORDER_MAX as binary64 words
comptime _WHOLE_MAX = UInt64(0x4340000000000000)
comptime _ORDER_MAX = UInt64(0x40C3880000000000)

comptime _SIZE = UInt64(0x7FFFFFFFFFFFFFFF)
comptime _INFINITE = UInt64(0x7FF0000000000000)
comptime _ONE = UInt64(0x3FF0000000000000)

comptime _TPB = 256
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


@always_inline
def rule_broken[RULE: Int](w: D64) -> Bool:
    """The binary64 word w breaks RULE."""
    var size = w & _SIZE
    var below = size != w and size != UInt64(0)  # (the sign bit; -0 is 0)
    comptime if RULE == CHECK_CONFIDENCE:
        return size <= _INFINITE and (below or (size == w and w > _ONE))
    elif RULE == CHECK_SCALE:
        return below or size > _INFINITE
    elif RULE == CHECK_DF:
        return below or size == UInt64(0) or size > _INFINITE
    elif RULE == CHECK_FINITE:
        return size >= _INFINITE
    elif RULE == CHECK_COUNTED:
        return below or size >= _INFINITE
    elif RULE == CHECK_UNIT:
        return below or (size == w and w > _ONE)
    elif RULE == CHECK_NUMBER:
        return size > _INFINITE
    else:
        return below or size == UInt64(0) or size >= _INFINITE


@always_inline
def order_fault(w: D64) -> Int:
    """What is wrong with moment's order w: 0 nothing, 1 no whole number, 2 below 0, 3 above DIST_ORDER_MAX."""
    if not (dge(w, dneg(_WHOLE_MAX)) and dle(w, _WHOLE_MAX)) or not deq(dfloor(w), w):
        return 1
    if dlt(w, D64_ZERO):
        return 2
    return 3 if dgt(w, _ORDER_MAX) else 0


def k_rule[RULE: Int](src: TailsP, fault: MutPointer[Int32, MutAnyOrigin], n: Int64, single: Int64):
    """One number a thread, grid-stride, float32 (`single`) or float64: a fault stored where one breaks RULE. Every thread that stores
    stores the same number (an order is one number), so their order does not matter."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var w = f32_to_f64_bits(UInt64(src.unsafe_bitcast[UInt32]()[unsafe_offset=i])) if Int(single) != 0 else src[unsafe_offset=i]
        comptime if RULE == CHECK_ORDER:
            var found = order_fault(w)
            if found != 0:
                fault[unsafe_offset=0] = Int32(found)
        else:
            if rule_broken[RULE](w):
                fault[unsafe_offset=0] = Int32(1)
        i += stride


struct RuleRuns(Movable):
    """The rules of one call's lent arrays: `add` for each, then `faults`, the one wait."""
    var flags: List[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.flags = List[DeviceBuffer[DType.int32]]()

    def add(mut self, rule: Int, address: Int, count: Int, single: Bool) raises:
        """The launch of `rule` over the `count` numbers lent at device `address`, float32 (`single`) or float64."""
        if count <= 0:
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var ctx = sequence_ctx()
            var flag = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(flag, Int32(0))
            comptime for r in range(CHECK_ORDER + 1):
                if rule == r:
                    ctx.enqueue_function[k_rule[r]](
                        TailsP(unsafe_from_address=address), flag.unsafe_ptr(), Int64(count), Int64(1 if single else 0),
                        grid_dim=max(1, min(_MAX_BLOCKS, (count + _TPB - 1) // _TPB)), block_dim=_TPB,
                    )
            self.flags.append(flag^)

    def faults(mut self) raises -> List[Int]:
        """What each launch found, in the order of `add` (an array of no element makes none): 0 nothing. Waits once."""
        var found = List[Int]()
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if len(self.flags) > 0:
                var ctx = sequence_ctx()
                var home = List[Int32](length=len(self.flags), fill=Int32(0))
                for k in range(len(self.flags)):  # small-loop(the call's lent arrays that have a rule: at most five)
                    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr().unsafe_offset(k), src_buf=self.flags[k])
                ctx.synchronize()
                for k in range(len(home)):  # small-loop(the same)
                    found.append(Int(home[k]))
                self.flags.clear()  # (written by the launches and read by the copies: freed past the wait)
        return found^
