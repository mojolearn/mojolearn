# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""STUDENTIZED_RANGE BY A BLOCK'S THREADS (lane w810; out of core/special_tails_eval.mojo and core/special_tails_device.mojo unchanged,
lane w1434, 2027-01-01): the one law whose tail is an integral of integrals. Its element with the outer nodes formed by a team
(`range_element`), the kernel, one element a block (`k_range_team`), and `BlockRange`, what the tail table's last range hands
core/special_tails_device.mojo (core/dist_method_loop.mojo `RangeTeam`). The units of the other two ranges import nothing of this
file, so an edit of the integral laws does not rebuild them. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from core.contin_laws_integral import LineTeam
from core.d64_words import (
    D64, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dexp, dgt, disnan, dlog, dlt, dmul, dsub,
)
from core.dist_method_loop import RangeTeam
from core.law_codes import (
    ST_CDF, ST_ISF, ST_LOGCDF, ST_LOGPDF, ST_LOGSF, ST_PPF, ST_SF, ST_STUDENTIZED_RANGE,
)
from core.law_last import LastLaws, range_log_tail, range_logpdf, range_quantile, range_tail
from core.tails_ops import ST_AFFINE, ST_RVS, TF_METHODS, family_method
from core.tails_plan import TP_C0, TP_C1, TP_SEED, _operand, put_word
from core.uniform_midpoint import _uniform_midpoint
from core.words_up import TailsP


def range_element[METHOD: Int, Team: LineTeam](plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                                               mut team: Team) -> D64:
    """Element i of method METHOD of studentized_range, its integrals' nodes formed by `team` (lane w810): what
    core/special_tails_eval.mojo `dist_method_element` answers for this law, the same words (core/law_table.mojo `dist_eval_of`'s
    cases, in its order)."""
    var k = _operand(plan, 1, i, o1)
    var df = _operand(plan, 2, i, o2)
    var loc = _operand(plan, 3, i, o3)
    var scale = _operand(plan, 4, i, o4)
    comptime if METHOD == ST_RVS:
        return dadd(loc, dmul(scale, range_quantile[False](_uniform_midpoint(plan[unsafe_offset=TP_SEED], i), k, df, team)))
    else:
        var x = _operand(plan, 0, i, o0)
        comptime if METHOD == ST_AFFINE:
            x = dadd(plan[unsafe_offset=TP_C0], dmul(plan[unsafe_offset=TP_C1], x))
        if (disnan(x) or disnan(loc) or disnan(scale) or not dgt(scale, D64_ZERO)
                or not LastLaws.ok[ST_STUDENTIZED_RANGE](k, df, D64_ZERO, D64_ZERO)):
            return D64_NAN
        comptime if METHOD == ST_PPF or METHOD == ST_ISF or METHOD == ST_AFFINE:
            comptime UPPER = METHOD == ST_ISF
            if dlt(x, D64_ZERO) or dgt(x, D64_ONE):
                return D64_NAN
            var v: D64
            if deq(x, D64_ONE if UPPER else D64_ZERO):
                v = D64_ZERO
            elif deq(x, D64_ZERO if UPPER else D64_ONE):
                v = D64_INF
            else:
                v = range_quantile[UPPER](x, k, df, team)
            return dadd(loc, dmul(scale, v))
        else:
            var z = ddiv(dsub(x, loc), scale)
            if disnan(z):
                return D64_NAN
            comptime if METHOD == ST_CDF or METHOD == ST_SF:
                return range_tail[METHOD == ST_SF](z, k, df, team)
            elif METHOD == ST_LOGCDF or METHOD == ST_LOGSF:
                return range_log_tail[METHOD == ST_LOGSF](z, k, df, team)
            else:
                var lp = D64_NEG_INF
                if not dlt(z, D64_ZERO) and not deq(z, D64_INF):
                    lp = range_logpdf(z, k, df, team)
                lp = dsub(lp, dlog(scale))
                comptime if METHOD == ST_LOGPDF:
                    return lp
                else:
                    if deq(lp, D64_NEG_INF):
                        return D64_ZERO
                    return D64_INF if deq(lp, D64_INF) else dexp(lp)


#: the threads of a block that share one element's integral, about the nodes on one side of its peak
comptime _TEAM = 32
#: studentized_range's elements up to which each has a block of its own. A tail's integral is some ten nodes that wait on each
#: other (the search of its peak) and some sixty that do not, thirty a side, each node an integral itself: a thread alone takes
#: about seventy node times an element, a team about thirteen, at 32 threads for 1. So a team answers sooner while the device
#: has threads to spare, and a thread an element does more work a second when it is full. Up to here a team's threads, 32
#: times 2048, are what the devices hold at once.
comptime _TEAM_ELEMENTS = 2048


struct BlockTeam(LineTeam):
    """The _TEAM threads of a block, the nodes' values in their shared memory. Every thread takes the same branches (they compare the
    same words), so all of them reach every `meet`."""
    comptime WIDTH = _TEAM
    var own: Int
    var values: Pointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED]

    def __init__(out self, own: Int, values: Pointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED]):
        self.own = own
        self.values = values

    @always_inline
    def holds(self, j: Int) -> Bool:
        return j == self.own

    @always_inline
    def put(mut self, j: Int, value: D64):
        self.values[unsafe_offset=j] = value

    @always_inline
    def value_at(self, j: Int) -> D64:
        return self.values[unsafe_offset=j]

    @always_inline
    def meet(self):
        barrier()


def k_range_team[FAMILY: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, dst: TailsP, n: Int64,
                              method: Int64):
    """One element of studentized_range per block, grid-stride: `range_element` by the block's threads together, its first thread
    writing the word."""
    var team = BlockTeam(Int(thread_idx.x), stack_allocation[_TEAM, UInt64, address_space=AddressSpace.SHARED]())
    var i = Int(block_idx.x)
    comptime for k in range(TF_METHODS):
        comptime M = family_method(ST_STUDENTIZED_RANGE, FAMILY, k)
        comptime if M >= 0:
            if Int(method) == M:
                while i < Int(n):
                    var r = range_element[M](plan, i, o0, o1, o2, o3, o4, team)
                    if team.own == 0:
                        put_word(plan, i, r, dst)
                    i += Int(grid_dim.x)


struct BlockRange(RangeTeam):
    """The last range's: one launch of `k_range_team` for up to _TEAM_ELEMENTS elements."""
    comptime ELEMENTS = _TEAM_ELEMENTS

    @staticmethod
    def launch[FAMILY: Int](ctx: DeviceContext, plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP,
                            dst: TailsP, n: Int, method: Int) raises:
        ctx.enqueue_function[k_range_team[FAMILY]](
            plan, o0, o1, o2, o3, o4, dst, Int64(n), Int64(method), grid_dim=n, block_dim=_TEAM,
        )
