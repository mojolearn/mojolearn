# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE PREPROCESSING AND SECOND-FAMILY KINDS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same
units in the same ranges): the op words P2M_BASE .. (x_prep/py2mojo.mojo) and F2_BASE .. (x_prep/fam2.mojo, x_prep/gram_blocked.mojo
and x_prep/cpu2_prep.mojo). Unit stagemap of a split library compiles this file, beside the second half of the base family."""
from core.host_stage_ranges import HOST_STAGE_CUT_CELLS, HOST_STAGE_CUT_MAP
from x_prep.blocked import XB
from x_prep.common import FP, IP, p
from x_prep.cpu2_prep import C2_FIRST
from x_prep.fam2 import F2_BASE, F2_N, run_f2_unit
from x_prep.host.stage_run import (
    HostStageUnits, W_ELEM, W_FN32, W_FN64, host_stage_put, host_stage_run, host_stage_table_at, log2_up,
)
from x_prep.py2mojo import P2M_BASE, P2M_N, run_p2m_unit


@always_inline
def _p2m_work[KIND: Int](q: IP) -> Int:
    """The scalar operations of one unit of kind KIND of x_prep/py2mojo.mojo (x_prep/host/stage_run.mojo THE WORK), by the lengths
    of its words."""
    comptime if KIND == 0 or KIND == 3:
        return W_ELEM * p(q, 3) + 2 * p(q, 2)  # a chunk of CH rows, K counts
    elif KIND == 6 or KIND == 8:
        return W_ELEM * p(q, 3)
    elif KIND == 1 or KIND == 7:
        return W_ELEM * p(q, 1)  # the chunks' counts of a class or column
    elif KIND == 2:
        return W_ELEM * p(q, 1)
    elif KIND == 5:
        return 2 * W_ELEM
    elif KIND == 10:
        return W_ELEM * p(q, 2)
    elif KIND == 11:
        return 2 * W_FN32
    elif KIND == 12:
        return 2 * W_ELEM * p(q, 1)
    elif KIND == 13:
        return 2 * W_FN64 * p(q, 2)  # a binary64 softmax over K classes
    else:  # 4 rgather, 9 transpose: one word moved
        return W_ELEM


@always_inline
def _f2_work[KIND: Int](q: IP) -> Int:
    """`_p2m_work`'s twin for x_prep/fam2.mojo; from C2_FIRST on, x_prep/cpu2_prep.mojo's by their order there."""
    comptime if KIND == 0:
        return W_ELEM * min(XB, p(q, 1))
    elif KIND == 1 or KIND == 8 or KIND == 10:
        return W_ELEM * (1 + p(q, 1))
    elif KIND == 2:
        return W_ELEM * (min(XB, p(q, 1)) + log2_up(p(q, 4)))  # the block's search, then the row's
    elif KIND == 3 or KIND == C2_FIRST + 1:
        return 4 * W_FN32  # a keyed permutation's six rounds
    elif KIND == 4:
        return 2 * W_ELEM * p(q, 1) * (1 + p(q, 3))
    elif KIND == 6:
        return W_ELEM * p(q, 5)
    elif KIND == 9:
        return 2 * W_ELEM * p(q, 8) + W_ELEM * p(q, 4)
    elif KIND == 11:
        return 2 * W_ELEM
    elif KIND == C2_FIRST + 2:
        return W_ELEM * (1 + p(q, 3))
    elif KIND == C2_FIRST + 4:
        return W_ELEM * (1 + p(q, 5)) + 4 * W_FN32
    elif KIND == C2_FIRST + 5:
        return W_ELEM * p(q, 3)
    elif KIND == C2_FIRST + 28:
        return W_ELEM * p(q, 2)
    elif KIND == C2_FIRST + 8:
        return 2 * W_ELEM * p(q, 2)
    elif KIND == C2_FIRST + 9 or KIND == C2_FIRST + 12 or KIND == C2_FIRST + 17 or KIND == C2_FIRST + 29:
        return W_ELEM * (1 + p(q, 1))
    elif KIND == C2_FIRST + 14:
        return W_ELEM * (1 + p(q, 2))
    elif KIND == C2_FIRST + 18:
        return 2 * W_ELEM * (p(q, 1) + p(q, 3))
    elif KIND == C2_FIRST + 19:
        return 4 * W_ELEM * p(q, 1)
    elif KIND == C2_FIRST + 3 or KIND == C2_FIRST + 6 or KIND == C2_FIRST + 20:
        return W_ELEM * p(q, 1)  # (one unit)
    elif KIND == C2_FIRST + 10 or KIND == C2_FIRST + 21 or KIND == C2_FIRST + 22:
        return 2 * W_FN32
    elif KIND == C2_FIRST + 25 or KIND == C2_FIRST + 26:
        return 10 * W_ELEM  # five fitted words a column
    else:
        # one element op: 5 clamp0, and of cpu2_prep's the bin code, the frequency mask, the ordered key, the threshold, the
        # ranks, the missing counts, the NaN rows, the zero counts and the 64-bit sum; and the empty id 7
        return W_ELEM


struct _PrepUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        comptime if Self.OP < F2_BASE:
            run_p2m_unit[Self.OP](t, f, q)
        else:
            run_f2_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP < F2_BASE:
            return _p2m_work[Self.OP - P2M_BASE](q)
        else:
            return _f2_work[Self.OP - F2_BASE](q)


def prep_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_PrepUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def prep_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a kind of these families."""
    return (op >= P2M_BASE and op < P2M_BASE + P2M_N) or (op >= F2_BASE and op < F2_BASE + F2_N)


def prep_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagemap, once
    per process: core/split_host_stages.mojo)."""
    comptime assert P2M_BASE >= HOST_STAGE_CUT_MAP and P2M_BASE + P2M_N <= F2_BASE and F2_BASE + F2_N <= HOST_STAGE_CUT_CELLS, (
        "x_prep: the P2M and F2 kinds left the range of unit stagemap: move HOST_STAGE_CUT_CELLS of core/host_stage_ranges.mojo")
    var at = host_stage_table_at(table, words)
    comptime for op in range(P2M_BASE, F2_BASE + F2_N):
        comptime if prep_stage_served(op):
            host_stage_put(at, op, prep_host_stage[op])
