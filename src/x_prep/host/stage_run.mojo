# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE STAGE'S UNITS ON THE HOST (out of x_prep/host/stages.mojo, lane w962, 2026-12-27): `host_stage_run[Units]` runs them on the
calling thread or as contiguous ranges across the pool (x_prep/host/program.mojo THE THREAD SPLIT), and a split library's units
put their stages' addresses into the runner's table. Imports no family: each file of x_prep/host/stages.mojo's list holds its
own families' `HostStageUnits`, so a unit's closure is the files it names.

THE WORK (lane perf-small-fixes 2026-11-06; every stage priced by lane w962). `HostStageUnits.work` gives the scalar element
operations ONE unit of the stage costs, in the unit of core/host_predict_threads.mojo HOST_MIN_TASK_WORK: a load, an arithmetic
step and a store on one element, about 1 ns on one thread. It is read once a stage, from the lengths among the stage's own words
(and, for the few stages whose lengths stand in the arena, from there: words written before the program began), before the split
and never in it. It is an estimate of cost, never a shape, and it moves no bit: every stage is a set of
independent units, each writing its own outputs (the device contract), so the task count decides which thread runs a unit and
nothing else. An estimate is taken high where a unit's length is bounded and not stated (a segment's rows by its sample's, a
search's turns by its limit): a high one splits a stage a little too early, a low one leaves cores idle on a large one."""
from std.atomic import Atomic, Ordering
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_stage_ranges import HOST_STAGE_WORDS, HostStageCall
from core.prep_stage_words import TAIL_WORD_LAST
from x_prep.common import FP, IP

#: THE WEIGHTS, in the unit above. One element op of a column (index arithmetic, two to four loads, a compare or two, one store);
comptime W_ELEM = 8
#: a float32 transcendental function (log, exp, the Yeo-Johnson and Box-Cox powers and their inverses);
comptime W_FN32 = 32
#: two bisections over a column's quantiles, at most 256 of them: 2 log2(256) steps of about four operations;
comptime W_BISECT = 64
#: one binary64 sum, product or comparison on 64-bit words (core/d64_words.mojo): 20 to 45 integer steps;
comptime W_D64 = 32
#: one binary64 division, root, exponential or logarithm: 200 to 400 steps, or one elementwise special function of a value;
comptime W_FN64 = 256
#: one tail, density or distribution function of a law at one value, between the normal law's (one rational form and an
#: exponential: about 2,000) and the incomplete beta's (core/tails_d64.mojo `_d_betacf`: some fifteen terms of six divisions and
#: twenty-seven sums and products, about 2,400 a term, and the front's logarithms: about 36,000);
comptime W_LAW = 8192
#: one quantile of a law: a start, then its distribution function some eight to thirty times
comptime W_QUANTILE = 16 * W_LAW


trait HostStageUnits:
    """The items of one stage: its units, or groups of them. total: the stage's units."""

    @staticmethod
    def unit(t: Int, total: Int, f: FP, q: IP): ...

    @staticmethod
    def work(total: Int, f: FP, q: IP) -> Int: ...


@always_inline
def log2_up(n: Int) -> Int:
    """The turns of a bisection over n values, at least 1 (host side, once a stage)."""
    var turns = 1
    while (1 << turns) < n:  # small-loop(the bits of a length)
        turns += 1
    return turns


@always_inline
def sort_work(n: Int) -> Int:
    """A sort of n words: about six operations a word and level (a compare, the moves, the indices)."""
    return 6 * n * log2_up(n)


@always_inline
def block_rows(n: Int, blocks: Int) -> Int:
    """The rows of one of `blocks` blocks of n rows."""
    return (n + blocks - 1) // blocks if blocks > 0 else n


@always_inline
def chunks_search_work(chunks: Int, length: Int) -> Int:
    """A bisection in each of `chunks` sorted chunks of `length` words."""
    return W_ELEM + 4 * chunks * log2_up(length)


@no_inline
def _units_range[Units: HostStageUnits](lo: Int, hi: Int, total: Int, f: FP, q: IP):
    """Items [lo, hi) in order: the one copy of a stage's body, entered once by the calling thread or once by each task. (An
    instance held two, the calling thread's loop and the tasks', each with the family's whole dispatch to fold away.)"""
    for t in range(lo, hi):
        Units.unit(t, total, f, q)


@always_inline
def host_stage_run[Units: HostStageUnits](items: Int, total: Int, f: FP, q: IP):
    """Items [0, items) of one stage of `total` units: on the calling thread when their work is one task's, else contiguous ranges
    across the pool."""
    var tasks = host_predict_task_count_work(items, items * Units.work(total, f, q))
    if tasks <= 1:
        _units_range[Units](0, items, total, f, q)
        return
    var chunk = host_predict_chunk(items, tasks)

    def body(c: Int) {imm f, imm q, imm chunk, imm items, imm total}:
        _units_range[Units](c * chunk, min((c + 1) * chunk, items), total, f, q)

    host_parallelize(body, tasks)


# ---------------------------------------------------------------- a split library's units


def host_stage_table_at(table: Int, words: Int) raises -> MutPointer[Int64, MutUntrackedOrigin]:
    """The runner's `words` Int64 words at `table`, one an op word (core/split_host_stages.mojo)."""
    comptime assert TAIL_WORD_LAST < HOST_STAGE_WORDS, (
        "x_prep: the stage table passed HOST_STAGE_WORDS of core/host_stage_ranges.mojo: raise it, and the slot's version with it"
        " (core/split_host_stages.mojo)")
    if words != HOST_STAGE_WORDS:
        raise Error("RuntimeError: mojolearn core: the host stage table has " + String(words) + " words, not "
                    + String(HOST_STAGE_WORDS))
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)


def host_stage_put(at: MutPointer[Int64, MutUntrackedOrigin], op: Int, stage: HostStageCall):
    """The code address of op word `op`'s stage into its place, a release store (core/split_unit.mojo `split_code_of`'s form)."""
    var held = stage
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    Atomic.store[ordering=Ordering.RELEASE](at.unsafe_offset(op), Int64(code))
