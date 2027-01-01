# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE MEASURES OF A SAMPLE'S SPREAD (lane w765b, 2026-12-23): SciPy 1.18's `scipy.stats.qmc` `scale`,
`discrepancy`, `update_discrepancy` and `geometric_discrepancy` on the table "mojolearn.stats.qmc.functions.v1", one
Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the summary statistics' table). The file
core/schema/functions/stats_qmc.json describes the public functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). Searched the schema and src/: qmc held the engines alone.
The spanning trees of the library (sparse.csgraph's, single linkage's, FlowSOM's) are float32 and live in other libraries'
units; the mean edge here is SciPy's float64 one, so Prim's step stands in this family's units (x_prep/stats_space.mojo),
on the sample itself and without its n x n matrix.

THE OPERATIONS: 0 scale, 1 discrepancy, 2 update_discrepancy, 3 geometric_discrepancy.
THE REQUEST (descriptor; every array float64, borrowed for the call):
  addresses (SJ_FN_ADDRESSES): 0 the sample, 1 l_bounds or x_new, 2 u_bounds
  ints (SJ_FN_INTS): 0 the sample's rank, 1 .. 8 its extents, 9 .. 17 the second array's, 18 .. 26 the third's, 27 reverse or
    iterative, 28 the method, 29 the metric, or discrepancy's workers, 30 .. 32 the arrays' dtype words (x_prep/stats_lent.mojo: an
    array on the device is read there and the answers stay there)
  floats (SJ_FN_FLOATS): 0 initial_disc
THE RESULT: a RESULT this entry mints, the field "result", and geometric_discrepancy's notice of points that coincide.

THE GPU PATH. One x_prep program a call on this library's x_prep transport, every loop over points in its units; the host
loops over a tree's steps (two stages each) and reads flags and answers.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import D64, D64_INF, D64_ZERO, deq, disnan, dv, dw
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, FN_F64, fn_array, fn_numbers
from core.device_lent import is_lent_word
from core.prep_stage_words import FI_BASE
from x_prep.stats_finish import FI_ORDERED, FI_OVER, FI_TAKE
from x_prep.stats_lent import StatsLent
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_ktests_entry import _fill
from x_prep.stats_measures_entry import (
    _copy_words, _first_array, _fsum_tree, _mint, _read_d, _second_array, _w32, _words, _Request,
)
from x_prep.stats_space import (
    SJ_BLOCK, SJ_CROSS, SJ_DISCREPANCY, SJ_FOLD, SJ_INSIDE, SJ_LEAST, SJ_LINE, SJ_NEAREST, SJ_RELAX, SJ_ROW, SJ_SCALE,
    SJ_STRETCH, SJ_TAKE, SJ_UPDATE, SJ_UPDATE_ROW, SJM_CORRELATION, SJM_COSINE, SJM_EUCLIDEAN, SJM_JENSENSHANNON,
    SJM_MAHALANOBIS, SJM_MINKOWSKI, SJM_SEUCLIDEAN, sj_class,
)
from x_prep.stats_summary_entry import _one_field
from x_prep.stats_vectors import SH_SQUARE
from x_prep.stats_vectors_entry import _factored

comptime SJ_FN_ABI = "mojolearn.stats.qmc.functions.v1"
comptime SJ_FN_OPERATION_COUNT = 4
comptime SJ_FN_OPERATIONS = "0 scale -;1 discrepancy -;2 update_discrepancy initial_disc;3 geometric_discrepancy -"
comptime SJ_FN_ADDRESSES = 3
comptime SJ_FN_INTS = 33
comptime SJ_FN_FLOATS = 1

comptime _Q_THIRD = 18
comptime _Q_FLAG = 27
comptime _Q_METHOD = 28
comptime _Q_METRIC = 29
#: the dtype words of the arrays at addresses 0 .. 2
comptime _Q_DTYPES = 30

comptime _BOUNDS_TEXT = "ValueError: Bounds are not consistent 'l_bounds' < 'u_bounds'"

#: the most blocks of rows a covariance is summed in (each holds a whole one)
comptime _CROSS_BLOCKS = 64


def _sample(a: FnIntPtr, q: FnIntPtr) raises -> FnArray:
    var xa = _first_array(a, q)
    if len(xa.dims) != 2:
        raise Error("ValueError: Sample is not a 2D array")
    if xa.count() == 0:
        raise Error("ValueError: zero-size array to reduction operation maximum which has no identity")
    return xa^


def _folded(mut prog: EncProgram, src: Int, n: Int, parts: Int) -> Int:
    """The sums of n records of `parts` binary64 words, by a tree of a shape only n decides."""
    var cur = src
    var c = n
    while c > 1:  # driver-loop: over the tree's levels (sizes only)
        var groups = (c + SJ_BLOCK - 1) // SJ_BLOCK
        var dst = prog.work(2 * parts * groups)
        prep_program_stage(prog.program, SJ_FOLD, groups, cur, c, parts, dst)
        cur = dst
        c = groups
    return cur


def _outside(mut prog: EncProgram, x: Int, count: Int) -> Int:
    """The host word that counts the coordinates outside [0, 1]."""
    var flags = prog.work(count)
    prep_program_stage(prog.program, SJ_INSIDE, count, x, flags)
    return _fsum_tree(prog, flags, count)


def _bounds(b: FnArray, d: Int) raises -> Int:
    """How many bounds there are: one, or one a column."""
    var n = b.count()
    if len(b.dims) > 1 or (n != 1 and n != d):
        raise Error("ValueError: 'l_bounds' and 'u_bounds' must be broadcastable and respect the sample dimension")
    return n


def _scale(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.qmc.scale."""
    var xa = _sample(a, q)
    var d = xa.dims[1]
    var la = _second_array(a, q)
    var ua = fn_array(a, q, 2, _Q_THIRD, -1)
    var lowers = _bounds(la, d)
    var uppers = _bounds(ua, d)
    var there = is_lent_word(la.address) or is_lent_word(ua.address)  # (bounds on the device: the program compares them)
    if not there:
        var lower = fn_numbers(la.address, lowers)
        var upper = fn_numbers(ua.address, uppers)
        for j in range(max(lowers, uppers)):  # driver-loop: over the bounds
            if not (lower[j if lowers > 1 else 0] < upper[j if uppers > 1 else 0]):
                raise Error(String(_BOUNDS_TEXT))
    var fields = _one_field(FN_F64)
    var count = xa.count()
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address, la.address, ua.address]
    var x = enc_input(prog, 2 * count, 0)
    var low = enc_input(prog, 2 * lowers, 1)
    var high = enc_input(prog, 2 * uppers, 2)
    var turned = -1
    if there:
        var pairs = max(lowers, uppers)
        var fl = prog.work(pairs)
        prep_program_stage(prog.program, FI_BASE + FI_ORDERED, pairs, low, 1 if lowers > 1 else 0, high, 1 if uppers > 1 else 0, fl)
        turned = _fsum_tree(prog, fl, pairs)
    var o = prog.alloc(2 * count)
    var flags = prog.work(count)
    prep_program_stage(prog.program, SJ_SCALE, count, x, d, low, lowers, high, uppers, q[unsafe_offset=_Q_FLAG], o, flags)
    var bad = _fsum_tree(prog, flags, count)
    lent.put(fields, 0, xa.dims, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if turned >= 0 and _w32(arena, turned) != 0.0:
        raise Error(String(_BOUNDS_TEXT))
    if _w32(arena, bad) != 0.0:
        raise Error("ValueError: Sample is out of bounds" if q[unsafe_offset=_Q_FLAG] != 0 else "ValueError: Sample is not in unit hypercube")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _discrepancy(mut lent: StatsLent, update: Bool,a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """scipy.stats.qmc.discrepancy and update_discrepancy."""
    var xa = _sample(a, q)
    var n = xa.dims[0]
    var d = xa.dims[1]
    var workers = q[unsafe_offset=_Q_METRIC]  # (discrepancy's: it has no metric)
    if not update and (workers == 0 or workers < -1):
        raise Error("ValueError: Invalid number of workers: " + String(workers) + ", must be -1 or > 0")
    var na = _second_array(a, q)
    if update:
        if len(na.dims) != 1:
            raise Error("ValueError: x_new is not a 1D array")
        if na.count() != d:
            raise Error("ValueError: x_new and sample must be broadcastable")
    var fields = _one_field(FN_F64)
    var shape = List[Int]()
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var x = enc_input(prog, 2 * n * d, 0)
    var bad = _outside(prog, x, n * d)
    var bad_new = -1
    var o = prog.alloc(2)
    if update:
        owners.append(na.address)
        var fresh = enc_input(prog, 2 * d, 1)
        bad_new = _outside(prog, fresh, d)
        var rows = prog.work(2 * n)
        prep_program_stage(prog.program, SJ_UPDATE_ROW, n, x, d, fresh, rows)
        var before: List[D64] = [dw(f[unsafe_offset=0])]
        prep_program_stage(prog.program, SJ_UPDATE, 1, _folded(prog, rows, n, 1), n, d, fresh, _words(prog, before), o)
    else:
        var rows = prog.work(4 * n)
        prep_program_stage(prog.program, SJ_ROW + q[unsafe_offset=_Q_METHOD], n, x, n, d, rows)
        prep_program_stage(prog.program, SJ_DISCREPANCY, 1, _folded(prog, rows, n, 2), n, d, q[unsafe_offset=_Q_METHOD], q[unsafe_offset=_Q_FLAG], o)
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, bad) != 0.0:
        raise Error("ValueError: Sample is not in unit hypercube")
    if bad_new >= 0 and _w32(arena, bad_new) != 0.0:
        raise Error("ValueError: x_new is not in unit hypercube")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


def _whitened(mut prog: EncProgram, x: Int, n: Int, d: Int, whole: Bool, mut det: Int) raises -> Int:
    """The points at x whose euclidean distances are x's under the sample's own covariance (`whole`: mahalanobis) or its columns'
    variances (seuclidean). `det`: the host word that is NaN where the covariance is singular, left as it is without one."""
    if whole and n <= d:
        raise Error("ValueError: The number of observations (" + String(n) + ") is too small; the covariance matrix is "
                    + "singular. For observations with " + String(d) + " dimensions, at least " + String(d + 1)
                    + " observations are required.")
    var width = d * d if whole else d
    var run = max(SJ_BLOCK, (n + _CROSS_BLOCKS - 1) // _CROSS_BLOCKS)
    var blocks = (n + run - 1) // run
    var parts = prog.work(2 * blocks * width)
    prep_program_stage(prog.program, SJ_CROSS, blocks * width, x, n, d, _folded(prog, x, n, d), 0 if whole else 1, run, parts)
    var cross = _folded(prog, parts, blocks, width)
    var points = prog.work(2 * n * d)
    if not whole:
        prep_program_stage(prog.program, SJ_STRETCH, n * d, x, d, cross, points)
        return points
    var part = _factored(prog, cross, 2, d, False)
    var none = List[D64](length=d, fill=D64_ZERO)
    prep_program_stage(prog.program, SH_SQUARE, n, x, _words(prog, none), part.at, d, points, prog.work(2 * n))
    det = part.det
    return points


def _geometric(mut lent: StatsLent, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """scipy.stats.qmc.geometric_discrepancy: the least distance of two points, or the mean edge of the spanning tree."""
    var xa = _sample(a, q)
    var n = xa.dims[0]
    var d = xa.dims[1]
    if n < 2:
        raise Error("ValueError: Sample must contain at least two points")
    var tree = q[unsafe_offset=_Q_METHOD] != 0
    var fields = _one_field(FN_F64)
    var shape = List[Int]()
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [xa.address]
    var x = enc_input(prog, 2 * n * d, 0)
    var bad = _outside(prog, x, n * d)
    var metric = q[unsafe_offset=_Q_METRIC]
    var det = -1
    if metric == SJM_COSINE or metric == SJM_CORRELATION or metric == SJM_JENSENSHANNON:
        var lines = prog.work(2 * n * d)
        prep_program_stage(prog.program, SJ_LINE, n, x, d,
                           0 if metric == SJM_COSINE else (1 if metric == SJM_CORRELATION else 2), lines)
        x = lines
    elif metric == SJM_SEUCLIDEAN or metric == SJM_MAHALANOBIS:
        x = _whitened(prog, x, n, d, metric == SJM_MAHALANOBIS, det)
        metric = SJM_EUCLIDEAN
    elif metric == SJM_MINKOWSKI:  # (of p = 2)
        metric = SJM_EUCLIDEAN
    var kind = sj_class(metric)
    var rows = prog.work(2 * n)
    var flags = prog.work(n)
    prep_program_stage(prog.program, SJ_NEAREST + kind, n, x, n, d, metric, rows, flags)
    var twins = _fsum_tree(prog, flags, n)
    var least = prog.alloc(2)
    var cur = rows
    var c = n
    while not tree:  # driver-loop: over the levels of the least (sizes only; the tree reads the coinciding points alone)
        var groups = (c + SJ_BLOCK - 1) // SJ_BLOCK
        var up = least if groups == 1 else prog.work(2 * groups)
        prep_program_stage(prog.program, SJ_LEAST, groups, cur, c, up)
        cur = up
        c = groups
        if groups == 1:
            break
    var total = prog.alloc(2)
    if tree:
        var blocks = (n + SJ_BLOCK - 1) // SJ_BLOCK
        var keys = prog.work(2 * n)
        var best = prog.work(4 * blocks)
        var last = prog.work(1)
        for step in range(n - 1):  # driver-loop: over the tree's edges (two stages each)
            prep_program_stage(prog.program, SJ_RELAX + kind, blocks, x, n, d, metric, step, last, keys, best)
            prep_program_stage(prog.program, SJ_TAKE, 1, best, blocks, step, last, total)
    var there = lent.lends()
    if there:  # (the answer by a stage of its own: the host reads the words above, never the answer's)
        var o = prog.alloc(2)
        if tree:
            prep_program_stage(prog.program, FI_BASE + FI_OVER, 1, total, n - 1, o)
        else:
            prep_program_stage(prog.program, FI_BASE + FI_TAKE, 1, least, 2, o, -1, 0)
        lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    var arena = ran.address()
    if _w32(arena, bad) != 0.0:
        raise Error("ValueError: Sample is not in unit hypercube")
    if det >= 0 and disnan(_read_d(arena, det)):
        raise Error("LinAlgError: Singular matrix")
    if _w32(arena, twins) != 0.0:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, "Sample contains duplicate points.")
    if not tree and deq(_read_d(arena, least), D64_INF):
        raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")
    if not there:
        var dst = fields.alloc(0, shape)
        if tree:
            _fill(dst, 1, dv(_read_d(arena, total)) / Float64(n - 1))
        else:
            _copy_words(dst, arena, least, 2)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_space_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.qmc.functions.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SJ_FN_ADDRESSES or np != SJ_FN_INTS or nf != SJ_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats qmc entry: the request layout differs")
        var r = _Request(aa, pp, ff)
        var lent = StatsLent()
        for k in range(SJ_FN_ADDRESSES):  # small-loop(the call's arrays)
            lent.array(r.a, r.q, SJ_FN_ADDRESSES, k, 9 * k, _Q_DTYPES + k, True)
        var a = lent.words(r.a)
        if operation == 0:
            _scale(lent, a, r.q, result)
        elif operation == 1 or operation == 2:
            _discrepancy(lent, operation == 2, a, r.q, r.f, result)
        elif operation == 3:
            _geometric(lent, a, r.q, result)
        else:
            raise Error("RuntimeError: unknown stats qmc function " + String(operation))
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
