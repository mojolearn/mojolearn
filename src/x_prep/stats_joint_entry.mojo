# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF TWO JOINT DISTRIBUTIONS (lane w810, 2026-12-23): SciPy 1.18's `scipy.stats.normal_inverse_gamma` (pdf, logpdf, mean,
var, rvs) and `random_table` (pmf, logpmf, mean, rvs), their methods as functions of the parameters, on the table
"mojolearn.stats.joint.v1", one Python-free `NativeDescriptorCall` (metricsfn/function_rows_f2a.mojo routes it beside the summary
statistics' table). core/schema/functions/stats_normal_inverse_gamma.json and stats_random_table.json describe the functions.

WHY NOTHING EXISTING TOOK THESE NAMES (AGENTS.md "No duplicates"). The distributions of vectors take one point's vector and one
parameter vector (x_prep/stats_vectors_entry.mojo); these broadcast six arrays, or hold two margins. fisher_exact draws its tables cell
by cell and keeps their probabilities, not the tables.

THE OPERATIONS: 0 normal_inverse_gamma.pdf, 1 its logarithm, 2 mean, 3 var, 4 rvs; 5 random_table.pmf, 6 its logarithm, 7 mean, 8 rvs.
THE REQUEST (descriptor; every array float64, borrowed for the call):
  addresses (SX2_FN_ADDRESSES): 0 .. 5 the arrays (normal_inverse_gamma: x, s2, mu, lmbda, a, b; random_table: x, row, col), 0 where not
    given; 6 the size (elements)
  ints (SX2_FN_INTS): 9 k .. 9 k + 8 array k's rank and extents, 54 the count of the size's elements (0: None), 55 the seed, 56 whether
    it is given, 57 .. 62 the arrays' dtype words
  floats (SX2_FN_FLOATS): one word, random_table.rvs's method (0 'boyett', 1 'patefield')
THE RESULT: a RESULT this entry mints: "result", or the pair "x" and "s2".

THE SEED: the draws' counter stream; none given is core/seed_none.mojo's sampler group, fixed.

THE GPU PATH: one x_prep program a call on this library's x_prep transport, every loop over elements, tables and observations in its
units; the host reads the margins of random_table (its parameters), flags and the answers. AN ARRAY THAT LIES ON THE DEVICE (lane w1279;
x_prep/stats_lent.mojo) is read there and the answers stay there; margins there are checked by the program (`_MarginsThere`), but for
random_table.rvs, whose margins size its program: how many observations a table shuffles.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.d64_words import D64, D64_ONE, D64_ZERO, dw
from core.session_room import session_room
from core.env_switches import xprep_r3
from core.fn_entry_kit import FnArray, FnF64Ptr, FnIntPtr, fn_array, fn_numbers
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.resample_index_map import RESAMPLE_KIND_PERM_PAIRINGS, resample_key
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from x_prep.axis_plan import _aligned, _broadcast, _count, _plan_of
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.preprocessing_program import prep_program_stage
from x_prep.stats_lent import StatsLent
from x_prep.stats_measures_entry import _fsum_tree, _mint, _w32, _words, _Request
from x_prep.stats_nulls import (
    SN_ARRANGE, SN_MARGIN, SN_NIG, SN_TABLE_CONST, SN_TABLE_DRAW, SN_TABLE_MASS, SN_TABLE_MEAN, SN_UNIFORM, SN_VECTORS,
)
from x_prep.stats_nulls_run import line_sums, seed_words
from x_prep.stats_pairs_entry import _fields_of
from x_prep.stats_shares_entry import _lines64
from x_prep.stats_vectors import SHD_HYPERGEOM
from x_prep.stats_vectors_many import VM_BAD, VM_CHECK, VM_PLANES, VM_VECTOR

comptime SX2_FN_ABI = "mojolearn.stats.joint.v1"
comptime SX2_FN_OPERATION_COUNT = 9
comptime SX2_FN_OPERATIONS = "0 normal_inverse_gamma.pdf -;1 normal_inverse_gamma.logpdf -;2 normal_inverse_gamma.mean -;3 normal_inverse_gamma.var -;4 normal_inverse_gamma.rvs -;5 random_table.pmf -;6 random_table.logpmf -;7 random_table.mean -;8 random_table.rvs -"
comptime SX2_FN_ADDRESSES = 7
comptime SX2_FN_INTS = 63
comptime SX2_FN_FLOATS = 1

comptime _A_SIZE = 6
comptime _Q_SIZE_COUNT = 54
comptime _Q_SEED = 55
comptime _Q_SEED_GIVEN = 56
comptime _Q_DTYPES = 57

comptime _PATEFIELD = 1.0
#: random_table.rvs: the most observations a shuffled table holds, the most int words a batch of rearrangements holds, and the most cells one
#: call answers
comptime _MOST_TOTAL = 1 << 24
comptime _BATCH_WORDS = 1 << 25
comptime _MOST_CELLS = 1 << 28


def _size_of(a: FnIntPtr, q: FnIntPtr) raises -> List[Int]:
    var shape = List[Int]()
    for v in fn_numbers(a[unsafe_offset=_A_SIZE], q[unsafe_offset=_Q_SIZE_COUNT]):  # small-loop(the size's axes)
        if not (v >= 0.0) or Float64(Int(v)) != v:
            raise Error("ValueError: `size` must be a non-negative integer or `None`")
        shape.append(Int(v))
    return shape^


def _seed_of(q: FnIntPtr, who: String) raises -> UInt64:
    return UInt64(q[unsafe_offset=_Q_SEED]) if q[unsafe_offset=_Q_SEED_GIVEN] != 0 else seed_of_none(SEED_NONE_SAMPLER, who)


# ---------------------------------------------------------------- normal_inverse_gamma


def _nig(mut lent: StatsLent, which: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    """The five methods: the parameters (0, 1, 1, 1 where not given) and the point broadcast against each other."""
    var first = 0 if which <= 1 else 2
    var given = List[FnArray]()
    var shapes = List[List[Int]]()
    var rank = 0
    for k in range(6):  # small-loop(the six arrays)
        given.append(fn_array(a, q, k, 9 * k, -1))
        if k >= first:
            rank = max(rank, len(given[k].dims))
    var size = List[Int]()
    var sized = which == 4 and q[unsafe_offset=_Q_SIZE_COUNT] > 0
    if sized:
        size = _size_of(a, q)
        rank = max(rank, len(size))
        shapes.append(_aligned(size, rank))
    for k in range(first, 6):  # small-loop(the arrays read)
        shapes.append(_aligned(given[k].dims, rank))
    var shape = List[Int]()
    if rank > 0:
        var none = List[Bool](length=rank, fill=False)
        shape = _broadcast(shapes, none, "shape mismatch: objects cannot be broadcast to a single shape")
    if sized and (len(size) != rank or _count(shape) != _count(size)):
        raise Error("ValueError: size does not match the broadcast shape of the parameters.")
    var total = _count(shape)
    var names: List[String] = [String("result")]
    if which >= 2:
        names = [String("x"), String("s2")]
    var fields = _fields_of(names^)
    if total == 0:
        for k in range(2 if which >= 2 else 1):  # small-loop(the answers)
            _ = fields.alloc(k, shape)
        _mint(result, fields)
        return
    var tgt = shape.copy()
    if rank == 0:
        tgt.append(1)
    var kept = List[Bool](length=len(tgt), fill=False)
    var pl = _plan_of(tgt, kept, -1)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var at = List[Int](length=6, fill=0)
    for k in range(first, 6):  # small-loop(the arrays read)
        if given[k].given():
            var o = enc_input(prog, 2 * given[k].count(), len(owners))
            owners.append(given[k].address)
            at[k] = _lines64(prog, o, given[k].dims, pl)
        else:
            var number: List[D64] = [D64_ZERO if k == 2 else D64_ONE]
            var o = _words(prog, number)
            var scalar = List[Int]()
            at[k] = _lines64(prog, o, scalar, pl)
    if which == 4:
        var seedw = seed_words(prog, _seed_of(q, "normal_inverse_gamma.rvs"))
        for k in range(2):  # small-loop(a draw's two uniforms, a stream each)
            at[k] = prog.work(2 * total)
            prep_program_stage(prog.program, SN_UNIFORM, total, seedw, k, at[k], 0, 0)
    var o1 = prog.alloc(2 * total)
    var o2 = prog.alloc(2 * total) if which >= 2 else 0
    prep_program_stage(prog.program, SN_NIG, total, which, at[2], at[3], at[4], at[5], at[0], at[1], o1, o2)
    lent.put(fields, 0, shape, o1)
    if which >= 2:
        lent.put(fields, 1, shape, o2)
    var ran = lent.run(prog, owners, fields)
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- random_table


def _margin_shape(x: FnArray, name: String) raises:
    if len(x.dims) != 1:
        raise Error("ValueError: `" + name + "` must be one-dimensional")


def _margin(x: FnArray, name: String, mut upto: List[Int]) raises -> List[D64]:
    """A margin's counts as words, and their running sums."""
    _margin_shape(x, name)
    var words = List[D64]()
    var total = 0
    var given = fn_numbers(x.address, x.count())
    for v in given:  # small-loop(a margin's counts)
        if v < 0.0:
            raise Error(_margin_text(name, False))
        if not (v <= 9007199254740992.0) or Float64(Int(v)) != v:
            raise Error(_margin_text(name, True))
        words.append(dw(v))
        total += Int(v)
        upto.append(total)
    return words^


def _margin_text(name: String, whole: Bool) -> String:
    """SciPy's words for a margin with a negative count, or one that is no whole number."""
    return "ValueError: each element of `" + name + "` must be " + (String("an integer") if whole else String("non-negative"))


comptime _UNEQUAL = "ValueError: sums over `row` and `col` must be equal"


struct _MarginsThere(Movable):
    """The margins of a call that lends an array on the device (lane w1279), read and checked by its program: their places, the place of
    their total, and the host words of the refusals."""
    var row: Int
    var col: Int
    var total: Int
    var flags: List[Int]

    def __init__(out self, mut prog: EncProgram, mut owners: List[Int], row: FnArray, col: FnArray):
        """The stages. A set of one vector checked by the multivariate hypergeometric law's own rules (x_prep/stats_vectors_many.mojo
        `vm_check_unit`: BAD where a count is negative or fewer than N are there, VECTOR where one is no whole number): each margin
        with N 0, then with the other's total, which both have only where the totals are equal."""
        var r = row.count()
        var c = col.count()
        owners.append(row.address)
        self.row = enc_input(prog, 2 * r, len(owners) - 1)
        owners.append(col.address)
        self.col = enc_input(prog, 2 * c, len(owners) - 1)
        self.total = line_sums(prog, self.row, -1, -1, -1, r, 1, False, -1)
        var other = line_sums(prog, self.col, -1, -1, -1, c, 1, False, -1)
        var none: List[D64] = [D64_ZERO]
        var nonew = _words(prog, none)
        self.flags = List[Int]()
        for k in range(4):  # small-loop(the two margins, twice)
            var checked = prog.work(VM_PLANES)
            var against = nonew if k < 2 else (other if k == 2 else self.total)
            prep_program_stage(prog.program, SN_VECTORS + VM_CHECK, 1, self.row if k % 2 == 0 else self.col, r if k % 2 == 0 else c, against,
                               SHD_HYPERGEOM, checked, 1, prog.work(2))
            if k < 2:
                self.flags.append(_fsum_tree(prog, checked + VM_VECTOR, 1))
            self.flags.append(_fsum_tree(prog, checked + VM_BAD, 1))

    def refuse(self, arena: Int) raises:
        """The refusals of `_margin` and of unequal totals, from the run's words."""
        for k in range(2):  # small-loop(the two margins)
            for whole in range(2):  # small-loop(a negative count, then a fraction)
                if _w32(arena, self.flags[2 * k + 1 - whole]) != 0.0:
                    raise Error(_margin_text("row" if k == 0 else "col", whole == 1))
        if _w32(arena, self.flags[4]) != 0.0 or _w32(arena, self.flags[5]) != 0.0:
            raise Error(String(_UNEQUAL))


def _random_table(mut lent: StatsLent, method: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """pmf (0), logpmf (1), mean (2), rvs (3) of the tables with the margins row and col, every pairing of the observations' rows and
    columns equally likely."""
    var upto_r = List[Int]()
    var upto_c = List[Int]()
    var ra = fn_array(a, q, 1, 9, -1)
    var ca = fn_array(a, q, 2, 18, -1)
    var there = lent.lends()  # (rvs is lent none: its margins size the program)
    var row = List[D64]()
    var col = List[D64]()
    var n = 0
    if there:
        _margin_shape(ra, "row")
        _margin_shape(ca, "col")
    else:
        row = _margin(ra, "row", upto_r)
        col = _margin(ca, "col", upto_c)
        n = upto_r[len(row) - 1] if len(row) > 0 else 0
        if n != (upto_c[len(col) - 1] if len(col) > 0 else 0):
            raise Error(String(_UNEQUAL))
    var r = ra.count()
    var c = ca.count()
    var shape = List[Int]()
    var points = 1
    var xa = fn_array(a, q, 0, 0, -1)
    if method <= 1:
        var rank = len(xa.dims)
        if rank < 2:
            raise Error("ValueError: `x` must be at least two-dimensional")
        if xa.dims[rank - 2] != r:
            raise Error("ValueError: shape of `x` must agree with `row`")
        if xa.dims[rank - 1] != c:
            raise Error("ValueError: shape of `x` must agree with `col`")
        for k in range(rank - 2):  # small-loop(x's axes)
            shape.append(xa.dims[k])
        points = _count(shape)
    else:
        if method == 3:
            shape = _size_of(a, q)
            points = _count(shape)
        shape.append(r)
        shape.append(c)
    if points * max(r * c, 1) > _MOST_CELLS:
        raise Error("ValueError: random_table: at most " + String(_MOST_CELLS) + " cells a call")
    var names: List[String] = [String("result")]
    var fields = _fields_of(names^)
    var words = 2 * _count(shape)
    if words == 0:
        _ = fields.alloc(0, shape)
        _mint(result, fields)
        return
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var o = prog.alloc(words)
    var bad = -1
    var margins = List[_MarginsThere]()
    if there:
        margins.append(_MarginsThere(prog, owners, ra, ca))
    if method <= 1:
        owners.append(xa.address)
        var x = enc_input(prog, 2 * xa.count(), len(owners) - 1)
        var rowsw = margins[0].row if there else _words(prog, row)
        var colsw = margins[0].col if there else _words(prog, col)
        var constant = prog.work(2)
        prep_program_stage(prog.program, SN_TABLE_CONST, 1, rowsw, r, colsw, c, constant)
        var flags = prog.work(points)
        prep_program_stage(prog.program, SN_TABLE_MASS, points, x, rowsw, colsw, r, c, constant, method, o, flags)
        bad = _fsum_tree(prog, flags, points)
    elif method == 2:
        var rowsw = margins[0].row if there else _words(prog, row)
        var colsw = margins[0].col if there else _words(prog, col)
        var total: List[D64] = [dw(Float64(n))]
        var totalw = margins[0].total if there else _words(prog, total)
        prep_program_stage(prog.program, SN_TABLE_MEAN, r * c, rowsw, colsw, c, totalw, o)
    elif f[unsafe_offset=0] == _PATEFIELD:
        if n > 9007199254740992:
            raise Error("ValueError: random_table.rvs: a table of at most 9007199254740992 observations is drawn, got " + String(n))
        var rowsw = _words(prog, row)
        var colsw = _words(prog, col)
        var seeds: List[D64] = [_seed_of(q, "random_table.rvs")]
        prep_program_stage(prog.program, SN_TABLE_DRAW, points, -1, rowsw, colsw, 0, r, c, _words(prog, seeds), o)
    else:
        if n > _MOST_TOTAL:
            raise Error("ValueError: random_table.rvs: a table of at most " + String(_MOST_TOTAL) + " observations is drawn by "
                        + "method='boyett', got " + String(n) + "; 'patefield' has no such bound")
        var seedw = seed_words(prog, resample_key(_seed_of(q, "random_table.rvs"), RESAMPLE_KIND_PERM_PAIRINGS))
        var uptor = prog.put_ints(upto_r)
        var uptoc = prog.put_ints(upto_c)
        var of_row = prog.work(n)
        var of_col = prog.work(n)
        if n > 0:
            prep_program_stage(prog.program, SN_MARGIN, n, uptor, r, of_row)
            prep_program_stage(prog.program, SN_MARGIN, n, uptoc, c, of_col)
        # (lane w1377: fewer where the device has less free; a table is drawn by its own number)
        var per = max(1, n + r * c)
        var batch = max(1, min(points, session_room(min(points * per, _BATCH_WORDS), 4) // per))
        var idx = prog.work(batch * n)
        var room = prog.work(batch * r * c)
        var first = 0
        while first < points:  # driver-loop: over the batches of tables
            var tables = min(batch, points - first)
            if n > 0:
                prep_program_stage(prog.program, SN_ARRANGE, tables, seedw, n, 0, first, 0, idx)
            prep_program_stage(prog.program, SN_TABLE_DRAW, tables, idx, of_row, of_col, n, r, c, room, o + 2 * first * r * c)
            first += tables
    lent.put(fields, 0, shape, o)
    var ran = lent.run(prog, owners, fields)
    if there:
        margins[0].refuse(ran.address())
    if bad >= 0 and _w32(ran.address(), bad) != 0.0:
        raise Error("ValueError: `x` must contain only non-negative integral values")
    lent.land(ran)
    _ = ran^  # read above
    _ = len(owners)  # the caller's words, alive past the run
    _mint(result, fields)


# ---------------------------------------------------------------- the entry


def stats_joint_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.joint.v1" (module note): one program on this library's x_prep transport."""
    try:
        if (na != SX2_FN_ADDRESSES or np != SX2_FN_INTS or nf != SX2_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: stats joint entry: the request layout differs")
        if operation < 0 or operation >= SX2_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown stats joint function " + String(operation))
        var r = _Request(aa, pp, ff)
        var lent = StatsLent()
        for k in range(_A_SIZE):  # small-loop(the request's six arrays)
            lent.array(r.a, r.q, SX2_FN_ADDRESSES, k, 9 * k, _Q_DTYPES + k, True)
        var a = lent.words(r.a)
        if operation < 5:
            _nig(lent, operation, a, r.q, result)
        else:
            _random_table(lent, operation - 5, a, r.q, r.f, result)
        lent.keep()
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
