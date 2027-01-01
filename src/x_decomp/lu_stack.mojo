# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A STACK OF SYSTEMS SOLVED AT ONCE (linalg.solve and linalg.inv of many matrices): every matrix of the
stack factored, every right-hand side solved and every matrix's condition estimated in one run of launches with one wait,
where the sequence of one matrix (x_decomp/lu_told.mojo, x_decomp/chol_told.mojo) makes its launches and up to a dozen waits a
matrix.

ONE BODY: the factor is x_decomp/lu_rect.mojo's over the stack (the square factorization's own cells, x_decomp/cells.mojo, in
the same order for every word); a solve is the chain of `trs_tri_cols` (each finished row applied to the rows it feeds); the
estimate is lu_told's (Hager's steps as Higham takes them), its decisions made by each matrix for itself from the words
`lus_first_unit` .. `lus_last_unit` keep. So x and the number a warning says are those of the matrices solved one by one.
(Of an answer that is NaN both columns pin the word, `lu_result_word`; a NaN that an overflowing elimination leaves is passed over by
the pivot search as by the matrix's alone, x_decomp/lu_rect.mojo `lur_chunk_unit`.)

SYMMETRIC POSITIVE DEFINITE MATRICES (assume_a='pos'): the Cholesky factor, cell by cell in the blocked factorization's own order
(`pos_cell`: cholesky/host/chol_oracle.mojo and cholesky/checks/potrf.mojo), and the substitution of cholesky/host/trsm_host.mojo,
whose back half sums the solved rows ASCENDING. That order makes a right-hand side one chain of n^2 dependent steps, so a solve is
one thread a right-hand side, and a matrix's whole estimate one thread, ended as soon as its steps end.

A `fast` GPU BUILD takes the same run, and one refinement step of a system that is not turned, as its one-matrix sequence does
(x_decomp/lu_stack_fast.mojo).

  the matrices      a matrix that several systems share (numpy's broadcast) is factored and measured once
  THE HOST COLUMN   one task a matrix for its factor and estimate, then one a slice of a system's right-hand sides
  THE GPU           the same launches as one matrix of this order takes, over the whole stack. The estimate's steps are all
                    enqueued: a matrix whose estimate has ended keeps its words, and no step asks the host.

WHEN (`lus_takes`): more than one system, of an order up to LUS_MAX_ORDER. The factor here applies one step at a time to the
whole trailing square, 12 bytes moved a cell; the factor of one matrix applies 32 steps at a time from threadgroup memory. At
order 512 a step of one matrix moves 3 MB, a few microseconds of a GPU's memory and about what a launch itself costs: up to
there the launches decide, and a stack shares them; above it the words moved do, and each matrix takes the tiled factor.
A COST ARGUMENT AND NOTHING ELSE: the two costs cross slowly (a step's words grow as n^2, its launches not at all), so orders on
either side of the limit cost about the same by both routes, and no word of an answer depends on which one ran.

WHEN, 'pos' (`lus_takes_pos`): the serial chains are n^2 steps long and run side by side, about a dozen of them for a matrix, where
the one-matrix sequence pays its dozen waits again for every matrix. So the stack is taken while n^2 is at most LUS_POS_STEPS for
each system: two systems of order 32, eight of order 64, 128 of order 256. Cost again: the words are the same by both routes.

A GROUP of the stack takes at most LUS_WORDS words of its own on the device. No state: a second binary compiling this file
holds nothing. The context is the linear algebra's (core/session_queue.mojo XDECOMP_CTX_SLOT)."""
from std.math import inf
from std.memory import bitcast, stack_allocation
from std.sys.defines import get_defined_int
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul_add, identical_sqrt
from cholesky.trsm_cell import trsm_div, trsm_pivot, trsm_term
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.pinned_scalar import pk_a as add, pk_s as sub
from core.session_queue import XDECOMP_CTX_SLOT
from x_decomp.cells import (
    F32Ptr, I32Ptr, div0, lu_perm_src, lu_result_word, trs_coef, trs_divides, trs_feed_cell, trs_tri_cols, trsm_step,
)
from x_decomp.lu_rect import (
    LUR_SCAL, LUR_TPB, _chunks, _dfp, _dip, _factor_host, _factor_launches, _grid, lur_finish_kernel,
)
from x_decomp.lu_told import _STEPS, reciprocal_condition
from x_decomp.part_cell import part_source
from x_decomp.qfix import LU_QFIX

#: the largest order a stack is solved at once for (module note, WHEN). THE A/B OWED: -D MOJOLEARN_LUS_MAX_ORDER=0 is the
#: one-matrix route for every stack, 1024 the stack route past the limit
comptime LUS_MAX_ORDER = get_defined_int["MOJOLEARN_LUS_MAX_ORDER", 512]()
#: 'pos': the squared order a system of the stack may bring (module note, WHEN). THE A/B OWED: -D MOJOLEARN_LUS_POS_STEPS=0 is the
#: one-matrix route
comptime LUS_POS_STEPS = get_defined_int["MOJOLEARN_LUS_POS_STEPS", 512]()
#: columns of a panel of the blocked Cholesky factorization, whose products a cell takes off one at a time. NUMERIC: cholesky/host/
#: chol_oracle.mojo CHOL_HOST_NB_PINNED and cholesky/checks/potrf.mojo CHOL_NB_PINNED are the same number, and the words of a stack
#: are those of its matrices one by one only while they are (checks/native_tests/linalg_stack_words.mojo compares them)
comptime LUS_POS_PANEL = 32
#: words of device memory one group of the stack takes for its factors and answers (256 MiB)
comptime LUS_WORDS = 1 << 26
#: rows of a diagonal block of a triangle, one thread a row. No word depends on it.
comptime LUS_BLOCK = 64
#: right-hand sides of one host task
comptime LUS_COLS = 16

# the words a matrix keeps: its own 1-norm; the largest size an answer of the estimate had, or the made inverse's 1-norm; the size of
# the last vector's answer; how its estimate ended; the unit vector tried last, its place from 1
comptime _MATRIX = 0
comptime _FOUND = 1
comptime _OTHER = 2
comptime _END = 3
comptime _LAST = 4
comptime LUS_STATE = 5

comptime _GOING = Float32(0)
comptime _SETTLED = Float32(1)
comptime _INFINITE = Float32(2)
comptime _ORDER_ONE = Float32(3)


def lus_takes(items: Int, n: Int) -> Bool:
    """Whether `items` systems of order n are solved at once (module note, WHEN)."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and MEMBER_ROUTE_COLUMN_HOST:
        return False  # (the refinement step of a fast build is a GPU's)
    return items > 1 and n <= LUS_MAX_ORDER


def lus_takes_pos(items: Int, n: Int) -> Bool:
    """`lus_takes` of symmetric positive definite matrices (module note, WHEN)."""
    return lus_takes(items, n) and n * n <= LUS_POS_STEPS * items


# ---------------------------------------------------------------- the units both columns run


@always_inline
def _finite_size(size: Float32) -> Bool:
    return size < bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def lus_size_unit(a: F32Ptr, start: Int, stride: Int, count: Int) -> Float32:
    """The sum of `count` magnitudes, in order (one fold block: LUS_MAX_ORDER is below FOLD_BLOCK)."""
    var acc = Float32(0)
    for i in range(count):
        acc = add(acc, abs(ftz(a.unsafe_load(start + i * stride))))
    return acc


@always_inline
def lus_most_unit(sizes: F32Ptr, n: Int) -> Float32:
    """The largest of n sizes; a NaN stays one."""
    var most = sizes.unsafe_load(0)
    for j in range(1, n):
        var size = sizes.unsafe_load(j)
        if size > most or size != size:
            most = size
    return most


@always_inline
def _sign(x: Float32) -> Float32:
    return Float32(-1) if ftz(x) < Float32(0) else Float32(1)


@always_inline
def lus_first_unit(v: F32Ptr, signs: F32Ptr, state: F32Ptr, n: Int):
    """The answer v to the vector of 1 / n: the first size, and the signs the first step sends back."""
    var size = lus_size_unit(v, 0, 1, n)
    state.unsafe_store(_LAST, Float32(0))
    state.unsafe_store(_FOUND, size)
    if not _finite_size(size):
        state.unsafe_store(_END, _INFINITE)
    else:
        state.unsafe_store(_END, _ORDER_ONE if n == 1 else _GOING)
    for i in range(n):
        signs.unsafe_store(i, _sign(v.unsafe_load(i)))


@always_inline
def lus_steep_unit(slopes: F32Ptr, unit: F32Ptr, state: F32Ptr, n: Int):
    """The unit vector a step tries next: the first place of the largest magnitude of `slopes`; the estimate has settled where it
    is the one tried before."""
    if state.unsafe_load(_END) != _GOING:
        return
    var best = 0
    var top = Float32(-1)
    for i in range(n):
        var size = abs(ftz(slopes.unsafe_load(i)))
        if size != size:  # (the solve overflowed)
            state.unsafe_store(_END, _INFINITE)
            return
        if size > top:
            top = size
            best = i
    if Int(state.unsafe_load(_LAST)) == best + 1:
        state.unsafe_store(_END, _SETTLED)
        return
    state.unsafe_store(_LAST, Float32(best + 1))
    for i in range(n):
        unit.unsafe_store(i, Float32(1) if i == best else Float32(0))


@always_inline
def lus_found_unit(v: F32Ptr, signs: F32Ptr, state: F32Ptr, n: Int):
    """The answer v to the unit vector: a larger size goes on unless its signs are the step's before."""
    if state.unsafe_load(_END) != _GOING:
        return
    var size = lus_size_unit(v, 0, 1, n)
    if not _finite_size(size):
        state.unsafe_store(_END, _INFINITE)
        return
    if size <= state.unsafe_load(_FOUND):
        state.unsafe_store(_END, _SETTLED)
        return
    state.unsafe_store(_FOUND, size)
    var turned = False
    for i in range(n):
        var now = _sign(v.unsafe_load(i))
        if now != signs.unsafe_load(i):
            turned = True
            signs.unsafe_store(i, now)
    if not turned:
        state.unsafe_store(_END, _SETTLED)


@always_inline
def lus_last_unit(v: F32Ptr, state: F32Ptr, n: Int):
    """The answer v to the vector of alternating signs."""
    var end = state.unsafe_load(_END)
    if end == _INFINITE or end == _ORDER_ONE:
        return
    var size = lus_size_unit(v, 0, 1, n)
    if _finite_size(size):
        state.unsafe_store(_OTHER, size)
    else:
        state.unsafe_store(_END, _INFINITE)


@always_inline
def pos_cell(a: F32Ptr, i: Int, j: Int, n: Int) -> Float32:
    """What the columns before j leave of cell (i, j), i >= j, of a matrix whose lower triangle is factored in place: each finished
    panel's product, summed from nought and taken off at once (the blocked factorization's trailing update, whose one leaf a panel
    is), then the cell's own panel a step at a time."""
    var left = ftz(a.unsafe_load(i * n + j))
    var own = j - j % LUS_POS_PANEL
    var lo = 0
    while lo < own:
        var made = Float32(0)
        for k in range(lo, lo + LUS_POS_PANEL):
            made = ftz(identical_mul_add(ftz(a.unsafe_load(i * n + k)), ftz(a.unsafe_load(j * n + k)), made))
        left = sub(left, made)
        lo += LUS_POS_PANEL
    for k in range(own, j):
        left = trsm_term(a.unsafe_load(i * n + k), a.unsafe_load(j * n + k), left)
    return left


@always_inline
def pos_root(pivot: Float32) -> Float32:
    """The diagonal of the factor: a pivot that is not above 0 leaves 1, and its matrix is refused by its number."""
    return ftz(identical_sqrt(pivot)) if pivot > Float32(0) else Float32(1)


@always_inline
def pos_solve_unit(l: F32Ptr, root: F32Ptr, b: F32Ptr, step: Int, n: Int):
    """One right-hand side, its words `step` apart, in place: forward, then back over the transposed factor; each row's sum ascends
    over the solved ones in both. `root`: the factor's diagonal."""
    for i in range(n):
        var t = ftz(b.unsafe_load(i * step))
        for k in range(i):
            t = trsm_term(l.unsafe_load(i * n + k), b.unsafe_load(k * step), t)
        b.unsafe_store(i * step, trsm_pivot(t, root.unsafe_load(i)))
    for back in range(n):
        var i = n - 1 - back
        var t = ftz(b.unsafe_load(i * step))
        for k in range(i + 1, n):
            t = trsm_term(l.unsafe_load(k * n + i), b.unsafe_load(k * step), t)
        b.unsafe_store(i * step, trsm_pivot(t, root.unsafe_load(i)))


@always_inline
def _pos_probe(l: F32Ptr, root: F32Ptr, src: F32Ptr, v: F32Ptr, n: Int):
    for i in range(n):
        v.unsafe_store(i, src.unsafe_load(i))
    pos_solve_unit(l, root, v, 1, n)


@always_inline
def pos_estimate_unit(l: F32Ptr, root: F32Ptr, probes: F32Ptr, state: F32Ptr, room: F32Ptr, n: Int):
    """`_estimate_host`'s steps over a Cholesky factor, whose system is its own transpose. `room`: 3 n words."""
    var v = room
    var signs = room.unsafe_offset(n)
    var unit = room.unsafe_offset(2 * n)
    _pos_probe(l, root, probes, v, n)
    lus_first_unit(v, signs, state, n)
    for _ in range(_STEPS):
        if state.unsafe_load(_END) != _GOING:
            break
        _pos_probe(l, root, signs, v, n)
        lus_steep_unit(v, unit, state, n)
        if state.unsafe_load(_END) != _GOING:
            break
        _pos_probe(l, root, unit, v, n)
        lus_found_unit(v, signs, state, n)
    _pos_probe(l, root, probes.unsafe_offset(n), v, n)
    lus_last_unit(v, state, n)


def _condition(state: F32Ptr, n: Int, inverts: Bool) -> Float64:
    """The reciprocal condition number a matrix's words say. `inverts`: _FOUND is the made inverse's norm."""
    var inverse = Float64(state.unsafe_load(_FOUND))
    var end = state.unsafe_load(_END)
    if not (inverse < inf[DType.float64]()) or (not inverts and end == _INFINITE):
        inverse = inf[DType.float64]()
    elif not inverts and end != _ORDER_ONE:
        inverse = max(inverse, 2.0 * Float64(state.unsafe_load(_OTHER)) / Float64(3 * n))
    return reciprocal_condition(Float64(state.unsafe_load(_MATRIX)), inverse)


def _probe_words(n: Int) -> List[Float32]:
    """The estimate's two fixed vectors, n words each: 1 / n, and 1 + i / (n - 1) with the signs alternating. Made on the host for
    both columns."""
    var words = List[Float32](length=2 * n, fill=Float32(1.0) / Float32(n))
    for i in range(n):  # small-loop(one word a row, once a group)
        var word = Float32(1.0) + Float32(i) / Float32(max(n - 1, 1))
        words[n + i] = word if i % 2 == 0 else -word
    return words^


# ---------------------------------------------------------------- the stack in groups


struct _Group(Copyable, Movable):
    """One group's arrays, each from the first matrix (right-hand side, answer) the group reads, and its sizes."""
    var a_at: Int      # matrices of the array a, `a_span` of them, on the device where `a_there`
    var a_span: Int
    var a_there: Bool
    var b_at: Int      # right-hand sides; unread where `inverts`
    var b_span: Int
    var b_there: Bool
    var x_at: Int      # the answers, one a system, in order
    var x_there: Bool
    var items: Int     # systems
    var kinds: Int     # different matrices
    var n: Int
    var nrhs: Int
    var part: Int      # PART_WHOLE or XD_PART_*
    var turned: Bool
    var inverts: Bool  # the right-hand sides are the identity
    var pos: Bool      # the Cholesky factor of symmetric positive definite matrices

    def __init__(out self, n: Int, nrhs: Int, part: Int, turned: Bool, inverts: Bool, a_there: Bool, b_there: Bool,
                 x_there: Bool):
        self.pos = False
        self.a_at = 0
        self.a_span = 0
        self.a_there = a_there
        self.b_at = 0
        self.b_span = 0
        self.b_there = b_there
        self.x_at = 0
        self.x_there = x_there
        self.items = 0
        self.kinds = 0
        self.n = n
        self.nrhs = nrhs
        self.part = part
        self.turned = turned
        self.inverts = inverts


# a group's index words, int32, one list after another: the factor of each system (`items`), its right-hand side (`items`), the
# matrix of a each factor is of (`kinds`), 0 .. kinds - 1, `kinds` zeros, `kinds` ones


def lus_solve(
    a_at: Int, a_there: Bool, b_at: Int, b_there: Bool, x_at: Int, x_there: Bool, a_of: List[Int], b_of: List[Int], n: Int,
    nrhs: Int, part: Int, turned: Bool, inverts: Bool, mut info: List[Int], mut rcond: List[Float64], pos: Bool = False,
) raises:
    """x of every system m, A x = b or (`turned`) A^T x = b, A the part `part` of matrix a_of[m] of the array at a_at and b the n x nrhs
    right-hand side b_of[m] of the array at b_at (`inverts`: the identity, b unread), into answer m of the array at x_at. Each
    array lies on the host, or (`*_there`) on the device. info[m]: the first exactly zero diagonal's number, x then meaning
    nothing, 0 for a regular matrix; rcond[m]: a regular matrix's reciprocal condition number. `pos`: every matrix is symmetric and
    factored by Cholesky, `turned` says nothing, and info[m] is the order of the first leading minor that is not positive definite."""
    var items = len(a_of)
    var cells = n * n
    var per = n * nrhs
    var more = 1 if LU_QFIX else 0  # (a refinement's matrices and its step)
    var most = max(1, LUS_WORDS // ((3 + more) * cells + (2 + more) * per))
    var last = 0
    for m in range(items):  # small-loop(the stack's systems)
        last = max(last, a_of[m])
    var place = List[Int](length=last + 1, fill=-1)  # by matrix of a: its factor in the group, -1 for none
    var g = _Group(n, nrhs, part, turned, inverts, a_there, b_there, x_there)
    g.pos = pos
    if pos:
        g.turned = False
    var lo = 0
    while lo < items:  # driver-loop: over the groups of the stack
        var hi = min(items, lo + most)
        var kinds = List[Int]()
        var maps = List[Int32](capacity=6 * (hi - lo))
        var a_first = a_of[lo]
        var a_last = a_first
        var b_first = 0 if inverts else b_of[lo]
        var b_last = b_first
        for m in range(lo, hi):  # small-loop(the group's systems)
            var which = a_of[m]
            if place[which] < 0:
                place[which] = len(kinds)
                kinds.append(which)
                a_first = min(a_first, which)
                a_last = max(a_last, which)
            maps.append(Int32(place[which]))
            if not inverts:
                b_first = min(b_first, b_of[m])
                b_last = max(b_last, b_of[m])
        for m in range(lo, hi):  # small-loop(the group's systems)
            maps.append(Int32(0 if inverts else b_of[m] - b_first))
        var count = len(kinds)
        for k in range(count):  # small-loop(the group's matrices)
            maps.append(Int32(kinds[k] - a_first))
        for k in range(count):  # small-loop(the group's matrices)
            maps.append(Int32(k))
        for k in range(2 * count):  # small-loop(the group's matrices)
            maps.append(Int32(k // count))
        g.a_at = a_at + a_first * cells * 4
        g.a_span = a_last - a_first + 1
        g.b_at = b_at + b_first * per * 4
        g.b_span = b_last - b_first + 1
        g.x_at = x_at + lo * per * 4
        g.items = hi - lo
        g.kinds = count
        # each matrix's singular diagonal (`count` words), then its LUS_STATE words
        var found = List[Float32](length=count * (1 + LUS_STATE), fill=Float32(0))
        var found_at = F32Ptr(unsafe_from_address=Int(found.unsafe_ptr()))
        var maps_at = I32Ptr(unsafe_from_address=Int(maps.unsafe_ptr()))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _group_host(g, maps_at, found_at)
        else:
            _group_device(g, maps_at, len(maps), found_at)
        for m in range(lo, hi):  # small-loop(the group's systems)
            var k = place[a_of[m]]
            info[m] = Int(found_at.unsafe_load(k))
            if info[m] == 0:
                rcond[m] = _condition(found_at.unsafe_offset(count + k * LUS_STATE), n, inverts)
        _ = len(found)  # written and read through their addresses above
        _ = len(maps)
        for k in range(count):  # small-loop(the group's matrices)
            place[kinds[k]] = -1
        lo = hi


# ---------------------------------------------------------------- the host column


def _solve_columns(f: F32Ptr, order: I32Ptr, rhs: F32Ptr, x: F32Ptr, work: F32Ptr, n: Int, nrhs: Int, c0: Int, c1: Int,
                   turned: Bool):
    """The columns [c0, c1) of one system's answer: x_decomp/host.mojo `lu_solve_rl`'s steps, serial. `work`: n x nrhs words of the
    system's own, used where it is `turned`."""
    var into = work if turned else x
    for i in range(n):
        var row = i if turned else Int(order.unsafe_load(i))
        for c in range(c0, c1):
            into.unsafe_store(i * nrhs + c, rhs.unsafe_load(row * nrhs + c))
    var first = 2 if turned else 0
    trs_tri_cols(f, into, n, nrhs, first, c0, c1)
    trs_tri_cols(f, into, n, nrhs, first + 1, c0, c1)
    if turned:
        for i in range(n):
            var row = Int(order.unsafe_load(i))
            for c in range(c0, c1):
                x.unsafe_store(row * nrhs + c, work.unsafe_load(i * nrhs + c))


def _estimate_host(f: F32Ptr, order: I32Ptr, probes: F32Ptr, state: F32Ptr, room: F32Ptr, n: Int, turned: Bool):
    """One matrix's estimate; `room`: 4 n words."""
    var v = room
    var signs = room.unsafe_offset(n)
    var unit = room.unsafe_offset(2 * n)
    var work = room.unsafe_offset(3 * n)
    _solve_columns(f, order, probes, v, work, n, 1, 0, 1, turned)
    lus_first_unit(v, signs, state, n)
    for _ in range(_STEPS):
        if state.unsafe_load(_END) != _GOING:
            break
        _solve_columns(f, order, signs, v, work, n, 1, 0, 1, not turned)
        lus_steep_unit(v, unit, state, n)
        if state.unsafe_load(_END) != _GOING:
            break
        _solve_columns(f, order, unit, v, work, n, 1, 0, 1, turned)
        lus_found_unit(v, signs, state, n)
    _solve_columns(f, order, probes.unsafe_offset(n), v, work, n, 1, 0, 1, turned)
    lus_last_unit(v, state, n)


def _group_host(g: _Group, maps: I32Ptr, found: F32Ptr):
    var n = g.n
    var nrhs = g.nrhs
    var items = g.items
    var kinds = g.kinds
    var part = g.part
    var turned = g.turned
    var inverts = g.inverts
    var cells = n * n
    var per = n * nrhs
    var most = _chunks(n)
    var fl = List[Float32](unsafe_uninit_length=kinds * cells)
    var ordl = List[Int32](unsafe_uninit_length=kinds * n)
    var pivl = List[Int32](unsafe_uninit_length=kinds * n)
    var rowl = List[Int32](unsafe_uninit_length=kinds * most)
    var each = LUR_SCAL + most + 4 * n
    var rooml = List[Float32](unsafe_uninit_length=kinds * each)
    var workl = List[Float32](unsafe_uninit_length=items * per if turned else 1)
    var pos = g.pos
    var rootl = List[Float32](unsafe_uninit_length=kinds * n if pos else 1)
    var probes_l = _probe_words(n)
    var eye = List[Float32](length=cells if inverts else 1, fill=Float32(0))
    if inverts:
        for i in range(n):  # small-loop(the identity's diagonal)
            eye[i * n + i] = Float32(1)
    var a = F32Ptr(unsafe_from_address=g.a_at)
    var b = F32Ptr(unsafe_from_address=Int(eye.unsafe_ptr()) if inverts else g.b_at)
    var x = F32Ptr(unsafe_from_address=g.x_at)
    var f = F32Ptr(unsafe_from_address=Int(fl.unsafe_ptr()))
    var order = I32Ptr(unsafe_from_address=Int(ordl.unsafe_ptr()))
    var piv = I32Ptr(unsafe_from_address=Int(pivl.unsafe_ptr()))
    var row = I32Ptr(unsafe_from_address=Int(rowl.unsafe_ptr()))
    var room = F32Ptr(unsafe_from_address=Int(rooml.unsafe_ptr()))
    var work = F32Ptr(unsafe_from_address=Int(workl.unsafe_ptr()))
    var probes = F32Ptr(unsafe_from_address=Int(probes_l.unsafe_ptr()))
    var root = F32Ptr(unsafe_from_address=Int(rootl.unsafe_ptr()))

    def matrix(k: Int) {imm a, imm f, imm order, imm piv, imm row, imm room, imm probes, imm maps, imm found, imm items,
                        imm kinds, imm n, imm cells, imm most, imm each, imm part, imm turned, imm inverts, imm pos, imm root}:
        var source = a.unsafe_offset(Int(maps.unsafe_load(2 * items + k)) * cells)
        var own = f.unsafe_offset(k * cells)
        for i in range(n):
            for j in range(n):
                var at = part_source(part, n, i, j)
                own.unsafe_store(i * n + j, source.unsafe_load(at) if at >= 0 else Float32(0))
        var state = found.unsafe_offset(kinds + k * LUS_STATE)
        var mine = room.unsafe_offset(k * each)
        var rest = mine.unsafe_offset(LUR_SCAL + most)
        for j in range(n):
            rest.unsafe_store(j, lus_size_unit(own, j * n if turned else j, 1 if turned else n, n))
        state.unsafe_store(_MATRIX, lus_most_unit(rest, n))
        if pos:
            var roots = root.unsafe_offset(k * n)
            for j in range(n):
                var pivot = pos_cell(own, j, j, n)
                if not (pivot > Float32(0)):
                    found.unsafe_store(k, Float32(j + 1))
                    return  # (not positive definite: nothing of its answer is read)
                var top = pos_root(pivot)
                roots.unsafe_store(j, top)
                for i in range(j + 1, n):
                    own.unsafe_store(i * n + j, trsm_div(pos_cell(own, i, j, n), top))
            if not inverts:
                pos_estimate_unit(own, roots, probes, state, rest, n)
            return
        var turns = piv.unsafe_offset(k * n)
        _factor_host(own, turns, found.unsafe_offset(k), mine, mine.unsafe_offset(LUR_SCAL), row.unsafe_offset(k * most), n, n)
        if found.unsafe_load(k) != Float32(0):
            return  # (singular: nothing of its answer is read)
        for i in range(n):
            order.unsafe_store(k * n + i, Int32(lu_perm_src(turns, i)))
        if not inverts:
            _estimate_host(own, order.unsafe_offset(k * n), probes, state, rest, n, turned)

    host_parallelize(matrix, kinds, kinds * cells * n)
    var slices = (nrhs + LUS_COLS - 1) // LUS_COLS

    def answer(t: Int) {imm f, imm order, imm b, imm x, imm work, imm maps, imm found, imm items, imm n, imm nrhs, imm cells,
                        imm per, imm slices, imm turned, imm pos, imm root}:
        var m = t // slices
        var k = Int(maps.unsafe_load(m))
        if found.unsafe_load(k) != Float32(0):
            return
        var c0 = (t - m * slices) * LUS_COLS
        var c1 = min(nrhs, c0 + LUS_COLS)
        var own = x.unsafe_offset(m * per)
        var rhs = b.unsafe_offset(Int(maps.unsafe_load(items + m)) * per)
        if pos:
            for c in range(c0, c1):
                for i in range(n):
                    own.unsafe_store(i * nrhs + c, rhs.unsafe_load(i * nrhs + c))
                pos_solve_unit(f.unsafe_offset(k * cells), root.unsafe_offset(k * n), own.unsafe_offset(c), nrhs, n)
        else:
            _solve_columns(f.unsafe_offset(k * cells), order.unsafe_offset(k * n), rhs, own, work.unsafe_offset(m * per if turned else 0), n,
                           nrhs, c0, c1, turned)
        for i in range(n):
            for c in range(c0, c1):
                own.unsafe_store(i * nrhs + c, lu_result_word(own.unsafe_load(i * nrhs + c)))

    host_parallelize(answer, items * slices, items * per * n)
    if inverts:

        def size(k: Int) {imm x, imm room, imm found, imm kinds, imm n, imm per, imm each}:
            var mine = room.unsafe_offset(k * each)
            for j in range(n):
                mine.unsafe_store(j, lus_size_unit(x.unsafe_offset(k * per), j, n, n))
            found.unsafe_store(kinds + k * LUS_STATE + _FOUND, lus_most_unit(mine, n))

        host_parallelize(size, kinds, kinds * per)  # (an inverse each: the systems are the matrices)
    # every list is read or written through its pointer by the tasks above
    _ = len(fl)
    _ = len(ordl)
    _ = len(pivl)
    _ = len(rowl)
    _ = len(rooml)
    _ = len(workl)
    _ = len(rootl)
    _ = len(probes_l)
    _ = len(eye)


# ---------------------------------------------------------------- the device column


def lus_take_kernel(a: F32Ptr, maps: I32Ptr, f: F32Ptr, from_at: Int64, n: Int64, part: Int64, total: Int64):
    """Each matrix's part, from the array a into the words its factor will take."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var k = t // (nn * nn)
        var c = t - k * nn * nn
        var i = c // nn
        var at = part_source(Int(part), nn, i, c - i * nn)
        f.unsafe_store(t, a.unsafe_load(Int(maps.unsafe_load(Int(from_at) + k)) * nn * nn + at) if at >= 0 else Float32(0))


def lus_size_kernel(a: F32Ptr, sizes: F32Ptr, n: Int64, turned: Int64, total: Int64):
    """The size of one column (`turned`: row) of one matrix."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var k = t // nn
        var j = t - k * nn
        sizes.unsafe_store(t, lus_size_unit(a, k * nn * nn + (j * nn if turned != 0 else j), 1 if turned != 0 else nn, nn))


def lus_most_kernel(sizes: F32Ptr, state: F32Ptr, n: Int64, word: Int64, kinds: Int64):
    var k = launch_tid()
    if k < Int(kinds):
        state.unsafe_store(k * LUS_STATE + Int(word), lus_most_unit(sizes.unsafe_offset(k * Int(n)), Int(n)))


def lus_order_kernel(piv: I32Ptr, order: I32Ptr, n: Int64, total: Int64):
    var t = launch_tid()
    if t < Int(total):
        var k = t // Int(n)
        order.unsafe_store(t, Int32(lu_perm_src(piv.unsafe_offset(k * Int(n)), t - k * Int(n))))


def lus_load_kernel(rhs: F32Ptr, order: I32Ptr, maps: I32Ptr, into: F32Ptr, f_at: Int64, r_at: Int64, n: Int64, nrhs: Int64,
                    turned: Int64, total: Int64):
    """Each system's right-hand side, its rows in the factor's order (`turned`: in their own)."""
    var t = launch_tid()
    if t < Int(total):
        var per = Int(n) * Int(nrhs)
        var m = t // per
        var i = (t - m * per) // Int(nrhs)
        var c = t - m * per - i * Int(nrhs)
        if turned == 0:
            i = Int(order.unsafe_load(Int(maps.unsafe_load(Int(f_at) + m)) * Int(n) + i))
        into.unsafe_store(t, rhs.unsafe_load(Int(maps.unsafe_load(Int(r_at) + m)) * per + i * Int(nrhs) + c))


def lus_load_eye_kernel(order: I32Ptr, maps: I32Ptr, into: F32Ptr, n: Int64, total: Int64):
    """`lus_load_kernel` of the identity."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var m = t // (nn * nn)
        var i = (t - m * nn * nn) // nn
        var c = t - m * nn * nn - i * nn
        var one = Int(order.unsafe_load(Int(maps.unsafe_load(m)) * nn + i)) == c
        into.unsafe_store(t, Float32(1) if one else Float32(0))


def lus_scatter_kernel(work: F32Ptr, order: I32Ptr, maps: I32Ptr, x: F32Ptr, f_at: Int64, n: Int64, nrhs: Int64, total: Int64):
    """A turned system's answer, its rows back in their own order."""
    var t = launch_tid()
    if t < Int(total):
        var per = Int(n) * Int(nrhs)
        var m = t // per
        var i = (t - m * per) // Int(nrhs)
        var c = t - m * per - i * Int(nrhs)
        var row = Int(order.unsafe_load(Int(maps.unsafe_load(Int(f_at) + m)) * Int(n) + i))
        x.unsafe_store(m * per + row * Int(nrhs) + c, work.unsafe_load(t))


def lus_diag_kernel(f: F32Ptr, maps: I32Ptr, x: F32Ptr, f_at: Int64, n: Int64, nrhs: Int64, tri: Int64, lo: Int64, hi: Int64):
    """`trs_tri_cols` on the rows [lo, hi) of one column of one system, a block of threads a column and a thread a row: at each step
    every row the finished one feeds takes its one fused multiply-add, and the next row to finish divides. The chain of a cell
    is the serial one's."""
    var s = stack_allocation[LUS_BLOCK, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var nn = Int(n)
    var w = Int(nrhs)
    var kind = Int(tri)
    var l0 = Int(lo)
    var h = Int(hi) - l0
    var m = Int(block_idx.x) // w
    var c = Int(block_idx.x) - m * w
    var r = Int(thread_idx.x)
    var i = l0 + r
    var live = r < h
    var divides = trs_divides(kind)
    var lu = f.unsafe_offset(Int(maps.unsafe_load(Int(f_at) + m)) * nn * nn)
    var own = x.unsafe_offset(m * nn * w)
    var forward = kind == 0 or kind == 2
    var d = Float32(0)
    if live:
        var start = own.unsafe_load(i * w + c)
        if divides:
            d = lu.unsafe_load(i * nn + i)
            if r == (0 if forward else h - 1):
                start = div0(ftz(start), d)
        s.unsafe_store(r, start)
    barrier()
    for q in range(h - 1):
        var done = q if forward else h - 1 - q
        if live and (r > done if forward else r < done):
            var held = trsm_step(ftz(trs_coef(lu, nn, kind, i, l0 + done)), ftz(s.unsafe_load(done)), ftz(s.unsafe_load(r)))
            if divides and r == (done + 1 if forward else done - 1):
                held = div0(ftz(held), d)
            s.unsafe_store(r, held)
        barrier()
    if live:
        own.unsafe_store(i * w + c, s.unsafe_load(r))


def lus_feed_kernel(f: F32Ptr, maps: I32Ptr, x: F32Ptr, f_at: Int64, n: Int64, nrhs: Int64, tri: Int64, lo: Int64, hi: Int64,
                    rows: Int64, total: Int64):
    """`trs_feed_cell` for every cell the finished rows [lo, hi) feed: the rows below them going forward, above them going back."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var w = Int(nrhs)
        var each = Int(rows) * w
        var m = t // each
        var i = (t - m * each) // w
        var c = t - m * each - i * w
        if tri == 0 or tri == 2:
            i += Int(hi)
        trs_feed_cell(f.unsafe_offset(Int(maps.unsafe_load(Int(f_at) + m)) * nn * nn), x.unsafe_offset(m * nn * w), nn, w, Int(tri), Int(lo), Int(hi), i, c)


def lus_first_kernel(v: F32Ptr, signs: F32Ptr, state: F32Ptr, n: Int64, kinds: Int64):
    var k = launch_tid()
    if k < Int(kinds):
        lus_first_unit(v.unsafe_offset(k * Int(n)), signs.unsafe_offset(k * Int(n)), state.unsafe_offset(k * LUS_STATE), Int(n))


def lus_steep_kernel(slopes: F32Ptr, unit: F32Ptr, state: F32Ptr, n: Int64, kinds: Int64):
    var k = launch_tid()
    if k < Int(kinds):
        lus_steep_unit(slopes.unsafe_offset(k * Int(n)), unit.unsafe_offset(k * Int(n)), state.unsafe_offset(k * LUS_STATE), Int(n))


def lus_found_kernel(v: F32Ptr, signs: F32Ptr, state: F32Ptr, n: Int64, kinds: Int64):
    var k = launch_tid()
    if k < Int(kinds):
        lus_found_unit(v.unsafe_offset(k * Int(n)), signs.unsafe_offset(k * Int(n)), state.unsafe_offset(k * LUS_STATE), Int(n))


def lus_last_kernel(v: F32Ptr, state: F32Ptr, n: Int64, kinds: Int64):
    var k = launch_tid()
    if k < Int(kinds):
        lus_last_unit(v.unsafe_offset(k * Int(n)), state.unsafe_offset(k * LUS_STATE), Int(n))


def pos_step_kernel(f: F32Ptr, root: F32Ptr, info: F32Ptr, n: Int64, j: Int64, total: Int64):
    """Column j of every Cholesky factor, one thread a row from the diagonal down. Each thread forms the pivot for itself, and the
    diagonal's goes to `root`: no word a thread of the step reads is written in it."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var col = Int(j)
        var each = nn - col
        var k = t // each
        var i = col + t - k * each
        var own = f.unsafe_offset(k * nn * nn)
        var pivot = pos_cell(own, col, col, nn)
        var top = pos_root(pivot)
        if i == col:
            root.unsafe_store(k * nn + col, top)
            if not (pivot > Float32(0)) and info.unsafe_load(k) == Float32(0):
                info.unsafe_store(k, Float32(col + 1))
        else:
            own.unsafe_store(i * nn + col, trsm_div(pos_cell(own, i, col, nn), top))


def pos_solve_kernel(f: F32Ptr, root: F32Ptr, maps: I32Ptr, x: F32Ptr, n: Int64, nrhs: Int64, total: Int64):
    """One right-hand side of one system a thread (module note), in place in x."""
    var t = launch_tid()
    if t < Int(total):
        var nn = Int(n)
        var w = Int(nrhs)
        var m = t // w
        var k = Int(maps.unsafe_load(m))
        pos_solve_unit(f.unsafe_offset(k * nn * nn), root.unsafe_offset(k * nn), x.unsafe_offset(m * nn * w + t - m * w), w, nn)


def pos_eye_kernel(x: F32Ptr, n: Int64, total: Int64):
    """The identity, a right-hand side of every system."""
    var t = launch_tid()
    if t < Int(total):
        var c = t % (Int(n) * Int(n))
        x.unsafe_store(t, Float32(1) if c // Int(n) == c % Int(n) else Float32(0))


def pos_estimate_kernel(f: F32Ptr, root: F32Ptr, probes: F32Ptr, state: F32Ptr, room: F32Ptr, n: Int64, kinds: Int64):
    """One matrix's whole estimate a thread."""
    var k = launch_tid()
    if k < Int(kinds):
        var nn = Int(n)
        pos_estimate_unit(f.unsafe_offset(k * nn * nn), root.unsafe_offset(k * nn), probes, state.unsafe_offset(k * LUS_STATE),
                          room.unsafe_offset(3 * k * nn), nn)


struct _Solver(Copyable, Movable):
    """What every solve of a group is given: the order and the factors' places in the index words."""
    var n: Int
    var f_at: Int   # where the systems' factors are named in the index words
    var items: Int
    var nrhs: Int

    def __init__(out self, n: Int, f_at: Int, items: Int, nrhs: Int):
        self.n = n
        self.f_at = f_at
        self.items = items
        self.nrhs = nrhs


def _tri_launches(ctx: DeviceContext, s: _Solver, f: F32Ptr, maps: I32Ptr, x: F32Ptr, tri: Int) raises:
    """One triangle of every system, LUS_BLOCK rows at a time in the order they finish."""
    var n = s.n
    var forward = tri == 0 or tri == 2
    var blocks = (n + LUS_BLOCK - 1) // LUS_BLOCK
    for q in range(blocks):  # driver-loop: over the triangle's blocks of rows
        var lo = (q if forward else blocks - 1 - q) * LUS_BLOCK
        var hi = min(n, lo + LUS_BLOCK)
        ctx.enqueue_function[lus_diag_kernel](f, maps, x, Int64(s.f_at), Int64(n), Int64(s.nrhs), Int64(tri), Int64(lo), Int64(hi),
                                              grid_dim=s.items * s.nrhs, block_dim=LUS_BLOCK)
        var rows = n - hi if forward else lo
        var owed = s.items * rows * s.nrhs
        if owed > 0:
            ctx.enqueue_function[lus_feed_kernel](f, maps, x, Int64(s.f_at), Int64(n), Int64(s.nrhs), Int64(tri), Int64(lo),
                                                  Int64(hi), Int64(rows), Int64(owed), grid_dim=_grid(owed), block_dim=LUR_TPB)


def _solve_launches(ctx: DeviceContext, s: _Solver, f: F32Ptr, order: I32Ptr, maps: I32Ptr, rhs: F32Ptr, r_at: Int, x: F32Ptr,
                    work: F32Ptr, turned: Bool) raises:
    """x of every system from the right-hand sides the index words at r_at name. `work`: as many words as x, used where `turned`."""
    var total = s.items * s.n * s.nrhs
    var into = work if turned else x
    ctx.enqueue_function[lus_load_kernel](rhs, order, maps, into, Int64(s.f_at), Int64(r_at), Int64(s.n), Int64(s.nrhs),
                                          Int64(1 if turned else 0), Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    _tri_launches(ctx, s, f, maps, into, 2 if turned else 0)
    _tri_launches(ctx, s, f, maps, into, 3 if turned else 1)
    if turned:
        ctx.enqueue_function[lus_scatter_kernel](work, order, maps, x, Int64(s.f_at), Int64(s.n), Int64(s.nrhs), Int64(total),
                                                 grid_dim=_grid(total), block_dim=LUR_TPB)


@always_inline
def _matrices_kept(ctx: DeviceContext, g: _Group, f: F32Ptr, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """A `fast` build's copy of the matrices, the last buffer of `hold`, for `_refined`: the factor is made in place. Nothing in an
    `identical` build, nor for turned systems, which are not refined."""
    comptime if LU_QFIX:
        from x_decomp.lu_stack_fast import lus_copy_launch
        if not g.turned:
            var wholeb = ctx.enqueue_create_buffer[DType.float32](g.kinds * g.n * g.n)
            lus_copy_launch(ctx, f, _dfp(wholeb), g.kinds * g.n * g.n)
            hold.append(wholeb^)


@always_inline
def _refined(ctx: DeviceContext, g: _Group, s: _Solver, f: F32Ptr, order: I32Ptr, maps: I32Ptr, b: F32Ptr, x: F32Ptr, total: Int,
             mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """A `fast` build's x += A^-1 (b - A x), the residual past float32 (x_decomp/qfix.mojo LU_QFIX), over what `_matrices_kept`
    left. Nothing in an `identical` build."""
    comptime if LU_QFIX:
        from x_decomp.lu_stack_fast import lus_add_launch, lus_residual_launches
        if not g.turned:
            var stepb = ctx.enqueue_create_buffer[DType.float32](total)
            var step = _dfp(stepb)
            lus_residual_launches(ctx, _dfp(hold[len(hold) - 1]), b, x, order, maps, step, g.n, g.nrhs, g.items, g.inverts)
            _tri_launches(ctx, s, f, maps, step, 0)
            _tri_launches(ctx, s, f, maps, step, 1)
            lus_add_launch(ctx, x, step, total)
            hold.append(stepb^)


def _group_device(g: _Group, maps_host: I32Ptr, maps_count: Int, found: F32Ptr) raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var n = g.n
    var kinds = g.kinds
    var cells = n * n
    var words = kinds * n
    var total = g.items * n * g.nrhs
    var hold_f = List[DeviceBuffer[DType.float32]]()
    var hold_i = List[DeviceBuffer[DType.int32]]()
    var hold_b = List[DeviceBuffer[DType.float32]]()  # the right-hand sides; a refinement's matrices and its step
    var ab = lent_words[DType.float32](ctx, g.a_at, g.a_span * cells, g.a_there)
    var mb = ctx.enqueue_create_buffer[DType.int32](maps_count)
    ctx.enqueue_copy(dst_buf=mb, src_ptr=maps_host)
    var fb = ctx.enqueue_create_buffer[DType.float32](kinds * cells)
    var pb = ctx.enqueue_create_buffer[DType.int32](words)
    var ob = ctx.enqueue_create_buffer[DType.int32](words)
    var vb = ctx.enqueue_create_buffer[DType.float32](words)
    var stateb = ctx.enqueue_create_buffer[DType.float32](kinds * LUS_STATE)
    stateb.enqueue_fill(Float32(0))
    var xb = answer_words[DType.float32](ctx, g.x_at, total, g.x_there)
    var workb = ctx.enqueue_create_buffer[DType.float32](total if g.turned else 1)
    var f = _dfp(fb)
    var maps = _dip(mb)
    var order = _dip(ob)
    var v = _dfp(vb)
    var state = _dfp(stateb)
    var x = _dfp(xb)
    ctx.enqueue_function[lus_take_kernel](_dfp(ab), maps, f, Int64(2 * g.items), Int64(n), Int64(g.part), Int64(kinds * cells),
                                          grid_dim=_grid(kinds * cells), block_dim=LUR_TPB)
    ctx.enqueue_function[lus_size_kernel](f, v, Int64(n), Int64(1 if g.turned else 0), Int64(words), grid_dim=_grid(words),
                                          block_dim=LUR_TPB)
    ctx.enqueue_function[lus_most_kernel](v, state, Int64(n), Int64(_MATRIX), Int64(kinds), grid_dim=_grid(kinds),
                                          block_dim=LUR_TPB)
    var systems = _Solver(n, 0, g.items, g.nrhs)
    var probe_words = _probe_words(n)  # (read by a queued upload: named past the drain)
    var b = f  # the right-hand sides, where there are any but the identity
    if not g.inverts:
        var bb = lent_words[DType.float32](ctx, g.b_at, g.b_span * n * g.nrhs, g.b_there)
        b = _dfp(bb)
        hold_b.append(bb^)
    if g.pos:
        _pos_launches(ctx, g, f, maps, order, b, x, total, Int(probe_words.unsafe_ptr()), state, hold_f)
    else:
        _matrices_kept(ctx, g, f, hold_b)
        _factor_launches(ctx, fb, pb, kinds, n, n, hold_f, hold_i)  # (its first held buffer: the singular diagonals)
        ctx.enqueue_function[lus_order_kernel](_dip(pb), order, Int64(n), Int64(words), grid_dim=_grid(words), block_dim=LUR_TPB)
        if g.inverts:
            ctx.enqueue_function[lus_load_eye_kernel](order, maps, x, Int64(n), Int64(total), grid_dim=_grid(total),
                                                      block_dim=LUR_TPB)
            _tri_launches(ctx, systems, f, maps, x, 0)
            _tri_launches(ctx, systems, f, maps, x, 1)
        else:
            _solve_launches(ctx, systems, f, order, maps, b, g.items, x, _dfp(workb), g.turned)
        _refined(ctx, g, systems, f, order, maps, b, x, total, hold_b)
        if not g.inverts:
            _estimate_launches(ctx, g, f, order, maps, Int(probe_words.unsafe_ptr()), v, state, hold_f)
    if g.inverts:
        # (an inverse each: the systems are the matrices)
        ctx.enqueue_function[lus_size_kernel](x, v, Int64(n), Int64(0), Int64(words), grid_dim=_grid(words), block_dim=LUR_TPB)
        ctx.enqueue_function[lus_most_kernel](v, state, Int64(n), Int64(_FOUND), Int64(kinds), grid_dim=_grid(kinds),
                                              block_dim=LUR_TPB)
    ctx.enqueue_function[lur_finish_kernel](x, Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    answer_land[DType.float32](ctx, xb, g.x_at, total, g.x_there, MEMBER_F32)
    ctx.enqueue_copy(dst_ptr=found, src_buf=hold_f[0])
    ctx.enqueue_copy(dst_ptr=found.unsafe_offset(kinds), src_buf=stateb)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = len(probe_words)
    _ = ab^
    _ = mb^
    _ = fb^
    _ = pb^
    _ = ob^
    _ = vb^
    _ = stateb^
    _ = xb^
    _ = workb^
    _ = hold_f^
    _ = hold_i^
    _ = hold_b^


def _pos_launches(ctx: DeviceContext, g: _Group, f: F32Ptr, maps: I32Ptr, order: I32Ptr, b: F32Ptr, x: F32Ptr, total: Int,
                  probes_at: Int, state: F32Ptr, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """The Cholesky factors in place in f, every system's x and, where the call does not make the inverses, every estimate. The
    first buffer that goes into `hold` is the matrices' failed minors. `order` is not read."""
    var n = g.n
    var kinds = g.kinds
    var columns = g.items * g.nrhs
    var infob = ctx.enqueue_create_buffer[DType.float32](kinds)
    infob.enqueue_fill(Float32(0))
    var rootb = ctx.enqueue_create_buffer[DType.float32](kinds * n)
    var info = _dfp(infob)
    var root = _dfp(rootb)
    hold.append(infob^)
    hold.append(rootb^)
    for j in range(n):  # driver-loop: over the factor's columns
        var rows = kinds * (n - j)
        ctx.enqueue_function[pos_step_kernel](f, root, info, Int64(n), Int64(j), Int64(rows), grid_dim=_grid(rows), block_dim=LUR_TPB)
    if g.inverts:
        ctx.enqueue_function[pos_eye_kernel](x, Int64(n), Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    else:  # (every row in its own place, as a turned system's)
        ctx.enqueue_function[lus_load_kernel](b, order, maps, x, Int64(0), Int64(g.items), Int64(n), Int64(g.nrhs), Int64(1),
                                              Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    ctx.enqueue_function[pos_solve_kernel](f, root, maps, x, Int64(n), Int64(g.nrhs), Int64(columns), grid_dim=_grid(columns),
                                           block_dim=LUR_TPB)
    if not g.inverts:
        var probeb = lent_words[DType.float32](ctx, probes_at, 2 * n, False)
        var roomb = ctx.enqueue_create_buffer[DType.float32](3 * kinds * n)
        ctx.enqueue_function[pos_estimate_kernel](f, root, _dfp(probeb), state, _dfp(roomb), Int64(n), Int64(kinds),
                                                  grid_dim=_grid(kinds), block_dim=LUR_TPB)
        hold.append(probeb^)
        hold.append(roomb^)


def _estimate_launches(ctx: DeviceContext, g: _Group, f: F32Ptr, order: I32Ptr, maps: I32Ptr, probes_at: Int, v: F32Ptr,
                       state: F32Ptr, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """Every matrix's estimate, `_estimate_host`'s steps (module note), from `_probe_words` at host address probes_at, which the
    caller keeps until its wait. The scratch goes into `hold`."""
    var n = g.n
    var kinds = g.kinds
    var own = 2 * g.items + kinds  # the index words 0 .. kinds - 1; the zeros and the ones follow
    var probeb = lent_words[DType.float32](ctx, probes_at, 2 * n, False)
    var signb = ctx.enqueue_create_buffer[DType.float32](kinds * n)
    var unitb = ctx.enqueue_create_buffer[DType.float32](kinds * n)
    unitb.enqueue_fill(Float32(0))  # (a matrix whose estimate ended before its first step solves with it, and reads nothing)
    var workb = ctx.enqueue_create_buffer[DType.float32](kinds * n)
    var probes = _dfp(probeb)
    var signs = _dfp(signb)
    var unit = _dfp(unitb)
    var work = _dfp(workb)
    var s = _Solver(n, own, kinds, 1)
    var grid = _grid(kinds)
    _solve_launches(ctx, s, f, order, maps, probes, own + kinds, v, work, g.turned)
    ctx.enqueue_function[lus_first_kernel](v, signs, state, Int64(n), Int64(kinds), grid_dim=grid, block_dim=LUR_TPB)
    for _ in range(_STEPS if n > 1 else 0):  # driver-loop: over the steps of the estimate
        _solve_launches(ctx, s, f, order, maps, signs, own, v, work, not g.turned)
        ctx.enqueue_function[lus_steep_kernel](v, unit, state, Int64(n), Int64(kinds), grid_dim=grid, block_dim=LUR_TPB)
        _solve_launches(ctx, s, f, order, maps, unit, own, v, work, g.turned)
        ctx.enqueue_function[lus_found_kernel](v, signs, state, Int64(n), Int64(kinds), grid_dim=grid, block_dim=LUR_TPB)
    _solve_launches(ctx, s, f, order, maps, probes, own + 2 * kinds, v, work, g.turned)
    ctx.enqueue_function[lus_last_kernel](v, state, Int64(n), Int64(kinds), grid_dim=grid, block_dim=LUR_TPB)
    hold.append(probeb^)
    hold.append(signb^)
    hold.append(unitb^)
    hold.append(workb^)
