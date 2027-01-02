# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF linalg.eig, eigvals, schur AND hessenberg (lane w729, 2026-12-23) on the host column and on this library's
GPU: a stack of nb real matrices of order n, over the word W (lane S10e: float32, or a binary64 number in 64 bits), through the one body decomposition/eig_general_cells.mojo (its
module note names the steps). Every unit is a function of that file, called by the host's tasks and by the kernels
alike, so the host column and every GPU column make the same words.

schur's sort and complex form are decomposition/schur_order_cells.mojo's, run here after the iteration; the generalized
problem (b given) is decomposition/qz_run.mojo's, on this file's helpers.

THE HOST COLUMN. A stack is one task per matrix over the host's cores; a single matrix runs on the calling thread and
splits its own lines over the cores (core/host_parallel.mojo runs a split inside a task serially, so the two never
multiply). The lines of a reduction step, the columns a sweep's batch leaves and the lines it owes at its end are split;
only the reflectors along the diagonal are one chain (eig_general_cells.mojo THE SWEEP IN BATCHES).

THE GPU. One launch per stage over the whole stack: the scale, the balancing passes, three launches per reduction step
(the reflector; its columns; its rows and those of Z), then the QR iteration as rounds, each one block per matrix for
the sweep's batches inside the window and one thread per line for every line the sweep owes afterwards, then (sort) the
order's rounds, one thread per matrix and one per line, then one thread per eigenvector or word. The host reads one
thing between the upload and the answers: the problems' state words, once every GE_ROUNDS_PER_READ rounds (how many
rounds a matrix needs is known only by running them; a finished matrix's rounds return at once), so one read per 16
sweeps and none per batch or step. Host loops on the GPU path are over the reduction's steps and the rounds.

CARE: nothing runs for a caller that did not ask for it: Z only for Schur vectors, Q or eigenvectors, the balancing
only for eig and eigvals, the lines outside the window only when the whole T or Z is wanted, the order only with sort.
No state: a second binary compiling this file holds nothing; the device context is the tridiagonal functions'
(decomposition/tridiag_fn_run.mojo TD_CTX_SLOT)."""
from std.math import ceildiv
from std.memory import unsafe_memset_zero
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import LentAnswers
from core.fn_entry_kit import FnResult, FN_F32, FN_F64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.neural_context import process_ctx
from core.width_words import ueq
from decomposition.eig_general_cells import (
    GE_BALANCE_SWEEPS, GE_FAILED, GE_HOST_STEPS, GE_NONE, GE_STATE, GE_STEPS, GE_ST_BOTTOM, GE_ST_COMPLEX, GE_ST_DONE,
    GE_ST_KIND, GE_ST_START, GE_ST_TOP, GE_ST_WIN, GE_SWEEP, ge_advance, ge_balance_cell, ge_balance_unit,
    ge_batch_edge, ge_chase, ge_far_unit, ge_fold_exponent, ge_house, ge_house_columns, ge_house_line, ge_round,
    ge_row_max, ge_sweep_columns, ge_vector_unit, ge_work_words,
)
from decomposition.schur_order_cells import (
    SO_AT, SO_CROSSED, SO_DONE, SO_NONE, SO_REFUSED, SO_SDIM, SO_STATE, SO_WORK, so_advance, so_complex_cell,
    so_complex_z, so_far_unit, so_partner, so_unitary_unit,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT, td_answer, td_source
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.width_cells import WordPtr, tw_int, tw_ldexp as tf_ldexp

#: threads per block: one thread per line or cell (no shared memory), and the team of a sweep
comptime GE_TPB = 64
comptime GE_TEAM = 256
#: Rounds between two reads of the state words. A read waits for the queue, tens of microseconds; a round of a small
#: matrix is a launch or two, so a read per round would double the time of small problems, and a matrix of order n
#: needs about 2 n rounds, so at most 15 empty rounds are launched past the last one that works.
comptime GE_ROUNDS_PER_READ = 16
#: a caller's words in `GeRun.parts` (a struct field's pointer names no AnyOrigin)
comptime GePart = MutPointer[Float32, MutUntrackedOrigin]


struct GeRun(Movable):
    """One call (the entry fills it): the stack at `a` (nb x n x n float32 words, read only) and what is wanted."""
    var nb: Int
    var n: Int
    var a: Int
    var b: Int  # the generalized problem's second stack, 0 without one (decomposition/qz_run.mojo)
    var sort: Int  # schur: SO_NONE, or the condition's code
    var complex: Bool  # schur: the complex form
    var eigen: Bool  # eig / eigvals: balance, eigenvalues out
    var schur: Bool  # run the QR iteration (False: hessenberg)
    var wantt: Bool  # the whole quasi-triangular T is needed
    var wantz: Bool  # the orthogonal factor is needed
    var left: Bool
    var right: Bool
    var homogeneous: Bool
    var values: Bool  # qz's run of a pencil: alpha and beta wanted too (decomposition/qz_run.mojo PENCIL)
    var batch: List[Int]
    #: schur's complex form of one matrix with its parts apart, on the host column (lane w778): n x n words of the caller's
    #: for Re T, Im T, Re Z and Im Z, written in place of the fields; empty: the fields, (re, im) pairs
    var parts: List[GePart]
    #: the same on a GPU column (lane w924a): the device buffers of T and of Z, 2 n x n words each, the imaginary part behind
    #: the real one, which the launch writes; nothing comes home, and the run makes no field. One buffer, for eig: the right
    #: vectors of one matrix or pencil, 2 n x n words (n x n of them written when every eigenvalue is real, which the
    #: field's dtype then says), in place of their field; the eigenvalues are a host field wherever a and b lie
    var wholes: List[DeviceBuffer[DType.float32]]
    #: lanes w910a and w924a, a GPU's run alone: bit 0 `a`, bit 1 `b` lies on the device (read there, never written), and
    #: then every array answer that is a field, but schur's counts, stays there. 0: a call given host arrays
    var there: Int
    #: a pencil's answers in device memory (decomposition/qz_form_run.mojo): the address of each field by its number, 0 for
    #: one that is not wanted; empty: host fields
    var answers: List[Int]

    def __init__(out self):
        self.parts = List[GePart]()
        self.wholes = List[DeviceBuffer[DType.float32]]()
        self.there = 0
        self.answers = List[Int]()
        self.nb = 0
        self.n = 0
        self.a = 0
        self.b = 0
        self.sort = SO_NONE
        self.complex = False
        self.eigen = False
        self.schur = False
        self.wantt = False
        self.wantz = False
        self.left = False
        self.right = False
        self.homogeneous = False
        self.values = False
        self.batch = List[Int]()


# (a list's words for the tasks and the queued copies, which name the list again after their join or wait)
@always_inline
def _fp[W: DType, //](l: List[Scalar[W]]) -> WordPtr[W]:
    return WordPtr[W](unsafe_from_address=Int(l.unsafe_ptr()))


@always_inline
def _ip(l: List[Int32]) -> I32Ptr:
    return I32Ptr(unsafe_from_address=Int(l.unsafe_ptr()))


def _shape(batch: List[Int], first: Int, second: Int) -> List[Int]:
    """The stack's extents, then (first, second), or (second,) when first is 0."""
    var shape = batch.copy()
    if first > 0:
        shape.append(first)
    shape.append(second)
    return shape^


def _state_words(nb: Int, n: Int) -> List[Int32]:
    """The state before the iteration: the whole matrix active."""
    var st = List[Int32](length=nb * GE_STATE, fill=Int32(0))
    for b in range(nb):  # small-loop(the stack's matrices: one word each, once per call)
        st[b * GE_STATE + GE_ST_BOTTOM] = Int32(n - 1)
    return st^


def _order_words(nb: Int) -> List[Int32]:
    """The order's state before its first round."""
    var so = List[Int32](length=nb * SO_STATE, fill=Int32(0))
    for b in range(nb):  # small-loop(the stack's matrices: one word each, once per call)
        so[b * SO_STATE + SO_AT] = Int32(-1)
    return so^


def _order_settle(run: GeRun, so: List[Int32], mut fields: FnResult) raises:
    """After the order: SciPy's two refusals, and sdim (int64, one number per matrix of the stack)."""
    for b in range(run.nb):  # small-loop(the stack's matrices: one word each, once per call)
        var done = Int(so[b * SO_STATE + SO_DONE])
        if done == SO_REFUSED:
            raise Error("LinAlgError: Eigenvalues could not be separated for reordering.")
        if done == SO_CROSSED:
            raise Error("LinAlgError: Leading eigenvalues do not satisfy sort condition.")
    var sdim = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(2, run.batch))
    for b in range(run.nb):  # small-loop(the stack's matrices: one word each, once per call)
        sdim[unsafe_offset=b] = Int64(so[b * SO_STATE + SO_SDIM])


def _settle(run: GeRun, st: List[Int32]) raises -> Bool:
    """After the iteration: every matrix converged (else SciPy's LinAlgError), and whether any eigenvalue is
    complex."""
    var found = False
    for b in range(run.nb):  # small-loop(the stack's matrices: two words each, once per call)
        if Int(st[b * GE_STATE + GE_ST_DONE]) == GE_FAILED:
            if run.eigen:
                raise Error("LinAlgError: mojolearn.linalg.eig: the QR iteration did not converge for slice "
                    + String(b))
            raise Error("LinAlgError: Schur form not found. Possibly ill-conditioned.")
        if st[b * GE_STATE + GE_ST_COMPLEX] != 0:
            found = True
    return found


@always_inline
def _w_unit[W: DType](t: Int, n: Int, rows: Int, wr: WordPtr[W], wi: WordPtr[W], ex: I32Ptr, w: WordPtr[W]):
    """Unit t of the eigenvalue answer: `rows` rows of n (re, im) pairs per matrix, the eigenvalues with the scale
    undone, then (homogeneous) ones."""
    var b = t // (rows * n)
    var at = t - b * rows * n
    if at < n:
        var e = -Int(ex.unsafe_load(b))
        w.unsafe_store(2 * t, tf_ldexp(wr.unsafe_load(b * n + at), e))
        w.unsafe_store(2 * t + 1, tf_ldexp(wi.unsafe_load(b * n + at), e))
    else:
        w.unsafe_store(2 * t, tw_int[W](1))
        w.unsafe_store(2 * t + 1, tw_int[W](0))


# ---------------------------------------------------------------- the host column


def _host_scale[W: DType](src: WordPtr[W], h: WordPtr[W], n: Int, k: Int):
    """h = src 2^k (src may be h)."""

    def scale_task(r: Int) {imm src, imm h, imm n, imm k}:
        for t in range(r * n, (r + 1) * n):  # parallel: this task's row
            h.unsafe_store(t, tf_ldexp(src.unsafe_load(t), k))

    host_parallelize(scale_task, n, n * n)


def _host_prepare[W: DType](src: WordPtr[W], h: WordPtr[W], n: Int, rows: WordPtr[W]) -> Int:
    """h = src scaled; answers the scale's exponent."""

    def row_task(r: Int) {imm src, imm n, imm rows}:
        rows.unsafe_store(r, ge_row_max(src, n, r))

    host_parallelize(row_task, n, n * n)
    var k = ge_fold_exponent(rows, n)
    _host_scale(src, h, n, k)
    return k


def _host_balance[W: DType](h: WordPtr[W], g: I32Ptr, d: I32Ptr, n: Int):
    """The balancing passes; the first one that changes nothing ends them (the later ones would change nothing)."""
    var cells = n * n
    for _ in range(GE_BALANCE_SWEEPS):  # driver-loop: over the balancing passes

        def sums(i: Int) {imm h, imm g, imm d, imm n}:
            ge_balance_unit(h, g, d, n, i)

        host_parallelize(sums, n, 2 * cells)
        var changed = False
        for i in range(n):  # small-loop(one exponent per row)
            if g.unsafe_load(i) != Int32(0):
                changed = True
        if not changed:
            break

        def apply(i: Int) {imm h, imm g, imm n}:
            for t in range(i * n, (i + 1) * n):  # parallel: this task's row
                ge_balance_cell(h, g, n, t)

        host_parallelize(apply, n, cells)


def _host_reduce[W: DType](h: WordPtr[W], z: WordPtr[W], n: Int, wantz: Bool, rf: WordPtr[W]):
    """The Hessenberg reduction, Z accumulated from the identity. rf (`ge_work_words`): the reflector, then n running
    sums, its last word tau."""
    if wantz:
        for r in range(n):  # small-loop(the identity's diagonal; the words are zero)
            z.unsafe_store(r * n + r, tw_int[W](1))
    var sums = rf.unsafe_offset(n)
    var tau_at = rf.unsafe_offset(3 * n)
    for k in range(n - 2):  # driver-loop: over the reduction's steps (each reflector reads the last one's answer)
        ge_house(h, rf, tau_at, n, k, k + 1)
        var tau = tau_at.unsafe_load(0)
        if ueq(tau, tw_int[W](0)):
            continue
        var m = n - k - 1
        var tasks = host_predict_task_count_work(m, 4 * m * m)
        var chunk = host_predict_chunk(m, tasks)

        def columns(t: Int) {imm h, imm rf, imm tau, imm n, imm k, imm chunk, imm sums}:
            var lo = k + 1 + t * chunk
            ge_house_columns(h, rf, tau, n, k + 1, lo, min(lo + chunk, n), sums)

        host_parallelize(columns, tasks)
        var lines = 2 * n if wantz else n

        def rows(t: Int) {imm h, imm z, imm rf, imm tau, imm n, imm k}:
            ge_house_line(h.unsafe_offset(t * n) if t < n else z.unsafe_offset((t - n) * n), 1, rf, tau, n, k + 1)

        host_parallelize(rows, lines, 4 * m * lines)


def _host_iterate[W: DType](h: WordPtr[W], z: WordPtr[W], n: Int, wantt: Bool, wantz: Bool, wr: WordPtr[W], wi: WordPtr[W], st: I32Ptr,
                            rf: WordPtr[W]):
    """The QR iteration to the end of one matrix: the rounds of `ge_round`, their lines split over the cores."""
    var last = 3 * n if wantz else 2 * n
    while st.unsafe_load(GE_ST_DONE) == Int32(0):  # driver-loop: over the sweeps (each starts from the last one's words)
        ge_advance(h, n, wr, wi, st, rf)
        var kind = Int(st.unsafe_load(GE_ST_KIND))
        if kind == GE_NONE:
            continue
        var top = Int(st.unsafe_load(GE_ST_TOP))
        var m = Int(st.unsafe_load(GE_ST_START))
        var bottom = Int(st.unsafe_load(GE_ST_WIN))
        var steps = 1
        # a block's rotation is owed to T's columns too; a sweep's batches take the columns right of the window along
        var first = 0 if wantt else n
        if kind == GE_SWEEP:
            first = n
            steps = bottom - m
            var end_column = n if wantt else bottom + 1
            var k0 = m
            while k0 < bottom:  # driver-loop: over the sweep's batches (each reads the last one's words)
                var k1 = min(k0 + GE_HOST_STEPS, bottom)
                ge_chase(h, n, k0, k1, top, m, bottom, rf)
                var from_column = ge_batch_edge(k1, bottom) + 1
                var columns = end_column - from_column
                if columns > 0:
                    var parts = host_predict_task_count_work(columns, 10 * (k1 - k0) * columns)
                    var each = host_predict_chunk(columns, parts)

                    def near(t: Int) {imm h, imm n, imm k0, imm k1, imm from_column, imm end_column, imm each,
                                      imm bottom, imm rf}:
                        var lo = from_column + t * each
                        ge_sweep_columns(h, n, k0, k1, lo, min(lo + each, end_column), bottom, rf)

                    host_parallelize(near, parts)
                k0 = k1
        var count = last - first
        var tasks = host_predict_task_count_work(count, 10 * steps * count)
        var chunk = host_predict_chunk(count, tasks)

        def lines(t: Int) {imm h, imm z, imm n, imm wantt, imm wantz, imm st, imm rf, imm first, imm last, imm chunk}:
            for u in range(first + t * chunk, min(first + (t + 1) * chunk, last)):  # parallel: this task's lines
                ge_far_unit[GE_HOST_STEPS](u, n, h, z, st, rf, wantt, wantz)

        host_parallelize(lines, tasks)


def _host_order(h: F32Ptr, z: F32Ptr, n: Int, sort: Int, ex: Int, level: Float32, so: I32Ptr, ws: F32Ptr):
    """schur's sort on one matrix, round by round (decomposition/schur_order_cells.mojo)."""
    while so.unsafe_load(SO_DONE) == Int32(0):  # driver-loop: over the order's rounds
        so_advance(h, n, sort, ex, level, so, ws)

        def lines(t: Int) {imm h, imm z, imm n, imm so, imm ws}:
            so_far_unit(t, n, h, z, so, ws)

        host_parallelize(lines, 3 * n, 64 * 3 * n)


def _host_complex(run: GeRun, h: F32Ptr, z: F32Ptr, p: F32Ptr, q: F32Ptr, ex: I32Ptr, mut fields: FnResult) raises:
    """schur's complex form: T and Z written whole, one task per row of the answers. p, q: nb n words each."""
    var n = run.n
    var cells = n * n
    var rows = run.nb * n
    var apart = len(run.parts) == 4
    var step = 1 if apart else 2
    var tr: F32Ptr
    var ti: F32Ptr
    var zr: F32Ptr
    var zi: F32Ptr
    if apart:
        tr = run.parts[0].unsafe_origin_cast[MutAnyOrigin]()
        ti = run.parts[1].unsafe_origin_cast[MutAnyOrigin]()
        zr = run.parts[2].unsafe_origin_cast[MutAnyOrigin]()
        zi = run.parts[3].unsafe_origin_cast[MutAnyOrigin]()
    else:
        tr = F32Ptr(unsafe_from_address=fields.alloc(0, _shape(run.batch, n, n)))
        ti = tr.unsafe_offset(1)
        zr = F32Ptr(unsafe_from_address=fields.alloc(1, _shape(run.batch, n, n)))
        zi = zr.unsafe_offset(1)

    def unitary(t: Int) {imm h, imm p, imm q, imm n, imm cells}:
        var b = t // n
        so_unitary_unit(h.unsafe_offset(b * cells), n, t - b * n, p.unsafe_offset(b * n), q.unsafe_offset(b * n))

    host_parallelize(unitary, rows, 8 * rows)

    def row(t: Int) {imm h, imm z, imm p, imm q, imm ex, imm tr, imm ti, imm zr, imm zi, imm step, imm n, imm cells}:
        var b = t // n
        var r = t - b * n
        var e = Int(ex.unsafe_load(b))
        var above = so_partner(h.unsafe_offset(b * cells), n, r)
        for c in range(n):  # parallel: this task's row of T and of Z
            var beside = so_partner(h.unsafe_offset(b * cells), n, c)
            var a = so_complex_cell(h.unsafe_offset(b * cells), n, r, c, above, beside, p.unsafe_offset(b * n), q.unsafe_offset(b * n), e)
            tr.unsafe_store(step * (t * n + c), a[0])
            ti.unsafe_store(step * (t * n + c), a[1])
            var v = so_complex_z(z.unsafe_offset(b * cells), n, r, c, beside, p.unsafe_offset(b * n), q.unsafe_offset(b * n))
            zr.unsafe_store(step * (t * n + c), v[0])
            zi.unsafe_store(step * (t * n + c), v[1])

    host_parallelize(row, rows, 12 * rows * n)


def _host_vectors[W: DType, //, LEFT: Bool, REAL: Bool](run: GeRun, h: WordPtr[W], z: WordPtr[W], d: I32Ptr, wr: WordPtr[W], wi: WordPtr[W],
                                                        dst: WordPtr[W]):
    """The left or right eigenvectors, one task per eigenvalue."""
    var n = run.n
    var cells = n * n
    comptime width = 1 if REAL else 2
    var total = run.nb * n
    var scratch = List[Scalar[W]](unsafe_uninit_length=total * 2 * n)
    var x = _fp(scratch)

    def vector(t: Int) {imm h, imm z, imm d, imm wr, imm wi, imm dst, imm x, imm n, imm cells}:
        var b = t // n
        ge_vector_unit[LEFT, REAL](t - b * n, n, h.unsafe_offset(b * cells), z.unsafe_offset(b * cells), x.unsafe_offset(t * 2 * n), d.unsafe_offset(b * n), wr.unsafe_offset(b * n),
                                   wi.unsafe_offset(b * n), dst.unsafe_offset(width * b * cells))

    host_parallelize(vector, total, 3 * cells * total)
    _ = len(scratch)  # read through its pointer by the tasks above


@always_inline
def _field[W: DType]() -> Int:
    """The dtype of an answer's words W."""
    return FN_F64 if W == DType.uint64 else FN_F32


def _single_only[W: DType](run: GeRun) raises:
    """schur's sort and complex form (decomposition/schur_order_cells.mojo) are float32's alone; their entry asks for no other."""
    if W != DType.float32 and (run.complex or run.sort != SO_NONE or len(run.wholes) > 0):
        raise Error("RuntimeError: mojolearn.linalg: schur's sort and complex form are made in float32")


def ge_run_host[W: DType = DType.float32](run: GeRun, mut fields: FnResult) raises:
    """The call on the host's cores (module note). W: the word a is read in and the answers are made in."""
    _single_only[W](run)
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var total = nb * cells
    var src = WordPtr[W](unsafe_from_address=run.a)
    var hl = List[Scalar[W]]()
    var zl = List[Scalar[W]]()
    # schur and hessenberg write their real factors where they are answered; eig keeps them to itself
    var held = run.eigen or run.complex
    var h: WordPtr[W]
    var z: WordPtr[W]
    if held:
        hl = List[Scalar[W]](unsafe_uninit_length=total)
        h = _fp(hl)
    else:
        h = WordPtr[W](unsafe_from_address=fields.alloc(0, _shape(run.batch, n, n)))
    if run.wantz and not held:
        z = WordPtr[W](unsafe_from_address=fields.alloc(1, _shape(run.batch, n, n)))
        unsafe_memset_zero(z, total)
    else:
        zl = List[Scalar[W]](length=total if run.wantz else 1, fill=tw_int[W](0))
        z = _fp(zl)
    var wrl = List[Scalar[W]](length=nb * n, fill=tw_int[W](0))
    var wil = List[Scalar[W]](length=nb * n, fill=tw_int[W](0))
    var rfl = List[Scalar[W]](length=nb * ge_work_words(n), fill=tw_int[W](0))
    var exl = List[Int32](length=nb, fill=Int32(0))
    var gl = List[Int32](length=nb * n, fill=Int32(0))
    var dl = List[Int32](length=nb * n, fill=Int32(0))
    var stl = _state_words(nb, n)
    var wr = _fp(wrl)
    var wi = _fp(wil)
    var rf = _fp(rfl)
    var ex = _ip(exl)
    var g = _ip(gl)
    var d = _ip(dl)
    var st = _ip(stl)
    var eigen = run.eigen
    var schur = run.schur
    var wantt = run.wantt
    var wantz = run.wantz
    var sort = run.sort
    var form = run.complex
    var sol = _order_words(nb if sort != SO_NONE else 0)
    var wsl = List[Float32](unsafe_uninit_length=nb * SO_WORK if sort != SO_NONE else 1)
    var so = _ip(sol)
    var ws = _fp(wsl)

    def problem(b: Int) {imm src, imm h, imm z, imm wr, imm wi, imm rf, imm ex, imm g, imm d, imm st, imm n, imm cells,
                         imm eigen, imm schur, imm wantt, imm wantz, imm sort, imm form, imm so, imm ws}:
        var hb = h.unsafe_offset(b * cells)
        var zb = z.unsafe_offset(b * cells) if wantz else z
        var work = rf.unsafe_offset(b * ge_work_words(n))
        ex.unsafe_store(b, Int32(_host_prepare(src.unsafe_offset(b * cells), hb, n, work)))
        if eigen:
            _host_balance(hb, g.unsafe_offset(b * n), d.unsafe_offset(b * n), n)
        _host_reduce(hb, zb, n, wantz, work)
        if schur:
            _host_iterate(hb, zb, n, wantt, wantz, wr.unsafe_offset(b * n), wi.unsafe_offset(b * n), st.unsafe_offset(b * GE_STATE), work)
        if sort != SO_NONE and Int(st.unsafe_load(b * GE_STATE + GE_ST_DONE)) != GE_FAILED:
            comptime if W == DType.float32:
                _host_order(rebind[F32Ptr](hb), rebind[F32Ptr](zb), n, sort, Int(ex.unsafe_load(b)), Float32(0.0), so.unsafe_offset(b * SO_STATE),
                            ws.unsafe_offset(b * SO_WORK))
        if not eigen and not form:
            _host_scale(hb, hb, n, -Int(ex.unsafe_load(b)))

    host_parallelize(problem, nb, 10 * n * total)
    if schur:
        var found = _settle(run, stl)
        comptime if W == DType.float32:
            if form:
                _host_complex(run, rebind[F32Ptr](h), rebind[F32Ptr](z), rebind[F32Ptr](wr), rebind[F32Ptr](wi), ex, fields)
        if sort != SO_NONE:
            _order_settle(run, sol, fields)
        if eigen:
            var rows = 2 if run.homogeneous else 1
            var w = WordPtr[W](unsafe_from_address=fields.alloc(0, _shape(run.batch, 2 if run.homogeneous else 0, n)))

            def values(t: Int) {imm n, imm rows, imm wr, imm wi, imm ex, imm w}:
                _w_unit(t, n, rows, wr, wi, ex, w)

            host_parallelize(values, nb * rows * n, nb * rows * n)
            if not found:
                fields.dtypes[1] = _field[W]()
                fields.dtypes[2] = _field[W]()
            if run.left:
                var at = WordPtr[W](unsafe_from_address=fields.alloc(1, _shape(run.batch, n, n)))
                if found:
                    _host_vectors[True, False](run, h, z, d, wr, wi, at)
                else:
                    _host_vectors[True, True](run, h, z, d, wr, wi, at)
            if run.right:
                var at = WordPtr[W](unsafe_from_address=fields.alloc(2, _shape(run.batch, n, n)))
                if found:
                    _host_vectors[False, False](run, h, z, d, wr, wi, at)
                else:
                    _host_vectors[False, True](run, h, z, d, wr, wi, at)
    _ = len(hl)  # every list is read through its pointer by the tasks above
    _ = len(zl)
    _ = len(wrl)
    _ = len(wil)
    _ = len(rfl)
    _ = len(exl)
    _ = len(gl)
    _ = len(dl)
    _ = len(stl)
    _ = len(sol)
    _ = len(wsl)


# ---------------------------------------------------------------- the device column


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(count: Int) -> Int:
    return max(ceildiv(count, GE_TPB), 1)


def gek_rowmax_kernel[W: DType](h: WordPtr[W], rows: WordPtr[W], n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        rows.unsafe_store(t, ge_row_max(h.unsafe_offset(b * Int(n) * Int(n)), Int(n), t - b * Int(n)))


def gek_exponent_kernel[W: DType](rows: WordPtr[W], ex: I32Ptr, n: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        ex.unsafe_store(b, Int32(ge_fold_exponent(rows.unsafe_offset(b * Int(n)), Int(n))))


def gek_scale_kernel[W: DType](h: WordPtr[W], ex: I32Ptr, sign: Int32, cells: Int64, total: Int64):
    """Every word times its matrix's power of two (sign 1), or by it (sign -1)."""
    var t = _gid()
    if t < Int(total):
        h.unsafe_store(t, tf_ldexp(h.unsafe_load(t), Int(sign) * Int(ex.unsafe_load(t // Int(cells)))))


def gek_eye_kernel[W: DType](z: WordPtr[W], n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var c = t % (Int(n) * Int(n))
        z.unsafe_store(t, tw_int[W](1) if c % (Int(n) + 1) == 0 else tw_int[W](0))


def gek_balance_kernel[W: DType](h: WordPtr[W], g: I32Ptr, d: I32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        ge_balance_unit(h.unsafe_offset(b * Int(n) * Int(n)), g.unsafe_offset(b * Int(n)), d.unsafe_offset(b * Int(n)), Int(n), t - b * Int(n))


def gek_balance_cell_kernel[W: DType](h: WordPtr[W], g: I32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var cells = Int(n) * Int(n)
        var b = t // cells
        ge_balance_cell(h.unsafe_offset(b * cells), g.unsafe_offset(b * Int(n)), Int(n), t - b * cells)


def gek_house_kernel[W: DType](h: WordPtr[W], rf: WordPtr[W], n: Int64, k: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        var work = rf.unsafe_offset(b * ge_work_words(Int(n)))
        ge_house(h.unsafe_offset(b * Int(n) * Int(n)), work, work.unsafe_offset(3 * Int(n)), Int(n), Int(k), Int(k) + 1)


def gek_house_columns_kernel[W: DType](h: WordPtr[W], rf: WordPtr[W], n: Int64, k: Int64, total: Int64):
    """Unit t: column k + 1 + (t mod m) of its matrix, m = n - k - 1."""
    var t = _gid()
    if t < Int(total):
        var m = Int(n) - Int(k) - 1
        var b = t // m
        var work = rf.unsafe_offset(b * ge_work_words(Int(n)))
        var tau = work.unsafe_load(3 * Int(n))
        if not ueq(tau, tw_int[W](0)):
            ge_house_line(h.unsafe_offset(b * Int(n) * Int(n) + Int(k) + 1 + t - b * m), Int(n), work, tau, Int(n), Int(k) + 1)


def gek_house_rows_kernel[W: DType](h: WordPtr[W], z: WordPtr[W], rf: WordPtr[W], n: Int64, k: Int64, stack: Int64, total: Int64):
    """Unit t: row t of the stack's H, then of its Z (`stack` rows each)."""
    var t = _gid()
    if t < Int(total):
        var r = t if t < Int(stack) else t - Int(stack)
        var work = rf.unsafe_offset((r // Int(n)) * ge_work_words(Int(n)))
        var tau = work.unsafe_load(3 * Int(n))
        if not ueq(tau, tw_int[W](0)):
            var x = h.unsafe_offset(r * Int(n))
            if t >= Int(stack):
                x = z.unsafe_offset(r * Int(n))
            ge_house_line(x, 1, work, tau, Int(n), Int(k) + 1)


def gek_round_kernel[W: DType](h: WordPtr[W], wr: WordPtr[W], wi: WordPtr[W], st: I32Ptr, rf: WordPtr[W], n: Int64, own_rows: Int32):
    """One block per matrix: its threads share the round's lines (dev_barrier between the batches)."""
    var b = Int(block_idx.x)
    ge_round(Int(thread_idx.x), GE_TEAM, h.unsafe_offset(b * Int(n) * Int(n)), Int(n), wr.unsafe_offset(b * Int(n)), wi.unsafe_offset(b * Int(n)),
             st.unsafe_offset(b * GE_STATE), rf.unsafe_offset(b * ge_work_words(Int(n))), own_rows != Int32(0))


def gek_far_kernel[W: DType](h: WordPtr[W], z: WordPtr[W], st: I32Ptr, rf: WordPtr[W], n: Int64, wantt: Int32, wantz: Int32, first: Int64,
                             lines: Int64, total: Int64):
    """Unit t: line `first` + (t mod lines) of its matrix (`ge_far_unit`)."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(lines)
        var cells = Int(n) * Int(n)
        var zb = z
        if wantz != Int32(0):
            zb = z.unsafe_offset(b * cells)
        ge_far_unit[GE_STEPS](Int(first) + t - b * Int(lines), Int(n), h.unsafe_offset(b * cells), zb, st.unsafe_offset(b * GE_STATE),
                              rf.unsafe_offset(b * ge_work_words(Int(n))), wantt != Int32(0), wantz != Int32(0))


def gek_order_kernel(h: F32Ptr, ex: I32Ptr, so: I32Ptr, ws: F32Ptr, n: Int64, sort: Int32, level: Float32, nb: Int64):
    """The lead of an order's round, one thread per matrix."""
    var b = _gid()
    if b < Int(nb):
        so_advance(h.unsafe_offset(b * Int(n) * Int(n)), Int(n), Int(sort), Int(ex.unsafe_load(b)), level, so.unsafe_offset(b * SO_STATE),
                   ws.unsafe_offset(b * SO_WORK))


def gek_order_far_kernel(h: F32Ptr, z: F32Ptr, so: I32Ptr, ws: F32Ptr, n: Int64, total: Int64):
    """Unit t: line t mod 3 n of its matrix (`so_far_unit`)."""
    var t = _gid()
    if t < Int(total):
        var lines = 3 * Int(n)
        var b = t // lines
        var cells = Int(n) * Int(n)
        so_far_unit(t - b * lines, Int(n), h.unsafe_offset(b * cells), z.unsafe_offset(b * cells), so.unsafe_offset(b * SO_STATE), ws.unsafe_offset(b * SO_WORK))


def gek_unitary_kernel(h: F32Ptr, p: F32Ptr, q: F32Ptr, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        so_unitary_unit(h.unsafe_offset(b * Int(n) * Int(n)), Int(n), t - b * Int(n), p.unsafe_offset(b * Int(n)), q.unsafe_offset(b * Int(n)))


def gek_complex_kernel(h: F32Ptr, z: F32Ptr, p: F32Ptr, q: F32Ptr, ex: I32Ptr, tc: F32Ptr, zc: F32Ptr, n: Int64,
                       total: Int64, step: Int64, beside_at: Int64):
    """Unit t: word t of the complex T and of the complex Z: the real parts `step` words apart, the imaginary part
    `beside_at` words after its real one."""
    var t = _gid()
    if t < Int(total):
        var cells = Int(n) * Int(n)
        var b = t // cells
        var r = (t - b * cells) // Int(n)
        var c = t - b * cells - r * Int(n)
        var above = so_partner(h.unsafe_offset(b * cells), Int(n), r)
        var beside = so_partner(h.unsafe_offset(b * cells), Int(n), c)
        var a = so_complex_cell(h.unsafe_offset(b * cells), Int(n), r, c, above, beside, p.unsafe_offset(b * Int(n)), q.unsafe_offset(b * Int(n)),
                                Int(ex.unsafe_load(b)))
        tc.unsafe_store(Int(step) * t, a[0])
        tc.unsafe_store(Int(step) * t + Int(beside_at), a[1])
        var v = so_complex_z(z.unsafe_offset(b * cells), Int(n), r, c, beside, p.unsafe_offset(b * Int(n)), q.unsafe_offset(b * Int(n)))
        zc.unsafe_store(Int(step) * t, v[0])
        zc.unsafe_store(Int(step) * t + Int(beside_at), v[1])


def gek_vector_kernel[LEFT: Bool, REAL: Bool, W: DType](h: WordPtr[W], z: WordPtr[W], x: WordPtr[W], d: I32Ptr, wr: WordPtr[W], wi: WordPtr[W],
                                                        vec: WordPtr[W], n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        var cells = Int(n) * Int(n)
        comptime width = 1 if REAL else 2
        ge_vector_unit[LEFT, REAL](t - b * Int(n), Int(n), h.unsafe_offset(b * cells), z.unsafe_offset(b * cells), x.unsafe_offset(t * 2 * Int(n)),
                                   d.unsafe_offset(b * Int(n)), wr.unsafe_offset(b * Int(n)), wi.unsafe_offset(b * Int(n)), vec.unsafe_offset(width * b * cells))


def gek_values_kernel[W: DType](wr: WordPtr[W], wi: WordPtr[W], ex: I32Ptr, w: WordPtr[W], n: Int64, rows: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        _w_unit(t, Int(n), Int(rows), wr, wi, ex, w)


@always_inline
def _dfp[W: DType, //](buf: DeviceBuffer[W]) -> WordPtr[W]:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dip(buf: DeviceBuffer[DType.int32]) -> I32Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _launch_vectors[W: DType, //, LEFT: Bool](ctx: DeviceContext, real: Bool, h: WordPtr[W], z: WordPtr[W], x: WordPtr[W], d: I32Ptr,
                                              wr: WordPtr[W], wi: WordPtr[W], vec: WordPtr[W], n: Int, total: Int) raises:
    """One thread per eigenvalue (the caller holds every buffer to its own wait)."""
    if real:
        ctx.enqueue_function[gek_vector_kernel[LEFT, True, W]](h, z, x, d, wr, wi, vec, Int64(n), Int64(total),
                                                            grid_dim=_grid(total), block_dim=GE_TPB)
    else:
        ctx.enqueue_function[gek_vector_kernel[LEFT, False, W]](h, z, x, d, wr, wi, vec, Int64(n), Int64(total),
                                                             grid_dim=_grid(total), block_dim=GE_TPB)


def _device_order(ctx: DeviceContext, nb: Int, n: Int, sort: Int, level: Float32, h: F32Ptr, z: F32Ptr,
                  ex: I32Ptr) raises -> List[Int32]:
    """schur's sort over the stack: rounds of two launches, the state words read once every GE_ROUNDS_PER_READ rounds
    and answered as they ended (no work is queued by then). The caller holds h, z and ex."""
    var sol = _order_words(nb)
    var sob = ctx.enqueue_create_buffer[DType.int32](nb * SO_STATE)
    ctx.enqueue_copy(dst_buf=sob, src_ptr=_ip(sol))
    var wsb = ctx.enqueue_create_buffer[DType.float32](nb * SO_WORK)
    var so = _dip(sob)
    var ws = _dfp(wsb)
    var owed = 3 * n * nb
    while True:  # driver-loop: over the groups of the order's rounds (one read of the state words each)
        for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
            ctx.enqueue_function[gek_order_kernel](h, ex, so, ws, Int64(n), Int32(sort), level, Int64(nb),
                                                   grid_dim=_grid(nb), block_dim=GE_TPB)
            ctx.enqueue_function[gek_order_far_kernel](h, z, so, ws, Int64(n), Int64(owed), grid_dim=_grid(owed),
                                                       block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_ip(sol), src_buf=sob)
        ctx.synchronize()
        var working = False
        for b in range(nb):  # small-loop(the stack's matrices: one word each per read)
            if sol[b * SO_STATE + SO_DONE] == 0:
                working = True
        if not working:
            break
    _ = sob^  # read by the queued launches and copies above: named past the drain
    _ = wsb^
    return sol^


def _device_complex(ctx: DeviceContext, run: GeRun, h: F32Ptr, z: F32Ptr, wr: F32Ptr, wi: F32Ptr, ex: I32Ptr, mut answers: LentAnswers,
                    mut fields: FnResult) raises:
    """schur's complex form, the unitary's words in wr and wi, which the iteration is done with. One wait; the caller holds h, z, wr, wi and ex."""
    var n = run.n
    var units = run.nb * n
    var total = units * n
    var stays = run.there != 0
    var apart = len(run.wholes) == 2
    var tcb = run.wholes[0].copy() if apart else ctx.enqueue_create_buffer[DType.float32](2 * total)
    var zcb = run.wholes[1].copy() if apart else ctx.enqueue_create_buffer[DType.float32](2 * total)
    ctx.enqueue_function[gek_unitary_kernel](h, wr, wi, Int64(n), Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)
    ctx.enqueue_function[gek_complex_kernel](h, z, wr, wi, ex, _dfp(tcb), _dfp(zcb), Int64(n), Int64(total),
                                             Int64(1 if apart else 2), Int64(total if apart else 1),
                                             grid_dim=_grid(total), block_dim=GE_TPB)
    if not apart:
        td_answer(ctx, tcb, answers.alloc(fields, 0, _shape(run.batch, n, n)), 2 * total, stays, FN_F32)
        td_answer(ctx, zcb, answers.alloc(fields, 1, _shape(run.batch, n, n)), 2 * total, stays, FN_F32)
    ctx.synchronize()
    _ = tcb^
    _ = zcb^


def ge_reorder[DEVICE: Bool](n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
    """A real Schur form's blocks that meet an SO_KEYED condition moved to the top of T, and Z with them (T and Z n x n,
    row major, changed in place): schur's sort on a T that is already made (a Krylov-Schur restart, spectral/
    krylov.mojo). A swap that is refused, two eigenvalues too close to be parted, ends the order where it stands: T and
    Z are then still a Schur form, only the leading block is not the one asked for, which costs a restart its choice and
    not its correctness. One upload and one download on a GPU."""
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var hb = ctx.enqueue_create_buffer[DType.float32](n * n)
        var zb = ctx.enqueue_create_buffer[DType.float32](n * n)
        var exb = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_buf=hb, src_ptr=_fp(t))
        ctx.enqueue_copy(dst_buf=zb, src_ptr=_fp(z))
        exb.enqueue_fill(Int32(0))
        _ = _device_order(ctx, 1, n, sort, level, _dfp(hb), _dfp(zb), _dip(exb))
        ctx.enqueue_copy(dst_ptr=_fp(t), src_buf=hb)
        ctx.enqueue_copy(dst_ptr=_fp(z), src_buf=zb)
        ctx.synchronize()
        _ = hb^  # read by the queued launches and copies above: named past the drain
        _ = zb^
        _ = exb^
    else:
        var sol = _order_words(1)
        var wsl = List[Float32](unsafe_uninit_length=SO_WORK)
        _host_order(_fp(t), _fp(z), n, sort, 0, level, _ip(sol), _fp(wsl))
        _ = len(sol)  # read through their pointers above
        _ = len(wsl)
    _ = len(t)
    _ = len(z)


def ge_balance_exponents[DEVICE: Bool](n: Int, mut h: List[Float32],
                                       there: List[DeviceBuffer[DType.float32]]) raises -> List[Int32]:
    """eig's balancing passes on one n x n matrix (row major, changed in place): the exponents d for which 2^-d H 2^d has
    row and column sums of one size (scipy.linalg.matrix_balance's scale with permute=0; the Riccati solvers,
    decomposition/mateq_run.mojo). The matrix is h on the host column; on a GPU it is the buffer there[0], and the n
    exponents alone come home."""
    var gl = List[Int32](length=n, fill=Int32(0))
    var dl = List[Int32](length=n, fill=Int32(0))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var hb = there[0].copy()
        var gb = ctx.enqueue_create_buffer[DType.int32](n)
        var db = ctx.enqueue_create_buffer[DType.int32](n)
        db.enqueue_fill(Int32(0))
        var hp = _dfp(hb)
        var gp = _dip(gb)
        var dp = _dip(db)
        for _ in range(GE_BALANCE_SWEEPS):  # driver-loop: over the balancing passes
            ctx.enqueue_function[gek_balance_kernel[DType.float32]](hp, gp, dp, Int64(n), Int64(n), grid_dim=_grid(n), block_dim=GE_TPB)
            ctx.enqueue_function[gek_balance_cell_kernel[DType.float32]](hp, gp, Int64(n), Int64(n * n), grid_dim=_grid(n * n),
                                                          block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_ip(dl), src_buf=db)
        ctx.synchronize()
        _ = hb^  # read by the queued launches and copies above: named past the drain
        _ = gb^
        _ = db^
    else:
        _host_balance(_fp(h), _ip(gl), _ip(dl), n)
    _ = len(h)  # read through their pointers above
    _ = len(gl)
    return dl^


def ge_run_device[W: DType = DType.float32](run: GeRun, mut fields: FnResult) raises:
    """The call on this library's GPU (module note): one upload, the stages' launches, the state words read once every
    GE_ROUNDS_PER_READ rounds, one download of each answer. W as `ge_run_host`'s."""
    _single_only[W](run)
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var total = nb * cells
    var units = nb * n
    var eigen = run.eigen
    var wantz = run.wantz
    var ctx = process_ctx[TD_CTX_SLOT]()
    var kept = eigen and len(run.wholes) == 1  # the right vectors go to the caller's buffer
    var stays = run.there != 0 and not kept
    var answers = LentAnswers(stays)
    var hb = ctx.enqueue_create_buffer[W](total)
    td_source(ctx, hb, run.a, total, run.there != 0)
    var zb = ctx.enqueue_create_buffer[W](total if wantz else 1)
    var wrb = ctx.enqueue_create_buffer[W](units)
    var wib = ctx.enqueue_create_buffer[W](units)
    var rfb = ctx.enqueue_create_buffer[W](nb * ge_work_words(n))
    var exb = ctx.enqueue_create_buffer[DType.int32](nb)
    var gb = ctx.enqueue_create_buffer[DType.int32](units)
    var db = ctx.enqueue_create_buffer[DType.int32](units)
    var stl = _state_words(nb, n)
    var stb = ctx.enqueue_create_buffer[DType.int32](nb * GE_STATE)
    ctx.enqueue_copy(dst_buf=stb, src_ptr=_ip(stl))
    db.enqueue_fill(Int32(0))
    var h = _dfp(hb)
    var z = _dfp(zb)
    var wr = _dfp(wrb)
    var wi = _dfp(wib)
    var rf = _dfp(rfb)
    var ex = _dip(exb)
    var g = _dip(gb)
    var d = _dip(db)
    var st = _dip(stb)
    # the scale (the rows' maxima in wr, which the iteration writes later)
    ctx.enqueue_function[gek_rowmax_kernel[W]](h, wr, Int64(n), Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)
    ctx.enqueue_function[gek_exponent_kernel[W]](wr, ex, Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=GE_TPB)
    ctx.enqueue_function[gek_scale_kernel[W]](h, ex, Int32(1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                           block_dim=GE_TPB)
    if eigen:
        for _ in range(GE_BALANCE_SWEEPS):  # driver-loop: over the balancing passes
            ctx.enqueue_function[gek_balance_kernel[W]](h, g, d, Int64(n), Int64(units), grid_dim=_grid(units),
                                                     block_dim=GE_TPB)
            ctx.enqueue_function[gek_balance_cell_kernel[W]](h, g, Int64(n), Int64(total), grid_dim=_grid(total),
                                                          block_dim=GE_TPB)
    if wantz:
        ctx.enqueue_function[gek_eye_kernel[W]](z, Int64(n), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
    var lines = 2 * units if wantz else units
    for k in range(n - 2):  # driver-loop: over the reduction's steps
        var columns = nb * (n - k - 1)
        ctx.enqueue_function[gek_house_kernel[W]](h, rf, Int64(n), Int64(k), Int64(nb), grid_dim=_grid(nb),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[gek_house_columns_kernel[W]](h, rf, Int64(n), Int64(k), Int64(columns),
                                                       grid_dim=_grid(columns), block_dim=GE_TPB)
        ctx.enqueue_function[gek_house_rows_kernel[W]](h, z, rf, Int64(n), Int64(k), Int64(units), Int64(lines),
                                                    grid_dim=_grid(lines), block_dim=GE_TPB)
    var found = False
    if run.schur:
        var first = 0 if run.wantt else n
        var last = 3 * n if wantz else 2 * n
        # eigvals owes only the window's rows: the block's own threads take them while there are no more rows than
        # threads (a second launch would cost more than the lines), the whole device beyond that
        var far = run.wantt or n > GE_TEAM
        var owed = nb * (last - first)
        while True:  # driver-loop: over the groups of rounds (one read of the state words each)
            for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
                ctx.enqueue_function[gek_round_kernel[W]](h, wr, wi, st, rf, Int64(n), Int32(0 if far else 1),
                                                       grid_dim=nb, block_dim=GE_TEAM)
                if far:
                    ctx.enqueue_function[gek_far_kernel[W]](h, z, st, rf, Int64(n), Int32(1 if run.wantt else 0),
                                                         Int32(1 if wantz else 0), Int64(first), Int64(last - first),
                                                         Int64(owed), grid_dim=_grid(owed), block_dim=GE_TPB)
            ctx.enqueue_copy(dst_ptr=_ip(stl), src_buf=stb)
            ctx.synchronize()
            var working = False
            for b in range(nb):  # small-loop(the stack's matrices: one word each per read)
                if stl[b * GE_STATE + GE_ST_DONE] == 0:
                    working = True
            if not working:
                break
        # (the loop ended on a wait: a refusal here leaves no work queued)
        found = _settle(run, stl)
    comptime if W == DType.float32:
        if run.sort != SO_NONE:
            var sol = _device_order(ctx, nb, n, run.sort, Float32(0.0), rebind[F32Ptr](h), rebind[F32Ptr](z), ex)
            _order_settle(run, sol, fields)
    if run.complex:
        comptime if W == DType.float32:
            _device_complex(ctx, run, rebind[F32Ptr](h), rebind[F32Ptr](z), rebind[F32Ptr](wr), rebind[F32Ptr](wi), ex, answers, fields)
    elif not eigen:
        ctx.enqueue_function[gek_scale_kernel[W]](h, ex, Int32(-1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                               block_dim=GE_TPB)
        td_answer(ctx, hb, answers.alloc(fields, 0, _shape(run.batch, n, n)), total, stays, _field[W]())
        if wantz:
            td_answer(ctx, zb, answers.alloc(fields, 1, _shape(run.batch, n, n)), total, stays, _field[W]())
        ctx.synchronize()
    else:
        var rows = 2 if run.homogeneous else 1
        var wb = ctx.enqueue_create_buffer[W](2 * rows * units)
        ctx.enqueue_function[gek_values_kernel[W]](wr, wi, ex, _dfp(wb), Int64(n), Int64(rows), Int64(rows * units),
                                                grid_dim=_grid(rows * units), block_dim=GE_TPB)
        var w_at = answers.alloc(fields, 0, _shape(run.batch, 2 if run.homogeneous else 0, n))
        td_answer(ctx, wb, w_at, 2 * rows * units, stays, _field[W]())
        if not found:
            fields.dtypes[1] = _field[W]()
            fields.dtypes[2] = _field[W]()
        var width = 2 if found else 1
        var xb = ctx.enqueue_create_buffer[W](2 * total if wantz else 1)
        var vlb = ctx.enqueue_create_buffer[W](width * total if run.left else 1)
        var vrb: DeviceBuffer[W]
        comptime if W == DType.float32:
            vrb = rebind[DeviceBuffer[W]](run.wholes[0]).copy() if kept else ctx.enqueue_create_buffer[W](width * total if run.right else 1)
        else:  # (`_single_only`: no buffer of the caller's)
            vrb = ctx.enqueue_create_buffer[W](width * total if run.right else 1)
        if run.left:
            _launch_vectors[True](ctx, not found, h, z, _dfp(xb), d, wr, wi, _dfp(vlb), n, units)
            var vl_at = answers.alloc(fields, 1, _shape(run.batch, n, n))
            td_answer(ctx, vlb, vl_at, width * total, stays, _field[W]())
        if run.right:
            _launch_vectors[False](ctx, not found, h, z, _dfp(xb), d, wr, wi, _dfp(vrb), n, units)
            if not kept:
                var vr_at = answers.alloc(fields, 2, _shape(run.batch, n, n))
                td_answer(ctx, vrb, vr_at, width * total, stays, _field[W]())
        ctx.synchronize()
        _ = wb^
        _ = xb^
        _ = vlb^
        _ = vrb^
    answers.give(fields)
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = hb^
    _ = zb^
    _ = wrb^
    _ = wib^
    _ = rfb^
    _ = exb^
    _ = gb^
    _ = db^
    _ = stb^
    _ = len(stl)
