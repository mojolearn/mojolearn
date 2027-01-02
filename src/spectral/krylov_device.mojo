# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the Krylov solvers (lane w740; spectral/krylov.mojo `KrylovOps`): every vector stays on the device
for the whole solve; one launch an operation, the matrix-vector product the Lanczos' kernels in its order, the matrix
products the profile's entry, a scalar step one thread. The form of spectral/impl/sparse/solver/detail/lobpcg_device.mojo.

HOST READS. `read` (the words W, once an iteration, for the stopping test), `fetch` (an answer, or the projected problem
of a restart), `put` / `load` (the start, a restart) and `largest` (once, for a right side out of float32's range) wait;
nothing else does, but `ritz` asked again for a problem of 64 rows or more that its tridiagonal solver refused: the Jacobi
reads its convergence test before each sweep.

LIFETIMES. The struct owns every buffer, view and staging buffer its launches read, and a handle on each of the matrix'
buffers. An operand handed to an entry is a counted handle on one of those. A view made for one copy is named past that
copy's wait."""
from core.launch_words import launch_tid as _gid
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_lent import answer_land, answer_words, device_view, publish_words
from core.device_zero import enqueue_fill
from core.member_dtypes import MEMBER_F32
from decomposition.eig_general_run import ge_reorder
from gemm.checks.gemm_identical import identical_gemm_workspace_max_floats
from gemm.contract import OP_NT
from spectral.impl.sparse.solver.detail.lanczos import LANCZOS_TPB, _grid, _lz_gemm_into
from spectral.spmv_kernels import ID_SPMV_ROWS, ID_SPMV_TPB, id_spmv_lanes_kernel, spmv_kernel
from operators.device import OperatorDevice
from operators.steps import OperatorPlan
from spectral.krylov import (
    KrylovCsr, KrylovMatrices, KrylovOps, KrylovPlain, KrylovWords, OF_A, OF_AT, OF_M, OF_M2, OF_M2T, OF_MT,
)
from spectral.krylov_cells import (
    KRY_PEAK_BLOCK, KRY_RITZ_AGAIN, KW_WORDS, kry_cell, kry_diagonal_cell, kry_peak_fold, kry_peak_part, kry_phase_cell,
    kry_ritz_word, kry_ritz_words, kry_step,
)
from spectral.krylov_small import krylov_eigen, krylov_schur
from spectral.sparse_lent import sparse_ldexp_enqueue, words_largest
from spectral.spmv_order import IDN_SPMV_LANES
from core.step_gate import step_gate_open_word
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.device import DevExec, EighTail
from x_decomp.eigh_ops import eigh_op_dense, eigh_op_dense_words
from x_decomp.eigh_scale import es_rect_words
from x_decomp.eigh_tridiag import EighTdScratch
from x_decomp.lanczos_step import lz_break_word


def krylov_cell_kernel[CELL: Int, S: Int, T: Int](w: F32Ptr, d: F32Ptr, a: F32Ptr, b: F32Ptr, count: Int64):
    """d[i] = kry_cell[CELL, S, T](...): one thread an element."""
    var i = _gid()
    if i < Int(count):
        d.unsafe_store(i, kry_cell[CELL, S, T](w, d, a, b, i))


def krylov_step_kernel[STEP: Int](w: F32Ptr, a: F32Ptr, b: F32Ptr, j: Int64):
    """The scalars of one step (a chain by nature): one thread."""
    if _gid() == 0:
        kry_step[STEP](w, a, b, Int(j))


def krylov_hash_kernel(d: F32Ptr, seed: UInt64, count: Int64):
    var i = _gid()
    if i < Int(count):
        d.unsafe_store(i, lz_break_word(seed, i))


def krylov_diagonal_kernel(offsets: I32Ptr, columns: I32Ptr, values: F32Ptr, d: F32Ptr, rows: Int64):
    """One thread a row."""
    var r = _gid()
    if r < Int(rows):
        d.unsafe_store(r, kry_diagonal_cell(offsets, columns, values, r))


def krylov_peak_kernel(re: F32Ptr, im: F32Ptr, parts: F32Ptr, n: Int64, slices: Int64, total: Int64):
    """Unit t: slice t mod `slices` of vector t / slices."""
    var t = _gid()
    if t < Int(total):
        var c = t // Int(slices)
        var lo = (t - c * Int(slices)) * KRY_PEAK_BLOCK
        kry_peak_part(re.unsafe_offset(c * Int(n)), im.unsafe_offset(c * Int(n)), lo, min(lo + KRY_PEAK_BLOCK, Int(n)), parts.unsafe_offset(3 * t))


def krylov_fold_kernel(parts: F32Ptr, units: F32Ptr, slices: Int64, k: Int64):
    var c = _gid()
    if c < Int(k):
        kry_peak_fold(parts.unsafe_offset(3 * c * Int(slices)), Int(slices), units.unsafe_offset(2 * c))


def krylov_phase_kernel(re: F32Ptr, im: F32Ptr, units: F32Ptr, d: F32Ptr, n: Int64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        d.unsafe_store(t, kry_phase_cell(re, im, units, Int(n), Int(k), t))


def krylov_ritz_kernel(left: F32Ptr, z: F32Ptr, w: F32Ptr, status: I32Ptr, d: F32Ptr, said: F32Ptr, rows: Int64, q: Int64,
                       k: Int64, largest: Int32, total: Int64):
    """One thread a word of `kry_ritz_word`: the coefficients and the diagonal into d, the eigen words into said."""
    var t = _gid()
    if t < Int(total):
        var word = kry_ritz_word(left, z, w, Float32(status.unsafe_load(0)), Int(rows), Int(q), Int(k), largest != 0, t)
        var first = kry_ritz_words(Int(q), Int(k))
        if t < first:
            d.unsafe_store(t, word)
        else:
            said.unsafe_store(t - first, word)


def krylov_refused_kernel(info: F32Ptr, status: I32Ptr):
    """The tridiagonal solver's refusal word (info[2]) as `ritz`'s verdict."""
    if _gid() == 0:
        status.unsafe_store(0, Int32(KRY_RITZ_AGAIN) if info.unsafe_load(2) != Float32(0.0) else Int32(0))


#: below this many rows `ritz` runs the Jacobi in one launch: the tridiagonal solver's fewest rows
comptime _ONE_BLOCK_ROWS = 64


struct _SmallSolve(Movable):
    """The buffers of `ritz`'s eigensolver, made at a solve's first one for its most rows and kept: no iteration
    allocates. The launches of one solve are done before the next begins (the caller has read its verdict)."""
    var rows: Int
    var w: DeviceBuffer[DType.float32]
    var z: DeviceBuffer[DType.float32]
    var status: DeviceBuffer[DType.int32]
    var gate: DeviceBuffer[DType.int32]
    var scratch: DeviceBuffer[DType.float32]  # of the one-launch solver
    var tail: Optional[EighTail]  # what the other solver's queued end reads

    def __init__(out self, ctx: DeviceContext, rows: Int) raises:
        self.rows = rows
        self.w = ctx.enqueue_create_buffer[DType.float32](rows)
        self.z = ctx.enqueue_create_buffer[DType.float32](rows * rows)
        self.status = ctx.enqueue_create_buffer[DType.int32](1)
        self.gate = step_gate_open_word(ctx)
        self.scratch = ctx.enqueue_create_buffer[DType.float32](eigh_op_dense_words(1, min(rows, _ONE_BLOCK_ROWS - 1)))
        self.tail = Optional[EighTail](None)


struct _WideSolve(Movable):
    """The buffers of `ritz`'s tridiagonal solver, made at a solve's first use of it for its most rows and kept, as
    `_SmallSolve`'s."""
    var rows: Int
    var vectors: DeviceBuffer[DType.float32]
    var values: DeviceBuffer[DType.float32]  # the values, then the order's positions
    var info: DeviceBuffer[DType.float32]
    var factor: DeviceBuffer[DType.float32]
    var scratch: EighTdScratch

    def __init__(out self, ctx: DeviceContext, rows: Int) raises:
        self.rows = rows
        self.vectors = ctx.enqueue_create_buffer[DType.float32](rows * rows)
        self.values = ctx.enqueue_create_buffer[DType.float32](2 * rows)
        self.info = ctx.enqueue_create_buffer[DType.float32](4)
        self.factor = ctx.enqueue_create_buffer[DType.float32](es_rect_words(1, rows))  # the range scale's
        self.scratch = EighTdScratch(ctx, rows)


struct _DeviceCsr(Movable):
    """A CSR matrix on the device."""
    var rows: Int
    var offsets: DeviceBuffer[DType.int32]
    var columns: DeviceBuffer[DType.int32]
    var values: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, m: KrylovCsr) raises:
        """`m` uploaded (one word each for a matrix without rows); the caller waits before m's words go. A matrix on the
        device is read in place, and its owner keeps it past the solve."""
        var entries = max(m.entries, 1)
        self.rows = m.rows
        if m.is_operator():  # (its product is an `OperatorDevice`'s)
            self.rows = 0
            self.offsets = ctx.enqueue_create_buffer[DType.int32](1)
            self.columns = ctx.enqueue_create_buffer[DType.int32](1)
            self.values = ctx.enqueue_create_buffer[DType.float32](1)
            return
        if m.there:
            self.offsets = device_view[DType.int32](ctx, m.offsets, m.rows + 1)
            self.columns = device_view[DType.int32](ctx, m.columns, entries)
            self.values = device_view[DType.float32](ctx, m.values, entries)
            return
        self.offsets = ctx.enqueue_create_buffer[DType.int32](m.rows + 1)
        self.columns = ctx.enqueue_create_buffer[DType.int32](entries)
        self.values = ctx.enqueue_create_buffer[DType.float32](entries)
        if m.rows > 0:
            ctx.enqueue_copy(dst_buf=self.offsets, src_ptr=m.offset_words())
            if m.entries > 0:
                ctx.enqueue_copy(dst_buf=self.columns, src_ptr=m.column_words())
                ctx.enqueue_copy(dst_buf=self.values, src_ptr=m.value_words())


@always_inline
def _spmv(ctx: DeviceContext, mut m: _DeviceCsr, y: F32Ptr, x: F32Ptr) raises:
    """y = m x, one launch (the Lanczos' kernels: spectral/impl/sparse/solver/detail/lanczos.mojo `spmv_enqueue`)."""
    comptime if IDN_SPMV_LANES:
        ctx.enqueue_function[id_spmv_lanes_kernel](
            y, m.offsets.unsafe_ptr(), m.columns.unsafe_ptr(), m.values.unsafe_ptr(), x, Int32(m.rows),
            grid_dim=(_grid(m.rows, ID_SPMV_ROWS), 1, 1), block_dim=(ID_SPMV_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[spmv_kernel](
            y, m.offsets.unsafe_ptr(), m.columns.unsafe_ptr(), m.values.unsafe_ptr(), x, Int32(m.rows),
            grid_dim=(_grid(m.rows, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )


struct KrylovDeviceOps(KrylovOps, Movable):
    var ctx: DeviceContext
    var a: _DeviceCsr  # the four matrices of KrylovMatrices; one word each for those the solver never asks for
    var at: _DeviceCsr
    var m: _DeviceCsr
    var mt: _DeviceCsr
    var m2: _DeviceCsr  # qmr's M2 and its transpose
    var m2t: _DeviceCsr
    var plain: KrylovPlain  # which of the six are matrices
    var operators: List[OperatorDevice]  # those that are linear operators, and at `runs[of]` the place of each
    var runs: List[Int]
    var f: List[DeviceBuffer[DType.float32]]
    #: a one-word view of each word of W: where a dot product lands
    var slots: List[DeviceBuffer[DType.float32]]
    var ws: DeviceBuffer[DType.float32]
    var ws_floats: Int  # the words of `ws` (`reserve` grows it)
    var staged: HostBuffer[DType.float32]  # `read`'s words
    var small: Optional[_SmallSolve]  # `ritz`'s buffers, for the solvers that ask for it
    var wide: Optional[_WideSolve]  # and those of its problems of 64 rows or more

    def __init__(out self, ctx: DeviceContext, matrices: KrylovMatrices, sizes: List[Int], basis: Int) raises:
        """`basis`: the most rows of a matrix product's basis (the Arnoldi methods), 0 for a solver of dot products
        alone."""
        var made = List[DeviceBuffer[DType.float32]]()
        for i in range(len(sizes)):  # driver-loop: over the solve's buffers
            var one = ctx.enqueue_create_buffer[DType.float32](max(sizes[i], 1))
            enqueue_fill(ctx, one, Float32(0.0))
            made.append(one^)
        var views = List[DeviceBuffer[DType.float32]]()
        for slot in range(KW_WORDS):  # driver-loop: over the words of W (one view each, once a solve)
            views.append(made[0].create_sub_buffer[DType.float32](slot, 1))
        var n = max(matrices.a.rows, matrices.a.cols)
        var floats = max(identical_gemm_workspace_max_floats(1, 1, n), 1)
        if basis > 0:
            for m in range(1, basis + 1):  # driver-loop: over the basis' row counts (the product's plan of each)
                floats = max(floats, identical_gemm_workspace_max_floats(m, 1, n))
                floats = max(floats, identical_gemm_workspace_max_floats(n, 1, m))
                floats = max(floats, identical_gemm_workspace_max_floats(m, n, basis))
                floats = max(floats, identical_gemm_workspace_max_floats(m, n, m))
                floats = max(floats, identical_gemm_workspace_max_floats(m, n, min(m + 1, basis)))
        self.ctx = ctx.copy()
        self.a = _DeviceCsr(ctx, matrices.a)
        self.at = _DeviceCsr(ctx, matrices.at)
        self.m = _DeviceCsr(ctx, matrices.m)
        self.mt = _DeviceCsr(ctx, matrices.mt)
        self.m2 = _DeviceCsr(ctx, matrices.m2)
        self.m2t = _DeviceCsr(ctx, matrices.m2t)
        self.plain = KrylovPlain(matrices)
        self.operators = List[OperatorDevice]()
        self.runs = List[Int](length=OF_M2T + 1, fill=-1)
        for of in range(OF_M2T + 1):  # small-loop(the six matrices of a solve)
            var one = matrices.matrix(of)
            if one.is_operator():
                self.runs[of] = len(self.operators)
                self.operators.append(OperatorDevice(ctx, OperatorPlan(one.view(), False, 1, String("LinearOperator"))))
        self.f = made^
        self.slots = views^
        self.ws = ctx.enqueue_create_buffer[DType.float32](floats)
        self.ws_floats = floats
        self.staged = ctx.enqueue_create_host_buffer[DType.float32](KW_WORDS)
        self.small = Optional[_SmallSolve](None)
        self.wide = Optional[_WideSolve](None)
        ctx.synchronize()  # the matrix' host words may go

    def _ptr(self, b: Int, at: Int) -> F32Ptr:
        # recast: two operands of a launch may lie in one buffer, which a launch refuses as aliased mutable arguments
        return self.f[b].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(at)

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        var dv = self.slots[slot].copy()
        var av = self.f[a].copy()
        var bv = self.f[b].copy()
        _lz_gemm_into(self.ctx, dv, av, bv, self.ws, 1, 1, count, OP_NT)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        var dv = self.f[dst].copy()
        var av = self.f[a].copy()
        var bv = self.f[b].copy()
        _lz_gemm_into(self.ctx, dv, av, bv, self.ws, m, n, k, op)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        # before the solve's first operation: no queued launch reads the workspace this replaces
        var floats = identical_gemm_workspace_max_floats(m, n, k)
        if floats > self.ws_floats:
            self.ws = self.ctx.enqueue_create_buffer[DType.float32](floats)
            self.ws_floats = floats

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        var y = self._ptr(dst, dst_at)
        var x = self._ptr(src, src_at)
        if not self.plain.holds[OF]():
            self.operators[self.runs[OF]].apply(1, x, y)
            return
        comptime if OF == OF_A:
            _spmv(self.ctx, self.a, y, x)
        elif OF == OF_AT:
            _spmv(self.ctx, self.at, y, x)
        elif OF == OF_M:
            _spmv(self.ctx, self.m, y, x)
        elif OF == OF_MT:
            _spmv(self.ctx, self.mt, y, x)
        elif OF == OF_M2:
            _spmv(self.ctx, self.m2, y, x)
        else:
            _spmv(self.ctx, self.m2t, y, x)

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int,
                                         b_at: Int) raises:
        self.ctx.enqueue_function[krylov_cell_kernel[CELL, S, T]](
            self._ptr(0, 0), self._ptr(dst, dst_at), self._ptr(a, a_at), self._ptr(b, b_at), Int64(count),
            grid_dim=(_grid(count, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        self.ctx.enqueue_function[krylov_step_kernel[STEP]](
            self._ptr(0, 0), self._ptr(a, 0), self._ptr(b, 0), Int64(j), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        self.ctx.enqueue_function[krylov_hash_kernel](
            self._ptr(dst, 0), seed, Int64(count),
            grid_dim=(_grid(count, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )

    def diagonal(mut self, dst: Int) raises:
        self.ctx.enqueue_function[krylov_diagonal_kernel](
            self.a.offsets.unsafe_ptr(), self.a.columns.unsafe_ptr(), self.a.values.unsafe_ptr(), self._ptr(dst, 0),
            Int64(self.a.rows), grid_dim=(_grid(self.a.rows, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )

    def read(mut self, mut words: List[Float32]) raises:
        self.ctx.enqueue_copy(dst_buf=self.staged, src_buf=self.f[0])
        self.ctx.synchronize()
        for i in range(len(words)):  # small-loop(the stopping test's words)
            words[i] = self.staged.unsafe_ptr().unsafe_load(i)

    def said(self, mut words: List[Float32]):
        for i in range(len(words)):  # small-loop(the words of the last read)
            words[i] = self.staged.unsafe_ptr().unsafe_load(i)

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        var view = self.f[dst].create_sub_buffer[DType.float32](0, count)
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src))
        self.ctx.synchronize()
        _ = view^

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        if not src.there:
            self.put(dst, src.address, count)
            if src.k != 0:  # (spectral/krylov.mojo `bring_in_range` alone; the entry scales host words itself)
                self.ldexp(dst, count, src.k)
            return
        var view = self.f[dst].create_sub_buffer[DType.float32](0, count)
        var theirs = device_view[DType.float32](self.ctx, src.address, count)
        self.ctx.enqueue_copy(dst_buf=view, src_buf=theirs)
        if src.k != 0:
            sparse_ldexp_enqueue(self.ctx, self._ptr(dst, 0), count, src.k)
        _ = view^  # views: the solve owns the one buffer, the call's caller the other
        _ = theirs^

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        var view = self.f[src].create_sub_buffer[DType.float32](0, count)
        var theirs = device_view[DType.float32](self.ctx, dst.address, count)
        self.ctx.enqueue_copy(dst_buf=theirs, src_buf=view)
        if dst.k != 0:
            sparse_ldexp_enqueue(self.ctx, F32Ptr(unsafe_from_address=dst.address), count, dst.k)
        publish_words(self.ctx, dst.address, count, MEMBER_F32)
        _ = view^
        _ = theirs^

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        self.put(dst, Int(words.unsafe_ptr()), count)
        _ = len(words)  # read through its address above

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        var view = self.f[src].create_sub_buffer[DType.float32](0, count)
        self.ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=view)
        self.ctx.synchronize()
        _ = view^

    def place(self, b: Int, at: Int) -> Int:
        return Int(self._ptr(b, at))

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        return words_largest(self.ctx, self._ptr(b, 0), count)

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        sparse_ldexp_enqueue(self.ctx, self._ptr(b, 0), count, k)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        krylov_schur[True](n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        ge_reorder[True](n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        krylov_eigen[True](n, t, w, v)

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int,
             again: Bool) raises:
        if not self.small or self.small.value().rows < max(q, d):
            self.small = Optional(_SmallSolve(self.ctx, max(q, d)))
        var c = self.f[src].copy()
        var w = self.small.value().w.copy()
        var z = self.small.value().z.copy()
        var status = self.small.value().status.copy()
        if DevExec.eigh_td_tried(d) and not again:
            # linalg.eigh's first solve of this size (x_decomp/device.mojo `_eigh_td_try_dev`) without its wait: the refusal
            # word becomes the verdict, and the launches after it run whatever it says (`eigh_td_enqueue`)
            if not self.wide or self.wide.value().rows < max(q, d):
                self.wide = Optional(_WideSolve(self.ctx, max(q, d)))
            ref wide = self.wide.value()
            # (solves follow one another without a wait: every buffer of theirs is this one set, the factor's too)
            DevExec._eigh_td_start_into(self.ctx, c, d, wide.vectors, wide.values, wide.info, wide.scratch, wide.factor)
            DevExec._eigh_td_finish_dev(self.ctx, wide.vectors, wide.values, wide.factor, w, z, d)
            self.ctx.enqueue_function[krylov_refused_kernel](
                wide.info.unsafe_ptr(), status.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
        elif d < _ONE_BLOCK_ROWS:
            # the Jacobi in one launch (`_eigh_batch_enq`) on the solve's own buffers: enqueued. linalg.eigh takes this form
            # up to XD_EIGH_ONE_BLOCK_N rows and one launch a round above, whose words are the same (x_decomp/rr_batch.mojo)
            # but which reads its convergence before every sweep; at 63 rows a round is 12 steps of the one block, less than
            # the launch pair a round costs there by that module's own bound (XD_EIGH_LAUNCH_PAIR_STEPS' note: 16 steps)
            var gate = self.small.value().gate.copy()
            var scratch = self.small.value().scratch.copy()
            eigh_op_dense(self.ctx, gate, c, w, z, status, 1, d,
                          scratch.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]())
        else:
            # THE ONE SOLVE THAT WAITS: 64 rows or more whose tridiagonal solve refused (or a build without that solve). It is
            # the round-robin Jacobi of x_decomp/device.mojo `DevExec._eigh_par_dev`, whose loop reads `_eigh_par_test`'s
            # three words before each sweep to decide whether to queue another: how many sweeps a matrix takes is in its
            # values, and a fixed count would queue all RR_EIGH_SWEEPS of them for every matrix
            var refused = Int32(0)
            try:
                self.small.value().tail = DevExec._eigh_jacobi_dev(self.ctx, c, w, z, d)
            except error:
                self.ctx.synchronize()
                if String(error).find("did not converge") < 0:
                    raise error^
                refused = Int32(1)
            enqueue_fill(self.ctx, status, refused)
        var total = kry_ritz_words(q, k) + q + 1
        self.ctx.enqueue_function[krylov_ritz_kernel](
            self._ptr(src, d * d), z.unsafe_ptr(), w.unsafe_ptr(), status.unsafe_ptr(), self._ptr(dst, 0),
            self._ptr(said, said_at), Int64(d), Int64(q), Int64(k), Int32(1 if largest else 0), Int64(total),
            grid_dim=(_grid(total, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        var slices = (n + KRY_PEAK_BLOCK - 1) // KRY_PEAK_BLOCK
        var total = 2 * n * k
        var parts = self.ctx.enqueue_create_buffer[DType.float32](3 * slices * k)
        var units = self.ctx.enqueue_create_buffer[DType.float32](2 * k)
        var words = answer_words[DType.float32](self.ctx, dst.address, total, dst.there)
        self.ctx.enqueue_function[krylov_peak_kernel](
            self._ptr(re, 0), self._ptr(im, 0), parts.unsafe_ptr(), Int64(n), Int64(slices), Int64(slices * k),
            grid_dim=(_grid(slices * k, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )
        self.ctx.enqueue_function[krylov_fold_kernel](
            parts.unsafe_ptr(), units.unsafe_ptr(), Int64(slices), Int64(k),
            grid_dim=(_grid(k, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )
        self.ctx.enqueue_function[krylov_phase_kernel](
            self._ptr(re, 0), self._ptr(im, 0), units.unsafe_ptr(), words.unsafe_ptr(), Int64(n), Int64(k),
            Int64(total), grid_dim=(_grid(total, LANCZOS_TPB), 1, 1), block_dim=(LANCZOS_TPB, 1, 1),
        )
        answer_land(self.ctx, words, dst.address, total, dst.there, MEMBER_F32)
        self.ctx.synchronize()
        _ = parts^  # read and written by the launches above
        _ = units^
        _ = words^
