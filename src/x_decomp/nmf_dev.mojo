# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""x_decomp/nmf.mojo's NMF solver loops on resident device matrices (lane
py-runtime-b): the same statements on `DKit` (x_decomp/kit_device.mojo),
the same cells on the same values, so the same words as the host column.
GPU binding only.

Lane n4-mds-labelprop-nmf-loops (2026-11-09): both solvers run as the
executor's bounded device loop (autograd/program_loop_device.mojo). W and H
(Ht for CD) are the loop's carried state, written in place only through
`DKit.put_gated`; the stopping test is a one-thread criterion kernel over the
summed words on the device (`nmf_err_f32`, `nmf_mu_stop_f32`,
`nmf_cd_stop_f32` of x_decomp/nmf.mojo, the host column's functions). The host
reads the loop's register block once per chunk: MU every 10 iterations (its
criterion period, so no iteration runs past the stop), CD every
NMF_CD_LOOP_CHUNK. Before, MU read 1-3 error words home per 10 iterations and
CD 1-2 violation words per iteration."""
# TOMBSTONE: nmf-mu-cd-host-word-loops (REFACTORED onto autograd/program_loop_device.mojo) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
from std.memory import unsafe_memcpy
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.bounded_loop import LoopTimers
from core.bounded_loop_device import LoopRegisters, LoopStep, bounded_device_loop, loop_lap
from core.step_gate import STEP_DONE, STEP_FAIL, STEP_ITER, STEP_STOP_ITER
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.fit_history import history_at
from x_decomp.cells import F32Ptr, I32Ptr, add
from x_decomp.device import xd_ctx
from x_decomp.kit import (
    Mat, OP_ABS, OP_ADD, OP_ADDS, OP_AXPY, OP_DIV, OP_EXP, OP_GTS, OP_LOGS, OP_MAXS, OP_MUL, OP_MUZ, OP_RECIP,
    OP_MINS, OP_SCALE, OP_SELECT, OP_SQ, OP_SQDIFF, OP_SQRT, mat_const, mat_eye, mat_from,
)
from x_decomp.kit_device import DKit, DMat
from x_decomp.nmf import (
    NMF_ERR_FRO, NMF_ERR_KL, NMF_F32_EPS, NMF_LOG_FLOOR, NMF_SMALL, NMF_ZERO_ERR0, NmfArgs, _f32_prod, _nrm_or0,
    nmf_cd_stop_f32, nmf_err_f32, nmf_err_kind, nmf_floors, nmf_gamma, nmf_mu_stop_f32,
)

#: CD's iterations enqueued between two reads of the loop's register block.
#: The stop is tested every iteration on the device; up to this many minus
#: one sweeps run gated past it (their state writes are no-ops). A cost
#: rule, not a shape: one drain per eight sweeps against at most seven
#: wasted sweeps (KMeans' Lloyd loop reads every 8 as well).
comptime NMF_CD_LOOP_CHUNK = 8
#: MU tests its error every 10 iterations (`_mu`'s period).
comptime NMF_MU_CHECK_PERIOD = 10
#: The failure code the MU criterion stores when the first error is 0.
comptime NMF_FAIL_ZERO_ERR0 = 1


def _view(D: DMat) -> DMat:
    """A non-owning view of all of D (the loop writes D's own buffer)."""
    return DMat(rows_of=D, row0=0, rows=D.r)


def _gate(mut registers: LoopRegisters) -> I32Ptr:
    return registers.words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _err_words_dev(k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64) raises -> List[DMat]:
    """`NMF._err`'s summed words, on the device, in `nmf_err_f32`'s order."""
    if beta == 2.0:
        var out = List[DMat]()
        out.append(k.ew1(OP_SQRT, _sqdiff_total_dev(k, M, k.mm(W, H, False, False)), 0.0))
        return out^
    return nmf_divergence_words_dev(k, M, W, H, beta)


def _sqdiff_total_dev(k: DKit, A: DMat, B: DMat) raises -> DMat:
    """sum (A - B)^2, one word."""
    return k.total(k.ew2(OP_SQDIFF, A, B))


def nmf_pow_pos_dev(k: DKit, A: DMat, p: Float64) raises -> DMat:
    """`nmf_pow_pos`."""
    return k.ew1(OP_EXP, k.ew1(OP_SCALE, k.ew1(OP_LOGS, A, NMF_LOG_FLOOR), p), 0.0)


def nmf_pow_dev(k: DKit, A: DMat, p: Float64) raises -> DMat:
    """`nmf_pow`."""
    return k.ew3(OP_SELECT, A, nmf_pow_pos_dev(k, A, p), A, 0.0)


def _beta_words_dev(k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64) raises -> List[DMat]:
    """`_beta_words`: the one combined word, then two zero words (each its own buffer, as the criterion kernels take
    three)."""
    var P = k.mm(W, H, False, False)
    var kept = k.ew2(OP_MUL, M, k.ew1(OP_GTS, M, NMF_F32_EPS))
    var r = k.total(nmf_pow_dev(k, kept, beta))
    var cross = k.total(k.ew2(OP_MUL, kept, nmf_pow_pos_dev(k, k.ew1(OP_MAXS, P, NMF_F32_EPS), beta - 1.0)))
    r = k.ew2s(OP_AXPY, r, cross, -beta)
    r = k.ew2s(OP_AXPY, r, k.total(nmf_pow_dev(k, P, beta)), beta - 1.0)
    var out = List[DMat]()
    out.append(k.ew1(OP_SCALE, r, 1.0 / (beta * (beta - 1.0))))
    out.append(k.zeros(1, 1))
    out.append(k.zeros(1, 1))
    return out^


def nmf_divergence_words_dev(k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64) raises -> List[DMat]:
    """`nmf_divergence_words` on the device, in `nmf_divergence_f32`'s order (one to three words)."""
    var kind = nmf_err_kind(beta)
    if kind == NMF_ERR_KL and beta != 1.0:
        return _beta_words_dev(k, M, W, H, beta)
    var out = List[DMat]()
    if kind == NMF_ERR_FRO:
        out.append(_sqdiff_total_dev(k, M, k.mm(W, H, False, False)))
        return out^
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    var keep = k.ew1(OP_GTS, M, NMF_F32_EPS)
    var div = k.ew2(OP_DIV, M, WH)
    if kind == NMF_ERR_KL:
        out.append(k.total(k.ew2(OP_MUL, k.ew2(OP_MUL, M, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR)), keep)))
        out.append(k.mm(k.colsum(W), k.rowsum(H), False, False))
        out.append(k.total(k.ew2(OP_MUL, M, keep)))
        return out^
    out.append(k.total(k.ew2(OP_MUL, div, keep)))
    out.append(k.total(k.ew2(OP_MUL, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR), keep)))
    return out^


@always_inline
def _nmf_mu_crit_body[HIST: Bool](
    words: I32Ptr, a: F32Ptr, b: F32Ptr, c: F32Ptr, state: F32Ptr, kind: Int32, mc: Float32, tol: Float32,
    it: Int32, hist: F32Ptr,
):
    """One thread. it == 0 (before the loop): the first error into state[0]
    (err0) and state[1] (prev). Else, while the loop runs: a zero err0 stops
    it with NMF_FAIL_ZERO_ERR0 (Python's ZeroDivisionError), `nmf_mu_stop_f32`
    stops it, otherwise prev = err. HIST (store_history, lane w530-t11b): the
    tested error into hist[it / 10 - 1] (two words a row: [error, iteration])
    before the stop test, as the host column adds it (x_decomp/nmf.mojo
    `nmf_mu`); the buffer is read home once after the loop."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    var err = nmf_err_f32(Int(kind), a.unsafe_load(0), b.unsafe_load(0), c.unsafe_load(0), mc)
    if it == Int32(0):
        state.unsafe_store(0, err)
        state.unsafe_store(1, err)
        return
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    words.unsafe_store(STEP_ITER, it)
    var err0 = state.unsafe_load(0)
    if err0 == Float32(0):
        words.unsafe_store(STEP_FAIL, Int32(NMF_FAIL_ZERO_ERR0))
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))
        return
    comptime if HIST:
        var row = Int(it) // NMF_MU_CHECK_PERIOD - 1
        hist.unsafe_store(2 * row, err)
        hist.unsafe_store(2 * row + 1, Float32(it))
    if nmf_mu_stop_f32(state.unsafe_load(1), err, err0, tol):
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))
        return
    state.unsafe_store(1, err)


def nmf_mu_crit_kernel(
    words: I32Ptr, a: F32Ptr, b: F32Ptr, c: F32Ptr, state: F32Ptr, kind: Int32, mc: Float32, tol: Float32,
    it: Int32,
):
    """`_nmf_mu_crit_body` without a history (the default launch, the old statements)."""
    _nmf_mu_crit_body[False](words, a, b, c, state, kind, mc, tol, it, state)


def nmf_mu_crit_hist_kernel(
    words: I32Ptr, a: F32Ptr, b: F32Ptr, c: F32Ptr, state: F32Ptr, kind: Int32, mc: Float32, tol: Float32,
    it: Int32, hist: F32Ptr,
):
    """`_nmf_mu_crit_body` with store_history's device rows (launched only by a fit that asked)."""
    _nmf_mu_crit_body[True](words, a, b, c, state, kind, mc, tol, it, hist)


@always_inline
def _nmf_cd_crit_body[HIST: Bool](
    words: I32Ptr, v1: F32Ptr, v2: F32Ptr, two: Int32, state: F32Ptr, tol: Float32, it: Int32, hist: F32Ptr
):
    """One thread, while the loop runs: the sweep's violation (both halves
    summed when `two`), the first one kept in state[0], and `nmf_cd_stop_f32`.
    HIST (store_history, lane w530-t11b): the violation into hist[it - 1]
    before the stop test (the gated sweeps past the stop return above it), as
    the host column adds it; read home once after the loop."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    words.unsafe_store(STEP_ITER, it)
    var v = v1.unsafe_load(0)
    if two != Int32(0):
        v = add(v, v2.unsafe_load(0))
    if it == Int32(1):
        state.unsafe_store(0, v)
    comptime if HIST:
        hist.unsafe_store(Int(it) - 1, v)
    if nmf_cd_stop_f32(v, state.unsafe_load(0), tol):
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))


def nmf_cd_crit_kernel(words: I32Ptr, v1: F32Ptr, v2: F32Ptr, two: Int32, state: F32Ptr, tol: Float32, it: Int32):
    """`_nmf_cd_crit_body` without a history (the default launch, the old statements)."""
    _nmf_cd_crit_body[False](words, v1, v2, two, state, tol, it, state)


def nmf_cd_crit_hist_kernel(
    words: I32Ptr, v1: F32Ptr, v2: F32Ptr, two: Int32, state: F32Ptr, tol: Float32, it: Int32, hist: F32Ptr
):
    """`_nmf_cd_crit_body` with store_history's device rows (launched only by a fit that asked)."""
    _nmf_cd_crit_body[True](words, v1, v2, two, state, tol, it, hist)


# ---- THE MULTIPLICATIVE UPDATE, one body (lane w736, 2026-12-23): x_decomp/nmf.mojo's functions on the resident kit,
# the launches `_MuStep` enqueued inline, in the same order; `_MuStep` and the mini-batch steps (x_decomp/
# nmf_batch_dev.mojo) call them, inlined. Each only enqueues: the caller writes its state through `put_gated`.


@always_inline
def nmf_floor_small_dev(k: DKit, A: DMat, zero: DMat) raises -> DMat:
    """`nmf_floor_small`."""
    return k.ew3(OP_SELECT, A, A, zero, NMF_SMALL)


@fieldwise_init
struct NmfTermsDev(Movable):
    """`NmfTerms` on the device."""
    var num: DMat
    var den: DMat


@always_inline
def _mu_regs_dev(k: DKit, var den: DMat, A: DMat, l1: Float64, l2: Float64) raises -> DMat:
    """`_mu_regs`."""
    if l1 > 0:
        den = k.ew1(OP_ADDS, den, l1)
    if l2 > 0:
        den = k.ew2s(OP_AXPY, den, A, l2)
    return den^


@always_inline
def _mu_scale_dev(k: DKit, A: DMat, num: DMat, den: DMat, gamma: Float64, eps: DMat) raises -> DMat:
    """`_mu_scale`."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED (its use here: the fused multiplicative update cell) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 9eacb23639.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED.expdel2-17-decomposition.patch.
    var safe = k.ew3(OP_SELECT, k.ew1(OP_ABS, den, 0.0), den, eps, 0.0)
    var delta = k.ew2(OP_DIV, num, safe)
    if gamma == 0.5:
        delta = k.ew1(OP_SQRT, delta, 0.0)
    elif gamma != 1.0:
        delta = nmf_pow_dev(k, delta, gamma)
    return k.ew2(OP_MUL, A, delta)


def _beta_terms_dev(k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64) raises -> NmfTermsDev:
    """`_beta_terms`."""
    var P = k.mm(W, H, False, False)
    if beta > 2.0:
        return NmfTermsDev(k.ew2(OP_MUL, M, nmf_pow_dev(k, P, beta - 2.0)), nmf_pow_dev(k, P, beta - 1.0))
    var safe = k.ew1(OP_MAXS, P, NMF_F32_EPS)
    var num = k.ew2(OP_MUL, M, nmf_pow_pos_dev(k, safe, beta - 2.0))
    if beta > 1.0:
        return NmfTermsDev(num^, nmf_pow_dev(k, P, beta - 1.0))
    return NmfTermsDev(num^, nmf_pow_pos_dev(k, safe, beta - 1.0))


def nmf_w_beta_dev(
    k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64, l1: Float64, l2: Float64, eps: DMat
) raises -> DMat:
    """`nmf_w_beta`."""
    var t = _beta_terms_dev(k, M, W, H, beta)
    var num = k.mm(t.num, H, False, True)
    var den = _mu_regs_dev(k, k.mm(t.den, H, False, True), W, l1, l2)
    return _mu_scale_dev(k, W, num, den, nmf_gamma(beta), eps)


@always_inline
def nmf_w_fro_dev(k: DKit, W: DMat, num: DMat, gram: DMat, l1: Float64, l2: Float64) raises -> DMat:
    """`nmf_w_fro`."""
    var den = _mu_regs_dev(k, k.mm(W, gram, False, False), W, l1, l2)
    return k.ew3(OP_MUZ, W, num, den, NMF_F32_EPS)


@always_inline
def nmf_w_kl_num_dev(k: DKit, M: DMat, W: DMat, H: DMat) raises -> DMat:
    """`nmf_w_kl_num`."""
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    return k.mm(k.ew2(OP_DIV, M, WH), H, False, True)


@always_inline
def nmf_w_kl_dev(k: DKit, W: DMat, num: DMat, h_sum: DMat, l1: Float64, l2: Float64, eps: DMat) raises -> DMat:
    """`nmf_w_kl`."""
    var den = _mu_regs_dev(k, k.ew2(OP_ADD, k.zeros(W.r, W.c), h_sum), W, l1, l2)
    return _mu_scale_dev(k, W, num, den, 1.0, eps)


@always_inline
def nmf_w_is_dev(k: DKit, M: DMat, W: DMat, H: DMat, l1: Float64, l2: Float64, eps: DMat) raises -> DMat:
    """`nmf_w_is`."""
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    var P = k.ew1(OP_RECIP, WH, 0.0)
    var num = k.mm(k.ew2(OP_DIV, k.ew2(OP_DIV, M, WH), WH), H, False, True)
    var den = _mu_regs_dev(k, k.mm(P, H, False, True), W, l1, l2)
    return _mu_scale_dev(k, W, num, den, 0.5, eps)


@always_inline
def nmf_w_update_dev(
    k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64, l1: Float64, l2: Float64, eps: DMat
) raises -> DMat:
    """`nmf_w_update`."""
    if beta == 2.0:
        return nmf_w_fro_dev(k, W, k.mm(M, H, False, True), k.mm(H, H, False, True), l1, l2)
    if beta == 1.0:
        return nmf_w_kl_dev(k, W, nmf_w_kl_num_dev(k, M, W, H), k.vec_t(k.rowsum(H)), l1, l2, eps)
    if beta == 0.0:
        return nmf_w_is_dev(k, M, W, H, l1, l2, eps)
    return nmf_w_beta_dev(k, M, W, H, beta, l1, l2, eps)


@always_inline
def nmf_h_terms_dev(
    k: DKit, M: DMat, W: DMat, H: DMat, beta: Float64, l1: Float64, l2: Float64, one: DMat
) raises -> NmfTermsDev:
    """`nmf_h_terms`."""
    var num: DMat
    var den: DMat
    if beta == 2.0:
        num = k.mm(W, M, True, False)
        den = k.mm(k.mm(W, W, True, False), H, False, False)
    elif beta != 1.0 and beta != 0.0:
        var t = _beta_terms_dev(k, M, W, H, beta)
        num = k.mm(W, t.num, True, False)
        den = k.mm(W, t.den, True, False)
    else:
        var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
        if beta == 1.0:
            num = k.mm(W, k.ew2(OP_DIV, M, WH), True, False)
            var ws = k.colsum(W)
            ws = k.ew3(OP_SELECT, k.ew1(OP_ABS, ws, 0.0), ws, one, 0.0)
            den = k.ew2(OP_ADD, k.zeros(H.r, H.c), k.vec_t(ws^))
        else:
            var P = k.ew1(OP_RECIP, WH, 0.0)
            num = k.mm(W, k.ew2(OP_DIV, k.ew2(OP_DIV, M, WH), WH), True, False)
            den = k.mm(W, P, True, False)
    den = _mu_regs_dev(k, den^, H, l1, l2)
    return NmfTermsDev(num^, den^)


struct _MuStep[HIST: Bool](LoopStep, Movable):
    """One `_mu` / `_mu_beta` iteration as a step of the bounded device loop:
    W and H (views of the caller's matrices) written through `put_gated`,
    then every NMF_MU_CHECK_PERIOD iterations (tol > 0) the error words and
    the criterion kernel. HIST (store_history, lane w530-t11b): the criterion
    is `nmf_mu_crit_hist_kernel` writing `hist` (2 words a test, allocated
    once here); [False] launches the old kernel and holds an empty `hist`."""
    var k: DKit
    var M: DMat
    var W: DMat
    var H: DMat
    var a: NmfArgs
    var kind: Int
    var gamma: Float64
    var floors: Bool
    var eps: DMat
    var one: DMat
    var zero: DMat
    var state: DMat
    var hist: DMat

    def __init__(out self, M: DMat, W: DMat, H: DMat, a: NmfArgs) raises:
        var k = DKit()
        var eps = k.upload(mat_const(NMF_F32_EPS, 1, 1))
        var one = k.upload(mat_const(1.0, 1, 1))
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C26_PRODUCTS (its use here: the fixed-H products computed once) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at e46341292a.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_PRODUCTS.expdel2-17-decomposition.patch.
        self.floors = nmf_floors(a.beta)
        if self.floors:
            self.zero = k.zeros(1, 1)
        else:
            self.zero = DMat(rows_of=eps, row0=0, rows=0)  # an empty view: no allocation
        self.k = k^
        self.M = _view(M)
        self.W = _view(W)
        self.H = _view(H)
        self.a = a.copy()
        self.kind = nmf_err_kind(a.beta)
        self.gamma = nmf_gamma(a.beta)
        self.eps = eps^
        self.one = one^
        var state = DMat(1, 2)
        comptime if Self.HIST:
            # one row per error test the loop can make (max_iter / 10), two words each
            self.hist = DMat(max(a.max_iter // NMF_MU_CHECK_PERIOD, 1), 2)
        else:
            self.hist = DMat(rows_of=state, row0=0, rows=0)  # an empty view: no allocation on the default path
        self.state = state^

    def criterion(self, mut registers: LoopRegisters, it: Int) raises:
        """The error words of the current W, H and the criterion kernel
        (it == 0: err0, before the loop)."""
        var w = _err_words_dev(self.k, self.M, self.W, self.H, self.a.beta)
        var pa = w[0].p()
        var pb = pa
        var pc = pa
        if len(w) > 1:
            pb = w[1].p()
        if len(w) > 2:
            pc = w[2].p()
        comptime if Self.HIST:
            self.k.ctx.enqueue_function[nmf_mu_crit_hist_kernel](
                _gate(registers), pa, pb, pc, self.state.p(), Int32(self.kind), Float32(self.M.r * self.M.c),
                Float32(self.a.tol), Int32(it), self.hist.p(), grid_dim=1, block_dim=1,
            )
        else:
            self.k.ctx.enqueue_function[nmf_mu_crit_kernel](
                _gate(registers), pa, pb, pc, self.state.p(), Int32(self.kind), Float32(self.M.r * self.M.c),
                Float32(self.a.tol), Int32(it), grid_dim=1, block_dim=1,
            )
        _ = w^

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var gate = _gate(registers)
        var beta = self.a.beta
        var Wn = nmf_w_update_dev(self.k, self.M, self.W, self.H, beta, self.a.l1w, self.a.l2w, self.eps)
        if self.floors:
            Wn = nmf_floor_small_dev(self.k, Wn, self.zero)
        self.k.put_gated(gate, self.W, Wn)
        if self.a.update_h:
            var t = nmf_h_terms_dev(self.k, self.M, self.W, self.H, beta, self.a.l1h, self.a.l2h, self.one)
            if beta == 2.0:
                self.k.put_gated(gate, self.H, self.k.ew3(OP_MUZ, self.H, t.num, t.den, NMF_F32_EPS))
            else:
                var Hn = _mu_scale_dev(self.k, self.H, t.num, t.den, self.gamma, self.eps)
                if self.floors:
                    Hn = nmf_floor_small_dev(self.k, Hn, self.zero)
                self.k.put_gated(gate, self.H, Hn)
        loop_lap(ctx, timers, "mu_update")
        if self.a.tol > 0 and it % NMF_MU_CHECK_PERIOD == 0:
            self.criterion(registers, it)
            loop_lap(ctx, timers, "criterion")


def nmf_mu_dev(M: DMat, mut W: DMat, mut H: DMat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`NMF._mu` (and `_mu_beta` for any other beta): W and H updated in place.
    Returns the iteration count, or NMF_ZERO_ERR0. `loop` receives the
    update loop's clock: read before the bounded loop and after its last
    register read, which drains the stream (no synchronization added).
    store_history (lane w530-t11b): `a.history` nonzero runs the [True] step,
    chosen once per solve."""
    if a.history != 0:
        return _nmf_mu_dev[True](M, W, H, a, loop)
    return _nmf_mu_dev[False](M, W, H, a, loop)


def _history_rows_add(h: Mat, rows: Int, columns: Int, history: Int):
    """store_history (lane w530-t11b): the device rows a HIST criterion kernel wrote, already read home ONCE after
    the loop by the caller (`k.get(step.hist)` then the kit's one sync: each borrow of the step a separate
    statement, the form mds_dev.mojo `_smacof_start_dev` uses), added to the FitHistory at `history`, each float32
    word widened exactly, as the host column adds the same words."""
    var table = history_at(history)
    for r in range(rows):  # small-loop(the kept rows of one fit's history, once per fit that asked for it)
        if columns == 1:
            table[].add(Float64(h.d[r]))
        else:
            table[].add(Float64(h.d[2 * r]), Float64(h.d[2 * r + 1]))


def _nmf_mu_dev[HIST: Bool](M: DMat, mut W: DMat, mut H: DMat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`nmf_mu_dev`'s body for one variant (HIST: the history rows kept on the device, read once at the end)."""
    var ctx = xd_ctx()
    var registers = LoopRegisters(ctx)
    var step = _MuStep[HIST](M, W, H, a)
    if a.tol > 0:
        step.criterion(registers, 0)
    # tol <= 0 has no criterion: the whole bound is one chunk, one read
    var check = NMF_MU_CHECK_PERIOD if a.tol > 0 else max(a.max_iter, 1)
    var timers = LoopTimers("nmf.mu")
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    var outcome = bounded_device_loop(ctx, step, registers, 1, a.max_iter, check, timers)
    loop = fit_loop_stop(loop_start, outcome.stop_iteration if outcome.converged else max(a.max_iter, 0))
    timers.report()
    step.k.sync()  # the step kit's held uploads, before it goes
    if outcome.converged and registers.failure() == NMF_FAIL_ZERO_ERR0:
        return NMF_ZERO_ERR0
    comptime if HIST:
        # one row per error test the loop made: every 10 iterations up to the last one run
        if a.tol > 0:
            var ran = outcome.stop_iteration if outcome.converged else max(a.max_iter, 0)
            var rows = ran // NMF_MU_CHECK_PERIOD
            if rows > 0:
                var hh = step.k.get(step.hist)  # the one download of the rows, after the loop
                step.k.sync()
                _history_rows_add(hh, rows, 2, a.history)
                _ = hh^
    if outcome.converged:
        return outcome.stop_iteration
    return max(a.max_iter, 0)


def _cd_sweep_dev(k: DKit, gate: I32Ptr, W: DMat, G: DMat, C: DMat, perm: DMat) raises -> DMat:
    """`cd_rows` on a copy of W, the copy written back through `put_gated`;
    the violation word stays on the device."""
    var Wc = k.copy(W)
    var v = k.cd_rows_enq(Wc, G, C, perm)
    k.put_gated(gate, W, Wc)
    return v^


def _cd_side_dev(k: DKit, gate: I32Ptr, M: DMat, W: DMat, Ht: DMat, l1: Float64, l2: Float64,
                 perm: DMat, eye: DMat, trans: Bool) raises -> DMat:
    """`NMF._cd_side`: one half sweep of W against Ht (W's buffer, gated).
    `eye` is the k x k identity, uploaded once per fit when an l2 term is set."""
    var HHt = k.mm(Ht, Ht, True, False)
    var XHt = k.mm(M, Ht, trans, False)
    if l2 != 0.0:
        HHt = k.ew2s(OP_AXPY, HHt, eye, l2)
    if l1 != 0.0:
        XHt = k.ew1(OP_ADDS, XHt, -l1)
    return _cd_sweep_dev(k, gate, W, HHt, XHt, perm)


struct _CdStep[HIST: Bool](LoopStep, Movable):
    """One `_cd` iteration as a step of the bounded device loop: the W half
    sweep (and with update_H the Ht half sweep), each on a copy written back
    through `put_gated`, then the violation criterion kernel. The coordinate
    order is the identity (uploaded once) or a Philox draw's stable order,
    both on the device; the draw counter advances per enqueued half sweep in
    the host column's order. HIST (store_history, lane w530-t11b): the
    criterion is `nmf_cd_crit_hist_kernel` writing `hist` (one word a sweep,
    allocated once here); [False] launches the old kernel."""
    var k: DKit
    var M: DMat
    var W: DMat
    var Ht: DMat
    var a: NmfArgs
    var kc: Int
    var draws: Int
    var ident: DMat
    var eye: DMat
    var state: DMat
    var hist: DMat

    def __init__(out self, M: DMat, W: DMat, Ht: DMat, a: NmfArgs) raises:
        var k = DKit()
        var kc = W.c
        # the per-fit constants, up once
        var ident = k.iota_i32(kc) if not a.shuffle else DMat(0, 0)
        var eye = k.upload(mat_eye(kc)) if (a.l2w != 0.0 or a.l2h != 0.0) else DMat(0, 0)
        self.k = k^
        self.M = _view(M)
        self.W = _view(W)
        self.Ht = _view(Ht)
        self.a = a.copy()
        self.kc = kc
        self.draws = 0
        self.ident = ident^
        self.eye = eye^
        var state = DMat(1, 1)
        comptime if Self.HIST:
            self.hist = DMat(max(a.max_iter, 1), 1)  # one violation word per sweep the loop can run
        else:
            self.hist = DMat(rows_of=state, row0=0, rows=0)  # an empty view: no allocation on the default path
        self.state = state^

    def _perm(mut self) raises -> DMat:
        """`NMF._perm`: a view of the identity, or the next Philox draw's
        stable order (int32 words, on the device)."""
        if not self.a.shuffle:
            return _view(self.ident)
        self.draws += 1
        var r = self.k.rand(1, self.kc, self.a.seed, 200 + self.draws, 0)
        return self.k.order_small_dev(r)

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var gate = _gate(registers)
        var p1 = self._perm()
        var v1: DMat
        v1 = _cd_side_dev(self.k, gate, self.M, self.W, self.Ht, self.a.l1w, self.a.l2w, p1, self.eye, False)
        loop_lap(ctx, timers, "cd_w")
        var two = self.a.update_h
        var v2 = DMat(0, 0)
        if two:
            var p2 = self._perm()
            v2 = _cd_side_dev(self.k, gate, self.M, self.Ht, self.W, self.a.l1h, self.a.l2h, p2, self.eye, True)
            loop_lap(ctx, timers, "cd_h")
        var p1v = v1.p()
        var p2v = p1v
        if two:
            p2v = v2.p()
        comptime if Self.HIST:
            self.k.ctx.enqueue_function[nmf_cd_crit_hist_kernel](
                gate, p1v, p2v, Int32(1 if two else 0), self.state.p(), Float32(self.a.tol),
                Int32(it), self.hist.p(), grid_dim=1, block_dim=1,
            )
        else:
            self.k.ctx.enqueue_function[nmf_cd_crit_kernel](
                gate, p1v, p2v, Int32(1 if two else 0), self.state.p(), Float32(self.a.tol),
                Int32(it), grid_dim=1, block_dim=1,
            )
        loop_lap(ctx, timers, "criterion")


def nmf_cd_dev(M: DMat, mut W: DMat, mut H: DMat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`NMF._cd`: W and (update_H) H updated. Returns the iteration count;
    `loop` receives the sweep loop's clock (stopped after the bounded loop's
    last register read, which drains the stream). store_history (lane
    w530-t11b): `a.history` nonzero runs the [True] step, chosen once per solve."""
    if a.history != 0:
        return _nmf_cd_dev[True](M, W, H, a, loop)
    return _nmf_cd_dev[False](M, W, H, a, loop)


def _nmf_cd_dev[HIST: Bool](M: DMat, mut W: DMat, mut H: DMat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`nmf_cd_dev`'s body for one variant (HIST: one violation word a sweep on the device, read once at the end)."""
    var k = DKit()
    var Ht = k.t(H)
    var ctx = xd_ctx()
    var registers = LoopRegisters(ctx)
    var step = _CdStep[HIST](M, W, Ht, a)
    var timers = LoopTimers("nmf.cd")
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    var outcome = bounded_device_loop(ctx, step, registers, 1, a.max_iter, NMF_CD_LOOP_CHUNK, timers)
    loop = fit_loop_stop(loop_start, outcome.stop_iteration if outcome.converged else max(a.max_iter, 0))
    timers.report()
    step.k.sync()  # the step kit's held uploads, before it goes
    comptime if HIST:
        # one row per sweep run: up to the stopping sweep (the gated sweeps past it wrote nothing)
        var rows = outcome.stop_iteration if outcome.converged else max(a.max_iter, 0)
        if rows > 0:
            var hh = step.k.get(step.hist)  # the one download of the rows, after the loop
            step.k.sync()
            _history_rows_add(hh, rows, 1, a.history)
            _ = hh^
    if a.update_h:
        H = k.t(Ht)
    if outcome.converged:
        return outcome.stop_iteration
    return max(a.max_iter, 0)


def _nmf_solve_shape(n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs) raises:
    if n * d > 2147483647 or n * nc > 2147483647 or nc * d > 2147483647:
        raise Error("x_decomp: nmf shape out of range")
    if solver == 0 and a.beta != 2.0:
        raise Error("x_decomp: nmf cd takes beta 2")


def nmf_solve_dev_run(
    px: F32Ptr, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs, mut loop: FitLoop
) raises -> Int:
    """`nmf_solve_run` on the resident kit; `loop` receives the solver
    loop's clock (after the uploads, before the readback)."""
    _nmf_solve_shape(n, d, nc, solver, a)
    var k = DKit()
    var X = k.upload(mat_from(px, n, d))
    var it = _nmf_solve_dev_on(k, X, pw, ph, n, d, nc, solver, a, loop)
    _ = X^
    return it


def nmf_solve_pool_dev_run(
    x_id: Int, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs, mut loop: FitLoop
) raises -> Int:
    """`nmf_solve_dev_run` over X already on the device (lane vdf-scope-neural4): `x_id` the x_decomp pool id of
    the n x d X (the caller's, read in place, never freed here: a fold the XDecomp member took on the device, or
    the X the owner's kit uploaded for its negativity test). No download and no second upload of X; the same
    cells on the same words, so the same bits as `nmf_solve_dev_run` and the host column."""
    _nmf_solve_shape(n, d, nc, solver, a)
    if x_id < 0:
        raise Error("x_decomp: nmf needs a resident X pool id")
    var k = DKit()
    var X = DMat(borrowed_pool=x_id, r=n, c=d)
    var it = _nmf_solve_dev_on(k, X, pw, ph, n, d, nc, solver, a, loop)
    _ = X^
    return it


def _nmf_solve_dev_on(
    mut k: DKit, X: DMat, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs,
    mut loop: FitLoop,
) raises -> Int:
    """The solve of `nmf_solve_dev_run` over the resident X: W and H uploaded from pw / ph, solved, written back."""
    var it = 0
    var W = k.upload(mat_from(pw, n, nc))
    var H = k.upload(mat_from(ph, nc, d))
    if solver == 0:
        it = nmf_cd_dev(X, W, H, a, loop)
    else:
        it = nmf_mu_dev(X, W, H, a, loop)
    var hw = k.get(W)
    var hh = k.get(H)
    k.sync()
    # the downloaded words copied out whole (lane vdf-scope-neural4: was a host loop over the elements)
    if n * nc > 0:
        unsafe_memcpy(dest=pw, src=F32Ptr(unsafe_from_address=Int(hw.d.unsafe_ptr())), count=n * nc)
    if nc * d > 0:
        unsafe_memcpy(dest=ph, src=F32Ptr(unsafe_from_address=Int(hh.d.unsafe_ptr())), count=nc * d)
    _ = hw^
    _ = hh^
    return it


def nmf_nndsvd_dev_run(
    pu: F32Ptr, ps: F32Ptr, pv: F32Ptr, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, r: Int, nc: Int
) raises -> Int:
    """`nmf_nndsvd_run` on the resident kit (the same cells per component;
    U's column j taken as the row of U^T, the same words in an n x 1 shape)."""
    if nc > r or n * r > 2147483647 or r * d > 2147483647 or n * nc > 2147483647:
        raise Error("x_decomp: nndsvd shape out of range")
    var k = DKit()
    var Ut = k.t(k.upload(mat_from(pu, n, r)))
    var Sd = k.upload(mat_from(ps, r, 1))
    var V = k.upload(mat_from(pv, r, d))
    var Wt = k.zeros(nc, n)
    var H = k.zeros(nc, d)
    for j in range(nc):  # small-loop(nc: components): one factor pair per component, each a whole-matrix cell chain
        var x = k.vec_t(k.rows(Ut, j, j + 1))
        var y = k.rows(V, j, j + 1)
        var sj = k.rows(Sd, j, j + 1)
        var wc: DMat
        var hr: DMat
        if j == 0:
            var rr = k.ew1(OP_SQRT, sj, 0.0)
            wc = k.ew2(OP_MUL, k.ew1(OP_ABS, x, 0.0), rr)
            hr = k.ew2(OP_MUL, k.ew1(OP_ABS, y, 0.0), rr)
        else:
            var xp = k.ew1(OP_MAXS, x, 0.0)
            var yp = k.ew1(OP_MAXS, y, 0.0)
            var xn = k.ew1(OP_ABS, k.ew1(OP_MINS, x, 0.0), 0.0)
            var yn = k.ew1(OP_ABS, k.ew1(OP_MINS, y, 0.0), 0.0)
            var xpn = _vnorm_dev(k, xp)
            var ypn = _vnorm_dev(k, yp)
            var xnn = _vnorm_dev(k, xn)
            var ynn = _vnorm_dev(k, yn)
            var mp = _f32_prod(xpn, ypn)
            var mn = _f32_prod(xnn, ynn)
            var uu: DMat
            var vv: DMat
            var sigma: Float64
            if mp > mn:
                uu = k.ew1(OP_SCALE, xp, _nrm_or0(xpn))
                vv = k.ew1(OP_SCALE, yp, _nrm_or0(ypn))
                sigma = mp
            else:
                uu = k.ew1(OP_SCALE, xn, _nrm_or0(xnn))
                vv = k.ew1(OP_SCALE, yn, _nrm_or0(ynn))
                sigma = mn
            var lbd = k.ew1(OP_SQRT, k.ew1(OP_SCALE, sj, sigma), 0.0)
            wc = k.ew2(OP_MUL, uu, lbd)
            hr = k.ew2(OP_MUL, vv, lbd)
        k.place_row(Wt, wc, j)
        k.place_row(H, hr, j)
    var Wd = k.t(Wt)
    var hw = k.get(Wd)
    var hh = k.get(H)
    k.sync()
    _ = Wd^
    for i in range(n * nc):
        pw.unsafe_store(i, hw.d[i])
    for i in range(nc * d):
        ph.unsafe_store(i, hh.d[i])
    return nc


def _vnorm_dev(mut k: DKit, v: DMat) raises -> Float64:
    return k.word(k.ew1(OP_SQRT, k.total(k.ew1(OP_SQ, v, 0.0)), 0.0))
