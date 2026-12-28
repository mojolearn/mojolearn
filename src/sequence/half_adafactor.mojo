# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ADAFACTOR OVER FLOAT16 AND BFLOAT16 ARRAYS (lane w1065): the one optimizer of sequence/half_optim.mojo's set whose step
is not elementwise.

WHAT. torch.optim.Adafactor (torch 2.11 torch/optim/_adafactor.py `_single_tensor_adafactor`) on a parameter in its own
dtype: the factors are tensors of that dtype, and each tensor operation computes in float32 and rounds its result to it:
every norm, its square, the mean, the lerp, the product of the factors, its quotient, the clamp and rsqrt, the update
and the sum into the parameter. The step's formulas and its scalars are sequence/adafactor.mojo's and
sequence/opt_torch_scalars64.mojo's; what differs is the rounding after each operation, so the statements stand here.
eps[0] None is the dtype's machine epsilon, as torch reads it.

FOLDS (the float32 step's: sequence/adafactor.mojo THE BLOCKED ORDER). A whole-tensor norm: blocks of AF_NORM_BLOCK values,
a thread each, folded ascending in float32, the block sums added ascending by one thread. A row, a column and a matrix's
mean of row factors: one ascending chain each, a thread a row, column or matrix. The order depends on the sizes alone, the
CPU column runs the same bodies, and no matrix unit is used, so every column gives the same bits.

THE ARENA is a HalfOptim's (the same transfers and layout) with three state ranges: the rows' factor (a vector's variance),
the columns' factor, the update; a second run holds the step's float32 words: [alpha, the applied scale, the block sums,
the matrices' means].

GPU PATH: one upload a tensor, at most ten launches a tensor, one download a tensor, one wait."""
from max.gpu import block_dim, block_idx, thread_idx

from checks.numerics import ftz, identical_mul, identical_rsqrt
from core.d64_words import dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import MEMBER_F16, MEMBER_BF16
from sequence.adafactor import AF_NORM_BLOCK, af_col_floats, af_columns, af_matrices
from sequence.half_optim import HalfOptim, half_item, half_optim_open, half_queue_down, half_queue_up
from sequence.opt_torch_scalars64 import torch_adafactor_scalars
from sequence.seq_wide import BP, WideRun, _WS_DEV, _add, _bp, _div, _fma, _lda, _lds, _lerp, _mul, _rnd, _sqrt, _sta, _sts

comptime _A = DType.float32
comptime _TPB = 128
comptime _ROWS = 2     # the ranges past the parameters (0) and the gradients (1), in units of `span`
comptime _COLS = 3
comptime _UPDATE = 4
comptime _ALPHA = 0    # the scratch's words
comptime _APPLIED = 1
comptime _SUMS = 2

comptime AF_SUMSQ = 0
comptime AF_STEP_ALPHA = 1
comptime AF_DECAY = 2
comptime AF_ROW = 3
comptime AF_COL = 4
comptime AF_MEAN = 5
comptime AF_UPDATE = 6
comptime AF_VECTOR = 7
comptime AF_DENOM = 8
comptime AF_APPLY = 9


@fieldwise_init
struct _AfArgs(ImplicitlyCopyable, Movable):
    var p0: BP
    var p1: BP
    var p2: BP
    var p3: BP
    var p4: BP
    var i0: Int
    var i1: Int
    var f0: Float32
    var f1: Float32


@always_inline
def _chain[S: DType](p: BP, start: Int, n: Int, stride: Int) -> Float32:
    """The sum of n squares, ascending from zero, one fma a term."""
    var s = Float32(0.0)
    for k in range(n):
        var v = _lds[S, _A](p, start + k * stride)
        s = _fma[_A](v, v, s)
    return s


@always_inline
def _norm[S: DType](sums: BP, count: Int) -> Float32:
    """||x|| as a tensor of S, from its block sums."""
    var s = Float32(0.0)
    for k in range(count):
        s = _add[_A](s, _lda[_A](sums, k))
    return _rnd[S, _A](_sqrt[_A](s))


@always_inline
def _moved[S: DType](old: Float32, ss: Float32, count: Int, w: Float32) -> Float32:
    """A factor's lerp toward norm^2 / count: torch.norm(...).square_().div_(count), then lerp_."""
    var nrm = _rnd[S, _A](_sqrt[_A](ss))
    var mean = _rnd[S, _A](_div[_A](_rnd[S, _A](_mul[_A](nrm, nrm)), Float32(count)))
    return _lerp[_A](old, mean, w)


@always_inline
def _update_of[S: DType](estimate: Float32, g: Float32, floor: Float32) -> Float32:
    """var_estimate.clamp_(min=eps1 * eps1).rsqrt_().mul_(grad); `floor` as S holds it."""
    # (`max` for the Metal compiler fault of sequence/adafactor.mojo op_af_alpha)
    var r = _rnd[S, _A](ftz(identical_rsqrt(max(estimate, _rnd[S, _A](floor)))))
    return _mul[_A](r, g)


@always_inline
def half_af_apply[S: DType, OP: Int](t: Int, a: _AfArgs):
    """Element t of operation OP (every column; the words of each in `_half_af_tensor`)."""
    comptime if OP == AF_SUMSQ:
        var lo = t * AF_NORM_BLOCK
        _sta[_A](a.p1, t, _chain[S](a.p0, lo, min(AF_NORM_BLOCK, a.i0 - lo), 1))
    elif OP == AF_STEP_ALPHA:
        # max(eps2, ||p|| / sqrt(numel)) rho
        var rms = _div[_A](_norm[S](a.p0, a.i1), _sqrt[_A](Float32(a.i0)))
        _sta[_A](a.p1, _ALPHA, _mul[_A](max(rms, a.f0), a.f1))
    elif OP == AF_DECAY:
        _sts[S, _A](a.p0, t, _mul[_A](_lds[S, _A](a.p0, t), a.f0))
    elif OP == AF_ROW:
        _sts[S, _A](a.p1, t, _moved[S](_lds[S, _A](a.p1, t), _chain[S](a.p0, t * a.i1, a.i1, 1), a.i1, a.f0))
    elif OP == AF_COL:
        # t = (matrix b, column c)
        var b = t // a.i1
        var first = b * a.i0 * a.i1 + t - b * a.i1
        _sts[S, _A](a.p1, t, _moved[S](_lds[S, _A](a.p1, t), _chain[S](a.p0, first, a.i0, a.i1), a.i0, a.f0))
    elif OP == AF_MEAN:
        # matrix t's row_var.mean().clamp_(min=eps1)
        var s = Float32(0.0)
        for k in range(a.i0):
            s = _add[_A](s, _lds[S, _A](a.p0, t * a.i0 + k))
        _sta[_A](a.p1, t, max(_rnd[S, _A](_div[_A](s, Float32(a.i0))), _rnd[S, _A](a.f0)))
    elif OP == AF_UPDATE:
        var r = t // a.i1
        var b = r // a.i0
        var both = _rnd[S, _A](_mul[_A](_lds[S, _A](a.p1, r), _lds[S, _A](a.p2, b * a.i1 + t - r * a.i1)))
        var estimate = _rnd[S, _A](_div[_A](both, _lda[_A](a.p3, b)))
        _sts[S, _A](a.p4, t, _update_of[S](estimate, _lds[S, _A](a.p0, t), a.f0))
    elif OP == AF_VECTOR:
        var g = _lds[S, _A](a.p0, t)
        var v = _rnd[S, _A](_lerp[_A](_lds[S, _A](a.p1, t), _rnd[S, _A](_mul[_A](g, g)), a.f0))
        _sts[S, _A](a.p1, t, v)
        _sts[S, _A](a.p4, t, _update_of[S](v, g, a.f1))
    elif OP == AF_DENOM:
        # -alpha / max(1, ||update|| / (sqrt(numel) d)); f1 -1, or 1 to ascend (torch negates the gradient: the squares
        # are the same and the update changes its sign, exactly)
        var over = _div[_A](_norm[S](a.p0, a.i1), _mul[_A](_sqrt[_A](Float32(a.i0)), a.f0))
        _sta[_A](a.p1, _APPLIED, _div[_A](_mul[_A](a.f1, _lda[_A](a.p1, _ALPHA)), max(over, Float32(1.0))))
    elif OP == AF_APPLY:
        _sts[S, _A](a.p0, t, _fma[_A](_lda[_A](a.p1, _APPLIED), _lds[S, _A](a.p4, t), _lds[S, _A](a.p0, t)))


def half_af_kernel[S: DType, OP: Int](
    p0: BP, p1: BP, p2: BP, p3: BP, p4: BP, i0: Int64, i1: Int64, f0: Float32, f1: Float32, n: Int64,
):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n):
        half_af_apply[S, OP](t, _AfArgs(p0, p1, p2, p3, p4, Int(i0), Int(i1), f0, f1))


def _launch[S: DType, OP: Int, DEV: Bool](mut rt: WideRun[DEV], a: _AfArgs, n: Int, work: Int) raises:
    """Operation OP over threads 0 .. n - 1; `work` the elements they read (the CPU column's grain)."""
    comptime if DEV:
        rt.ctx.value().enqueue_function[half_af_kernel[S, OP]](
            a.p0, a.p1, a.p2, a.p3, a.p4, Int64(a.i0), Int64(a.i1), a.f0, a.f1, Int64(n),
            grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB,
        )
    else:
        var tasks = host_predict_task_count_work(n, max(n, work))
        var chunk = host_predict_chunk(n, tasks)
        def task(worker: Int) {imm a, imm n, imm chunk}:
            for t in range(worker * chunk, min((worker + 1) * chunk, n)):
                half_af_apply[S, OP](t, a)
        host_parallelize(task, tasks)


def _blocks(n: Int) -> Int:
    return (n + AF_NORM_BLOCK - 1) // AF_NORM_BLOCK


def half_adafactor_open(mut h: HalfOptim, sizes: List[Int], columns: List[Int]) raises:
    """The group's arena and its scratch, for the dtypes in `h.now`; `columns` each tensor's columns word
    (sequence/adafactor.mojo). Once per optimizer (again only when a parameter's dtype changes)."""
    half_optim_open(h, sizes, 3)
    var words = 0
    for j in range(len(sizes)):  # driver-loop: over the group's tensors
        words = max(words, _blocks(sizes[j]) + max(af_matrices(columns[j]), 1))
    h.run.append(WideRun[_WS_DEV](4 * (_SUMS + words)))


def _factors(mut h: HalfOptim, state: List[Int], rows: List[Int], columns: List[Int], up: Bool) raises:
    """Every tensor's factors between the arena and the host's float32 words (`state`: two addresses a tensor, the second
    0 for a vector), a copy and a conversion launch each. The copies out are waited for here."""
    for k in range(2):  # small-loop(the rows' factor, the columns')
        for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
            var piece = h.pieces[q]
            for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors
                var count = rows[j] if k == 0 else af_col_floats(columns[j])
                if count == 0:
                    continue
                var at = (_ROWS + k) * h.span + piece.at + (h.offsets[j] - piece.first) * half_item(piece.code)
                # (a factor is no longer than its tensor, so the tensors' places in the transfer ranges hold it)
                if up:
                    half_queue_up(h, piece.code, state[2 * j + k], h.offsets[j], at, count)
                else:
                    half_queue_down(h, piece.code, at, h.offsets[j], count, state[2 * j + k])
    if not up:
        h.run[0].wait()


def half_adafactor_down(mut h: HalfOptim, state: List[Int], rows: List[Int], columns: List[Int]) raises:
    """The factors into the host words when the arena's are the newest (nothing otherwise)."""
    if h.resident:
        _factors(h, state, rows, columns, False)


def _half_af_tensor[S: DType, DEV: Bool](
    mut rt: WideRun[DEV], words: Int, span: Int, at: Int, n: Int, rows: Int, columns: Int, w: Float32, rho: Float32,
    shrink: Float32, eps1: Float32, eps2: Float32, d: Float32, maximize: Bool,
) raises:
    """One tensor's step: its launches in torch's order, queued. `words` the scratch's address, `at` the tensor's byte in
    every range."""
    var p = _bp(rt.at(at))
    var g = _bp(rt.at(span + at))
    var row = _bp(rt.at(_ROWS * span + at))
    var col = _bp(rt.at(_COLS * span + at))
    var u = _bp(rt.at(_UPDATE * span + at))
    var word = _bp(words)
    var sums = _bp(words + 4 * _SUMS)
    var blocks = _blocks(n)
    var means = _bp(words + 4 * (_SUMS + blocks))
    var floor = ftz(identical_mul(eps1, eps1))
    _launch[S, AF_SUMSQ](rt, _AfArgs(p, sums, p, p, p, n, 0, 0.0, 0.0), blocks, n)
    _launch[S, AF_STEP_ALPHA](rt, _AfArgs(sums, word, p, p, p, n, blocks, eps2, rho), 1, blocks)
    if shrink != Float32(1.0):
        _launch[S, AF_DECAY](rt, _AfArgs(p, p, p, p, p, 0, 0, shrink, 0.0), n, n)
    if columns > 0:
        var C = af_columns(columns)
        var matrices = max(af_matrices(columns), 1)
        var R = rows // matrices
        _launch[S, AF_ROW](rt, _AfArgs(g, row, p, p, p, R, C, w, 0.0), rows, n)
        _launch[S, AF_COL](rt, _AfArgs(g, col, p, p, p, R, C, w, 0.0), matrices * C, n)
        _launch[S, AF_MEAN](rt, _AfArgs(row, means, p, p, p, R, C, eps1, 0.0), matrices, rows)
        _launch[S, AF_UPDATE](rt, _AfArgs(g, row, col, means, u, R, C, floor, 0.0), n, n)
    else:
        _launch[S, AF_VECTOR](rt, _AfArgs(g, row, p, p, u, 0, 0, w, floor), n, n)
    _launch[S, AF_SUMSQ](rt, _AfArgs(u, sums, p, p, p, n, 0, 0.0, 0.0), blocks, n)
    _launch[S, AF_DENOM](rt, _AfArgs(sums, word, p, p, p, n, blocks, d, Float32(1.0) if maximize else Float32(-1.0)), 1,
                         blocks)
    _launch[S, AF_APPLY](rt, _AfArgs(p, word, p, p, u, 0, 0, 0.0, 0.0), n, n)


def half_adafactor_step(
    mut h: HalfOptim, lr: Float64, beta2_decay: Float64, eps1: Float64, own_eps: Bool, eps2: Float64, d: Float64,
    weight_decay: Float64, maximize: Bool, t: Int, rows: List[Int], columns: List[Int], state: List[Int],
) raises:
    """Step t (one-based) of the group: the arrays at `h.p_addr` and `h.g_addr`, the parameters written in place. `eps1`
    is torch's eps[0]; `own_eps` its None: each parameter's own dtype's machine epsilon. `rows` and `columns` each
    tensor's shape words (sequence/adafactor.mojo af_shape_words). `state`: the host words, read when they are the
    newest."""
    if not h.resident:
        _factors(h, state, rows, columns, True)
    var scalars = torch_adafactor_scalars(dw(lr), dw(beta2_decay), t)
    var shrink = Float32(1.0) - ftz(identical_mul(Float32(lr), Float32(weight_decay)))
    var words = h.run[1].at(0)
    for q in range(len(h.pieces)):  # driver-loop: over the group's pieces
        var piece = h.pieces[q]
        var item = half_item(piece.code)
        for j in range(piece.tensor, piece.tensor + piece.tensors):  # driver-loop: over its tensors (their launches)
            var n = h.offsets[j + 1] - h.offsets[j]
            var at = piece.at + (h.offsets[j] - piece.first) * item
            h.run[0].put(at, h.p_addr[j], n * item)
            h.run[0].put(h.span + at, h.g_addr[j], n * item)
            var small = Float32(eps1)
            if piece.code == MEMBER_BF16:
                if own_eps:
                    small = Float32(0.0078125)  # 2^-7
                _half_af_tensor[DType.bfloat16, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, small,
                    Float32(eps2), Float32(d), maximize)
            elif piece.code == MEMBER_F16:
                if own_eps:
                    small = Float32(0.0009765625)  # 2^-10
                _half_af_tensor[DType.float16, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, small,
                    Float32(eps2), Float32(d), maximize)
            else:
                _half_af_tensor[DType.float32, _WS_DEV](
                    h.run[0], words, h.span, at, n, rows[j], columns[j], scalars[0], scalars[1], shrink, small,
                    Float32(eps2), Float32(d), maximize)
            h.run[0].get_queued(h.p_addr[j], at, n * item)
    h.run[0].wait()
    h.resident = True
