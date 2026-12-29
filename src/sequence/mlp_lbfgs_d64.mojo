# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE L-BFGS OF A BINARY64 MULTI-LAYER PERCEPTRON (operand_format='float64', solver='lbfgs'): the vector steps of
x_linear/lbfgs.mojo (`lb_direction`, `lb_accept`, `lb_pair`: Nocedal and Wright, Numerical Optimization, 2nd ed.,
Algorithm 7.4) and of its fold x_linear/vfold.mojo, statement for statement over core/d64_words.mojo's binary64 words.

WHY A SECOND FORM. Those functions are float32 throughout (their pointers, their operations, their scratch), and a
float64 fit has no float32 statement; the two types share no text a compiler could take for both without rewriting the
float32 one, which every linear L-BFGS fit runs. What is not a word's arithmetic is theirs: the team
(x_linear/team.mojo), the chunk length and the scratch of a fold, the history's length, and the state's layout
(x_linear/lbfgs_device.mojo `lbd_*`, counted in elements).

ON A DEVICE the state never leaves it: a unit of the driver (sequence/mlp_lbfgs.mojo) is a trial launch (a thread a
parameter), the evaluation, and ONE launch that judges the trial, makes the pair and runs the two-loop recursion on one
block of LBD_TPB threads; the host reads the twelve words the float32 form's unit reads, once. On the host the same
bodies run as a team of one: the same words, for every sum is the same aligned tree. Every operation is one of
core/d64_words.mojo's, rounded on its own (a product is rounded, then added), so the words are one on every column.

THE CONSTANTS are x_linear/lbfgs.mojo's (Armijo 1e-4, curvature 0.9, the least s'y 1e-10 |s| |y|). The width inside which
the objective is taken for noise is this width's own: 1e-6 there for float32's 2^-23, scaled by 2^-29: 2e-15.

THE APPLE KERNEL'S SIZE (AGENTS.md part 6). By the counted sizes of the software doubles (a sum 461 instructions, a
product 239, a quotient 200, a root 150) a fold is about 3,500 at each of its eleven sites and everything else under
8,000: about 50,000 inlined instructions for the step kernel.

CARE: reached by operand_format='float64' with solver='lbfgs' only; sequence/mlp_f64_step.mojo is its one importer, so an
edit here rebuilds the unit doublesnn. State: none. Serial by nature: the recursion over the history's ten pairs; every
vector is dealt across the block."""
# PROVENANCE: this repository's x_linear/lbfgs.mojo, x_linear/lbfgs_device.mojo and x_linear/vfold.mojo, which cite
# J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., 2006; IEEE Std 754-2019. No library's code was copied;
# no MAX source or other MAX-licensed material was read.
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, dfrom_int, dgt, dle, dlt, dmul, dneg, dsqrt, dsub, dto_int, dw,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from sequence.mlp_d64_ops import DP, d64_bits, _ld, _st, _word
from x_decomp.ops import IP
from x_linear.lbfgs import LBFGS_M
from x_linear.lbfgs_device import (
    LBD_TPB, lbd_blocks, lbd_dr, lbd_flags, lbd_g, lbd_parts, lbd_rho, lbd_s, lbd_sc, lbd_th, lbd_y,
)
from x_linear.team import Team, team_at
from x_linear.vfold import VCH, VSTACK, vchunks
from x_linear.witness import witness_end

comptime _ARMIJO = dw(1e-4)
comptime _CURVATURE = dw(0.9)
comptime _PAIR = dw(1e-10)
comptime _NOISE = dw(2e-15)
#: the least width of the noise, for an objective at 0
comptime _NOISE_LEAST = dw(1e-300)


# ------------------------------------------------------------------ the fold (x_linear/vfold.mojo in binary64)
@always_inline
def _join[DOT: Bool](a: D64, b: D64) -> D64:
    comptime if DOT:
        return dadd(a, b)
    else:
        return b if dgt(b, a) else a


@always_inline
def _part[DOT: Bool](w: DP, a: Int, b: Int, p: Int, chunk: Int) -> D64:
    """Chunk `chunk` of VCH entries, ascending from zero: the products w[a + j] w[b + j], or the largest |w[a + j]|."""
    var acc = D64_ZERO
    for j in range(chunk * VCH, min(chunk * VCH + VCH, p)):
        comptime if DOT:
            acc = dadd(acc, dmul(_ld(w, a + j), _ld(w, b + j)))
        else:
            acc = _join[False](acc, dabs(_ld(w, a + j)))
    return acc


def _fold_serial[DOT: Bool](w: DP, a: Int, b: Int, p: Int) -> D64:
    """One thread: the aligned tree over the chunks (a binary counter)."""
    var vals = Array[D64, VSTACK](fill=D64_ZERO)
    var lvls = Array[Int, VSTACK](fill=0)
    var top = 0
    for c in range(vchunks(p)):
        var v = _part[DOT](w, a, b, p, c)
        var lv = 0
        while top > 0 and lvls[top - 1] == lv:
            v = _join[DOT](vals[top - 1], v)
            top -= 1
            lv += 1
        vals[top] = v
        lvls[top] = lv
        top += 1
    if top == 0:
        return D64_ZERO
    var r = vals[top - 1]
    var k = top - 2
    while k >= 0:
        r = _join[DOT](vals[k], r)
        k -= 1
    return r


def _fold_team[DOT: Bool](t: Team, w: DP, a: Int, b: Int, p: Int, parts: Int) -> D64:
    """The team: a thread a chunk, then the tree level by level through the words from w[parts]."""
    var m = vchunks(p)
    if m == 0:
        return D64_ZERO
    for c in range(t.tid, m, t.nt):
        _st(w, parts + c, _part[DOT](w, a, b, p, c))
    t.sync()
    var src = parts
    var dst = parts + m
    var cur = m
    while cur > 1:
        var half = cur // 2
        var nxt = (cur + 1) // 2
        for i in range(t.tid, nxt, t.nt):
            if i < half:
                _st(w, dst + i, _join[DOT](_ld(w, src + 2 * i), _ld(w, src + 2 * i + 1)))
            else:
                _st(w, dst + i, _ld(w, src + cur - 1))
        t.sync()
        var other = src
        src = dst
        dst = other
        cur = nxt
    var r = _ld(w, src)
    t.sync()
    return r


@always_inline
def _dot(t: Team, w: DP, a: Int, b: Int, p: Int) -> D64:
    """The sum over j < p of w[a + j] w[b + j]; every thread returns it."""
    if t.nt == 1:
        return _fold_serial[True](w, a, b, p)
    return _fold_team[True](t, w, a, b, p, lbd_parts(p))


@always_inline
def _largest(t: Team, w: DP, a: Int, p: Int) -> D64:
    """The largest |w[a + j]|, j < p."""
    if t.nt == 1:
        return _fold_serial[False](w, a, a, p)
    return _fold_team[False](t, w, a, a, p, lbd_parts(p))


# ------------------------------------------------------------------ the vector steps (x_linear/lbfgs.mojo in binary64)
def _direction(t: Team, w: DP, p: Int, o: Int, count_in: Int, head_in: Int, tol: D64) -> Tuple[Int, D64, Int, Int]:
    """`lb_direction` at parity o: (stop, slope, count, head); the direction in place."""
    var count = count_in
    var head = head_in
    var g = lbd_g(p, o)
    var dr = lbd_dr(p, o)
    var s_at = lbd_s(p)
    var y_at = lbd_y(p)
    var rho = lbd_rho(p)
    if dle(_largest(t, w, g, p), tol):
        return (1, D64_ZERO, count, head)
    for j in range(t.tid, p, t.nt):
        _st(w, dr + j, _ld(w, g + j))
    t.sync()
    var shares = Array[D64, LBFGS_M](fill=D64_ZERO)
    for kk in range(count):
        var k = (head - 1 - kk + 2 * LBFGS_M) % LBFGS_M
        var a = dmul(_ld(w, rho + k), _dot(t, w, s_at + k * p, dr, p))
        shares[k] = a
        for j in range(t.tid, p, t.nt):
            _st(w, dr + j, dsub(_ld(w, dr + j), dmul(a, _ld(w, y_at + k * p + j))))
        t.sync()
    var gamma: D64
    if count > 0:
        var k = (head - 1 + LBFGS_M) % LBFGS_M
        gamma = ddiv(_dot(t, w, s_at + k * p, y_at + k * p, p), _dot(t, w, y_at + k * p, y_at + k * p, p))
    else:
        gamma = ddiv(D64_ONE, _join[False](D64_ONE, dsqrt(_dot(t, w, g, g, p))))
    for j in range(t.tid, p, t.nt):
        _st(w, dr + j, dmul(gamma, _ld(w, dr + j)))
    t.sync()
    for kk in range(count):
        var k = (head - count + kk + 2 * LBFGS_M) % LBFGS_M
        var b = dmul(_ld(w, rho + k), _dot(t, w, y_at + k * p, dr, p))
        var c = dsub(shares[k], b)
        for j in range(t.tid, p, t.nt):
            _st(w, dr + j, dadd(_ld(w, dr + j), dmul(c, _ld(w, s_at + k * p + j))))
        t.sync()
    for j in range(t.tid, p, t.nt):
        _st(w, dr + j, dneg(_ld(w, dr + j)))
    t.sync()
    var slope = _dot(t, w, g, dr, p)
    if not dlt(slope, D64_ZERO):
        # not a direction of descent: the history is dropped for the plain gradient
        count = 0
        head = 0
        for j in range(t.tid, p, t.nt):
            _st(w, dr + j, dneg(_ld(w, g + j)))
        t.sync()
        slope = _dot(t, w, g, dr, p)
        if not dlt(slope, D64_ZERO):
            return (1, slope, count, head)
    return (0, slope, count, head)


def _accept(t: Team, w: DP, p: Int, c: Int, before: D64, after: D64, step_size: D64, slope: D64) -> Bool:
    """`lb_accept`: Armijo's test, or inside the objective's noise the strong Wolfe curvature test (a NaN is neither)."""
    if dle(after, dadd(before, dmul(dmul(_ARMIJO, step_size), slope))):
        return True
    if dle(after, dadd(before, dadd(dmul(_NOISE, dabs(before)), _NOISE_LEAST))):
        var along = _dot(t, w, lbd_g(p, 1 - c), lbd_dr(p, c), p)
        return dle(dabs(along), dmul(_CURVATURE, dabs(slope)))
    return False


def _pair(t: Team, w: DP, p: Int, c: Int, count_in: Int, head_in: Int) -> Tuple[Int, Int]:
    """`lb_pair`: s and y into the ring's slot `head`, kept when s'y is positive enough: (count, head)."""
    var count = count_in
    var head = head_in
    var o = 1 - c
    var s_k = lbd_s(p) + head * p
    var y_k = lbd_y(p) + head * p
    for j in range(t.tid, p, t.nt):
        _st(w, s_k + j, dsub(_ld(w, lbd_th(p, o) + j), _ld(w, lbd_th(p, c) + j)))
        _st(w, y_k + j, dsub(_ld(w, lbd_g(p, o) + j), _ld(w, lbd_g(p, c) + j)))
    t.sync()
    var sy = _dot(t, w, s_k, y_k, p)
    var ss = _dot(t, w, s_k, s_k, p)
    var yy = _dot(t, w, y_k, y_k, p)
    if dgt(sy, dmul(_PAIR, dsqrt(dmul(ss, yy)))) and dgt(sy, D64_ZERO):
        if t.lead():
            _st(w, lbd_rho(p) + head, ddiv(D64_ONE, sy))
        head = (head + 1) % LBFGS_M
        if count < LBFGS_M:
            count += 1
    elif count == LBFGS_M:
        count = LBFGS_M - 1
    t.sync()
    return (count, head)


# ------------------------------------------------------------------ the three launches' bodies, both columns
@always_inline
def _start(t: Team, w: DP, p: Int, tol: D64):
    """The first direction, of an empty history, at parity 0, and the flags (accepted, stop)."""
    var r = _direction(t, w, p, 0, 0, 0, tol)
    if t.lead():
        var sc = lbd_sc(p, 0)
        _st(w, sc + 1, r[1])
        _st(w, sc + 2, dfrom_int(r[2]))
        _st(w, sc + 3, dfrom_int(r[3]))
        _st(w, lbd_flags(p), D64_ONE)
        _st(w, lbd_flags(p) + 1, dfrom_int(r[0]))


@always_inline
def _trial(w: DP, p: Int, c: Int, step_size: D64, j: Int):
    """Parameter j of the trial point: theta[1 - c] = theta[c] + step_size direction[c]."""
    _st(w, lbd_th(p, 1 - c) + j, dcanon(dadd(_ld(w, lbd_th(p, c) + j), dmul(step_size, _ld(w, lbd_dr(p, c) + j)))))


@always_inline
def _step(t: Team, w: DP, p: Int, c: Int, step_size: D64, tol: D64):
    """Accept or not; on accept the pair and the next direction at parity 1 - c. It reads parity c and the trial's
    evaluation and writes parity 1 - c and the ring's free slot, so a rerun writes the same words."""
    var o = 1 - c
    var at_c = lbd_sc(p, c)
    var at_o = lbd_sc(p, o)
    var accepted = _accept(t, w, p, c, _ld(w, at_c), _ld(w, at_o), step_size, _ld(w, at_c + 1))
    if accepted:
        var pair = _pair(t, w, p, c, dto_int(_ld(w, at_c + 2)), dto_int(_ld(w, at_c + 3)))
        var r = _direction(t, w, p, o, pair[0], pair[1], tol)
        if t.lead():
            _st(w, at_o + 1, r[1])
            _st(w, at_o + 2, dfrom_int(r[2]))
            _st(w, at_o + 3, dfrom_int(r[3]))
            _st(w, lbd_flags(p) + 1, dfrom_int(r[0]))
    if t.lead():
        _st(w, lbd_flags(p), D64_ONE if accepted else D64_ZERO)


@always_inline
def _team(w: DP, tid: Int, nt: Int) -> Team:
    """Thread `tid` of `nt` (the team's own scratch words are not used: the folds' are in the state)."""
    return team_at(tid, nt, w.unsafe_bitcast[Float32]().unsafe_origin_cast[MutAnyOrigin](), 0, 0, 0)


# ------------------------------------------------------------------ a GPU's launches
def lbfgs_d64_start_kernel(lw: DP, p: Int32, tol: Int64, wf: IP, woff: Int32, nonce: Int32):
    _start(_team(lw, Int(thread_idx.x), Int(block_dim.x)), lw, Int(p), _word(Int(tol)))
    witness_end(wf, woff, nonce)


def lbfgs_d64_trial_kernel(lw: DP, p: Int32, c: Int32, step_size: Int64, wf: IP, woff: Int32, nonce: Int32):
    var j = Int(block_idx.x) * LBD_TPB + Int(thread_idx.x)
    if j < Int(p):
        _trial(lw, Int(p), Int(c), _word(Int(step_size)), j)
    witness_end(wf, woff, nonce)


def lbfgs_d64_step_kernel(
    lw: DP, p: Int32, c: Int32, step_size: Int64, tol: Int64, wf: IP, woff: Int32, nonce: Int32,
):
    _step(_team(lw, Int(thread_idx.x), Int(block_dim.x)), lw, Int(p), Int(c), _word(Int(step_size)), _word(Int(tol)))
    witness_end(wf, woff, nonce)


def lbfgs_d64_start_enqueue(ctx: DeviceContext, lw: DP, p: Int, tol: Float64, wf: IP, nonce: Int32) raises:
    ctx.enqueue_function[lbfgs_d64_start_kernel](lw, Int32(p), Int64(d64_bits(tol)), wf, Int32(0), nonce, grid_dim=1, block_dim=LBD_TPB)  # small-launch(p: parameters): one block strides the P-vector recursion, sequential over the pairs


def lbfgs_d64_trial_enqueue(
    ctx: DeviceContext, lw: DP, p: Int, c: Int, step_size: Float64, wf: IP, nonce: Int32,
) raises:
    ctx.enqueue_function[lbfgs_d64_trial_kernel](
        lw, Int32(p), Int32(c), Int64(d64_bits(step_size)), wf, Int32(0), nonce, grid_dim=lbd_blocks(p),
        block_dim=LBD_TPB,
    )


def lbfgs_d64_step_enqueue(
    ctx: DeviceContext, lw: DP, p: Int, c: Int, step_size: Float64, tol: Float64, wf: IP, nonce: Int32,
) raises:
    ctx.enqueue_function[lbfgs_d64_step_kernel](lw, Int32(p), Int32(c), Int64(d64_bits(step_size)), Int64(d64_bits(tol)), wf, Int32(lbd_blocks(p)), nonce, grid_dim=1, block_dim=LBD_TPB)  # small-launch(p: parameters): one block strides the P-vector accept, pair and recursion, sequential over the pairs


# ------------------------------------------------------------------ the host's: the same bodies, a team of one
def lbfgs_d64_start_host(lw: DP, p: Int, tol: Float64):
    _start(_team(lw, 0, 1), lw, p, dw(tol))


def lbfgs_d64_trial_host(lw: DP, p: Int, c: Int, step_size: Float64):
    """The trial point across the host's cores."""
    var word = dw(step_size)
    var tasks = host_predict_task_count_work(p, 2 * p)
    var chunk = host_predict_chunk(p, tasks)
    def task(worker: Int) {imm lw, imm p, imm c, imm word, imm chunk}:
        for j in range(worker * chunk, min((worker + 1) * chunk, p)):
            _trial(lw, p, c, word, j)
    host_parallelize(task, tasks)


def lbfgs_d64_step_host(lw: DP, p: Int, c: Int, step_size: Float64, tol: Float64):
    _step(_team(lw, 0, 1), lw, p, c, dw(step_size), dw(tol))
