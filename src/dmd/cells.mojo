# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THREE UNITS OF THE FAMILY'S OWN (lane w1293, 2026-12-31), host and device by one body; everything else is the kit's.

  dm_power_unit   word (i, j) of the dynamics: a_i w_i^e, e the time of column j in steps, or (RATE) a_i exp(w_i e), e that time.
                  By a grid e = j; by given times (t_j - t0) / dt. With windows, e is counted from the window's first column and the
                  word is 0 outside it. 0^0 is 1, and 0 to a power below 0 no number (NaN). w^e = exp(e log w)
                  (decomposition/matfun_run.mojo `_power_of`): the principal power, which for a whole e is the power; log w once a mode
  dm_scan_unit    line i of z_0 = s_i, z_(j+1) = w_i z_j + g_ij: a forced mode by itself, one chain of its T times
  dm_rate_unit    of mode i the growth rate log|w_i| / dt, or the frequency arg(w_i) / (2 pi dt) in cycles a unit of time; (RATE) of an
                  exponent w_i its real part, or its imaginary part over 2 pi. An eigenvalue 0 grows at minus infinity and does not turn

THE GPU. One launch, one thread a word of the dynamics or a mode of the recurrence; nothing comes home. THE HOST. The lines over
the cores. No state: a second binary compiling this file holds nothing."""
from std.math import inf, nan
from checks.numerics import identical_cos, identical_exp, identical_sin
from core.device_lent import LentAnswers
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.eig_general_cells import CF
from decomposition.eig_general_run import GE_TPB, _dfp, _gid, _grid
from decomposition.planar_kit import KitPair, mx_address, mx_lend
from decomposition.tri_wave_cells import tw_clog
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_mul, tf_sub
from x_decomp.linalg_ops_kit_run import LinKit

#: how a column's time is known: its number; the word of a list; its number within the mode's own window
comptime DM_GRID = 0
comptime DM_TIMES = 1
comptime DM_WINDOWS = 2
comptime DM_SHIFTED = 3  # its number less t0: the amplitudes are those of a later column


@always_inline
def _times(x: CF, y: CF) -> CF:
    return CF(tf_sub(tf_mul(x[0], y[0]), tf_mul(x[1], y[1])), tf_add(tf_mul(x[0], y[1]), tf_mul(x[1], y[0])))


@always_inline
def dm_log_unit(i: Int, w: F32Ptr) -> CF:
    """log w_i, 0 for an eigenvalue 0 (`_power_by` does not read it)."""
    var z = CF(w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    if z[0] == Float32(0.0) and z[1] == Float32(0.0):
        return CF(Float32(0.0), Float32(0.0))
    return tw_clog(z)


@always_inline
def _power_by(z: CF, l: CF, e: Float32) -> CF:
    """z^e of a z whose logarithm l is given: decomposition/matfun_run.mojo `_power_of`'s words."""
    if z[0] == Float32(0.0) and z[1] == Float32(0.0):
        return CF(Float32(0.0), Float32(0.0))
    var size = identical_exp(tf_mul(e, l[0]))
    var turn = tf_mul(e, l[1])
    if turn == Float32(0.0):
        return CF(size, Float32(0.0))
    return CF(tf_mul(size, identical_cos(turn)), tf_mul(size, identical_sin(turn)))


@always_inline
def dm_power_unit[FORM: Int, RATE: Bool](u: Int, wide: Int, w: F32Ptr, a: F32Ptr, t: F32Ptr, t0: Float32, dt: Float32, re: F32Ptr,
                                         im: F32Ptr, l: CF):
    """Word u = i wide + j (module note). w, a: pairs, one a mode; t: the times (DM_TIMES), or pairs (first column, the one past the
    last) a mode (DM_WINDOWS), else unread. l: the logarithm of w_i (`dm_log_unit`), made once a mode; of an exponent (RATE) unread."""
    var i = u // wide
    var j = u - i * wide
    var e = Float32(j)
    comptime if FORM == DM_TIMES:
        e = tf_div(tf_sub(t.unsafe_load(j), t0), dt)
    elif FORM == DM_WINDOWS:
        if e < t.unsafe_load(2 * i) or e >= t.unsafe_load(2 * i + 1):
            re.unsafe_store(u, Float32(0.0))
            im.unsafe_store(u, Float32(0.0))
            return
        e = tf_sub(e, t.unsafe_load(2 * i))
    elif FORM == DM_SHIFTED:
        e = tf_sub(e, t0)
    var z = CF(w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    var p = CF(Float32(1.0), Float32(0.0))
    if e != Float32(0.0):
        comptime if RATE:
            var size = identical_exp(tf_mul(e, z[0]))
            var turn = tf_mul(e, z[1])
            p = CF(tf_mul(size, identical_cos(turn)), tf_mul(size, identical_sin(turn)))
        else:
            comptime if FORM == DM_TIMES or FORM == DM_SHIFTED:
                if e < Float32(0.0) and z[0] == Float32(0.0) and z[1] == Float32(0.0):
                    re.unsafe_store(u, nan[DType.float32]())
                    im.unsafe_store(u, nan[DType.float32]())
                    return
            p = _power_by(z, l, e)
    var made = _times(CF(a.unsafe_load(2 * i), a.unsafe_load(2 * i + 1)), p)
    re.unsafe_store(u, made[0])
    im.unsafe_store(u, made[1])


@always_inline
def dm_scan_unit(i: Int, wide: Int, w: F32Ptr, s: F32Ptr, gr: F32Ptr, gi: F32Ptr, re: F32Ptr, im: F32Ptr):
    """Line i of the forced recurrence (module note): gr, gi (modes, wide) the forcing, whose last column is not read."""
    var z = CF(s.unsafe_load(2 * i), s.unsafe_load(2 * i + 1))
    var by = CF(w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    for j in range(wide):
        var u = i * wide + j
        re.unsafe_store(u, z[0])
        im.unsafe_store(u, z[1])
        var next = _times(by, z)
        z = CF(tf_add(next[0], gr.unsafe_load(u)), tf_add(next[1], gi.unsafe_load(u)))


@always_inline
def dm_rate_unit[TURN: Bool, RATE: Bool](i: Int, w: F32Ptr, dt: Float32, dst: F32Ptr):
    var z = CF(w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    comptime if not RATE:
        if z[0] == Float32(0.0) and z[1] == Float32(0.0):
            dst.unsafe_store(i, Float32(0.0) if TURN else -inf[DType.float32]())
            return
        var l = tw_clog(z)
        z = CF(tf_div(l[0], dt), tf_div(l[1], dt))
    dst.unsafe_store(i, tf_mul(z[1], Float32(0.15915494309189535)) if TURN else z[0])


def dmk_rate_kernel[TURN: Bool, RATE: Bool](w: F32Ptr, dst: F32Ptr, modes: Int64, dt: Float32):
    var i = _gid()
    if i < Int(modes):
        dm_rate_unit[TURN, RATE](i, w, dt, dst)


def dmk_log_kernel(w: F32Ptr, dst: F32Ptr, modes: Int64):
    var i = _gid()
    if i < Int(modes):
        var l = dm_log_unit(i, w)
        dst.unsafe_store(2 * i, l[0])
        dst.unsafe_store(2 * i + 1, l[1])


def dmk_power_kernel[FORM: Int, RATE: Bool](w: F32Ptr, a: F32Ptr, t: F32Ptr, logs: F32Ptr, re: F32Ptr, im: F32Ptr, wide: Int64,
                                            total: Int64, t0: Float32, dt: Float32):
    var u = _gid()
    if u < Int(total):
        var l = CF(Float32(0.0), Float32(0.0))
        comptime if not RATE:
            var i = u // Int(wide)
            l = CF(logs.unsafe_load(2 * i), logs.unsafe_load(2 * i + 1))
        dm_power_unit[FORM, RATE](u, Int(wide), w, a, t, t0, dt, re, im, l)


def dmk_scan_kernel(w: F32Ptr, s: F32Ptr, gr: F32Ptr, gi: F32Ptr, re: F32Ptr, im: F32Ptr, wide: Int64, modes: Int64):
    var i = _gid()
    if i < Int(modes):
        dm_scan_unit(i, Int(wide), w, s, gr, gi, re, im)


def dm_powers[DEVICE: Bool, FORM: Int, RATE: Bool](mut kit: LinKit, w: Int, a: Int, t: Int, wide: Int, t0: Float32, dt: Float32,
                                                   mut held: List[Planar]) raises -> KitPair:
    """The dynamics, (modes, wide), of the kit matrices w and a, both (modes, 2); t: the times or windows, or any matrix the form
    does not read. wide >= 1. `held` keeps the words the kit reads."""
    var modes = kit.r(w)
    var total = modes * wide
    var rooms = LentAnswers(True)
    var wp = F32Ptr(unsafe_from_address=mx_address(kit, w, rooms))
    var ap = F32Ptr(unsafe_from_address=mx_address(kit, a, rooms))
    var tp = F32Ptr(unsafe_from_address=mx_address(kit, t, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, modes, wide, True, False)
        var logs = planar_on(ctx, 1 if RATE else modes, 2, False, False)  # (an exponent's has none: one row, never read)
        comptime if not RATE:
            ctx.enqueue_function[dmk_log_kernel](wp, _dfp(logs.there[0]), Int64(modes), grid_dim=_grid(modes), block_dim=GE_TPB)
        ctx.enqueue_function[dmk_power_kernel[FORM, RATE]](wp, ap, tp, _dfp(logs.there[0]), _dfp(made.there[0]), _dfp(made.there[1]),
                                                           Int64(wide), Int64(total), t0, dt, grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        _ = logs^  # read by the launch the wait ended
        held.append(made^)
    else:
        var made = Planar(modes, wide, True)
        var re = F32Ptr(unsafe_from_address=made.at(0))
        var im = F32Ptr(unsafe_from_address=made.at(1))

        def line(i: Int) {imm wp, imm ap, imm tp, imm re, imm im, imm wide, imm t0, imm dt}:
            var l = CF(Float32(0.0), Float32(0.0))
            comptime if not RATE:
                l = dm_log_unit(i, wp)
            for u in range(i * wide, (i + 1) * wide):  # parallel: this task's mode
                dm_power_unit[FORM, RATE](u, wide, wp, ap, tp, t0, dt, re, im, l)

        host_parallelize(line, modes, 60 * total)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1])


def dm_rates[DEVICE: Bool, TURN: Bool, RATE: Bool](mut kit: LinKit, w: Int, dt: Float32, mut held: List[Planar]) raises -> Int:
    """The rate of every mode of w (modes, 2), a row (1, modes)."""
    var modes = kit.r(w)
    var rooms = LentAnswers(True)
    var wp = F32Ptr(unsafe_from_address=mx_address(kit, w, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, 1, modes, False, False)
        ctx.enqueue_function[dmk_rate_kernel[TURN, RATE]](wp, _dfp(made.there[0]), Int64(modes), dt, grid_dim=_grid(modes),
                                                          block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(1, modes, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))
        for i in range(modes):  # small-loop(the modes, a logarithm each)
            dm_rate_unit[TURN, RATE](i, wp, dt, dst)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re


def dm_scan[DEVICE: Bool](mut kit: LinKit, w: Int, start: Int, forcing: KitPair, mut held: List[Planar]) raises -> KitPair:
    """The forced recurrence of every mode, (modes, T): w and start (modes, 2), forcing (modes, T)."""
    var modes = kit.r(w)
    var wide = kit.c(forcing.re)
    var rooms = LentAnswers(True)
    var im_part = forcing.im if forcing.im >= 0 else kit.zeros(modes, wide)
    var wp = F32Ptr(unsafe_from_address=mx_address(kit, w, rooms))
    var sp = F32Ptr(unsafe_from_address=mx_address(kit, start, rooms))
    var gr = F32Ptr(unsafe_from_address=mx_address(kit, forcing.re, rooms))
    var gi = F32Ptr(unsafe_from_address=mx_address(kit, im_part, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, modes, wide, True, False)
        ctx.enqueue_function[dmk_scan_kernel](wp, sp, gr, gi, _dfp(made.there[0]), _dfp(made.there[1]), Int64(wide), Int64(modes),
                                              grid_dim=_grid(modes), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(modes, wide, True)
        var re = F32Ptr(unsafe_from_address=made.at(0))
        var im = F32Ptr(unsafe_from_address=made.at(1))

        def line(i: Int) {imm wp, imm sp, imm gr, imm gi, imm re, imm im, imm wide}:
            dm_scan_unit(i, wide, wp, sp, gr, gi, re, im)

        host_parallelize(line, modes, 8 * modes * wide)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1])
