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

THE WORD W (lane S10e): float32, or a binary64 number in 64 bits (core/width_words.mojo), which the matrix kit's `wide` names; the
float32 instance is the one there was.

THE GPU. One launch, one thread a word of the dynamics or a mode of the recurrence; nothing comes home. THE HOST. The lines over
the cores. No state: a second binary compiling this file holds nothing."""
from checks.numerics import identical_cos, identical_exp, identical_sin
from core.atan_d64 import datan2_words
from core.d64_words import dw
from core.device_lent import LentAnswers
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.special_elem_d64 import sx_sincos
from core.width_words import ueq, uexp, uge, ulog, ult, unan, uneg_inf  # lane S10e: uexp flushes, which the float32 body never did: `_exp`
from decomposition.eig_general_cells import ge_hypot
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.planar_kit import KitPair, mx_address, mx_lend
from decomposition.tri_wave_cells import tw_clog
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.width_cells import WordPtr, tw_add as tf_add, tw_div as tf_div, tw_fix, tw_int, tw_mul as tf_mul, tw_sub as tf_sub

#: how a column's time is known: its number; the word of a list; its number within the mode's own window
comptime DM_GRID = 0
comptime DM_TIMES = 1
comptime DM_WINDOWS = 2
comptime DM_SHIFTED = 3  # its number less t0: the amplitudes are those of a later column


@always_inline
def dm_word[W: DType](x: Float64) -> Scalar[W]:
    """x, a number of the host, in the word W."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


@always_inline
def _times[W: DType](x: SIMD[W, 2], y: SIMD[W, 2]) -> SIMD[W, 2]:
    return SIMD[W, 2](tf_sub(tf_mul(x[0], y[0]), tf_mul(x[1], y[1])), tf_add(tf_mul(x[0], y[1]), tf_mul(x[1], y[0])))


@always_inline
def _none[W: DType](z: SIMD[W, 2]) -> Bool:
    """z is 0."""
    return ueq(z[0], tw_int[W](0)) and ueq(z[1], tw_int[W](0))


@always_inline
def dm_clog[W: DType](z: SIMD[W, 2]) -> SIMD[W, 2]:
    """The principal logarithm of a z that is not 0 (decomposition/tri_wave_cells.mojo `tw_clog`)."""
    comptime if W == DType.uint64:
        return SIMD[W, 2](ulog(ge_hypot(z[0], z[1])), rebind[Scalar[W]](datan2_words(rebind[UInt64](z[1]), rebind[UInt64](z[0]))))
    else:
        return rebind[SIMD[W, 2]](tw_clog(rebind[SIMD[DType.float32, 2]](z)))


@always_inline
def _exp[W: DType](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return uexp(x)
    else:
        return rebind[Scalar[W]](identical_exp(rebind[Float32](x)))


@always_inline
def _on_circle[W: DType](turn: Scalar[W]) -> SIMD[W, 2]:
    """(cos, sin) of an angle."""
    comptime if W == DType.uint64:
        var both = sx_sincos(rebind[UInt64](turn))
        return SIMD[W, 2](rebind[Scalar[W]](both[1]), rebind[Scalar[W]](both[0]))
    else:
        return SIMD[W, 2](rebind[Scalar[W]](identical_cos(rebind[Float32](turn))), rebind[Scalar[W]](identical_sin(rebind[Float32](turn))))


@always_inline
def dm_log_unit[W: DType](i: Int, w: WordPtr[W]) -> SIMD[W, 2]:
    """log w_i, 0 for an eigenvalue 0 (`dm_power_by` does not read it)."""
    var z = SIMD[W, 2](w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    if _none(z):
        return SIMD[W, 2](tw_int[W](0), tw_int[W](0))
    return dm_clog(z)


@always_inline
def dm_power_by[W: DType](z: SIMD[W, 2], l: SIMD[W, 2], e: Scalar[W]) -> SIMD[W, 2]:
    """z^e of a z whose logarithm l is given: decomposition/matfun_run.mojo `_power_of`'s words."""
    if _none(z):
        return SIMD[W, 2](tw_int[W](0), tw_int[W](0))
    var size = _exp(tf_mul(e, l[0]))
    var turn = tf_mul(e, l[1])
    if ueq(turn, tw_int[W](0)):
        return SIMD[W, 2](size, tw_int[W](0))
    var at = _on_circle(turn)
    return SIMD[W, 2](tf_mul(size, at[0]), tf_mul(size, at[1]))


@always_inline
def dm_power_unit[W: DType, //, FORM: Int, RATE: Bool](u: Int, wide: Int, w: WordPtr[W], a: WordPtr[W], t: WordPtr[W], t0: Scalar[W],
                                                       dt: Scalar[W], re: WordPtr[W], im: WordPtr[W], l: SIMD[W, 2]):
    """Word u = i wide + j (module note). w, a: pairs, one a mode; t: the times (DM_TIMES), or pairs (first column, the one past the
    last) a mode (DM_WINDOWS), else unread. l: the logarithm of w_i (`dm_log_unit`), made once a mode; of an exponent (RATE) unread."""
    var zero = tw_int[W](0)
    var i = u // wide
    var j = u - i * wide
    var e = tw_int[W](j)
    comptime if FORM == DM_TIMES:
        e = tf_div(tf_sub(t.unsafe_load(j), t0), dt)
    elif FORM == DM_WINDOWS:
        if ult(e, t.unsafe_load(2 * i)) or uge(e, t.unsafe_load(2 * i + 1)):
            re.unsafe_store(u, zero)
            im.unsafe_store(u, zero)
            return
        e = tf_sub(e, t.unsafe_load(2 * i))
    elif FORM == DM_SHIFTED:
        e = tf_sub(e, t0)
    var z = SIMD[W, 2](w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    var p = SIMD[W, 2](tw_int[W](1), zero)
    if not ueq(e, zero):
        comptime if RATE:
            var size = _exp(tf_mul(e, z[0]))
            var at = _on_circle(tf_mul(e, z[1]))
            p = SIMD[W, 2](tf_mul(size, at[0]), tf_mul(size, at[1]))
        else:
            comptime if FORM == DM_TIMES or FORM == DM_SHIFTED:
                if ult(e, zero) and _none(z):
                    re.unsafe_store(u, unan[W]())
                    im.unsafe_store(u, unan[W]())
                    return
            p = dm_power_by(z, l, e)
    var made = _times(SIMD[W, 2](a.unsafe_load(2 * i), a.unsafe_load(2 * i + 1)), p)
    re.unsafe_store(u, made[0])
    im.unsafe_store(u, made[1])


@always_inline
def dm_scan_unit[W: DType](i: Int, wide: Int, w: WordPtr[W], s: WordPtr[W], gr: WordPtr[W], gi: WordPtr[W], re: WordPtr[W], im: WordPtr[W]):
    """Line i of the forced recurrence (module note): gr, gi (modes, wide) the forcing, whose last column is not read."""
    var z = SIMD[W, 2](s.unsafe_load(2 * i), s.unsafe_load(2 * i + 1))
    var by = SIMD[W, 2](w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    for j in range(wide):
        var u = i * wide + j
        re.unsafe_store(u, z[0])
        im.unsafe_store(u, z[1])
        var next = _times(by, z)
        z = SIMD[W, 2](tf_add(next[0], gr.unsafe_load(u)), tf_add(next[1], gi.unsafe_load(u)))


@always_inline
def dm_rate_unit[W: DType, //, TURN: Bool, RATE: Bool](i: Int, w: WordPtr[W], dt: Scalar[W], dst: WordPtr[W]):
    var z = SIMD[W, 2](w.unsafe_load(2 * i), w.unsafe_load(2 * i + 1))
    comptime if not RATE:
        if _none(z):
            dst.unsafe_store(i, tw_int[W](0) if TURN else uneg_inf[W]())
            return
        var l = dm_clog(z)
        z = SIMD[W, 2](tf_div(l[0], dt), tf_div(l[1], dt))
    dst.unsafe_store(i, tf_mul(z[1], tw_fix[W, 0.15915494309189535]()) if TURN else z[0])


def dmk_rate_kernel[W: DType, TURN: Bool, RATE: Bool](w: WordPtr[W], dst: WordPtr[W], modes: Int64, dt: Scalar[W]):
    var i = _gid()
    if i < Int(modes):
        dm_rate_unit[TURN, RATE](i, w, dt, dst)


def dmk_log_kernel[W: DType](w: WordPtr[W], dst: WordPtr[W], modes: Int64):
    var i = _gid()
    if i < Int(modes):
        var l = dm_log_unit(i, w)
        dst.unsafe_store(2 * i, l[0])
        dst.unsafe_store(2 * i + 1, l[1])


def dmk_power_kernel[W: DType, FORM: Int, RATE: Bool](w: WordPtr[W], a: WordPtr[W], t: WordPtr[W], logs: WordPtr[W], re: WordPtr[W],
                                                      im: WordPtr[W], wide: Int64, total: Int64, t0: Scalar[W], dt: Scalar[W]):
    var u = _gid()
    if u < Int(total):
        var l = SIMD[W, 2](tw_int[W](0), tw_int[W](0))
        comptime if not RATE:
            var i = u // Int(wide)
            l = SIMD[W, 2](logs.unsafe_load(2 * i), logs.unsafe_load(2 * i + 1))
        dm_power_unit[FORM, RATE](u, Int(wide), w, a, t, t0, dt, re, im, l)


def dmk_scan_kernel[W: DType](w: WordPtr[W], s: WordPtr[W], gr: WordPtr[W], gi: WordPtr[W], re: WordPtr[W], im: WordPtr[W], wide: Int64,
                              modes: Int64):
    var i = _gid()
    if i < Int(modes):
        dm_scan_unit(i, Int(wide), w, s, gr, gi, re, im)


def dm_powers[DEVICE: Bool, FORM: Int, RATE: Bool](mut kit: LinKit, w: Int, a: Int, t: Int, wide: Int, t0: Float64, dt: Float64,
                                                   mut held: List[Planar]) raises -> KitPair:
    """The dynamics, (modes, wide), of the kit matrices w and a, both (modes, 2); t: the times or windows, or any matrix the form
    does not read. wide >= 1. `held` keeps the words the kit reads."""
    if kit.wide:
        return _powers[DType.uint64, DEVICE, FORM, RATE](kit, w, a, t, wide, t0, dt, held)
    return _powers[DType.float32, DEVICE, FORM, RATE](kit, w, a, t, wide, t0, dt, held)


def _powers[W: DType, DEVICE: Bool, FORM: Int, RATE: Bool](mut kit: LinKit, w: Int, a: Int, t: Int, wide: Int, t0_in: Float64,
                                                           dt_in: Float64, mut held: List[Planar]) raises -> KitPair:
    var t0 = dm_word[W](t0_in)
    var dt = dm_word[W](dt_in)
    var modes = kit.r(w)
    var total = modes * wide
    var rooms = LentAnswers(True)
    var wp = WordPtr[W](unsafe_from_address=mx_address(kit, w, rooms))
    var ap = WordPtr[W](unsafe_from_address=mx_address(kit, a, rooms))
    var tp = WordPtr[W](unsafe_from_address=mx_address(kit, t, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, modes, wide, True, False, kit.wide)
        var logs = planar_on(ctx, 1 if RATE else modes, 2, False, False, kit.wide)  # (an exponent's has none: one row, never read)
        var lp = WordPtr[W](unsafe_from_address=logs.at(0))
        comptime if not RATE:
            ctx.enqueue_function[dmk_log_kernel[W]](wp, lp, Int64(modes), grid_dim=_grid(modes), block_dim=GE_TPB)
        ctx.enqueue_function[dmk_power_kernel[W, FORM, RATE]](wp, ap, tp, lp, WordPtr[W](unsafe_from_address=made.at(0)),
                                                              WordPtr[W](unsafe_from_address=made.at(1)), Int64(wide), Int64(total), t0, dt,
                                                              grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        _ = logs^  # read by the launch the wait ended
        held.append(made^)
    else:
        var made = Planar(modes, wide, True, kit.wide)
        var re = WordPtr[W](unsafe_from_address=made.at(0))
        var im = WordPtr[W](unsafe_from_address=made.at(1))

        def line(i: Int) {imm wp, imm ap, imm tp, imm re, imm im, imm wide, imm t0, imm dt}:
            var l = SIMD[W, 2](tw_int[W](0), tw_int[W](0))
            comptime if not RATE:
                l = dm_log_unit(i, wp)
            for u in range(i * wide, (i + 1) * wide):  # parallel: this task's mode
                dm_power_unit[FORM, RATE](u, wide, wp, ap, tp, t0, dt, re, im, l)

        host_parallelize(line, modes, 60 * total)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1])


def dm_rates[DEVICE: Bool, TURN: Bool, RATE: Bool](mut kit: LinKit, w: Int, dt: Float64, mut held: List[Planar]) raises -> Int:
    """The rate of every mode of w (modes, 2), a row (1, modes)."""
    if kit.wide:
        return _rates[DType.uint64, DEVICE, TURN, RATE](kit, w, dt, held)
    return _rates[DType.float32, DEVICE, TURN, RATE](kit, w, dt, held)


def _rates[W: DType, DEVICE: Bool, TURN: Bool, RATE: Bool](mut kit: LinKit, w: Int, dt_in: Float64, mut held: List[Planar]) raises -> Int:
    var dt = dm_word[W](dt_in)
    var modes = kit.r(w)
    var rooms = LentAnswers(True)
    var wp = WordPtr[W](unsafe_from_address=mx_address(kit, w, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, 1, modes, False, False, kit.wide)
        ctx.enqueue_function[dmk_rate_kernel[W, TURN, RATE]](wp, WordPtr[W](unsafe_from_address=made.at(0)), Int64(modes), dt,
                                                             grid_dim=_grid(modes), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(1, modes, False, kit.wide)
        var dst = WordPtr[W](unsafe_from_address=made.at(0))
        for i in range(modes):  # small-loop(the modes, a logarithm each)
            dm_rate_unit[TURN, RATE](i, wp, dt, dst)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re


def dm_scan[DEVICE: Bool](mut kit: LinKit, w: Int, start: Int, forcing: KitPair, mut held: List[Planar]) raises -> KitPair:
    """The forced recurrence of every mode, (modes, T): w and start (modes, 2), forcing (modes, T)."""
    if kit.wide:
        return _scan[DType.uint64, DEVICE](kit, w, start, forcing, held)
    return _scan[DType.float32, DEVICE](kit, w, start, forcing, held)


def _scan[W: DType, DEVICE: Bool](mut kit: LinKit, w: Int, start: Int, forcing: KitPair, mut held: List[Planar]) raises -> KitPair:
    var modes = kit.r(w)
    var wide = kit.c(forcing.re)
    var rooms = LentAnswers(True)
    var im_part = forcing.im if forcing.im >= 0 else kit.zeros(modes, wide)
    var wp = WordPtr[W](unsafe_from_address=mx_address(kit, w, rooms))
    var sp = WordPtr[W](unsafe_from_address=mx_address(kit, start, rooms))
    var gr = WordPtr[W](unsafe_from_address=mx_address(kit, forcing.re, rooms))
    var gi = WordPtr[W](unsafe_from_address=mx_address(kit, im_part, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, modes, wide, True, False, kit.wide)
        ctx.enqueue_function[dmk_scan_kernel[W]](wp, sp, gr, gi, WordPtr[W](unsafe_from_address=made.at(0)),
                                                 WordPtr[W](unsafe_from_address=made.at(1)), Int64(wide), Int64(modes),
                                                 grid_dim=_grid(modes), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(modes, wide, True, kit.wide)
        var re = WordPtr[W](unsafe_from_address=made.at(0))
        var im = WordPtr[W](unsafe_from_address=made.at(1))

        def line(i: Int) {imm wp, imm sp, imm gr, imm gi, imm re, imm im, imm wide}:
            dm_scan_unit(i, wide, wp, sp, gr, gi, re, im)

        host_parallelize(line, modes, 8 * modes * wide)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1])
