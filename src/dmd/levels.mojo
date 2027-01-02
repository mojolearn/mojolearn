# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTI-RESOLUTION DECOMPOSITION (lane w1293, 2026-12-31; Kutz, Fu and Brunton 2016). Level l cuts the snapshots into 2^l
windows. In a window of b columns every (b // (8 max_cycles))-th column, one at least, is fitted, and of its modes the SLOW ones are
kept, those that turn or grow by at most max_cycles cycles in the window: |log w| <= 2 pi (max_cycles / b) a column. What they
make of the window is taken from the snapshots, and the next level reads what is left.

A kept mode is answered with its eigenvalue a column, w^(1 / step), and the window it is of, so that the whole is one sum:
dmd/cells.mojo's DM_WINDOWS. The windows of a level are apart, each a run whose factors are parallel; the levels are one chain, as the
method is. Every window has a kit of its own, given back at its end. CARE: once a call; the loops are over windows and modes. No state."""
from core.d64_words import dv, dw
from decomposition.eig_general_cells import CF, GE_EPS
from decomposition.matfun_run import _power_of
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_ew, mx_keep, mx_lend, mx_mul
from decomposition.tri_wave_cells import tw_clog
from decomposition.tri_wave_run import Planar
from dmd.cells import DM_WINDOWS, dm_clog, dm_power_by, dm_powers
from dmd.fit import DmAsk, dm_fit
from dmd.steps import DmEigen, dm_joined, dm_kept, dm_numbers, dm_refused, dm_square, dm_taken
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import ip_columns
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_SUB

#: the columns a cycle is given where a window is thinned: twice Nyquist's two, twice over
comptime DM_COLUMNS_A_CYCLE = 8
comptime _TWO_PI = Float64(6.283185307179586)


@always_inline
def dm_left(n: Int, max_cycles: Int, wide: Bool = False) -> Float64:
    """What a level leaves of n snapshots it explains whole, as a part of the largest of them. In float32's spacings at 1 (wide: float64's): an
    eigenvalue is itself a float32 number, found with a rounding and stored with another, and its power over k columns has k times that
    error: n. The power is exp(k log w), whose argument is at most 2 pi max_cycles for a mode that is kept, and the logarithm, the product
    and the exponential round it: 3 pi max_cycles, taken as 16. The products of mode, amplitude and power, and the difference: 8. What
    the factorizations add is a few spacings more where the modes are apart, and as many as the modes' condition number where they are
    not: a window that keeps a mode for that reason has it with an amplitude of that size."""
    var spacings = n + 16 * max_cycles + 8
    return 2.220446049250313e-16 * Float64(spacings) if wide else Float64(GE_EPS * Float32(spacings))


struct DmLevels(Movable):
    """The kept modes of every window, a list entry a window that kept one, and by mode its eigenvalue a column, its amplitude, its
    level and its window's first column and the one past the last."""
    var modes: List[Planar]
    var eigs: List[Float64]
    var amplitudes: List[Float64]
    var level: List[Int64]
    var windows: List[Float32]

    def __init__(out self):
        self.modes = List[Planar]()
        self.eigs = List[Float64]()
        self.amplitudes = List[Float64]()
        self.level = List[Int64]()
        self.windows = List[Float32]()


def _slow(eigs: List[Float64], i: Int, most: Float64, wide: Bool) -> Bool:
    """|log w| is at most `most`; a mode that is gone after one step (w = 0) is not slow."""
    var re = eigs[2 * i]
    var im = eigs[2 * i + 1]
    if re == 0.0 and im == 0.0:
        return False
    if wide:
        var l = dm_clog(SIMD[DType.uint64, 2](dw(re), dw(im)))
        return dm_square(dv(l[0])) + dm_square(dv(l[1])) <= dm_square(most)
    var l = tw_clog(CF(Float32(re), Float32(im)))
    return dm_square(Float64(l[0])) + dm_square(Float64(l[1])) <= dm_square(most)


def _a_step(re: Float64, im: Float64, step: Int, wide: Bool) -> List[Float64]:
    """w^(1 / step), the eigenvalue of one column of a window whose every step-th one was fitted."""
    if wide:
        var w = SIMD[DType.uint64, 2](dw(re), dw(im))
        var l = SIMD[DType.uint64, 2](dw(0.0), dw(0.0))
        if re != 0.0 or im != 0.0:
            l = dm_clog(w)
        var root = dm_power_by(w, l, dw(1.0 / Float64(step)))
        return [dv(root[0]), dv(root[1])]
    var root = _power_of(CF(Float32(re), Float32(im)), Float32(1.0) / Float32(step))
    return [Float64(root[0]), Float64(root[1])]


def dm_levels[DEVICE: Bool](a: MxIntPtr, mut home: LinKit, snapshots: KitPair, ask: DmAsk, max_level: Int,
                            max_cycles: Int) raises -> DmLevels:
    """The tree of `snapshots` (m, n), levels 0 to max_level."""
    var n = home.c(snapshots.re)
    if max_level < 0 or max_level > 30 or (1 << max_level) * 2 > n:
        raise dm_refused(ask.who, "max_level " + String(max_level) + " cuts " + String(n) + " snapshots into 2^max_level windows, which "
            + "need two each")
    var made = DmLevels()
    var floor = dm_kept(dm_left(n, max_cycles, home.wide) * _largest(home, snapshots), home.wide)
    var rest = mx_keep(home, snapshots)
    for level in range(max_level + 1):  # driver-loop: over the levels, each reading what the ones before left
        var bins = 1 << level
        var start = 0
        var pieces = List[Planar]()
        for k in range(bins):  # driver-loop: over the windows
            var width = n // bins + (1 if k < n % bins else 0)
            var kit = _kit(a)
            kit.wide = home.wide
            var held = List[Planar]()
            try:
                var whole = mx_lend(kit, rest)
                var window = mx_cols(kit, whole, start, start + width)
                pieces.append(_window[DEVICE](a, kit, window, ask, level, start, width, max_cycles, floor, made, held))
            finally:
                kit.close()
            _ = len(held)  # lent to the window's kit
            start += width
        if level < max_level:
            rest = _joined(a, pieces)
    return made^


def _window[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, window: KitPair, ask: DmAsk, level: Int, start: Int, width: Int,
                          max_cycles: Int, floor: Float64, mut made: DmLevels, mut held: List[Planar]) raises -> Planar:
    """One window's slow modes into `made`; the window without them."""
    var step = max(width // (DM_COLUMNS_A_CYCLE * max_cycles), 1)
    var thin = window.copy()
    if step > 1:
        var count = (width + step - 1) // step
        var places = List[Int32](capacity=count)
        for i in range(count):  # small-loop(8 max_cycles columns and a few)
            places.append(Int32(i * step))
        thin = ip_columns(kit, window, places, 0, count)
    # (the levels before left float32's rounding of the snapshots a step begins at: no mode. The last one begins none)
    if _largest(kit, mx_cols(kit, thin, 0, kit.c(thin.re) - 1)) <= floor:
        return mx_keep(kit, window)
    var f = dm_fit[DEVICE](a, kit, thin, KitPair(-1, -1), ask, held)
    var most = _TWO_PI * Float64(max_cycles) / Float64(width) * Float64(step)
    var keep = List[Int]()
    for i in range(len(f.eigs) // 2):  # small-loop(the modes)
        if _slow(f.eigs, i, most, kit.wide):
            keep.append(i)
    if len(keep) == 0:
        return mx_keep(kit, window)
    var found = DmEigen(f.eigs.copy(), f.modes.copy())
    dm_taken(kit, found, keep)
    var r = len(keep)
    var own = List[Float64](capacity=2 * r)
    var sizes = List[Float64](capacity=2 * r)
    var windows = List[Float64](capacity=2 * r)
    for k in range(r):  # small-loop(the kept modes)
        var w: List[Float64] = [found.values[2 * k], found.values[2 * k + 1]]
        if step > 1:
            w = _a_step(w[0], w[1], step, kit.wide)
        own.append(w[0])
        own.append(w[1])
        sizes.append(f.amplitudes[2 * keep[k]])
        sizes.append(f.amplitudes[2 * keep[k] + 1])
        windows.append(0.0)
        windows.append(Float64(width))
        made.level.append(Int64(level))
        made.windows.append(Float32(start))
        made.windows.append(Float32(start + width))
    made.eigs.extend(Span(own))
    made.amplitudes.extend(Span(sizes))
    made.modes.append(mx_keep(kit, found.w))
    var moved = dm_powers[DEVICE, DM_WINDOWS, False](kit, dm_numbers(kit, own, r, 2), dm_numbers(kit, sizes, r, 2),
                                                     dm_numbers(kit, windows, r, 2), width, 0.0, 1.0, held)
    var slow = mx_mul(kit, found.w, moved, want_im=window.im >= 0)
    return mx_keep(kit, mx_ew(kit, OP_SUB, window, slow))


def _largest(mut kit: LinKit, x: KitPair) raises -> Float64:
    """The largest |re| or |im| of x: two words home at most."""
    var most = kit.max_number(kit.ew(OP_ABS, x.re))
    if x.im >= 0:
        most = max(most, kit.max_number(kit.ew(OP_ABS, x.im)))
    return most


def _joined(a: MxIntPtr, pieces: List[Planar]) raises -> Planar:
    """The windows side by side again, where they lie."""
    var kit = _kit(a)
    kit.wide = pieces[0].wide
    try:
        var parts = List[KitPair](capacity=len(pieces))
        for k in range(len(pieces)):  # driver-loop: over the windows
            parts.append(mx_lend(kit, pieces[k]))
        return mx_keep(kit, dm_joined(kit, parts^, True))
    finally:
        kit.close()


def dm_levels_modes(mut kit: LinKit, made: DmLevels) raises -> KitPair:
    """Every kept mode, (m, K), K >= 1, read from `made`, which the caller names after the kit's last read."""
    var parts = List[KitPair](capacity=len(made.modes))
    for k in range(len(made.modes)):  # driver-loop: over the windows that kept a mode
        parts.append(mx_lend(kit, made.modes[k]))
    return dm_joined(kit, parts^, True)
