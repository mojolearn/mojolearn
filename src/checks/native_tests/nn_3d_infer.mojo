# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Lane nn-3d-infer (2026-11-29): rankn_flip (autograd/rankn_layout.mojo, Sequential.flip and ops.Session.flip) and
the sliding-window inference kernels and geometry (autograd/sliding_window_ops.mojo, autograd/sliding_window.mojo).

One test, test_nn_3d_infer, runs five independent units across host cores (each on its own HostExec):
  - unit 0, flip by hand: x (2, 3, 4) = 0 .. 23 flipped along axes 0 and 2 is x[1 - i, j, 3 - k]; the same of a
    permuted view (axes (2, 0, 1), a strided read) is its permuted values reversed; the gradient of
    sum(flip(x) * c) is flip(c) (c = 100 + the position), every word exact.
  - unit 1, the geometry by hand: windows of 4 over 7 stepping 2 start at 0, 2, 3 (3 windows, 3 colours: 3 - 0 < 4);
    over 9 stepping 3 at 0, 3, 5 (3 windows, 2 colours: 5 - 0 >= 4); stepping 4 over 8 at 0, 4 (1 colour); one
    window when the volume is not larger; the mirror combinations of axes {0, 2} are [0, 1, 4, 5] and of {0, 1, 2}
    [0, 1, 2, 4, 3, 5, 6, 7] (none, singles, pairs, the triple: itertools.combinations' order).
  - unit 2, padding by hand: one 1-D volume [1, 2, 3] in a window of 5 (padded 1 each side) reads [9, 1, 2, 3, 9]
    (constant, cval 9), [2, 1, 2, 3, 2] (reflect), [1, 1, 2, 3, 3] (replicate), [3, 1, 2, 3, 1] (circular), and
    flipped (mirror mask 1) the reversed words.
  - unit 3, the blend with an identity predictor (each window's prediction is the window itself): two (1, 7, 5)
    integer volumes, windows (4, 4) stepping (2, 3), constant weights, mirror axes {0, 1} (four combinations, each
    flipped back), sw_batch_size 3: the result is the volume itself, every word exact (integers summed and divided
    by their count are exact), on every colour class.
  - unit 4, the Gaussian map by hand: a window of 3 with den -18 (sigma 3) weighs exp(-1/18), 1, exp(-1/18) to
    2e-7 relative; a window of (4, 4) with sigma 0.5 has its corner below 1e-3 raised to it; the identity
    predictor blended with the Gaussian map over a (1, 6, 5) volume returns the volume to 2e-6 relative.
  - one `NN3D <unit> digest` line over the words of each unit.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
Sabotage: autograd/checks/sabotage/coverage_nn3d_flip_stride_{cpu,gpu}.patch make unit 0 FAIL;
coverage_nn3d_swi_flipback_* make unit 3 FAIL; coverage_nn3d_swi_weights_* concern the driver's map choice, which
these units do not run (the identity lanes catch them).
"""
from std.math import exp
from std.memory import bitcast
from std.testing import TestSuite
from std.time import perf_counter_ns
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import RankNRules, rn_shape
from autograd.rankn_layout import rankn_flip, rn_flip_mask
from autograd.sliding_window import (
    swi_window_count, swi_colours, swi_mirror_masks, swi_geometry, _swi_upload_words,
)
from autograd.sliding_window_ops import (
    OP_SWI_WEIGHTS, OP_SWI_EXTRACT, OP_SWI_TTA, OP_SWI_BLEND, OP_SWI_FINISH, SWD_AXIS, SWD_AXIS_WORDS, SWA_C, SWA_N,
    SWD_PR, SWD_PS, SWD_PSP, SWI_PAD_CONSTANT, SWI_PAD_REFLECT, SWI_PAD_REPLICATE, SWI_PAD_CIRCULAR,
    SWI_BLEND_CONSTANT, SWI_BLEND_GAUSSIAN,
)
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD


def _fail(message: String) raises:
    print("FAIL NN3D", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _same_words(name: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        _fail(name + ": host and device word counts differ")
    for i in range(len(a)):  # small-loop(check comparison): fixture-sized
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            _fail(name + ": host and device words differ at " + String(i) + " (" + String(a[i]) + " vs "
                  + String(b[i]) + ")")


def _exact(name: String, got: List[Float32], want: List[Float32]) raises:
    if len(got) != len(want):
        _fail(name + ": " + String(len(got)) + " words, by hand " + String(len(want)))
    for i in range(len(got)):  # small-loop(check): fixture-sized
        if bitcast[DType.uint32](got[i]) != bitcast[DType.uint32](want[i]):
            _fail(name + ": word " + String(i) + " is " + String(got[i]) + ", by hand " + String(want[i]))


# ---------------------------------------------------------------- unit 0: flip
def run_flip[E: Exec](mut ex: E) raises -> List[Float32]:
    var vals = List[Float32]()
    var cs = List[Float32]()
    for i in range(24):  # small-loop(fixture)
        vals.append(Float32(i))
        cs.append(Float32(100 + i))
    var tape = Tape()
    var dims: List[Int] = [2, 3, 4]
    var s = rn_shape(dims, "flip check")
    var x = tape.tensor_nd(ex, vals, s, True)
    var axes: List[Int] = [0, -1]
    var y = rankn_flip(tape, ex, x, rn_flip_mask(axes, 3, "flip"))
    var got = tape.values(ex, y)
    var want = List[Float32]()
    for i in range(2):  # small-loop(oracle)
        for j in range(3):  # small-loop(oracle)
            for k in range(4):  # small-loop(oracle)
                want.append(Float32((1 - i) * 12 + j * 4 + (3 - k)))
    _exact("flip (0, -1)", got, want)
    # a permuted (strided) view: p[a, b, c] = x[b, c, a], shape (4, 2, 3), flipped along axis 1
    var perm: List[Int] = [2, 0, 1]
    var p = tape.permute(ex, x, perm)
    var one: List[Int] = [1]
    var q = rankn_flip(tape, ex, p, rn_flip_mask(one, 3, "flip"))
    var gotp = tape.values(ex, q)
    var wantp = List[Float32]()
    for a in range(4):  # small-loop(oracle)
        for b in range(2):  # small-loop(oracle)
            for c in range(3):  # small-loop(oracle)
                wantp.append(Float32((1 - b) * 12 + c * 4 + a))
    _exact("flip of a permuted view", gotp, wantp)
    # backward: d/dx sum(flip(x) * c) = flip(c)
    var ct = tape.tensor_nd(ex, cs, s, False)
    var loss = tape.sum(ex, tape.multiply(ex, y, ct))
    tape.backward_scalar_with_rules(ex, loss, RankNRules())
    var g = tape.gradients(ex, x)
    var wantg = List[Float32]()
    for i in range(2):  # small-loop(oracle)
        for j in range(3):  # small-loop(oracle)
            for k in range(4):  # small-loop(oracle)
                wantg.append(Float32(100 + (1 - i) * 12 + j * 4 + (3 - k)))
    _exact("flip gradient", g, wantg)
    tape.release(ex)
    var words = got.copy()
    for i in range(len(gotp)):  # small-loop(fixture)
        words.append(gotp[i])
    for i in range(len(g)):  # small-loop(fixture)
        words.append(g[i])
    return words^


# ---------------------------------------------------------------- unit 1: geometry
def run_geometry() raises -> List[Float32]:
    _require(swi_window_count(7, 4, 2) == 3, "windows of 4 over 7 stepping 2")
    _require(swi_colours(7, 4, 2, 3) == 3, "colours of 4 over 7 stepping 2")
    _require(swi_window_count(9, 4, 3) == 3, "windows of 4 over 9 stepping 3")
    _require(swi_colours(9, 4, 3, 3) == 2, "colours of 4 over 9 stepping 3")
    _require(swi_window_count(8, 4, 4) == 2 and swi_colours(8, 4, 4, 2) == 1, "windows of 4 over 8 stepping 4")
    _require(swi_window_count(4, 4, 1) == 1 and swi_window_count(3, 4, 1) == 1, "one window when not larger")
    var m = swi_mirror_masks(5, 3)
    var want: List[Int] = [0, 1, 4, 5]
    _require(len(m) == len(want), "mirror combinations of {0, 2}: " + String(len(m)))
    for i in range(len(want)):  # small-loop(check)
        _require(m[i] == want[i], "mirror combination " + String(i) + " of {0, 2}: " + String(m[i]))
    var m3 = swi_mirror_masks(7, 3)
    var want3: List[Int] = [0, 1, 2, 4, 3, 5, 6, 7]
    _require(len(m3) == len(want3), "mirror combinations of {0, 1, 2}")
    for i in range(len(want3)):  # small-loop(check)
        _require(m3[i] == want3[i], "mirror combination " + String(i) + " of {0, 1, 2}: " + String(m3[i]))
    var words = List[Float32]()
    for i in range(len(m3)):  # small-loop(fixture)
        words.append(Float32(m3[i]))
    return words^


# ---------------------------------------------------------------- the kernels with an identity predictor
def _upload[E: Exec](mut ex: E, values: List[Float32]) raises -> FP:
    var p = ex.alloc(len(values))
    ex.upload(p, FP(unsafe_from_address=Int(values.unsafe_ptr())), len(values))
    _ = len(values)
    return p


def _download[E: Exec](mut ex: E, p: FP, n: Int) raises -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    ex.sync()
    ex.download(FP(unsafe_from_address=Int(out.unsafe_ptr())), p, n)
    return out^


def _identity_blend[E: Exec](
    mut ex: E, vol: List[Float32], N: Int, window: List[Int], sizes: List[Int], steps: List[Int], pad: Int,
    cval: Float32, blend: Int, dens: List[Float32], mirror: Int, B: Int,
) raises -> List[Float32]:
    """autograd/sliding_window.mojo _swi_run's loop with C = OC = 1 and each window's prediction the (flipped)
    window itself, so the result must be the volume."""
    var r = len(window)
    var words = swi_geometry(window, sizes, steps, N, 1, 1, pad)
    var PR = words[SWD_PR]
    var PS = words[SWD_PS]
    var PSP = words[SWD_PSP]
    var desc = _swi_upload_words(ex, words)
    var dX = _upload(ex, vol)
    var dW = ex.alloc(PR)
    var wa = Args()
    wa.p0 = dW
    wa.p11 = desc
    wa.i0 = blend
    wa.f1 = dens[0]
    wa.f2 = dens[1] if r > 1 else Float32(-1)
    wa.f3 = dens[2] if r > 2 else Float32(-1)
    ex.launch[OP_SWI_WEIGHTS](wa, PR)
    var num = ex.alloc(N * PSP)
    var den = ex.alloc(N * PSP)
    var patches = ex.alloc(B * PR)
    var acc = ex.alloc(B * PR)
    var masks = swi_mirror_masks(mirror, r)
    var classes = 1
    for k in range(r):  # small-loop(r)
        classes *= words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_C]
    for cls in range(classes):  # driver-loop: over the colour classes of the fixture
        var members = 1
        var div = classes
        for k in range(r):  # small-loop(r)
            var ck = words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_C]
            div //= ck
            var colour = (cls // div) % ck
            members *= (words[SWD_AXIS + SWD_AXIS_WORDS * k + SWA_N] - colour + ck - 1) // ck
        var total = N * members
        var j0 = 0
        while j0 < total:  # driver-loop: over the fixture's batches
            var b = B if j0 + B <= total else total - j0
            for which in range(len(masks)):  # driver-loop: over the mirror combinations
                var ea = Args()
                ea.p0 = dX
                ea.p1 = patches
                ea.p11 = desc
                ea.i0 = cls
                ea.i1 = j0
                ea.i3 = masks[which]
                ea.i4 = pad
                ea.i5 = members
                ea.f0 = cval
                ex.launch[OP_SWI_EXTRACT](ea, b * PR)
                var ta = Args()
                ta.p0 = acc
                ta.p1 = patches
                ta.p11 = desc
                ta.i3 = masks[which]
                ta.i4 = 1 if which == 0 else 0
                ex.launch[OP_SWI_TTA](ta, b * PR)
            var ba = Args()
            ba.p0 = acc
            ba.p1 = dW
            ba.p2 = num
            ba.p3 = den
            ba.p11 = desc
            ba.i0 = cls
            ba.i1 = j0
            ba.i2 = len(masks)
            ba.i5 = members
            ex.launch[OP_SWI_BLEND](ba, b * PR)
            j0 += b
    var result = ex.alloc(N * PS)
    var fa = Args()
    fa.p0 = num
    fa.p1 = den
    fa.p2 = result
    fa.p11 = desc
    ex.launch[OP_SWI_FINISH](fa, N * PS)
    return _download(ex, result, N * PS)


def _extract_one[E: Exec](mut ex: E, pad: Int, mirror: Int) raises -> List[Float32]:
    """The one window of 5 over the 1-D volume [1, 2, 3] (cval 9)."""
    var vol: List[Float32] = [1.0, 2.0, 3.0]
    var window: List[Int] = [5]
    var sizes: List[Int] = [3]
    var steps: List[Int] = [1]
    var desc = _swi_upload_words(ex, swi_geometry(window, sizes, steps, 1, 1, 1, pad))
    var dX = _upload(ex, vol)
    var patch = ex.alloc(5)
    var ea = Args()
    ea.p0 = dX
    ea.p1 = patch
    ea.p11 = desc
    ea.i0 = 0
    ea.i1 = 0
    ea.i3 = mirror
    ea.i4 = pad
    ea.i5 = 1
    ea.f0 = Float32(9)
    ex.launch[OP_SWI_EXTRACT](ea, 5)
    return _download(ex, patch, 5)


# ---------------------------------------------------------------- unit 2: padding
def run_padding[E: Exec](mut ex: E) raises -> List[Float32]:
    var want_c: List[Float32] = [9.0, 1.0, 2.0, 3.0, 9.0]
    var want_f: List[Float32] = [2.0, 1.0, 2.0, 3.0, 2.0]
    var want_p: List[Float32] = [1.0, 1.0, 2.0, 3.0, 3.0]
    var want_w: List[Float32] = [3.0, 1.0, 2.0, 3.0, 1.0]
    var want_m: List[Float32] = [2.0, 3.0, 2.0, 1.0, 2.0]
    var c = _extract_one(ex, SWI_PAD_CONSTANT, 0)
    _exact("constant padding", c, want_c)
    var f = _extract_one(ex, SWI_PAD_REFLECT, 0)
    _exact("reflect padding", f, want_f)
    var p = _extract_one(ex, SWI_PAD_REPLICATE, 0)
    _exact("replicate padding", p, want_p)
    var w = _extract_one(ex, SWI_PAD_CIRCULAR, 0)
    _exact("circular padding", w, want_w)
    var m = _extract_one(ex, SWI_PAD_REFLECT, 1)
    _exact("reflect padding, mirrored", m, want_m)
    var words = c.copy()
    for i in range(5):  # small-loop(fixture)
        words.append(f[i])
        words.append(p[i])
        words.append(w[i])
        words.append(m[i])
    return words^


# ---------------------------------------------------------------- unit 3: identity blend, mirrored
def run_identity_blend[E: Exec](mut ex: E) raises -> List[Float32]:
    var vol = List[Float32]()
    for i in range(70):  # small-loop(fixture): two (7, 5) volumes of small integers
        vol.append(Float32((i * 7) % 23 - 11))
    var window: List[Int] = [4, 4]
    var sizes: List[Int] = [7, 5]
    var steps: List[Int] = [2, 3]
    var dens: List[Float32] = [-1.0, -1.0]
    var got = _identity_blend(ex, vol, 2, window, sizes, steps, SWI_PAD_CONSTANT, Float32(0), SWI_BLEND_CONSTANT,
                              dens, 3, 3)
    _exact("identity blend, constant map, mirror axes {0, 1}", got, vol)
    return got^


# ---------------------------------------------------------------- unit 4: the Gaussian map
def _weights[E: Exec](mut ex: E, window: List[Int], dens: List[Float32]) raises -> List[Float32]:
    var r = len(window)
    var sizes = window.copy()
    var steps = List[Int](length=r, fill=1)
    var words = swi_geometry(window, sizes, steps, 1, 1, 1, SWI_PAD_CONSTANT)
    var desc = _swi_upload_words(ex, words)
    var dW = ex.alloc(words[SWD_PR])
    var wa = Args()
    wa.p0 = dW
    wa.p11 = desc
    wa.i0 = SWI_BLEND_GAUSSIAN
    wa.f1 = dens[0]
    wa.f2 = dens[1] if r > 1 else Float32(-1)
    wa.f3 = dens[2] if r > 2 else Float32(-1)
    ex.launch[OP_SWI_WEIGHTS](wa, words[SWD_PR])
    return _download(ex, dW, words[SWD_PR])


def run_gaussian[E: Exec](mut ex: E) raises -> List[Float32]:
    var w3: List[Int] = [3]
    var d3: List[Float32] = [-18.0]
    var g = _weights(ex, w3, d3)
    var e = exp(-1.0 / 18.0)
    _require(abs(Float64(g[0]) - e) <= 2.0e-7 * e and abs(Float64(g[2]) - e) <= 2.0e-7 * e and g[1] == Float32(1),
             "Gaussian of 3, sigma 3: " + String(g[0]) + ", " + String(g[1]) + ", " + String(g[2]))
    # sigma 0.5 over 4: g(+-1.5) = exp(-4.5) = 0.0111, the corner 1.2e-4 < 1e-3 is raised to 1e-3
    var w44: List[Int] = [4, 4]
    var d44: List[Float32] = [-0.5, -0.5]
    var g2 = _weights(ex, w44, d44)
    _require(g2[0] == Float32(1.0e-3) and g2[15] == Float32(1.0e-3), "the corner floor: " + String(g2[0]))
    _require(abs(Float64(g2[5]) - exp(-0.25 / 0.5) * exp(-0.25 / 0.5)) <= 1.0e-6, "an inner weight: " + String(g2[5]))
    var vol = List[Float32]()
    for i in range(30):  # small-loop(fixture): one (6, 5) volume
        vol.append(Float32((i * 5) % 17 - 8) * Float32(0.25))
    var window: List[Int] = [4, 4]
    var sizes: List[Int] = [6, 5]
    var steps: List[Int] = [2, 1]
    var dens: List[Float32] = [-2.0, -2.0]
    var got = _identity_blend(ex, vol, 1, window, sizes, steps, SWI_PAD_CONSTANT, Float32(0), SWI_BLEND_GAUSSIAN,
                              dens, 0, 2)
    for i in range(len(vol)):  # small-loop(check)
        _require(abs(Float64(got[i]) - Float64(vol[i])) <= 2.0e-6 * (1.0 + abs(Float64(vol[i]))),
                 "Gaussian identity blend word " + String(i) + ": " + String(got[i]) + " vs " + String(vol[i]))
    var words = g.copy()
    for i in range(len(g2)):  # small-loop(fixture)
        words.append(g2[i])
    for i in range(len(got)):  # small-loop(fixture)
        words.append(got[i])
    return words^


# ---------------------------------------------------------------- tests
comptime _UNITS = 5


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var t0 = perf_counter_ns()
    var words: List[Float32]
    if unit == 0:
        words = run_flip(ex)
    elif unit == 1:
        words = run_geometry()
    elif unit == 2:
        words = run_padding(ex)
    elif unit == 3:
        words = run_identity_blend(ex)
    else:
        words = run_gaussian(ex)
    print("NN3D unit", unit, "digest", _digest(words), "seconds", Float64(perf_counter_ns() - t0) * 1.0e-9)
    return words^


def test_nn_3d_infer() raises:
    # Independent units: on the host column each runs on its own HostExec across host cores; the device column
    # then runs them in order on the one device and requires the host words.
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = _run_unit(host, unit)
        except error:
            print("FAIL NN3D unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_UNITS):  # driver-loop: over the units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            _same_words("unit " + String(unit) + " host vs device", host_words[unit], dw)
    _ = failed^
    _ = host_words^
    print("PASS NN3D units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
