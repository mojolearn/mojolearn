# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The diffusion pseudotime (lane sc-dpt-1, 2026-11-28; spectral/diffmap_words.mojo `dpt_*`) through the spectral
native ABI's SPECTRAL_DPT route of this binary's column (the host kernels on the CPU build, the device kernels on
the GPU build, where the host kernels' words are compared with them bit for bit).

    a hand case: three components (eigenvalues 1, 1/2, 1/4: the first stationary, unweighted; the others weighted
        by 1 and 1/3) on five cells, every root, against the check's own float64 sum: the root reads 0, the
        farthest cell reads 1 exactly, the scale word is the largest distance
    n_dcs: the first two of three components only
    the 0.9994 split: an eigenvalue of exactly 0.9994 enters unweighted, 0.9993 weighted by 0.9993 / 0.0007
    every distance 0 (all cells equal): the one quiet NaN word 0x7FC00000 in every cell, the scale 0
    dpt_scale keeps a non-finite distance's word; dpt_max_step skips it
    1000 cells (more than DPT_HOST_PARTS chunks): the column's words equal a serial loop of the same words
    the image refuses a root outside the rows and n_dcs above the stride
    branchings (lane w1060, spectral/dpt_branch_words.mojo): a star of three arms of five cells and its center, by
        hand; three arms that share no cell, by hand; an arm of 300 cells whose branch the 95% rule
        shortens, by hand; the split position against Scanpy's own recurrence; 700 cells, three branchings
"""
from std.testing import TestSuite
from std.math import sqrt
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from spectral.spectral_native_api import (
    SpectralDriver, SpectralInput, SpectralEmbeddingOptions, SpectralEmbeddingRequest, SPECTRAL_DPT,
)
from spectral.spectral_native_host import SpectralHostKernels
from spectral.spectral_native_device import SpectralDeviceKernels
from spectral.spectral_native_provider import spectral_native_v1
from spectral.diffmap_words import (
    DptPtr, dpt_distance_cell, dpt_max_step, dpt_scale, dpt_finite, dpt_weights, DPT_NO_SCALE,
)
from spectral.dpt_branch_words import DptMap
from spectral.host.dpt_branch_host import DptBranchHost


def _run(driver: SpectralDriver, lam: List[Float32], psi: List[Float32], n: Int, stride: Int, used: Int,
         root: Int, mut scale: Float32) raises -> List[Float32]:
    """The pseudotimes of one request through `driver` (SPECTRAL_DPT), the scale word into `scale`."""
    var out = List[Float32](length=n, fill=Float32(-7))
    var word = List[Float32](length=1, fill=Float32(-7))
    var request = SpectralEmbeddingRequest(
        SpectralInput(Int(lam.unsafe_ptr()), 0, 0, Int(psi.unsafe_ptr()), SPECTRAL_DPT, n, used, 0, 0,
                      Int(word.unsafe_ptr())),
        Int(out.unsafe_ptr()), SpectralEmbeddingOptions(stride, 1, root, False, False, 0, 0.0))
    var columns = driver.embed(request)
    require(columns == 1, "SPECTRAL_DPT returned " + String(columns) + " columns")
    scale = word[0]
    _ = lam
    _ = psi
    _ = word
    return out^


def _column(lam: List[Float32], psi: List[Float32], n: Int, stride: Int, used: Int, root: Int,
            mut scale: Float32) raises -> List[Float32]:
    """This binary's column; on the GPU build the host kernels' words must equal the device's."""
    comptime if CPU_COLUMN_BUILD:
        return _run(SpectralDriver(spectral_native_v1[SpectralHostKernels]), lam, psi, n, stride, used, root, scale)
    else:
        var device = _run(SpectralDriver(spectral_native_v1[SpectralDeviceKernels]), lam, psi, n, stride, used,
                          root, scale)
        var host_scale = Float32(0)
        var host = _run(SpectralDriver(spectral_native_v1[SpectralHostKernels]), lam, psi, n, stride, used, root,
                        host_scale)
        assert_same_words[DType.float32](device, host, "device vs host pseudotimes")
        require(bitcast[DType.uint32](scale) == bitcast[DType.uint32](host_scale), "device vs host scale")
        return device^


def _oracle(lam: List[Float32], psi: List[Float32], n: Int, stride: Int, used: Int, root: Int) -> List[Float64]:
    """Scanpy's distance in float64 (the check's own sum, not the kernel's words)."""
    var d = List[Float64](length=n, fill=0.0)
    for x in range(n):  # small-loop: the check's cells
        var s = Float64(0)
        for l in range(used):  # small-loop: the components
            var v = Float64(lam[l])
            var diff = Float64(psi[root * stride + l]) - Float64(psi[x * stride + l])
            if lam[l] < Float32(0.9994):
                var t = v / (1.0 - v) * diff
                s += t * t
            else:
                s += diff * diff
        d[x] = sqrt(s)
    return d^


def _hand_lam() -> List[Float32]:
    var lam: List[Float32] = [1.0, 0.5, 0.25]
    return lam^


def _hand_psi() -> List[Float32]:
    var psi: List[Float32] = [0.5, 0.25, -0.5,
                              0.5, -0.75, 0.125,
                              0.5, 0.0, 1.0,
                              0.5, 1.5, -0.25,
                              0.5, -0.125, 0.75]
    return psi^


def test_hand_case_every_root() raises:
    var lam = _hand_lam()
    var psi = _hand_psi()
    var n = 5
    for root in range(n):  # small-loop: every root of the hand case
        var scale = Float32(0)
        var got = _column(lam, psi, n, 3, 3, root, scale)
        var want = _oracle(lam, psi, n, 3, 3, root)
        var top = Float64(0)
        for x in range(n):  # small-loop: the cells
            top = max(top, want[x])
        require(abs(Float64(scale) - top) <= 1e-6 * top, "root " + String(root) + ": scale " + String(scale)
                + " vs " + String(top))
        require(got[root] == Float32(0), "root " + String(root) + " reads " + String(got[root]))
        var ones = 0
        for x in range(n):  # small-loop: the cells
            require(abs(Float64(got[x]) - want[x] / top) <= 1e-6, "root " + String(root) + " cell " + String(x)
                    + ": " + String(got[x]) + " vs " + String(want[x] / top))
            if got[x] == Float32(1):
                ones += 1
        require(ones >= 1, "root " + String(root) + ": no cell reads exactly 1")


def test_n_dcs_uses_the_first_components() raises:
    var lam = _hand_lam()
    var psi = _hand_psi()
    var scale = Float32(0)
    var got = _column(lam, psi, 5, 3, 2, 1, scale)
    var want = _oracle(lam, psi, 5, 3, 2, 1)
    var top = Float64(0)
    for x in range(5):  # small-loop: the cells
        top = max(top, want[x])
    for x in range(5):  # small-loop: the cells
        require(abs(Float64(got[x]) - want[x] / top) <= 1e-6, "n_dcs=2 cell " + String(x))


def test_stationary_split() raises:
    # two cells, one component: at 0.9994 the difference enters unweighted (distance 1); at 0.9993 weighted
    var psi: List[Float32] = [0.0, 1.0]
    var at: List[Float32] = [0.9994]
    var below: List[Float32] = [0.9993]
    var s_at = Float32(0)
    var s_below = Float32(0)
    _ = _column(at, psi, 2, 1, 1, 0, s_at)
    _ = _column(below, psi, 2, 1, 1, 0, s_below)
    require(s_at == Float32(1), "eigenvalue 0.9994 must enter unweighted, scale " + String(s_at))
    var w = Float64(Float32(0.9993)) / (1.0 - Float64(Float32(0.9993)))
    require(abs(Float64(s_below) - w) <= 1e-3 * w, "eigenvalue 0.9993 weighted: " + String(s_below) + " vs "
            + String(w))


def test_all_distances_zero() raises:
    var lam: List[Float32] = [1.0, 0.5]
    var psi: List[Float32] = [0.25, 0.5, 0.25, 0.5, 0.25, 0.5]
    var scale = Float32(-3)
    var got = _column(lam, psi, 3, 2, 2, 2, scale)
    require(scale == Float32(0), "scale of equal cells " + String(scale))
    for x in range(3):  # small-loop: the cells
        require(bitcast[DType.uint32](got[x]) == UInt32(0x7FC00000), "cell " + String(x) + " is not the quiet NaN")


def test_non_finite_words() raises:
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    var nan = bitcast[DType.float32](UInt32(0x7FC00001))
    require(not dpt_finite(inf) and not dpt_finite(nan) and dpt_finite(Float32(3)), "dpt_finite")
    require(dpt_max_step(Float32(2), inf) == Float32(2), "the maximum skips inf")
    require(dpt_max_step(Float32(2), nan) == Float32(2), "the maximum skips NaN")
    require(dpt_max_step(DPT_NO_SCALE, Float32(0)) == Float32(0), "a zero distance is a scale")
    require(dpt_scale(inf, Float32(2)) == inf, "inf / m")
    # audit-8 (spectral/diffmap_words.mojo dpt_scale): a NaN distance comes back as the one quiet NaN word, not the
    # vendor's payload
    require(bitcast[DType.uint32](dpt_scale(nan, Float32(2))) == UInt32(0x7FC00000), "NaN becomes the one quiet NaN")


def test_many_cells_match_a_serial_loop() raises:
    var n = 1000
    var stride = 4
    var lam: List[Float32] = [1.0, 0.875, 0.5, 0.125]
    var psi = List[Float32](length=n * stride, fill=Float32(0))
    for i in range(n * stride):  # small-loop: the fixture's words, exact binary fractions
        psi[i] = Float32((i * 37) % 101 - 50) / Float32(64)
    var root = 613
    var scale = Float32(0)
    var got = _column(lam, psi, n, stride, 3, root, scale)
    var pp: DptPtr = psi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lp: DptPtr = lam.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wl = dpt_weights(lp, 3)
    var wp: DptPtr = wl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var d = List[Float32](length=n, fill=Float32(0))
    var m = DPT_NO_SCALE
    for x in range(n):  # small-loop: the serial reference over the same words
        d[x] = dpt_distance_cell(pp, lp, wp, stride, 3, root, x)
        m = dpt_max_step(m, d[x])
    for x in range(n):  # small-loop: the serial scale
        d[x] = dpt_scale(d[x], m)
    require(bitcast[DType.uint32](scale) == bitcast[DType.uint32](m), "scale " + String(scale) + " vs " + String(m))
    assert_same_words[DType.float32](got, d, "1000 cells vs the serial loop")
    _ = psi
    _ = lam
    _ = len(wl)


def test_image_refusals() raises:
    var lam = _hand_lam()
    var psi = _hand_psi()
    var scale = Float32(0)
    var refused = False
    try:
        _ = _column(lam, psi, 5, 3, 3, 5, scale)
    except:
        refused = True
    require(refused, "root 5 of 5 cells was admitted")
    refused = False
    try:
        _ = _column(lam, psi, 5, 3, 4, 0, scale)
    except:
        refused = True
    require(refused, "n_dcs 4 above a stride of 3 was admitted")


def _branches_of(driver: SpectralDriver, lam: List[Float32], psi: List[Float32], n: Int, stride: Int, root: Int,
                 branchings: Int, min_cells: Int, shift: Bool) raises -> List[Int32]:
    """The groups, the order and the order's cells of one request through `driver`."""
    var pseudotime = List[Float32](length=n, fill=Float32(-7))
    var word = List[Float32](length=1, fill=Float32(-7))
    var answer = List[Int32](length=3 * n, fill=Int32(-7))
    var request = SpectralEmbeddingRequest(
        SpectralInput(Int(lam.unsafe_ptr()), Int(answer.unsafe_ptr()), 0, Int(psi.unsafe_ptr()), SPECTRAL_DPT, n,
                      stride, branchings, 0, Int(word.unsafe_ptr())),
        Int(pseudotime.unsafe_ptr()), SpectralEmbeddingOptions(stride, 1, root, False, shift, min_cells, 0.0))
    var columns = driver.embed(request)
    require(columns == 1, "SPECTRAL_DPT returned " + String(columns) + " columns")
    _ = lam
    _ = psi
    _ = len(word)
    _ = len(pseudotime)
    return answer^


def _branches(lam: List[Float32], psi: List[Float32], n: Int, stride: Int, root: Int, branchings: Int, min_cells: Int,
              shift: Bool) raises -> List[Int32]:
    """This binary's column; on the GPU build the host kernels' words must equal the device's."""
    var host = _branches_of(SpectralDriver(spectral_native_v1[SpectralHostKernels]), lam, psi, n, stride, root,
                            branchings, min_cells, shift)
    comptime if not CPU_COLUMN_BUILD:
        var device = _branches_of(SpectralDriver(spectral_native_v1[SpectralDeviceKernels]), lam, psi, n, stride, root,
                                  branchings, min_cells, shift)
        assert_same_words[DType.int32](device, host, "device vs host branches")
    return host^


def _ones() -> List[Float32]:
    var lam: List[Float32] = [1.0, 1.0, 1.0]
    return lam^


def _star(var a: List[Float32], b: List[Float32], c: List[Float32], center: Bool = True) -> List[Float32]:
    """The center (with `center`), then the cells at a, b and c on three orthogonal axes: with every eigenvalue 1 the
    distance is the one between the points, |s - t| on an arm and sqrt(s^2 + t^2) between two."""
    var psi = List[Float32](length=3 if center else 0, fill=Float32(0))
    for s in a:  # small-loop: the arm's cells
        psi.append(s)
        psi.append(0.0)
        psi.append(0.0)
    for s in b:  # small-loop: the arm's cells
        psi.append(0.0)
        psi.append(s)
        psi.append(0.0)
    for s in c:  # small-loop: the arm's cells
        psi.append(0.0)
        psi.append(0.0)
        psi.append(s)
    return psi^


def test_star_of_three_arms() raises:
    # From the root, C's tip (13), the farthest cell is A's tip (sqrt(169 + 256)), from it B's (sqrt(256 + 196)), and
    # C's tip has the largest sum of distances to both. Moving away from a tip, its arm and the center come first and
    # the distances to the other two tips fall together (tau 1); the cells of the other two arms all disagree (tau -1).
    # The criterion is 2 at position 5 alone (at 6 a cell of another arm disagrees with the center), so each branch is
    # its arm and the center. The center is in all three: undecided, it keeps the number 0, and the arms are 1, 2, 3 in
    # the order of the tips. The five cells of an arm are too few to split again.
    var a: List[Float32] = [3.0, 6.0, 9.0, 12.0, 16.0]
    var b: List[Float32] = [2.0, 5.0, 8.0, 11.0, 14.0]
    var c: List[Float32] = [1.0, 4.0, 7.0, 10.0, 13.0]
    var psi = _star(a^, b, c)
    var got = _branches(_ones(), psi, 16, 3, 15, 2, 0, True)
    var want: List[Int32] = [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
                             0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 14, 13, 12, 11,
                             0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 14, 13, 12, 11]
    assert_same_words[DType.int32](got, want, "the star's groups, order and order's cells")
    # a group of at most min_cells cells is not split
    var whole = _branches(_ones(), psi, 16, 3, 15, 2, 16, True)
    for x in range(16):  # small-loop: the cells
        require(whole[x] == 0, "min_cells 16: cell " + String(x) + " in group " + String(whole[x]))


def test_three_arms_without_a_shared_cell() raises:
    # From the root, A's 12, the farthest cell is C's 21, from it B's 16, and A's 12 has the largest sum of distances to
    # both. From each tip its own arm comes first (tau 1) and the other cells all disagree with each other (tau -1). The
    # criterion is 2 at two positions of each: C and B at their last cell and at the next, A's 1, which agrees with them
    # (it is nearer to both other tips); A at the cell before its last and at its last, 1. The float32 start of the
    # second part's tau (16 cells, 120 pairs) decides. An own cell u agrees with every other cell below it, and with the
    # own cells left. C: 7 is above 1, 2, 3, 6, 4, 5: -(120 - 12) / 120 = -9/10, rounded towards 0: the first position,
    # C's six cells. B: 4 is above 1, 2, 3: -19/20, towards 0: B's six. A: 6 own pairs and 6 above 4, 5: -(120 - 16) / 120
    # = -13/15, rounded away from 0: the second, all nine. (Scanpy's rounding step by step in float64 is far below that
    # of the start.) No cell is in two branches, so the branch nearest to the other two keeps the number 0: A, sqrt(1 + 49)
    # + sqrt(1 + 16) = 11.2 against B's 12.2 and C's 15.1. C is 1 and B 2, in the order of the tips. With the first tip's
    # branch kept, C would be 0 (fault arm w1060-first-branch-keeps-place). The order in A runs from 12 down, in C and B
    # from the lowest cell up.
    var a: List[Float32] = [1.0, 2.0, 3.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    var b: List[Float32] = [4.0, 5.0, 13.0, 14.0, 15.0, 16.0]
    var c: List[Float32] = [7.0, 17.0, 18.0, 19.0, 20.0, 21.0]
    var psi = _star(a^, b, c, False)
    var got = _branches(_ones(), psi, 21, 3, 8, 1, 0, True)
    var want: List[Int32] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,
                             8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 16, 17, 18, 19, 20, 9, 10, 11, 12, 13, 14,
                             8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 16, 17, 18, 19, 20, 9, 10, 11, 12, 13, 14]
    assert_same_words[DType.int32](got, want, "the three arms' groups, order and order's cells")


def test_long_arm_and_the_shift() raises:
    # An arm of 299 cells at 2 .. 300 and one at (299.999, 0.4, -0.3), which is nearer to B's tip and farther from C's
    # than A's tip is: the one pair of the arm that disagrees. So tau of the arm grows with every cell and is largest
    # with the center, position 300 of 307 (tau -1 behind it; the start of the second part, 45397/45451, rounds down in
    # float32, which favors the later position too). Without the shift A's branch is its 300 cells and the
    # center; with it (300 > 0.95 x 307) the first int(0.95 x 300) = 285 of them, the cells at 3 .. 16 in no branch. B's
    # and C's branches are six cells each: the arm's three, the center, the nearest cell of the other short arm and
    # the cell at 2. Undecided, so group 0: the center, the cell at 2, B's 1.1 and C's 1.2.
    var a = List[Float32]()
    for s in range(2, 301):  # small-loop: the arm's cells
        a.append(Float32(s))
    var b: List[Float32] = [1.1, 2.1, 3.2]
    var c: List[Float32] = [1.2, 2.4, 3.5]
    var psi = _star(a^, b, c)
    psi.append(299.999)
    psi.append(0.4)
    psi.append(-0.3)
    var n = 307
    for pass_ in range(2):  # small-loop: the two rules
        var got = _branches(_ones(), psi, n, 3, 0, 1, 0, pass_ == 1)
        var held = List[Int](length=4, fill=0)
        for x in range(n):  # small-loop: the cells
            require(got[x] >= 0 and got[x] < 4, "cell " + String(x) + " in group " + String(got[x]))
            held[Int(got[x])] += 1
            require(got[2 * n + Int(got[n + x])] == Int32(x), "the order and its cells disagree at " + String(x))
        require(held[1] == (285 if pass_ == 1 else 299), "A's branch has " + String(held[1]) + " cells")
        require(held[0] == (18 if pass_ == 1 else 4), "group 0 has " + String(held[0]) + " cells")
        require(held[2] == 2 and held[3] == 2, "the short arms have " + String(held[2]) + " and " + String(held[3]))


def _scattered(n: Int) -> List[Float32]:
    """n points of three coordinates, no two at one distance from a third (the third coordinate's fractions)."""
    var psi = List[Float32](length=3 * n, fill=Float32(0))
    for i in range(n):  # small-loop: the fixture's cells
        psi[3 * i] = Float32((i * 7919) % 1009) / Float32(64)
        psi[3 * i + 1] = Float32((i * 6101) % 997) / Float32(128)
        psi[3 * i + 2] = Float32((i * i * 31 + 17 * i) % 4093) / Float32(1024)
    return psi^


def _order_of(p: Float32, q: Float32) -> Int:
    return (1 if p > q else 0) - (1 if p < q else 0)


def _agreement(a: List[Float32], b: List[Float32], i: Int, lo: Int, hi: Int) -> Int:
    """The concordant less the discordant of position i with the positions lo .. hi - 1."""
    var s = 0
    for j in range(lo, hi):  # small-loop: the check's positions
        s += _order_of(a[j], a[i]) * _order_of(b[j], b[i])
    return s


def test_split_position_against_the_recurrence() raises:
    # scanpy/tools/_dpt.py kendall_tau_split in float64, its two starts counted directly (no ties in the fixture) and
    # rounded to float32, as SciPy's kendalltau answers them for float32 distances
    var n = 60
    var psi = _scattered(n)
    var lam = _ones()
    var wts = dpt_weights(lam.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 3)
    var ops = DptBranchHost(DptMap(Int(psi.unsafe_ptr()), Int(lam.unsafe_ptr()), Int(wts.unsafe_ptr()), 3, 3), n)
    for p in range(3):  # small-loop: the three tips
        ops.row(p, 7 + 19 * p)
    for p in range(3):  # small-loop: the three tips
        var got = ops.split_position(0, n, p)
        var a = ops.a.copy()
        var b = ops.b.copy()
        var early = 0
        var late = 0
        for i in range(5):  # small-loop: the first part
            early += _agreement(a, b, i, 0, i)
        for i in range(5, n):  # small-loop: the second part
            late += _agreement(a, b, i, 5, i)
        var pos = Float64(Float32(Float64(early) / 10.0))
        var neg = Float64(Float32(Float64(late) / Float64((n - 5) * (n - 6) // 2)))
        var at = -1
        var top = Float64(0)
        for i in range(5, n - 6):  # small-loop: the positions tried
            pos += 2.0 / Float64(i + 1) * (Float64(_agreement(a, b, i, 0, i)) / Float64(i) - pos)
            var left = Float64(n - i)
            neg += 2.0 / (left - 2.0) * (neg - Float64(_agreement(a, b, i, i, n)) / (left - 1.0))
            if at < 0 or pos - neg > top + 1e-12:
                at = i
                top = pos - neg
        require(got == at, "tip " + String(p) + ": split at " + String(got) + ", the recurrence " + String(at))
    _ = len(psi)
    _ = len(lam)
    _ = len(wts)


def test_many_cells_three_branchings() raises:
    # every cell in a group below 10 (at most three more a branching) and the two orders one permutation, on both columns
    var n = 700
    var got = _branches(_ones(), _scattered(n), n, 3, 11, 3, 7, True)
    var last = 0
    for x in range(n):  # small-loop: the cells
        require(got[x] >= 0 and got[x] < 10, "cell " + String(x) + " in group " + String(got[x]))
        require(got[2 * n + Int(got[n + x])] == Int32(x), "the order and its cells disagree at " + String(x))
        var g = Int(got[Int(got[2 * n + x])])
        require(g >= last, "the order leaves group " + String(last) + " and comes back")
        last = g


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
