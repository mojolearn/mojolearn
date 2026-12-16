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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
