# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The spectral family on the tape (lane fft-2, 2026-11-29): autograd/spectral_api.mojo's transforms and their
rules, and autograd/spectral_afno.mojo's AFNO2D block, through ImportRules.

One test, test_spectral_tape, runs three independent units across host cores (each on its own HostExec):
  - unit 0, the forward words: the tape's fft of a (2, 12) complex tensor equals `mojolearn.fft`'s host column
    word for word (x_fft/host/fft_host.mojo, the same program); fft of lengths 12, 7 (Bluestein) and 10 (a crop),
    rfft of 12 (half size) and 11, irfft to 12 and 13, and fftn over two axes of a (3, 5, 4) array, each against
    the check's own float64 DFT (relative RMS below 5e-6).
  - unit 1, the gradients: for L = sum(v * T(x)) the gradient of x is the adjoint T^H v, against float64 sums
    written here: fft (norm backward and ortho, a crop and a pad), ifft, rfft (even and odd), irfft (even and
    odd; the zero and Nyquist terms' imaginary gradients +0), and fftn over two axes.
  - unit 2, AFNO2D on (1, 4, 6, 4), 2 blocks, hidden factor 1, threshold 0.01, every mode kept and then a
    fraction 0.5: the block against a float64 oracle of FourCastNet's forward (DFTs written here), and the
    gradients of x, w1, b1, w2, b2 against central differences of that oracle.
    The Sequential layer (autograd/nn_afno.mojo code 82, lane fft-3) over a flat parameter vector returns the
    op's words.
    Unit 0 also repeats the first fft on the same executor: its twiddles are kept there (lane fft-3) and the
    repeat reads the same buffer and returns the same words.
  - one `SPECTRAL_TAPE <unit> digest` line over each unit's words.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
"""
# Oracle row (lane oracle-G6): AFNO2D by the float64 oracle of FourCastNet's forward and central differences (unit 2).
# oracle-invariant: mojolearn.AFNO2D

from std.math import cos, sin, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.ops import AXIS_ALL
from autograd.rankn import ShapeN
from autograd.import_rules import ImportRules
from autograd.spectral_api import (
    spx_transform, SPX_FFT, SPX_IFFT, SPX_RFFT, SPX_IRFFT, SPX_NORM_BACKWARD, SPX_NORM_ORTHO, SPX_KEPT_FAMILY,
)
from autograd.spectral_afno import afno2d_forward
from autograd.nn_afno import LAYER_AFNO2D, nn_afno_shape, nn_afno_forward  # lane fft-3
from sequence.ops import FP
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from x_fft.fft_plan import fft_program_read, FFT_OP_TRANSFORM, FFT_SCALE_ONE, FFT_TABLE_TWIDDLE, fft_table_key
from x_fft.fft_rule import fft_adjoint_words
from x_fft.host.fft_host import fft_run_host
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.native_tests.kit import same_words

comptime _UNITS = 3
comptime _PI: Float64 = 3.141592653589793


def _fail(message: String) raises:
    print("FAIL SPECTRAL_TAPE", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _signal(count: Int, seed: Int) -> List[Float32]:
    var out = List[Float32](length=count, fill=Float32(0))
    for i in range(count):  # small-loop(fixture)
        out[i] = Float32(sin(Float64(7 * i + 3 * seed) * 0.37 + 0.2) + 0.25 * cos(Float64(i * i + seed) * 0.11))
    return out^


def _rel_rms(name: String, got: List[Float32], want: List[Float64]) raises:
    _require(len(got) == len(want), name + ": " + String(len(got)) + " words, want " + String(len(want)))
    var num = 0.0
    var den = 0.0
    for i in range(len(want)):  # small-loop(check comparison)
        var d = Float64(got[i]) - want[i]
        num += d * d
        den += want[i] * want[i]
    var err = sqrt(num / max(den, 1e-30))
    _require(err < 5e-6, name + ": relative RMS error " + String(err))


# ---------------------------------------------------------------- float64 oracles (independent of the bodies)
def _cdft(re: List[Float64], im: List[Float64], n_out: Int, sign: Float64, scale: Float64) -> List[Float64]:
    """sum_j x_j exp(sign 2 pi i j k / n_out) for k < n_out over the given points (cropped or zero-padded to
    n_out), times scale, as (re, im) pairs."""
    var out = List[Float64](length=2 * n_out, fill=0.0)
    var n_in = min(len(re), n_out)
    for k in range(n_out):  # small-loop(oracle)
        var sr = 0.0
        var si = 0.0
        for j in range(n_in):  # small-loop(oracle)
            var a = sign * 2.0 * _PI * Float64((j * k) % n_out) / Float64(n_out)
            sr += re[j] * cos(a) - im[j] * sin(a)
            si += re[j] * sin(a) + im[j] * cos(a)
        out[2 * k] = sr * scale
        out[2 * k + 1] = si * scale
    return out^


def _rows_dft(x: List[Float32], rows: Int, n_in: Int, cplx: Bool, n_out: Int, sign: Float64,
              scale: Float64) -> List[Float64]:
    var out = List[Float64]()
    for r in range(rows):  # small-loop(oracle)
        var re = List[Float64]()
        var im = List[Float64]()
        for j in range(n_in):  # small-loop(oracle)
            if cplx:
                re.append(Float64(x[2 * (r * n_in + j)]))
                im.append(Float64(x[2 * (r * n_in + j) + 1]))
            else:
                re.append(Float64(x[r * n_in + j]))
                im.append(0.0)
        var y = _cdft(re, im, n_out, sign, scale)
        for i in range(len(y)):  # small-loop(oracle)
            out.append(y[i])
    return out^


# ---------------------------------------------------------------- unit 0: forward words
def _tape_values[E: Exec](mut ex: E, kind: Int, x: List[Float32], dims: List[Int], axes: List[Int], s: List[Int],
                          norm: Int) raises -> List[Float32]:
    var tape = Tape()
    var xt = tape.tensor_nd(ex, x, ShapeN.of(dims), False)
    var y = tape.values(ex, spx_transform(tape, ex, kind, xt, axes, s, norm))
    tape.release(ex)
    return y^


def run_forward[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var z = _signal(48, 1)  # (2, 12) complex
    var f = _tape_values(ex, SPX_FFT, z, [2, 12, 2], [1], [12], SPX_NORM_BACKWARD)
    # the column's words for the same program (x_fft/fft_plan.mojo's layout)
    var col = List[Float32](length=48, fill=Float32(-7))
    var prog: List[Int64] = [Int64(FFT_OP_TRANSFORM), Int64(Int(z.unsafe_ptr())), Int64(Int(col.unsafe_ptr())), 0, 0,
                             0, 0, 2, 1, 2, 12, 1, 12, 12, 0, 0, Int64(FFT_SCALE_ONE)]
    fft_run_host(fft_program_read(Int(prog.unsafe_ptr()), len(prog)))
    _ = len(prog)
    same_words[DType.float32](f, col, "tape fft vs the mojolearn.fft host column")
    # lane fft-3: the length-12 twiddles are kept in this executor; a second transform (a later training step)
    # reads the same buffer, uploads nothing and returns the same words
    var tw_key = SPX_KEPT_FAMILY | fft_table_key(FFT_TABLE_TWIDDLE, 12, False)
    var kept_at = ex.kept_find(tw_key)
    _require(kept_at != 0, "the tape keeps its twiddles in the executor")
    var again = _tape_values(ex, SPX_FFT, z, [2, 12, 2], [1], [12], SPX_NORM_BACKWARD)
    _require(ex.kept_find(tw_key) == kept_at, "a repeat transform reads the kept twiddles")
    same_words[DType.float32](f, again, "tape fft, repeated on kept tables")
    _rel_rms("fft 12", f, _rows_dft(z, 2, 12, True, 12, -1.0, 1.0))
    var z7 = _signal(28, 2)
    _rel_rms("fft 7", _tape_values(ex, SPX_FFT, z7, [2, 7, 2], [1], [7], SPX_NORM_BACKWARD),
             _rows_dft(z7, 2, 7, True, 7, -1.0, 1.0))
    _rel_rms("fft 12 cropped to 10", _tape_values(ex, SPX_FFT, z, [2, 12, 2], [1], [10], SPX_NORM_BACKWARD),
             _rows_dft(z, 2, 12, True, 10, -1.0, 1.0))
    for which in range(2):  # small-loop(fixture: an even and an odd length)
        var n = 12 if which == 0 else 11
        var h = n // 2 + 1
        var x = _signal(2 * n, 3 + which)
        var r = _tape_values(ex, SPX_RFFT, x, [2, n], [1], [n], SPX_NORM_BACKWARD)
        var full = _rows_dft(x, 2, n, False, n, -1.0, 1.0)
        var want = List[Float64]()
        for row in range(2):  # small-loop(oracle)
            for k in range(2 * h):  # small-loop(oracle)
                want.append(full[2 * row * n + k])
        _rel_rms("rfft " + String(n), r, want)
        for w in range(len(r)):  # small-loop(fixture)
            words.append(r[w])
        var back = _tape_values(ex, SPX_IRFFT, r, [2, h, 2], [1], [n], SPX_NORM_BACKWARD)
        var xb = List[Float64]()
        for i in range(len(x)):  # small-loop(oracle)
            xb.append(Float64(x[i]))
        _rel_rms("irfft(rfft(x)) " + String(n), back, xb)
    var a = _signal(120, 5)  # (3, 5, 4) complex
    var nd = _tape_values(ex, SPX_FFT, a, [3, 5, 4, 2], [0, 2], [3, 4], SPX_NORM_ORTHO)
    _require(len(nd) == 120, "fftn keeps the shape")
    # the oracle: along axis 2 then axis 0, ortho
    var want_nd = List[Float64](length=120, fill=0.0)
    for i in range(3):  # small-loop(oracle)
        for j in range(5):  # small-loop(oracle)
            for k in range(4):  # small-loop(oracle)
                var sr = 0.0
                var si = 0.0
                for p in range(3):  # small-loop(oracle)
                    for q in range(4):  # small-loop(oracle)
                        var ang = -2.0 * _PI * (Float64(p * i) / 3.0 + Float64(q * k) / 4.0)
                        var at = 2 * ((p * 5 + j) * 4 + q)
                        sr += Float64(a[at]) * cos(ang) - Float64(a[at + 1]) * sin(ang)
                        si += Float64(a[at]) * sin(ang) + Float64(a[at + 1]) * cos(ang)
                want_nd[2 * ((i * 5 + j) * 4 + k)] = sr / sqrt(12.0)
                want_nd[2 * ((i * 5 + j) * 4 + k) + 1] = si / sqrt(12.0)
    _rel_rms("fftn axes (0, 2) ortho", nd, want_nd)
    for w in range(len(f)):  # small-loop(fixture)
        words.append(f[w])
    for w in range(len(nd)):  # small-loop(fixture)
        words.append(nd[w])
    return words^


# ---------------------------------------------------------------- unit 1: gradients
def _grad[E: Exec](mut ex: E, kind: Int, x: List[Float32], dims: List[Int], axes: List[Int], s: List[Int],
                   norm: Int, v: List[Float32]) raises -> List[Float32]:
    """The gradient of sum(v * T(x)) with respect to x."""
    var tape = Tape()
    tape.fft_rule = fft_adjoint_words()  # (a session asks the FFT family for them: autograd/function_rules.mojo)
    var xt = tape.tensor_nd(ex, x, ShapeN.of(dims), True)
    var y = spx_transform(tape, ex, kind, xt, axes, s, norm)
    var vt = tape.tensor_nd(ex, v, tape.shape_of(y), False)
    var loss = tape.sum(ex, tape.multiply(ex, y, vt), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, loss, ImportRules())
    var g = tape.gradients(ex, xt)
    tape.release(ex)
    return g^


def _pairs(v: List[Float32], start: Int, count: Int) -> Tuple[List[Float64], List[Float64]]:
    var re = List[Float64]()
    var im = List[Float64]()
    for k in range(count):  # small-loop(oracle)
        re.append(Float64(v[2 * (start + k)]))
        im.append(Float64(v[2 * (start + k) + 1]))
    return (re^, im^)


def run_grads[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    # fft: x_bar = s conj(F)^T v, i.e. sum_k v_k exp(+2 pi i j k / n) s, then cropped / padded to the input
    var lens: List[Int] = [12, 12, 10, 14, 7]
    var norms: List[Int] = [SPX_NORM_BACKWARD, SPX_NORM_ORTHO, SPX_NORM_BACKWARD, SPX_NORM_BACKWARD,
                            SPX_NORM_BACKWARD]
    for c in range(len(lens)):  # small-loop(fixture: the cases)
        var n = lens[c]
        var nin = 12 if c < 4 else 7
        var x = _signal(2 * nin * 2, 10 + c)
        var v = _signal(2 * n * 2, 20 + c)
        var scale = 1.0 / sqrt(Float64(n)) if norms[c] == SPX_NORM_ORTHO else 1.0
        var g = _grad(ex, SPX_FFT, x, [2, nin, 2], [1], [n], norms[c], v)
        var want = List[Float64]()
        for r in range(2):  # small-loop(oracle)
            var p = _pairs(v, r * n, n)
            # the transform's own length n: the forward cropped (n < nin) or padded (n > nin) the input to n points,
            # so x_bar is the length-n conjugate DFT of v, then zero past n (a length-max(n, nin) DFT put the wrong
            # roots of unity in the cropped case 2: relative RMS 1.32)
            var line = _cdft(p[0], p[1], n, 1.0, scale)
            for j in range(nin):  # small-loop(oracle)
                want.append(line[2 * j] if j < n else 0.0)
                want.append(line[2 * j + 1] if j < n else 0.0)
        _rel_rms("fft gradient case " + String(c), g, want)
        for w in range(len(g)):  # small-loop(fixture)
            words.append(g[w])
    # ifft (backward norm scales the forward by 1 / n): x_bar = (1 / n) F v
    var xi = _signal(48, 31)
    var vi = _signal(48, 32)
    var gi = _grad(ex, SPX_IFFT, xi, [2, 12, 2], [1], [12], SPX_NORM_BACKWARD, vi)
    _rel_rms("ifft gradient", gi, _rows_dft(vi, 2, 12, True, 12, -1.0, 1.0 / 12.0))
    # rfft: x_bar_j = Re sum_{k < h} v_k exp(+2 pi i j k / n)
    for which in range(2):  # small-loop(fixture: an even and an odd length)
        var n = 12 if which == 0 else 11
        var h = n // 2 + 1
        var x = _signal(2 * n, 40 + which)
        var v = _signal(2 * 2 * h, 42 + which)
        var g = _grad(ex, SPX_RFFT, x, [2, n], [1], [n], SPX_NORM_BACKWARD, v)
        var want = List[Float64]()
        for r in range(2):  # small-loop(oracle)
            var p = _pairs(v, r * h, h)
            var line = _cdft(p[0], p[1], n, 1.0, 1.0)
            for j in range(n):  # small-loop(oracle)
                want.append(line[2 * j])
        _rel_rms("rfft gradient " + String(n), g, want)
        for w in range(len(g)):  # small-loop(fixture)
            words.append(g[w])
    # irfft (backward norm, 1 / n): Y_bar_k = (c_k / n) sum_j v_j exp(-2 pi i j k / n), c_k 1 at the zero and
    # Nyquist terms and 2 between; the imaginary parts of the zero and Nyquist terms take +0
    for which in range(2):  # small-loop(fixture: an even and an odd length)
        var n = 12 if which == 0 else 13
        var h = n // 2 + 1
        var y = _signal(2 * 2 * h, 50 + which)
        var v = _signal(2 * n, 52 + which)
        var g = _grad(ex, SPX_IRFFT, y, [2, h, 2], [1], [n], SPX_NORM_BACKWARD, v)
        var want = List[Float64]()
        for r in range(2):  # small-loop(oracle)
            var re = List[Float64]()
            var im = List[Float64]()
            for j in range(n):  # small-loop(oracle)
                re.append(Float64(v[r * n + j]))
                im.append(0.0)
            var line = _cdft(re, im, n, -1.0, 1.0 / Float64(n))
            for k in range(h):  # small-loop(oracle)
                var ck = 1.0 if (k == 0 or 2 * k == n) else 2.0
                want.append(ck * line[2 * k])
                want.append(0.0 if (k == 0 or 2 * k == n) else ck * line[2 * k + 1])
        _rel_rms("irfft gradient " + String(n), g, want)
        for w in range(len(g)):  # small-loop(fixture)
            words.append(g[w])
    # fftn over both axes of a (3, 4) complex array: the adjoint is the unscaled inverse 2-D DFT
    var a = _signal(24, 60)
    var va = _signal(24, 61)
    var ga = _grad(ex, SPX_FFT, a, [3, 4, 2], [0, 1], [3, 4], SPX_NORM_BACKWARD, va)
    var want2 = List[Float64](length=24, fill=0.0)
    for i in range(3):  # small-loop(oracle)
        for j in range(4):  # small-loop(oracle)
            var sr = 0.0
            var si = 0.0
            for p in range(3):  # small-loop(oracle)
                for q in range(4):  # small-loop(oracle)
                    var ang = 2.0 * _PI * (Float64(p * i) / 3.0 + Float64(q * j) / 4.0)
                    var at = 2 * (p * 4 + q)
                    sr += Float64(va[at]) * cos(ang) - Float64(va[at + 1]) * sin(ang)
                    si += Float64(va[at]) * sin(ang) + Float64(va[at + 1]) * cos(ang)
            want2[2 * (i * 4 + j)] = sr
            want2[2 * (i * 4 + j) + 1] = si
    _rel_rms("fftn gradient", ga, want2)
    for w in range(len(ga)):  # small-loop(fixture)
        words.append(ga[w])
    return words^


# ---------------------------------------------------------------- unit 2: AFNO2D
comptime _B = 1
comptime _H = 4
comptime _W = 6
comptime _C = 4
comptime _NB = 2
comptime _BS = 2
comptime _HD = 2
comptime _WF = 4


def _afno64(x: List[Float64], w1: List[Float64], b1: List[Float64], w2: List[Float64], b2: List[Float64],
            lam: Float64, fraction: Float64) -> List[Float64]:
    """FourCastNet's AFNO2D.forward in float64 (module docstring of autograd/spectral_afno.mojo)."""
    var total = _H // 2 + 1
    var kept = Int(Float64(total) * fraction)
    var r0 = max(total - kept, 0)
    var r1 = min(total + kept, _H)
    var c1 = min(kept, _WF)
    var norm = 1.0 / sqrt(Float64(_H * _W))
    var fr = List[Float64](length=_H * _WF * _C, fill=0.0)
    var fi = List[Float64](length=_H * _WF * _C, fill=0.0)
    for u in range(_H):  # small-loop(oracle)
        for v in range(_WF):  # small-loop(oracle)
            for c in range(_C):  # small-loop(oracle)
                var sr = 0.0
                var si = 0.0
                for p in range(_H):  # small-loop(oracle)
                    for q in range(_W):  # small-loop(oracle)
                        var ang = -2.0 * _PI * (Float64(p * u) / Float64(_H) + Float64(q * v) / Float64(_W))
                        var xv = x[(p * _W + q) * _C + c]
                        sr += xv * cos(ang)
                        si += xv * sin(ang)
                fr[(u * _WF + v) * _C + c] = sr * norm
                fi[(u * _WF + v) * _C + c] = si * norm
    var yr = List[Float64](length=_H * _WF * _C, fill=0.0)
    var yi = List[Float64](length=_H * _WF * _C, fill=0.0)
    for u in range(r0, r1):  # small-loop(oracle)
        for v in range(c1):  # small-loop(oracle)
            var pos = u * _WF + v
            for blk in range(_NB):  # small-loop(oracle)
                var o1r = List[Float64](length=_HD, fill=0.0)
                var o1i = List[Float64](length=_HD, fill=0.0)
                for j in range(_HD):  # small-loop(oracle)
                    var ar = b1[blk * _HD + j]
                    var ai = b1[_NB * _HD + blk * _HD + j]
                    for i in range(_BS):  # small-loop(oracle)
                        var xr = fr[pos * _C + blk * _BS + i]
                        var xi = fi[pos * _C + blk * _BS + i]
                        var wr = w1[(blk * _BS + i) * _HD + j]
                        var wm = w1[_NB * _BS * _HD + (blk * _BS + i) * _HD + j]
                        ar += xr * wr - xi * wm
                        ai += xi * wr + xr * wm
                    o1r[j] = max(ar, 0.0)
                    o1i[j] = max(ai, 0.0)
                for c in range(_BS):  # small-loop(oracle)
                    var ar = b2[blk * _BS + c]
                    var ai = b2[_NB * _BS + blk * _BS + c]
                    for j in range(_HD):  # small-loop(oracle)
                        var wr = w2[(blk * _HD + j) * _BS + c]
                        var wm = w2[_NB * _HD * _BS + (blk * _HD + j) * _BS + c]
                        ar += o1r[j] * wr - o1i[j] * wm
                        ai += o1i[j] * wr + o1r[j] * wm
                    var sr = ar - lam if ar > lam else (ar + lam if ar < -lam else 0.0)
                    var si = ai - lam if ai > lam else (ai + lam if ai < -lam else 0.0)
                    yr[pos * _C + blk * _BS + c] = sr
                    yi[pos * _C + blk * _BS + c] = si
    # irfft2 (s = (H, W), ortho): the inverse transform along H first (complex), then the real line along W, whose
    # zero and Nyquist columns' imaginary parts are dropped (numpy's and torch's c2r)
    var zr = List[Float64](length=_H * _WF * _C, fill=0.0)
    var zi = List[Float64](length=_H * _WF * _C, fill=0.0)
    for p in range(_H):  # small-loop(oracle)
        for v in range(_WF):  # small-loop(oracle)
            for c in range(_C):  # small-loop(oracle)
                var sr = 0.0
                var si = 0.0
                for u in range(_H):  # small-loop(oracle)
                    var ang = 2.0 * _PI * Float64(p * u) / Float64(_H)
                    var re = yr[(u * _WF + v) * _C + c]
                    var im = yi[(u * _WF + v) * _C + c]
                    sr += re * cos(ang) - im * sin(ang)
                    si += re * sin(ang) + im * cos(ang)
                zr[(p * _WF + v) * _C + c] = sr
                zi[(p * _WF + v) * _C + c] = si
    var out = List[Float64](length=_H * _W * _C, fill=0.0)
    for p in range(_H):  # small-loop(oracle)
        for q in range(_W):  # small-loop(oracle)
            for c in range(_C):  # small-loop(oracle)
                var acc = 0.0
                for v in range(_WF):  # small-loop(oracle)
                    var re = zr[(p * _WF + v) * _C + c]
                    var im = zi[(p * _WF + v) * _C + c]
                    var ang = 2.0 * _PI * Float64(q * v) / Float64(_W)
                    if v == 0 or 2 * v == _W:
                        acc += re * cos(ang)
                    else:
                        acc += 2.0 * (re * cos(ang) - im * sin(ang))
                out[(p * _W + q) * _C + c] = acc * norm + x[(p * _W + q) * _C + c]
    return out^


def _afno_tape[E: Exec](mut ex: E, x: List[Float32], w1: List[Float32], b1: List[Float32], w2: List[Float32],
                        b2: List[Float32], v: List[Float32], fraction: Float32,
                        mut grads: List[List[Float32]]) raises -> List[Float32]:
    var tape = Tape()
    tape.fft_rule = fft_adjoint_words()
    var xt = tape.tensor_nd(ex, x, ShapeN.of([_B, _H, _W, _C]), True)
    var w1t = tape.tensor_nd(ex, w1, ShapeN.of([2, _NB, _BS, _HD]), True)
    var b1t = tape.tensor_nd(ex, b1, ShapeN.of([2, _NB, _HD]), True)
    var w2t = tape.tensor_nd(ex, w2, ShapeN.of([2, _NB, _HD, _BS]), True)
    var b2t = tape.tensor_nd(ex, b2, ShapeN.of([2, _NB, _BS]), True)
    var y = afno2d_forward(tape, ex, xt, w1t, b1t, w2t, b2t, _NB, Float32(0.01), fraction)
    var out = tape.values(ex, y)
    var vt = tape.tensor_nd(ex, v, tape.shape_of(y), False)
    var loss = tape.sum(ex, tape.multiply(ex, y, vt), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, loss, ImportRules())
    grads.append(tape.gradients(ex, xt))
    grads.append(tape.gradients(ex, w1t))
    grads.append(tape.gradients(ex, b1t))
    grads.append(tape.gradients(ex, w2t))
    grads.append(tape.gradients(ex, b2t))
    tape.release(ex)
    return out^


def _wide(v: List[Float32]) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(v)):  # small-loop(oracle)
        out.append(Float64(v[i]))
    return out^


def _loss64(x: List[Float64], w1: List[Float64], b1: List[Float64], w2: List[Float64], b2: List[Float64],
            v: List[Float32], fraction: Float64) -> Float64:
    var out = _afno64(x, w1, b1, w2, b2, 0.01, fraction)
    var acc = 0.0
    for i in range(len(out)):  # small-loop(oracle)
        acc += out[i] * Float64(v[i])
    return acc


def run_afno[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var x = _signal(_B * _H * _W * _C, 70)
    var w1 = _signal(2 * _NB * _BS * _HD, 71)
    var b1 = _signal(2 * _NB * _HD, 72)
    var w2 = _signal(2 * _NB * _HD * _BS, 73)
    var b2 = _signal(2 * _NB * _BS, 74)
    var v = _signal(_B * _H * _W * _C, 75)
    var fractions: List[Float32] = [1.0, 0.5]
    for fc in range(2):  # small-loop(fixture: every mode kept, then half of them)
        var grads = List[List[Float32]]()
        var out = _afno_tape(ex, x, w1, b1, w2, b2, v, fractions[fc], grads)
        var params: List[List[Float64]] = [_wide(x), _wide(w1), _wide(b1), _wide(w2), _wide(b2)]
        _rel_rms("afno2d forward, fraction " + String(fractions[fc]),
                 out, _afno64(params[0], params[1], params[2], params[3], params[4], 0.01, Float64(fractions[fc])))
        for w in range(len(out)):  # small-loop(fixture)
            words.append(out[w])
        # central differences of the float64 oracle, a few entries of every parameter
        for which in range(5):  # small-loop(fixture: the five parameters)
            var g = grads[which].copy()
            for e in range(0, len(params[which]), 3):  # small-loop(fixture: every third entry)
                var up = params.copy()
                var dn = params.copy()
                up[which][e] += 1e-5
                dn[which][e] -= 1e-5
                var lu = _loss64(up[0], up[1], up[2], up[3], up[4], v, Float64(fractions[fc]))
                var ld = _loss64(dn[0], dn[1], dn[2], dn[3], dn[4], v, Float64(fractions[fc]))
                var want = (lu - ld) / 2e-5
                _require(abs(Float64(g[e]) - want) <= 2e-3 + 2e-3 * abs(want),
                         "afno2d gradient of parameter " + String(which) + " entry " + String(e) + ": "
                         + String(g[e]) + ", want " + String(want))
            for w in range(len(g)):  # small-loop(fixture)
                words.append(g[w])
        if fc == 0:
            # lane fft-3: the Sequential layer (autograd/nn_afno.mojo code 82) reads its four tensors from one flat
            # parameter vector and records the same block: its output equals the op's word for word
            var layer = _afno_layer(ex, x, w1, b1, w2, b2)
            same_words[DType.float32](out, layer, "afno2d layer (code 82) vs the session op")
    return words^


def _afno_layer[E: Exec](mut ex: E, x: List[Float32], w1: List[Float32], b1: List[Float32], w2: List[Float32],
                         b2: List[Float32]) raises -> List[Float32]:
    """The AFNO2D layer's forward (every mode kept, threshold 0.01) over the flat vector [w1, b1, w2, b2]."""
    var flat = List[Float32]()
    var parts: List[List[Float32]] = [w1.copy(), b1.copy(), w2.copy(), b2.copy()]
    for k in range(4):  # small-loop(fixture: the four tensors)
        for e in range(len(parts[k])):  # small-loop(fixture)
            flat.append(parts[k][e])
    var P = ex.alloc(len(flat))
    ex.upload(P, FP(unsafe_from_address=Int(flat.unsafe_ptr())), len(flat))
    _ = len(flat)  # copied by the upload above
    var xargs: List[Int] = [_C, _NB, _HD // _BS, Int(bitcast[DType.int32](Float32(1.0))), 0, 0]
    var cur = ShapeN.of([_H, _W, _C])
    var tape = Tape()
    var h = tape.tensor_nd(ex, x, ShapeN.of([_B, _H * _W * _C]), False)
    _ = nn_afno_shape(LAYER_AFNO2D, xargs, 0, Float32(0.01), cur, "check")
    var y = nn_afno_forward(tape, ex, LAYER_AFNO2D, xargs, 0, Float32(0.01), cur, P, P, 0, h, False)
    var out = tape.values(ex, y)
    tape.release(ex)
    ex.free(P)
    return out^


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var words: List[Float32]
    if unit == 0:
        words = run_forward(ex)
    elif unit == 1:
        words = run_grads(ex)
    else:
        words = run_afno(ex)
    print("SPECTRAL_TAPE unit", unit, "digest", _digest(words))
    return words^


def test_spectral_tape() raises:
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
            print("FAIL SPECTRAL_TAPE unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_UNITS):  # driver-loop: over the units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            same_words[DType.float32](host_words[unit], dw, "unit " + String(unit) + " host vs device")
    _ = failed^
    _ = host_words^
    print("PASS SPECTRAL_TAPE units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
