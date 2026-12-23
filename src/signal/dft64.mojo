# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal.minimum_phase (SciPy 1.18.1, _fir_filter_design.py; lane w752b, 2026-12-23) and the float64 transform it
needs. The FFT family's transform is float32; this design takes the logarithm of a filter's response in its stop band,
down to 1e-7 of its least value, which only float64 holds. It works on a filter's own n_fft numbers, never on a signal,
and runs on the host with the other designs, every product pinned, so every machine makes the same words.

`dft64`: a power of two by radix-2 stages whose twiddles are the family's rule (x_fft/fft_plan.mojo `fft_cos_sin64`);
another length by Bluestein's convolution over them. No state."""
from std.math import sqrt
from core.host_parallel import host_parallelize
from signal.poly_math import c64_scale
from signal.sig_math import (
    C64, PI64, c64_abs, c64_add, c64_conj, c64_mul, c64_sub, cospi64, exp64, log64, m64, sinpi64,
)
from x_fft.fft_plan import fft_cos_sin64

#: The butterflies of a stage's one task
comptime DFT_TASK = 4096


def _spun(t: Int, n: Int, inverse: Bool) -> C64:
    """exp(-2 pi i t / n), or its conjugate."""
    var cs = fft_cos_sin64(t % n, n)
    return C64(cs[0], cs[1] if inverse else -cs[1])


def _stages(x: List[C64], inverse: Bool) -> List[C64]:
    """The unscaled transform of a power of two (Stockham's order: each stage reads one list and writes the next)."""
    var n = len(x)
    var given = x.copy()
    var half = n // 2
    var span = 1  # the transforms already joined
    while span < n:  # small-loop(the stages: at most 30)
        var made = List[C64](length=n, fill=C64(Float64(0), Float64(0)))

        def join(t: Int) {mut made, imm given, imm half, imm span, imm inverse}:
            for i in range(t * DFT_TASK, min((t + 1) * DFT_TASK, half)):  # parallel: this task's butterflies
                var k = i % span
                var j = i // span
                var v = c64_mul(given[i + half], _spun(k, 2 * span, inverse))
                made[2 * j * span + k] = c64_add(given[i], v)
                made[(2 * j + 1) * span + k] = c64_sub(given[i], v)

        host_parallelize(join, (half + DFT_TASK - 1) // DFT_TASK, half * 60)
        given = made^
        span *= 2
    return given^


def dft64(x: List[C64], inverse: Bool) -> List[C64]:
    """The transform of x, the inverse divided by its length."""
    var n = len(x)
    var made: List[C64]
    var top = 1
    while top < n:  # small-loop(the doublings)
        top *= 2
    if top == n:
        made = _stages(x, inverse)
    else:
        while top < 2 * n - 1:  # small-loop(the doublings)
            top *= 2
        var zero = C64(Float64(0), Float64(0))
        var a = List[C64](length=top, fill=zero)
        var b = List[C64](length=top, fill=zero)
        for k in range(n):  # small-loop(a design's numbers)
            var w = _spun((k * k) % (2 * n), 2 * n, inverse)
            a[k] = c64_mul(x[k], w)
            b[k] = c64_conj(w)
            if k > 0:
                b[top - k] = b[k]
        var fa = _stages(a, False)
        var fb = _stages(b, False)
        for i in range(top):  # small-loop(a design's numbers)
            fa[i] = c64_mul(fa[i], fb[i])
        var back = _stages(fa, True)
        made = List[C64](capacity=n)
        for k in range(n):  # small-loop(a design's numbers)
            made.append(c64_scale(c64_mul(back[k], _spun((k * k) % (2 * n), 2 * n, inverse)), 1.0 / Float64(top)))
    if inverse:
        for k in range(n):  # small-loop(a design's numbers)
            made[k] = c64_scale(made[k], 1.0 / Float64(n))
    return made^


def _logs(size: List[Float64], by: Float64) -> List[C64]:
    var v = List[C64](capacity=len(size))
    for i in range(len(size)):  # small-loop(a design's numbers)
        v.append(C64(m64(log64(size[i]), by), Float64(0)))
    return v^


def minimum_phase_taps(h: List[Float64], hilbert: Bool, n_fft_in: Int, half: Bool, mut asymmetric: Bool) raises -> List[Float64]:
    """minimum_phase; n_fft_in 0: SciPy's own length."""
    var n = len(h)
    if n <= 2:
        raise Error("ValueError: h must be 1-D and at least 2 samples long")
    var n_half = n // 2
    # SciPy documents a warning for a filter that is not symmetric; its code gives one only when every tap of the second
    # half is larger than its pair, so most such filters pass in silence. Here one pair that differs is enough.
    asymmetric = False
    for i in range(n_half):  # small-loop(the taps)
        if not (abs(h[n - 1 - i] - h[i]) <= 1e-8 + m64(1e-6, abs(h[i]))):
            asymmetric = True
    if hilbert and not half:
        raise Error("ValueError: `half=False` is only supported when `method='homomorphic'`")
    var length = n_fft_in
    if length == 0:
        # the power of two at or past 200 (n - 1)
        length = 1
        while length < 200 * (n - 1):  # small-loop(the doublings)
            length *= 2
    if length < n:
        raise Error("ValueError: n_fft must be at least len(h)==" + String(n))
    var x = List[C64](length=length, fill=C64(Float64(0), Float64(0)))
    for i in range(n):  # small-loop(the taps)
        x[i] = C64(h[i], Float64(0))
    var spectrum = dft64(x, False)
    var size = List[Float64](capacity=length)
    var made: List[C64]
    if hilbert:
        var most = Float64(0)
        var least = Float64(0)
        for k in range(length):  # small-loop(a design's numbers)
            # the linear phase taken out: exp(2 pi i k n_half / length)
            var v = c64_mul(spectrum[k], _spun(k * n_half, length, True)).re
            size.append(v)
            most = v if k == 0 else max(most, v)
            least = v if k == 0 else min(least, v)
        var dp = most - 1.0
        var ds = 0.0 - least
        var root = sqrt(1.0 + dp + ds) + sqrt(1.0 - dp + ds)
        var scale = 4.0 / m64(root, root)
        for k in range(length):  # small-loop(a design's numbers)
            size[k] = sqrt(m64(size[k] + ds, scale)) + 1e-10
        made = dft64(_logs(size, Float64(1)), True)
        var middle = length // 2
        for k in range(length):  # small-loop(a design's numbers)
            if k == 0 or k == middle:
                made[k] = C64(Float64(0), Float64(0))
            elif k > middle:
                made[k] = C64(-made[k].re, -made[k].im)
        made = dft64(made, False)
        for k in range(length):  # small-loop(a design's numbers)
            made[k] = c64_scale(_exp(made[k]), size[k])
    else:
        var least = Float64(0)
        for k in range(length):  # small-loop(a design's numbers)
            var v = c64_abs(spectrum[k])
            size.append(v)
            if v > 0.0 and (least == 0.0 or v < least):
                least = v
        for k in range(length):  # small-loop(a design's numbers)
            size[k] += m64(1e-7, least)
        made = dft64(_logs(size, Float64(0.5) if half else Float64(1)), True)
        # the causal part: the positive places twice, the negative ones not at all
        var stop = length // 2
        for k in range(length):  # small-loop(a design's numbers)
            var by = Float64(2)
            if k == 0 or (k == stop and length % 2 == 0):
                by = 1.0
            elif k > stop:
                by = 0.0
            made[k] = C64(m64(made[k].re, by), Float64(0))
        made = dft64(made, False)
        for k in range(length):  # small-loop(a design's numbers)
            made[k] = _exp(made[k])
    made = dft64(made, True)
    var taps = List[Float64]()
    for i in range(n_half + n % 2 if half else n):  # small-loop(the taps)
        taps.append(made[i].re)
    return taps^


def _exp(z: C64) -> C64:
    """exp z; its angle in turns first, so that the sine and cosine reduce exactly."""
    var size = exp64(z.re)
    var t = z.im / PI64
    return C64(m64(size, cospi64(t)), m64(size, sinpi64(t)))
