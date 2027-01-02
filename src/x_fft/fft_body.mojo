# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic of the FFT family (`mojolearn.fft`, lane fft-1, 2026-11-29), written ONCE and called by the
device kernels (`x_fft/device/fft_device.mojo`) and the host column (`x_fft/host/fft_host.mojo`), so the two agree
bit for bit (AGENTS.md "One body per operation"). No GPU import: the host binding compiles this file.

COMPLEX VALUES are interleaved pairs (re, im): element c of a complex buffer is words 2c and 2c + 1.

THE WORD W (lane S10c, 2027-01-01) of a transform is a float32, or a float64 as its 64 bits; it is read from the arguments. The operations
are core/width_words.mojo's: for float32 the pinned, flushed ones named below, for float64 core/d64_words.mojo's (the double unit, or on
Apple correctly rounded integer arithmetic; nothing is flushed). The spherical contractions, the shifts and the frequencies are float32's.

ONE FIXED ORDER ON EVERY DEVICE. A transform of length n is a fixed sequence of radix stages (`x_fft/fft_plan.mojo`
`fft_radices`: the 4s, then a 2, then the 3s, then the 5s), each the Stockham autosort step below; every butterfly is
written out here with its operations in one order, every product through the pinned multiply (`identical_mul`, no
fused multiply-add on any vendor), every sum and product flushed (`ftz`, the denormal policy every IDENTICAL kernel
uses). Which thread or host task computes a butterfly never changes its words. The twiddles come from one table per
length computed on the host by one rule (`x_fft/fft_plan.mojo` `fft_twiddle`), uploaded, never from a vendor's
sin/cos.

THE STOCKHAM STEP (Govindaraju et al., SC 2008, "High performance discrete Fourier transforms on graphics
processors", the FftIteration of their figure 2): for stage radix R with Ns = the product of the radices before it,
butterfly j (0 <= j < n / R) of a line reads v_r = x[j + r n / R], multiplies v_r (r >= 1) by W_{Ns R}^{r (j mod Ns)},
takes the length-R DFT and writes y[(j div Ns) Ns R + (j mod Ns) + r Ns]. After the last stage the line is in natural
order. W_{Ns R}^{t} = W_n^{t n / (Ns R)}, so one table of the n powers W_n^t serves every stage.
"""
from checks.numerics import ftz, identical_mul
from core.rk_tableau import rk_number
from core.width_words import uflush, uminus, uneg, uplus, utimes

#: The words W of a line, a table or an array, the same type on the device kernels and the host tasks (module note THE WORD W).
comptime FftWords[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]
#: of a float32 transform
comptime FftPtr = FftWords[DType.float32]
#: One complex value (re, im).
comptime Cx[W: DType] = SIMD[W, 2]
comptime C32 = Cx[DType.float32]

# The radix-3 and radix-5 butterfly constants (rounded once to the transform's word, at compile time).
comptime FFT_C3: Float64 = -0.5                       # cos(2 pi / 3), exact
comptime FFT_S3: Float64 = 0.86602540378443864676     # sin(2 pi / 3)
comptime FFT_C51: Float64 = 0.30901699437494742410    # cos(2 pi / 5)
comptime FFT_C52: Float64 = -0.80901699437494742410   # cos(4 pi / 5)
comptime FFT_S51: Float64 = 0.95105651629515357212    # sin(2 pi / 5)
comptime FFT_S52: Float64 = 0.58778525229247312917    # sin(4 pi / 5)


@always_inline
def c_zero[W: DType = DType.float32]() -> Cx[W]:
    return Cx[W](Scalar[W](0), Scalar[W](0))


@always_inline
def c_add[W: DType, //](a: Cx[W], b: Cx[W]) -> Cx[W]:
    """a + b, each part flushed (the operands are flushed words already)."""
    return Cx[W](uplus(a[0], b[0]), uplus(a[1], b[1]))


@always_inline
def c_sub[W: DType, //](a: Cx[W], b: Cx[W]) -> Cx[W]:
    return Cx[W](uminus(a[0], b[0]), uminus(a[1], b[1]))


@always_inline
def c_mul[W: DType, //](a: Cx[W], w: Cx[W]) -> Cx[W]:
    """a w = (a.re w.re - a.im w.im, a.re w.im + a.im w.re): four pinned products, each flushed, then one flushed
    difference and one flushed sum, in this order."""
    var rr = utimes(a[0], w[0])
    var ii = utimes(a[1], w[1])
    var ri = utimes(a[0], w[1])
    var ir = utimes(a[1], w[0])
    return Cx[W](uminus(rr, ii), uplus(ri, ir))


@always_inline
def c_scale[W: DType, //](a: Cx[W], s: Scalar[W]) -> Cx[W]:
    return Cx[W](utimes(a[0], s), utimes(a[1], s))


@always_inline
def c_conj[W: DType, //](a: Cx[W]) -> Cx[W]:
    return Cx[W](a[0], uneg(a[1]))


@always_inline
def c_mul_neg_i[W: DType, //](a: Cx[W]) -> Cx[W]:
    """-i a: exact."""
    return Cx[W](a[1], uneg(a[0]))


@always_inline
def c_mul_pos_i[W: DType, //](a: Cx[W]) -> Cx[W]:
    """+i a: exact."""
    return Cx[W](uneg(a[1]), a[0])


@always_inline
def c_rot[W: DType, //](a: Cx[W], inverse: Bool) -> Cx[W]:
    """-i a for the forward transform (sign -1 in the exponent), +i a for the inverse."""
    if inverse:
        return c_mul_pos_i(a)
    return c_mul_neg_i(a)


@always_inline
def c_load[W: DType, //](p: FftWords[W], c: Int) -> Cx[W]:
    """Complex element c of buffer p."""
    return Cx[W](p.unsafe_load(2 * c), p.unsafe_load(2 * c + 1))


@always_inline
def c_store[W: DType, //](p: FftWords[W], c: Int, v: Cx[W]):
    p.unsafe_store(2 * c, v[0])
    p.unsafe_store(2 * c + 1, v[1])


@always_inline
def c_twiddle[W: DType, //](tw: FftWords[W], t: Int, inverse: Bool) -> Cx[W]:
    """W_n^t from the table (forward sign); its conjugate for the inverse transform (an exact negation)."""
    var w = c_load(tw, t)
    if inverse:
        return c_conj(w)
    return w


# ---------------------------------------------------------------- the Stockham step


@always_inline
def fft_stage_point[W: DType, //](src: FftWords[W], dst: FftWords[W], tw: FftWords[W], line: Int, j: Int, n: Int, radix: Int, ns: Int,
                    inverse: Bool):
    """Butterfly j of line `line` (each line n complex words, lines back to back) of one Stockham stage of radix
    `radix` (2, 3, 4 or 5) after radices whose product is `ns`; reads `src`, writes `dst`, `tw` the n-word table of
    W_n^t. Reads and writes only its own `radix` words of the line."""
    var base = line * n
    var q = n // radix
    var k = j % ns
    var tstep = n // (ns * radix)
    var out0 = base + (j // ns) * ns * radix + k
    var a0 = c_load(src, base + j)
    var a1 = c_mul(c_load(src, base + j + q), c_twiddle(tw, k * tstep, inverse))
    if radix == 2:
        c_store(dst, out0, c_add(a0, a1))
        c_store(dst, out0 + ns, c_sub(a0, a1))
        return
    var a2 = c_mul(c_load(src, base + j + 2 * q), c_twiddle(tw, 2 * k * tstep, inverse))
    if radix == 3:
        var t1 = c_add(a1, a2)
        var t2 = c_sub(a1, a2)
        var m = c_add(a0, c_scale(t1, rk_number[W, FFT_C3]()))
        var w = c_rot(c_scale(t2, rk_number[W, FFT_S3]()), inverse)
        c_store(dst, out0, c_add(a0, t1))
        c_store(dst, out0 + ns, c_add(m, w))
        c_store(dst, out0 + 2 * ns, c_sub(m, w))
        return
    var a3 = c_mul(c_load(src, base + j + 3 * q), c_twiddle(tw, 3 * k * tstep, inverse))
    if radix == 4:
        var t0 = c_add(a0, a2)
        var t1 = c_sub(a0, a2)
        var t2 = c_add(a1, a3)
        var t3 = c_rot(c_sub(a1, a3), inverse)
        c_store(dst, out0, c_add(t0, t2))
        c_store(dst, out0 + ns, c_add(t1, t3))
        c_store(dst, out0 + 2 * ns, c_sub(t0, t2))
        c_store(dst, out0 + 3 * ns, c_sub(t1, t3))
        return
    # radix 5
    var a4 = c_mul(c_load(src, base + j + 4 * q), c_twiddle(tw, 4 * k * tstep, inverse))
    var t1 = c_add(a1, a4)
    var t2 = c_add(a2, a3)
    var t3 = c_sub(a1, a4)
    var t4 = c_sub(a2, a3)
    var c51 = rk_number[W, FFT_C51]()
    var c52 = rk_number[W, FFT_C52]()
    var s51 = rk_number[W, FFT_S51]()
    var s52 = rk_number[W, FFT_S52]()
    var m1 = c_add(c_add(a0, c_scale(t1, c51)), c_scale(t2, c52))
    var m2 = c_add(c_add(a0, c_scale(t1, c52)), c_scale(t2, c51))
    var n1 = c_rot(c_add(c_scale(t3, s51), c_scale(t4, s52)), inverse)
    var n2 = c_rot(c_sub(c_scale(t3, s52), c_scale(t4, s51)), inverse)
    c_store(dst, out0, c_add(c_add(a0, t1), t2))
    c_store(dst, out0 + ns, c_add(m1, n1))
    c_store(dst, out0 + 2 * ns, c_add(m2, n2))
    c_store(dst, out0 + 3 * ns, c_sub(m2, n2))
    c_store(dst, out0 + 4 * ns, c_sub(m1, n1))


# ---------------------------------------------------------------- gathering a line, scattering it back
# An array of logical shape (..., L, ...) along the transformed axis is `outer` blocks of L x `inner` complex (or
# real) words in C order; line b = o * inner + q reads element i at (o L + i) inner + q.


@always_inline
def fft_read[W: DType, //](src: FftWords[W], src_real: Bool, at: Int, conj_pre: Bool) -> Cx[W]:
    """One input value, flushed (the first seam): a real word with imaginary part +0, or a complex pair;
    conjugated when `conj_pre` (hfft's conj(a))."""
    var re: Scalar[W]
    var im = Scalar[W](0)
    if src_real:
        re = uflush(src.unsafe_load(at))
    else:
        re = uflush(src.unsafe_load(2 * at))
        im = uflush(src.unsafe_load(2 * at + 1))
    if conj_pre:
        im = uneg(im)
    return Cx[W](re, im)


@always_inline
def fft_gather_value[W: DType, //](src: FftWords[W], src_real: Bool, src_len: Int, inner: Int, line: Int, i: Int, n: Int,
                                   herm: Bool, conj_pre: Bool) -> Cx[W]:
    """Element i (0 <= i < n) of line `line` as the length-n transform reads it: the source cropped or zero-padded
    to n. With `herm` (the complex-to-real transforms) the line is the Hermitian extension of the first n // 2 + 1
    source values: y_i = x_i for i <= n // 2 (the imaginary parts of x_0 and, for even n, of x_{n/2} ignored, as
    pocketfft's c2r ignores them), y_i = conj(x_{n - i}) above."""
    var o = line // inner
    var q = line - o * inner
    var base = o * src_len * inner + q
    if not herm:
        if i < src_len:
            return fft_read(src, src_real, base + i * inner, conj_pre)
        return c_zero[W]()
    var h = n // 2 + 1
    if i < h:
        if i >= src_len:
            return c_zero[W]()
        var v = fft_read(src, src_real, base + i * inner, conj_pre)
        if i == 0 or 2 * i == n:
            return Cx[W](v[0], Scalar[W](0))
        return v
    var k = n - i
    if k >= src_len:
        return c_zero[W]()
    return c_conj(fft_read(src, src_real, base + k * inner, conj_pre))


@always_inline
def fft_gather_point[W: DType, //](src: FftWords[W], src_real: Bool, src_len: Int, inner: Int, line_ptr: FftWords[W], chirp: FftWords[W],
                     line: Int, i: Int, n: Int, line_len: Int, herm: Bool, conj_pre: Bool, bluestein: Bool):
    """Writes element i (0 <= i < line_len) of work line `line`: the gathered value (`fft_gather_value`); for a
    Bluestein pass (line_len = m >= 2 n - 1) the value times chirp_i below n and zero from n to m."""
    var v: Cx[W]
    if bluestein:
        if i < n:
            v = c_mul(fft_gather_value(src, src_real, src_len, inner, line, i, n, herm, conj_pre), c_load(chirp, i))
        else:
            v = c_zero[W]()
    else:
        v = fft_gather_value(src, src_real, src_len, inner, line, i, n, herm, conj_pre)
    c_store(line_ptr, line * line_len + i, v)


@always_inline
def fft_line_value[W: DType, //](line_ptr: FftWords[W], chirp: FftWords[W], line: Int, i: Int, line_len: Int, bluestein: Bool,
                                 inv_m: Scalar[W]) -> Cx[W]:
    """Transformed element i of work line `line`: the stages' value; for a Bluestein pass times 1/m (a power of
    two) and then chirp_i."""
    var v = c_load(line_ptr, line * line_len + i)
    if bluestein:
        v = c_mul(c_scale(v, inv_m), c_load(chirp, i))
    return v


@always_inline
def fft_scatter_point[W: DType, //](line_ptr: FftWords[W], dst: FftWords[W], chirp: FftWords[W], line: Int, i: Int, line_len: Int,
                      keep: Int, inner: Int, bluestein: Bool, inv_m: Scalar[W], scale: Scalar[W], scaled: Bool,
                      conj_post: Bool, dst_real: Bool):
    """Writes output element i (0 <= i < keep) of line `line` into `dst` (an array whose transformed axis has
    `keep` elements): the transformed value (`fft_line_value`); times `scale` when `scaled`; conjugated when
    `conj_post` (ihfft); its real part only when `dst_real`."""
    var v = fft_line_value(line_ptr, chirp, line, i, line_len, bluestein, inv_m)
    if scaled:
        v = c_scale(v, scale)
    if conj_post:
        v = c_conj(v)
    var o = line // inner
    var q = line - o * inner
    var at = (o * keep + i) * inner + q
    if dst_real:
        dst.unsafe_store(at, v[0])
    else:
        c_store(dst, at, v)


# ---------------------------------------------------------------- the real transforms at half size (lane fft-2)
# A pass of EVEN length n = 2 h whose input is real (rfft, the real-input forms of fft / ifft, the first pass of
# rfftn, the spherical transform's longitude rfft) or whose output is real (irfft, hfft, the last pass of irfftn,
# the inverse spherical transform's longitude irfft) runs ONE complex transform of length h, not n:
#   forward: z_j = x_{2j} + i x_{2j+1} (j < h); Z = DFT_h(z); for 0 <= k <= h, with A = Z_{k mod h} and
#            B = conj(Z_{(h - k) mod h}): E = (A + B) / 2, O = -i (A - B) / 2, X_k = E + W_n^k O; above h,
#            X_k = conj(X_{n - k}).
#   inverse: for k < h, with P = X_k and Q = conj(X_{h - k}) (the Hermitian line, x_0's and x_h's imaginary parts
#            ignored as for the full-length form): Z_k = (P + Q) + i (P - Q) conj(W_n^k); z = IDFT_h(Z) unscaled;
#            x_{2j} = re z_j, x_{2j+1} = im z_j.
# W_n^k (0 <= k <= h) is the pass's real-twiddle table, made by the one twiddle rule (`fft_real_twiddle_table`).
# Every operation is written out below in one order; the halving is an exact power-of-two product. Odd lengths
# keep the full-length complex form.


@always_inline
def _real_word[W: DType, //](src: FftWords[W], at: Int, ok: Bool) -> Scalar[W]:
    if ok:
        return uflush(src.unsafe_load(at))
    return Scalar[W](0)


@always_inline
def fft_real_gather_point[W: DType, //](src: FftWords[W], src_len: Int, inner: Int, line_ptr: FftWords[W], chirp: FftWords[W], line: Int, j: Int,
                          h: Int, line_len: Int, bluestein: Bool):
    """Element j (0 <= j < line_len) of packed work line `line` of a forward real pass of length 2 h: the real
    source (cropped or zero-padded to 2 h) as z_j = x_{2j} + i x_{2j+1}; for a Bluestein pass (line_len = m) times
    chirp_j below h and zero from h to m."""
    var v = c_zero[W]()
    if j < h:
        var o = line // inner
        var q = line - o * inner
        var base = o * src_len * inner + q
        var e = 2 * j
        v = Cx[W](_real_word(src, base + e * inner, e < src_len), _real_word(src, base + (e + 1) * inner,
                                                                             e + 1 < src_len))
        if bluestein:
            v = c_mul(v, c_load(chirp, j))
    c_store(line_ptr, line * line_len + j, v)


@always_inline
def fft_real_scatter_point[W: DType, //](line_ptr: FftWords[W], dst: FftWords[W], chirp: FftWords[W], rtw: FftWords[W], line: Int, k: Int, h: Int,
                           line_len: Int, keep: Int, inner: Int, bluestein: Bool, inv_m: Scalar[W], scale: Scalar[W],
                           scaled: Bool, conj_out: Bool):
    """Output element k (0 <= k < keep <= 2 h) of line `line` of a forward real pass (module note above): X_k from
    the packed line, conjugated above h (the Hermitian half) and again when `conj_out` (the inverse direction of a
    real input, ihfft), times `scale` when `scaled`, into the complex `dst`."""
    var n = 2 * h
    var mirror = k > h
    var kk = n - k if mirror else k
    var ia = kk if kk < h else 0
    var ib = h - kk if kk > 0 else 0
    var za = fft_line_value(line_ptr, chirp, line, ia, line_len, bluestein, inv_m)
    var zb = c_conj(fft_line_value(line_ptr, chirp, line, ib, line_len, bluestein, inv_m))
    var e = c_scale(c_add(za, zb), rk_number[W, 0.5]())
    var od = c_mul_neg_i(c_scale(c_sub(za, zb), rk_number[W, 0.5]()))
    var v = c_add(e, c_mul(od, c_load(rtw, kk)))
    if scaled:
        v = c_scale(v, scale)
    if mirror != conj_out:
        v = c_conj(v)
    var o = line // inner
    var q = line - o * inner
    c_store(dst, (o * keep + k) * inner + q, v)


@always_inline
def fft_herm_gather_point[W: DType, //](src: FftWords[W], src_real: Bool, src_len: Int, inner: Int, line_ptr: FftWords[W], chirp: FftWords[W],
                          rtw: FftWords[W], line: Int, k: Int, h: Int, line_len: Int, conj_pre: Bool, bluestein: Bool):
    """Element k (0 <= k < line_len) of packed work line `line` of an inverse real-output pass of length 2 h
    (module note above): Z_k from the Hermitian source line (`fft_gather_value`); for a Bluestein pass times
    chirp_k below h and zero from h to m."""
    var v = c_zero[W]()
    if k < h:
        var n = 2 * h
        var p = fft_gather_value(src, src_real, src_len, inner, line, k, n, True, conj_pre)
        var q = c_conj(fft_gather_value(src, src_real, src_len, inner, line, h - k, n, True, conj_pre))
        var odd = c_mul(c_sub(p, q), c_conj(c_load(rtw, k)))
        v = c_add(c_add(p, q), c_mul_pos_i(odd))
        if bluestein:
            v = c_mul(v, c_load(chirp, k))
    c_store(line_ptr, line * line_len + k, v)


@always_inline
def fft_herm_scatter_point[W: DType, //](line_ptr: FftWords[W], dst: FftWords[W], chirp: FftWords[W], line: Int, i: Int, line_len: Int,
                           keep: Int, inner: Int, bluestein: Bool, inv_m: Scalar[W], scale: Scalar[W], scaled: Bool):
    """Real output element i (0 <= i < keep = 2 h) of line `line` of an inverse real-output pass: the real part of
    z_{i/2} for even i, its imaginary part for odd i, times `scale` when `scaled`."""
    var z = fft_line_value(line_ptr, chirp, line, i // 2, line_len, bluestein, inv_m)
    var v = z[1] if (i & 1) == 1 else z[0]
    if scaled:
        v = utimes(v, scale)
    var o = line // inner
    var q = line - o * inner
    dst.unsafe_store((o * keep + i) * inner + q, v)


@always_inline
def fft_pointwise_point[W: DType, //](line_ptr: FftWords[W], spectrum: FftWords[W], line: Int, i: Int, line_len: Int):
    """Bluestein's convolution in the frequency domain: element i of work line `line` times spectrum_i."""
    var at = line * line_len + i
    c_store(line_ptr, at, c_mul(c_load(line_ptr, at), c_load(spectrum, i)))


@always_inline
def fft_chirp_line_point[W: DType, //](chirp: FftWords[W], dst: FftWords[W], i: Int, n: Int, m: Int):
    """Element i (0 <= i < m) of Bluestein's filter b: conj(chirp_i) below n, conj(chirp_{m - i}) above m - n,
    zero between (m >= 2 n - 1, so the two ranges never meet)."""
    var v: Cx[W]
    if i < n:
        v = c_conj(c_load(chirp, i))
    elif i > m - n:
        v = c_conj(c_load(chirp, m - i))
    else:
        v = c_zero[W]()
    c_store(dst, i, v)


# ---------------------------------------------------------------- fftshift / ifftshift


@always_inline
def fft_shift_source(dims: MutPointer[Int32, MutAnyOrigin], shifts: MutPointer[Int32, MutAnyOrigin], rank: Int,
                     at: Int) -> Int:
    """The source word of output word `at` of a C-order array of `rank` axes rolled by `shifts` (numpy.roll:
    out[(j + s) mod d] = x[j], so out[j] = x[(j - s) mod d] per axis, 0 <= s < d). A pure permutation: no
    arithmetic on values."""
    var rest = at
    var src = 0
    var stride = 1
    for ax in range(rank - 1, -1, -1):  # driver-loop: over the array's axes (its rank)
        var d = Int(dims.unsafe_load(ax))
        var j = rest % d
        rest = rest // d
        var s = j - Int(shifts.unsafe_load(ax))
        if s < 0:
            s += d
        src += s * stride
        stride *= d
    return src


# ---------------------------------------------------------------- fftfreq / rfftfreq


@always_inline
def fft_freq_point(dst: FftPtr, i: Int, n: Int, positive: Int, val: Float32):
    """Frequency i of a window of n: k val with k = i below `positive`, i - n above (numpy's fftfreq order; rfftfreq
    passes positive = its count). One pinned float32 product of the exact integer k (|k| < 2^24) and the host's
    float32 rounding of 1 / (n d), flushed: within 1 ulp of numpy's float64 k / (n d)."""
    var k = i if i < positive else i - n
    dst.unsafe_store(i, ftz(identical_mul(Float32(k), val)))


# ---------------------------------------------------------------- the spherical harmonic contractions


@always_inline
def sht_forward_point(f: FftPtr, table: FftPtr, dst: FftPtr, b: Int, l: Int, m: Int, nlat: Int, fm: Int,
                      lmax: Int, mmax: Int):
    """Coefficient (l, m) of field b: sum over the latitudes k, ascending, of table[m, l, k] F[b, k, m], `f` the
    fields' longitude transforms (batch x nlat x fm complex), `table` the forward table (weights folded in), `dst`
    batch x lmax x mmax complex. One fixed fold per coefficient."""
    var acc = c_zero()
    var tbase = (m * lmax + l) * nlat
    for k in range(nlat):  # the fold over the latitudes, ascending
        acc = c_add(acc, c_scale(c_load(f, (b * nlat + k) * fm + m), ftz(table.unsafe_load(tbase + k))))
    c_store(dst, (b * lmax + l) * mmax + m, acc)


@always_inline
def _vsht_term(u: C32, v: C32, w0: Float32, w1: Float32, which: Int) -> C32:
    """One latitude's (or degree's) term of the vector contraction (torch_harmonics/sht.py:351-370 forward and
    :456-466 inverse, the same algebra): with u, v the two input components and w0, w1 the two table words,
    which 0: w0 u + i w1 v = (w0 u.re - w1 v.im, w0 u.im + w1 v.re);
    which 1: i w1 u - w0 v = (-w1 u.im - w0 v.re, w1 u.re - w0 v.im). Four pinned products, two flushed adds."""
    if which == 0:
        var a = c_scale(u, w0)
        var c = c_scale(v, w1)
        return C32(ftz(a[0] - c[1]), ftz(a[1] + c[0]))
    var a = c_scale(u, w1)
    var c = c_scale(v, w0)
    return C32(ftz(-a[1] - c[0]), ftz(a[0] - c[1]))


@always_inline
def vsht_forward_point(f: FftPtr, table: FftPtr, dst: FftPtr, b: Int, which: Int, l: Int, m: Int, nlat: Int,
                       fm: Int, lmax: Int, mmax: Int):
    """Coefficient (which, l, m) of vector field b (lane ref-gaps-2; `RealVectorSHT`): which 0 the spheroidal,
    1 the toroidal coefficient; the sum over the latitudes k, ascending, of `_vsht_term` of the two components'
    longitude transforms (fields 2 b and 2 b + 1 of `f`, batch x 2 x nlat x fm complex) and the forward table's
    two planes (2 x mmax x lmax x nlat), into `dst` batch x 2 x lmax x mmax complex. One fixed fold."""
    var acc = c_zero()
    var t0 = (m * lmax + l) * nlat
    var t1 = mmax * lmax * nlat + t0
    for k in range(nlat):  # the fold over the latitudes, ascending
        var u = c_load(f, ((2 * b) * nlat + k) * fm + m)
        var v = c_load(f, ((2 * b + 1) * nlat + k) * fm + m)
        acc = c_add(acc, _vsht_term(u, v, ftz(table.unsafe_load(t0 + k)), ftz(table.unsafe_load(t1 + k)), which))
    c_store(dst, ((b * 2 + which) * lmax + l) * mmax + m, acc)


@always_inline
def vsht_inverse_point(a: FftPtr, table: FftPtr, dst: FftPtr, b: Int, which: Int, k: Int, m: Int, nlat: Int,
                       lmax: Int, mmax: Int):
    """Order m of latitude k of component `which` (0 theta, 1 phi) of vector field b (`InverseRealVectorSHT`): the
    sum over the degrees l, ascending, of `_vsht_term` of the spheroidal and toroidal coefficients (`a`, batch x 2
    x lmax x mmax complex) and the inverse table's two planes, into `dst` batch x 2 x nlat x mmax complex."""
    var acc = c_zero()
    var plane = mmax * lmax * nlat
    for l in range(lmax):  # the fold over the degrees, ascending
        var s = c_load(a, ((b * 2) * lmax + l) * mmax + m)
        var t = c_load(a, ((b * 2 + 1) * lmax + l) * mmax + m)
        var at = (m * lmax + l) * nlat + k
        acc = c_add(acc, _vsht_term(C32(ftz(s[0]), ftz(s[1])), C32(ftz(t[0]), ftz(t[1])), ftz(table.unsafe_load(at)),
                                    ftz(table.unsafe_load(plane + at)), which))
    c_store(dst, ((b * 2 + which) * nlat + k) * mmax + m, acc)


@always_inline
def sht_inverse_point(a: FftPtr, table: FftPtr, dst: FftPtr, b: Int, k: Int, m: Int, nlat: Int, lmax: Int,
                      mmax: Int):
    """Order m of latitude k of field b: sum over the degrees l, ascending, of table[m, l, k] a[b, l, m] (the
    inverse table), into `dst` batch x nlat x mmax complex. One fixed fold per value."""
    var acc = c_zero()
    for l in range(lmax):  # the fold over the degrees, ascending
        var v = c_load(a, (b * lmax + l) * mmax + m)
        var t = ftz(table.unsafe_load((m * lmax + l) * nlat + k))
        acc = c_add(acc, c_scale(C32(ftz(v[0]), ftz(v[1])), t))
    c_store(dst, (b * nlat + k) * mmax + m, acc)
