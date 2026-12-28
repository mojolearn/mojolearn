# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image and volume resampling family's arithmetic (lane image-resample, 2026-11-29), written ONCE: the device
kernels (image/resample_device.mojo) and the host column (image/host/resample_host.mojo) call these bodies per
output element or per line, so the two columns agree bit for bit ("One body per operation", AGENTS.md part 2).
No GPU import, no allocation, no launch, no Python: the host binding compiles this file.

REFERENCES (semantics; every number here is float32, the references compute in float64, so a comparison with them
is to a stated tolerance, never bits):
- scipy.ndimage `zoom`, `map_coordinates`, `spline_filter(1d)` (ni_interpolation.c, ni_splines.c): the coordinate
  rule, `map_coordinate` per boundary mode, B-spline weights of orders 0..5, the recursive prefilter (poles, gain,
  causal / anticausal initialisation per mode), the 12-sample pre-padding of 'nearest' and 'grid-constant'.
- scipy.ndimage `gaussian_filter` / `correlate1d` (the anti-aliasing filter of skimage `resize`): symmetric taps
  folded in pairs, NI_ExtendLine boundary extension.
- Pillow `Image.resize` (Resample.c `precompute_coeffs`, ImagingResampleHorizontal / Vertical, 'F' images): the
  support-scaled filters box, bilinear, hamming, bicubic (a = -0.5), lanczos (a = 3), and NEAREST's affine rule.
- torch `interpolate(mode='area')` (adaptive average pooling): integer windows [floor(o L / O), ceil((o+1) L / O)).

IDENTITY: every product goes through `identical_mul` (no contraction into a neighbouring add), every quotient
through `identical_div`, every word through `ftz` (the Apple flush model), sums in one fixed order: the bits are the
same on Apple, NVIDIA, AMD and the host column. Bits change against nothing: the family is new.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul, portable_sinf, portable_cosf

comptime ImgF32Ptr = MutPointer[Float32, MutAnyOrigin]
comptime ImgI32Ptr = MutPointer[Int32, MutAnyOrigin]

#: The largest rank the family resamples (a 3-D volume with a channel axis and one batch axis).
comptime IMG_MAX_RANK = 5

# ---- boundary modes (scipy.ndimage `_extend_mode_to_code` numbering, interpolation side) ----
comptime IMG_MODE_NEAREST = 0
comptime IMG_MODE_WRAP = 1
comptime IMG_MODE_REFLECT = 2  # 'reflect' and 'grid-mirror' (half-sample symmetric)
comptime IMG_MODE_MIRROR = 3  # whole-sample symmetric
comptime IMG_MODE_CONSTANT = 4
comptime IMG_MODE_GRID_WRAP = 5
comptime IMG_MODE_GRID_CONSTANT = 6

# ---- filter (correlate) extension modes: NI_ExtendLine, the `is_filter=True` mapping ----
comptime IMG_FMODE_NEAREST = 0
comptime IMG_FMODE_WRAP = 1  # periodic, period n ('wrap' and 'grid-wrap' for a filter)
comptime IMG_FMODE_REFLECT = 2
comptime IMG_FMODE_MIRROR = 3
comptime IMG_FMODE_CONSTANT = 4  # 'constant' and 'grid-constant' for a filter

# ---- coordinate rules of the gather ----
comptime IMG_RULE_GRID = 0  # scipy zoom grid_mode=True: c = (o + 0.5) * s - 0.5 (skimage resize)
comptime IMG_RULE_ALIGNED = 1  # scipy zoom grid_mode=False: c = o * s
comptime IMG_RULE_COORDS = 2  # map_coordinates: c read from the coordinate array

# ---- Pillow filters (Image.Resampling numbering) ----
comptime IMG_PIL_NEAREST = 0
comptime IMG_PIL_LANCZOS = 1
comptime IMG_PIL_BILINEAR = 2
comptime IMG_PIL_BICUBIC = 3
comptime IMG_PIL_BOX = 4
comptime IMG_PIL_HAMMING = 5

#: Pillow's largest support (lanczos 3.0) times the largest filterscale the family admits gives the tap bound
#: below; the door refuses a downscale whose `ceil(support * scale) * 2 + 1` exceeds it.
comptime IMG_PIL_MAX_TAPS = 4097

#: The scipy pre-padding of 'nearest' and 'grid-constant' (`_prepad_for_spline_filter`, npad = 12).
comptime IMG_NPAD = 12

# ---- the device plan words (Int32), one fixed layout for every gather-type launch ----
comptime IW_RANK = 0
comptime IW_MODE = 1
comptime IW_RULE = 2
comptime IW_NPAD = 3
comptime IW_PIL = 4  # Pillow filter (PIL passes) / vote threshold rule (label vote)
comptime IW_IN = 8  # IMG_MAX_RANK input lengths (unpadded), unused axes 1
comptime IW_OUT = IW_IN + IMG_MAX_RANK  # output lengths
comptime IW_ACT = IW_OUT + IMG_MAX_RANK  # 1: the axis is resampled, 0: identity (the output index is the input's)
comptime IW_ORD = IW_ACT + IMG_MAX_RANK  # per-axis spline order 0..5 (an identity axis reads 0)
comptime IW_CDIM = IW_ORD + IMG_MAX_RANK  # coefficient lengths (input + 2 npad on a padded active axis)
comptime IW_LEN = IW_CDIM + IMG_MAX_RANK

# ---- the device plan words (Float32) ----
comptime FW_CVAL = 0
comptime FW_SCALE = 1  # IMG_MAX_RANK per-axis coordinate scales
comptime FW_LEN = FW_SCALE + IMG_MAX_RANK

#: The one quiet NaN word every NaN output stores (a non-finite map_coordinates coordinate).
comptime IMG_NAN_BITS: UInt32 = 0x7FC00000


@always_inline
def img_nan() -> Float32:
    return bitcast[DType.float32](IMG_NAN_BITS)


@always_inline
def img_add(a: Float32, b: Float32) -> Float32:
    """One flushed add, left operand first."""
    return ftz(ftz(a) + ftz(b))


@always_inline
def img_sub(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def img_mul(a: Float32, b: Float32) -> Float32:
    """One pinned, flushed product (no fused multiply-add on any target)."""
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def img_div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def img_floor(x: Float32) -> Int:
    """floor(x) of a finite x as an Int (truncation, then one step down for a negative non-integer)."""
    var t = Int(x)
    if Float32(t) > x:
        t -= 1
    return t


@always_inline
def img_trunc(x: Float32) -> Float32:
    """C's `(npy_intp)x` of a finite x, as a float."""
    return Float32(Int(x))


@always_inline
def img_finite(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & UInt32(0x7F800000)) != UInt32(0x7F800000)


# ---------------------------------------------------------------------------------------------------- coordinates


@always_inline
def img_map_coordinate(cin: Float32, n: Int, mode: Int) -> Float32:
    """scipy.ndimage `map_coordinate`: a coordinate brought inside [0, n - 1] by the boundary mode (or into [0, n)
    for 'grid-wrap'). 'constant' returns -1 for a coordinate outside [0, n - 1] (the caller writes cval);
    'grid-constant' returns the coordinate unchanged (its taps read cval outside the grid)."""
    var x = cin
    var lenf = Float32(n)
    if x < Float32(0):
        if mode == IMG_MODE_MIRROR:
            if n <= 1:
                return Float32(0)
            var sz2 = Float32(2 * n - 2)
            x = img_add(img_mul(sz2, img_trunc(img_div(-x, sz2))), x)
            if x <= Float32(1 - n):
                return img_add(x, sz2)
            return -x
        if mode == IMG_MODE_REFLECT:
            if n <= 1:
                return Float32(0)
            var sz2 = Float32(2 * n)
            if x < -sz2:
                x = img_add(img_mul(sz2, img_trunc(img_div(-x, sz2))), x)
            if x < -lenf:
                return img_add(x, sz2)
            # scipy's -1e-15 guard against (-in - 1) == -1
            var y = Float32(1e-15) if x > Float32(-1e-15) else -x
            return img_sub(y, Float32(1))
        if mode == IMG_MODE_WRAP:
            if n <= 1:
                return Float32(0)
            var sz = Float32(n - 1)
            return img_add(x, img_mul(sz, img_add(img_trunc(img_div(-x, sz)), Float32(1))))
        if mode == IMG_MODE_GRID_WRAP:
            if n <= 1:
                return Float32(0)
            # final-nn: scipy's `in = fmod(in, len); if (in < 0) in += len` (ni_interpolation.c:75-83, scipy
            # 1.17 on disk). The old `in += len * ((int)((-1 - in) / len) + 1)` form left -len - 1 < in < -len
            # (e.g. -4.5 at len 4) negative. bits change ('grid-wrap' below -len only)
            x = img_sub(x, img_mul(lenf, img_trunc(img_div(x, lenf))))
            if x < Float32(0):
                x = img_add(x, lenf)
            return x
        if mode == IMG_MODE_NEAREST:
            return Float32(0)
        if mode == IMG_MODE_CONSTANT:
            return Float32(-1)
        return x
    if x > Float32(n - 1):
        if mode == IMG_MODE_MIRROR:
            if n <= 1:
                return Float32(0)
            var sz2 = Float32(2 * n - 2)
            x = img_sub(x, img_mul(sz2, img_trunc(img_div(x, sz2))))
            if x >= lenf:
                return img_sub(sz2, x)
            return x
        if mode == IMG_MODE_REFLECT:
            if n <= 1:
                return Float32(0)
            var sz2 = Float32(2 * n)
            x = img_sub(x, img_mul(sz2, img_trunc(img_div(x, sz2))))
            if x >= lenf:
                return img_sub(img_sub(sz2, x), Float32(1))
            return x
        if mode == IMG_MODE_WRAP:
            if n <= 1:
                return Float32(0)
            var sz = Float32(n - 1)
            return img_sub(x, img_mul(sz, img_trunc(img_div(x, sz))))
        if mode == IMG_MODE_GRID_WRAP:
            if n <= 1:
                return Float32(0)
            return img_sub(x, img_mul(lenf, img_trunc(img_div(x, lenf))))
        if mode == IMG_MODE_NEAREST:
            return Float32(n - 1)
        if mode == IMG_MODE_CONSTANT:
            return Float32(-1)
    return x


@always_inline
def img_fold_tap(i: Int, n: Int, mode: Int) -> Int:
    """The coefficient index a spline tap at integer position `i` reads (scipy maps a tap with the coordinate's
    own `map_coordinate`; 'constant' and 'wrap' taps fold whole-sample symmetric, as their mirror prefilter
    assumes). -1: the
    tap is outside the grid of a 'grid-constant' input and reads cval."""
    if i >= 0 and i < n:
        return i
    if n <= 1:
        return -1 if mode == IMG_MODE_GRID_CONSTANT else 0
    if mode == IMG_MODE_GRID_CONSTANT:
        return -1
    if mode == IMG_MODE_NEAREST:
        return 0 if i < 0 else n - 1
    if mode == IMG_MODE_REFLECT:
        var s2 = 2 * n
        var k = i
        if k < 0:
            if k < -s2:
                k = s2 * ((-k) // s2) + k
            if k < -n:
                return k + s2
            return -k - 1
        k -= s2 * (k // s2)
        if k >= n:
            return s2 - k - 1
        return k
    if mode == IMG_MODE_GRID_WRAP:
        if i < 0:
            return i + n * ((-1 - i) // n + 1)
        return i - n * (i // n)
    # mirror, and the taps of 'constant' and legacy 'wrap': scipy folds a spline tap with
    # `_get_spline_boundary_mode`, which maps NI_EXTEND_CONSTANT and NI_EXTEND_WRAP to NI_EXTEND_MIRROR
    # (ni_interpolation.c:246-253, :870-872). final-nn: 'wrap' taps were folded with the wrap period n - 1;
    # bits change ('wrap' with order >= 2 near the edges)
    var s2 = 2 * n - 2
    var k = i
    if k < 0:
        k = s2 * ((-k) // s2) + k
        if k <= 1 - n:
            return k + s2
        return -k
    k -= s2 * (k // s2)
    if k >= n:
        return s2 - k
    return k


@always_inline
def img_fold_filter(i: Int, n: Int, fmode: Int) -> Int:
    """NI_ExtendLine's sample at position `i` of a line of `n` (a correlate tap); -1 for 'constant' outside."""
    if i >= 0 and i < n:
        return i
    if fmode == IMG_FMODE_CONSTANT:
        return -1
    if fmode == IMG_FMODE_NEAREST:
        return 0 if i < 0 else n - 1
    if n <= 1:
        return 0
    if fmode == IMG_FMODE_WRAP:
        var m = i % n
        return m + n if m < 0 else m
    if fmode == IMG_FMODE_REFLECT:
        var p = 2 * n
        var m = i % p
        if m < 0:
            m += p
        return p - 1 - m if m >= n else m
    var p = 2 * n - 2
    var m = i % p
    if m < 0:
        m += p
    return p - m if m >= n else m


# ---------------------------------------------------------------------------------------------------- B-splines


@always_inline
def img_bspline(order: Int, t_in: Float32) -> Float32:
    """The centred B-spline of degree `order` (0..5) at offset t (scipy's `get_spline_interpolation_weights`
    evaluates the same pieces): beta_n(t), zero outside (-(n+1)/2, (n+1)/2)."""
    var t = t_in if t_in >= Float32(0) else -t_in
    if order == 0:
        return Float32(1) if t < Float32(0.5) else Float32(0)
    if order == 1:
        return img_sub(Float32(1), t) if t < Float32(1) else Float32(0)
    var t2 = img_mul(t, t)
    if order == 2:
        if t < Float32(0.5):
            return img_sub(Float32(0.75), t2)
        if t < Float32(1.5):
            var u = img_sub(Float32(1.5), t)
            return img_mul(Float32(0.5), img_mul(u, u))
        return Float32(0)
    if order == 3:
        if t < Float32(1):
            # 2/3 - t^2 + t^3 / 2
            return img_add(img_sub(Float32(2.0 / 3.0), t2), img_mul(Float32(0.5), img_mul(t2, t)))
        if t < Float32(2):
            var u = img_sub(Float32(2), t)
            return img_div(img_mul(img_mul(u, u), u), Float32(6))
        return Float32(0)
    if order == 4:
        if t < Float32(0.5):
            # 115/192 + t^2 (t^2 / 4 - 5/8)
            return img_add(Float32(115.0 / 192.0), img_mul(t2, img_sub(img_mul(t2, Float32(0.25)), Float32(0.625))))
        if t < Float32(1.5):
            # (55 + 20 t - 120 t^2 + 80 t^3 - 16 t^4) / 96, Horner in t
            var p = img_add(img_mul(Float32(-16), t), Float32(80))
            p = img_add(img_mul(p, t), Float32(-120))
            p = img_add(img_mul(p, t), Float32(20))
            p = img_add(img_mul(p, t), Float32(55))
            return img_div(p, Float32(96))
        if t < Float32(2.5):
            var u = img_sub(Float32(5), img_mul(Float32(2), t))
            var u2 = img_mul(u, u)
            return img_div(img_mul(u2, u2), Float32(384))
        return Float32(0)
    # order 5
    if t < Float32(1):
        # 11/20 - t^2/2 + t^4/4 - t^5/12, Horner in t^2 and t
        var p = img_add(img_mul(Float32(-1.0 / 12.0), t), Float32(0.25))
        p = img_mul(p, t2)
        p = img_add(p, Float32(-0.5))
        p = img_mul(p, t2)
        return img_add(p, Float32(0.55))
    if t < Float32(2):
        # 17/40 + 5t/8 - 7t^2/4 + 5t^3/4 - 3t^4/8 + t^5/24, Horner in t
        var p = img_add(img_mul(Float32(1.0 / 24.0), t), Float32(-0.375))
        p = img_add(img_mul(p, t), Float32(1.25))
        p = img_add(img_mul(p, t), Float32(-1.75))
        p = img_add(img_mul(p, t), Float32(0.625))
        return img_add(img_mul(p, t), Float32(0.425))
    if t < Float32(3):
        var u = img_sub(Float32(3), t)
        var u2 = img_mul(u, u)
        return img_div(img_mul(img_mul(u2, u2), u), Float32(120))
    return Float32(0)


@always_inline
def img_spline_start(c: Float32, order: Int) -> Int:
    """The first tap of an order-`order` spline at coordinate c: floor(c) - order // 2 for an odd order,
    floor(c + 0.5) - order // 2 for an even one (scipy)."""
    if order % 2 == 1:
        return img_floor(c) - order // 2
    return img_floor(img_add(c, Float32(0.5))) - order // 2


# The prefilter's poles (ni_splines.c `get_filter_poles`), as float32 literals of the float64 values.
comptime IMG_POLE_2 = Float32(-0.171572875253809902396622551580603843)
comptime IMG_POLE_3 = Float32(-0.267949192431122706472553658494127633)
comptime IMG_POLE_4A = Float32(-0.361341225900220177092212841325675255)
comptime IMG_POLE_4B = Float32(-0.013725429297339121360331226939128204)
comptime IMG_POLE_5A = Float32(-0.430575347099973791851434783493520110)
comptime IMG_POLE_5B = Float32(-0.043096288203264653822712376822550182)


@always_inline
def img_pole_count(order: Int) -> Int:
    if order < 2:
        return 0
    if order < 4:
        return 1
    return 2


@always_inline
def img_pole(order: Int, k: Int) -> Float32:
    if order == 2:
        return IMG_POLE_2
    if order == 3:
        return IMG_POLE_3
    if order == 4:
        return IMG_POLE_4A if k == 0 else IMG_POLE_4B
    return IMG_POLE_5A if k == 0 else IMG_POLE_5B


@always_inline
def _ld(p: ImgF32Ptr, base: Int, stride: Int, i: Int) -> Float32:
    return p[unsafe_offset=base + i * stride]


@always_inline
def _st(p: ImgF32Ptr, base: Int, stride: Int, i: Int, v: Float32):
    p[unsafe_offset=base + i * stride] = v


@always_inline
def img_prefilter_line(c: ImgF32Ptr, base: Int, stride: Int, n: Int, order: Int, mode: Int):
    """scipy `apply_filter` on one line of `n` coefficients at c[base + i * stride], in place: the gain, then per
    pole the causal initialisation, the forward recursion, the anticausal initialisation and the backward
    recursion. The initialisation follows the mode as scipy maps it: 'constant', 'grid-constant', 'mirror' and
    'wrap' the whole-sample mirror; 'grid-wrap' the periodic one; 'nearest' and 'reflect' the half-sample one.
    A line of one sample is left as it is (scipy's `len > 1` guard). Serial along the line by nature (a recursive
    filter); the callers run every line at once."""
    if n <= 1 or order < 2:
        return
    var np = img_pole_count(order)
    var gain = Float32(1)
    for k in range(np):  # small-loop(one or two poles)
        var z = img_pole(order, k)
        gain = img_mul(gain, img_mul(img_sub(Float32(1), z), img_sub(Float32(1), img_div(Float32(1), z))))
    for i in range(n):  # native data loop (one line of one prefilter launch thread or host task)
        _st(c, base, stride, i, img_mul(_ld(c, base, stride, i), gain))
    for k in range(np):  # small-loop(one or two poles)
        var z = img_pole(order, k)
        # ---- causal initialisation
        if mode == IMG_MODE_GRID_WRAP:
            var zi = z
            var c0 = _ld(c, base, stride, 0)
            for i in range(1, n):  # native data loop (the periodic initial sum of one line)
                c0 = img_add(c0, img_mul(zi, _ld(c, base, stride, n - i)))
                zi = img_mul(zi, z)
            _st(c, base, stride, 0, img_div(c0, img_sub(Float32(1), zi)))
        elif mode == IMG_MODE_NEAREST or mode == IMG_MODE_REFLECT:
            var zn = Float32(1)
            for _ in range(n):  # native data loop (z^n of one line, one multiply per sample)
                zn = img_mul(zn, z)
            var c00 = _ld(c, base, stride, 0)
            var c0 = img_add(c00, img_mul(zn, _ld(c, base, stride, n - 1)))
            var zi = z
            for i in range(1, n):  # native data loop (the half-sample initial sum of one line)
                c0 = img_add(c0, img_mul(zi, img_add(_ld(c, base, stride, i), img_mul(zn, _ld(c, base, stride, n - 1 - i)))))
                zi = img_mul(zi, z)
            c0 = img_mul(c0, img_div(z, img_sub(Float32(1), img_mul(zn, zn))))
            _st(c, base, stride, 0, img_add(c0, c00))
        else:
            var zn1 = Float32(1)
            for _ in range(n - 1):  # native data loop (z^(n-1) of one line)
                zn1 = img_mul(zn1, z)
            var c0 = img_add(_ld(c, base, stride, 0), img_mul(zn1, _ld(c, base, stride, n - 1)))
            var zi = z
            for i in range(1, n - 1):  # native data loop (the whole-sample initial sum of one line)
                c0 = img_add(c0, img_mul(zi, img_add(_ld(c, base, stride, i), img_mul(zn1, _ld(c, base, stride, n - 1 - i)))))
                zi = img_mul(zi, z)
            _st(c, base, stride, 0, img_div(c0, img_sub(Float32(1), img_mul(zn1, zn1))))
        # ---- forward recursion
        var prev = _ld(c, base, stride, 0)
        for i in range(1, n):  # native data loop (the causal recursion of one line)
            prev = img_add(_ld(c, base, stride, i), img_mul(z, prev))
            _st(c, base, stride, i, prev)
        # ---- anticausal initialisation
        if mode == IMG_MODE_GRID_WRAP:
            var zi = z
            var cl = _ld(c, base, stride, n - 1)
            for i in range(n - 1):  # native data loop (the periodic anticausal sum of one line)
                cl = img_add(cl, img_mul(zi, _ld(c, base, stride, i)))
                zi = img_mul(zi, z)
            _st(c, base, stride, n - 1, img_mul(cl, img_div(z, img_sub(zi, Float32(1)))))
        elif mode == IMG_MODE_NEAREST or mode == IMG_MODE_REFLECT:
            _st(c, base, stride, n - 1, img_mul(_ld(c, base, stride, n - 1), img_div(z, img_sub(z, Float32(1)))))
        else:
            var num = img_add(img_mul(z, _ld(c, base, stride, n - 2)), _ld(c, base, stride, n - 1))
            _st(c, base, stride, n - 1, img_div(img_mul(num, z), img_sub(img_mul(z, z), Float32(1))))
        # ---- backward recursion
        var nxt = _ld(c, base, stride, n - 1)
        var i = n - 2
        while i >= 0:  # native data loop (the anticausal recursion of one line)
            nxt = img_mul(z, img_sub(nxt, _ld(c, base, stride, i)))
            _st(c, base, stride, i, nxt)
            i -= 1


# ---------------------------------------------------------------------------------------------------- plan reads


@always_inline
def img_line_base(line: Int, axis: Int, rank: Int, dims: ImgI32Ptr, dims_at: Int) -> Int:
    """The flat offset of line `line` along `axis` of a C-ordered array of `rank` lengths dims[dims_at ...]: the
    line index enumerates the other axes in C order."""
    var base = 0
    var rest = line
    var stride = 1
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(dims[unsafe_offset=dims_at + a])
        if a != axis:
            var q = rest % d
            rest = rest // d
            base += q * stride
        stride *= d
        a -= 1
    return base


@always_inline
def img_axis_stride(axis: Int, rank: Int, dims: ImgI32Ptr, dims_at: Int) -> Int:
    var s = 1
    var a = rank - 1
    while a > axis:  # small-loop(rank <= IMG_MAX_RANK)
        s *= Int(dims[unsafe_offset=dims_at + a])
        a -= 1
    return s


@always_inline
def img_coord(rule: Int, o: Int, scale: Float32, coords: ImgF32Ptr, axis: Int, n_out: Int, t: Int) -> Float32:
    if rule == IMG_RULE_GRID:
        return img_sub(img_mul(img_add(Float32(o), Float32(0.5)), scale), Float32(0.5))
    if rule == IMG_RULE_ALIGNED:
        return img_mul(Float32(o), scale)
    return coords[unsafe_offset=axis * n_out + t]


# ---------------------------------------------------------------------------------------------------- gather


#: The words of one axis of a moved gather (`img_moved_coord`).
comptime IMG_MOVE_WORDS = 4


@always_inline
def img_moved_coord(moves: ImgF32Ptr, axis: Int, oi: Array[Int, IMG_MAX_RANK]) -> Float32:
    """The coordinate of a shift or a rotation in a plane: own o_axis + other o_partner + offset, the words
    [own, other, offset, partner] at moves[IMG_MOVE_WORDS axis] (lane w753)."""
    var at = IMG_MOVE_WORDS * axis
    var along = img_mul(moves[unsafe_offset=at], Float32(oi[axis]))
    var across = img_mul(moves[unsafe_offset=at + 1], Float32(oi[Int(moves[unsafe_offset=at + 3])]))
    return img_add(img_add(along, across), moves[unsafe_offset=at + 2])


@always_inline
def img_gather_point[MOVED: Bool = False](src: ImgF32Ptr, coords: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, t: Int,
                                          n_out: Int) -> Float32:
    """Output element `t` of a spline gather (scipy `zoom_shift` / `geometric_transform`): per resampled axis the
    coordinate (the plan's rule), the boundary map, the spline's first tap and weights; then the tensor product of
    the taps in C order (the last axis fastest), each term the coefficient times the axes' weights in axis order,
    summed from the first term. An identity axis reads the output's own index with one tap of weight 1 (exact).
    'constant' writes cval where any resampled axis' coordinate falls outside [0, n - 1]; a non-finite coordinate
    writes the one NaN word. MOVED (a shift or a rotation, lane w753): the coordinates are `img_moved_coord`'s, its words
    at `coords`."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var mode = Int(pi[unsafe_offset=IW_MODE])
    var rule = Int(pi[unsafe_offset=IW_RULE])
    var npad = Int(pi[unsafe_offset=IW_NPAD])
    var cval = pf[unsafe_offset=FW_CVAL]
    var start = Array[Int, IMG_MAX_RANK](fill=0)
    var taps = Array[Int, IMG_MAX_RANK](fill=1)
    var cpos = Array[Float32, IMG_MAX_RANK](fill=Float32(0))
    # the output's index on each axis (C order)
    var oi = Array[Int, IMG_MAX_RANK](fill=0)
    var rest = t
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(pi[unsafe_offset=IW_OUT + a])
        oi[a] = rest % d
        rest = rest // d
        a -= 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        var n = Int(pi[unsafe_offset=IW_IN + ax])
        if Int(pi[unsafe_offset=IW_ACT + ax]) == 0:
            start[ax] = oi[ax] + (npad if Int(pi[unsafe_offset=IW_CDIM + ax]) != n else 0)
            taps[ax] = 1
            continue
        var order = Int(pi[unsafe_offset=IW_ORD + ax])
        var c: Float32
        comptime if MOVED:
            c = img_moved_coord(coords, ax, oi)
        else:
            c = img_coord(rule, oi[ax], pf[unsafe_offset=FW_SCALE + ax], coords, ax, n_out, t)
        if not img_finite(c):
            return img_nan()
        var cdim = Int(pi[unsafe_offset=IW_CDIM + ax])
        var m: Float32
        if mode == IMG_MODE_NEAREST or mode == IMG_MODE_GRID_CONSTANT:
            # final-nn: scipy does not map a 'nearest' / 'grid-constant' coordinate; it bounds it to
            # [-order - 1, len + order + 1] of the (pre-padded) input and the taps fold instead
            # (ni_interpolation.c:823-838). The coordinate was clamped to [0, n - 1] for 'nearest', which put
            # the spline weights at the edge sample for every coordinate outside it (order >= 2 differed).
            # bits change ('nearest' outside [0, n - 1])
            m = c
            if cdim != n:
                m = img_add(m, Float32(npad))
            var lo = Float32(-order - 1)
            var hi = Float32(cdim + order + 1)
            if m < lo:
                m = lo
            if m > hi:
                m = hi
        else:
            m = img_map_coordinate(c, n, mode)
            if mode == IMG_MODE_CONSTANT and m <= Float32(-1):
                return cval
            if cdim != n:
                m = img_add(m, Float32(npad))
        cpos[ax] = m
        start[ax] = img_spline_start(m, order)
        taps[ax] = order + 1
    var total = 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        total *= taps[ax]
    var acc = Float32(0)
    var digit = Array[Int, IMG_MAX_RANK](fill=0)
    for k in range(total):  # small-loop(at most 6^rank taps of one output element)
        # the tap's digits, the last axis fastest
        var r = k
        var ax2 = rank - 1
        while ax2 >= 0:  # small-loop(rank <= IMG_MAX_RANK)
            digit[ax2] = r % taps[ax2]
            r = r // taps[ax2]
            ax2 -= 1
        var off = 0
        var stride = 1
        var outside = False
        var aw = rank - 1
        while aw >= 0:  # small-loop(rank <= IMG_MAX_RANK)
            var cd = Int(pi[unsafe_offset=IW_CDIM + aw])
            var pos = start[aw] + digit[aw]
            if Int(pi[unsafe_offset=IW_ACT + aw]) != 0:
                pos = img_fold_tap(pos, cd, mode)
                if pos < 0:
                    outside = True
            off += pos * stride
            stride *= cd
            aw -= 1
        var term = cval if outside else src[unsafe_offset=off]
        for ax3 in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            # an identity axis and an order-0 axis have one tap of weight 1: no product (the word is exact)
            if taps[ax3] > 1:
                var w = img_bspline(Int(pi[unsafe_offset=IW_ORD + ax3]), img_sub(cpos[ax3], Float32(start[ax3] + digit[ax3])))
                term = img_mul(term, w)
        acc = term if k == 0 else img_add(acc, term)
    return acc


@always_inline
def img_vote_point(src: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, t: Int) -> Float32:
    """Output element `t` of a label resample of order 1 (nnU-Net's `resize_segmentation` and its out-of-plane
    one-hot form): every label among the 2^k linear taps collects its taps' weights (taps in C order, each weight
    the axes' weights in axis order); the result is the LARGEST label whose collected weight passes the threshold
    (>= 0.5 for rule 0, the in-plane `reshaped_multihot >= 0.5`; > 0.5 for rule 1, the out-of-plane
    `round(...) > 0.5`, NumPy rounding 0.5 to 0), else 0 (nnU-Net's zero-filled result). Mode 'nearest' (skimage
    'edge'), the grid coordinate rule."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var rule_thr = Int(pi[unsafe_offset=IW_PIL])
    var start = Array[Int, IMG_MAX_RANK](fill=0)
    var taps = Array[Int, IMG_MAX_RANK](fill=1)
    var cpos = Array[Float32, IMG_MAX_RANK](fill=Float32(0))
    var oi = Array[Int, IMG_MAX_RANK](fill=0)
    var rest = t
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(pi[unsafe_offset=IW_OUT + a])
        oi[a] = rest % d
        rest = rest // d
        a -= 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if Int(pi[unsafe_offset=IW_ACT + ax]) == 0:
            start[ax] = oi[ax]
            continue
        var n = Int(pi[unsafe_offset=IW_IN + ax])
        var c = img_coord(IMG_RULE_GRID, oi[ax], pf[unsafe_offset=FW_SCALE + ax], pf, ax, 1, 0)
        var m = img_map_coordinate(c, n, IMG_MODE_NEAREST)
        cpos[ax] = m
        start[ax] = img_floor(m)
        taps[ax] = 2
    var total = 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        total *= taps[ax]
    var labels = Array[Float32, 32](fill=Float32(0))
    var sums = Array[Float32, 32](fill=Float32(0))
    var nl = 0
    var digit = Array[Int, IMG_MAX_RANK](fill=0)
    for k in range(total):  # small-loop(at most 2^rank taps of one output element)
        var r = k
        var ax2 = rank - 1
        while ax2 >= 0:  # small-loop(rank <= IMG_MAX_RANK)
            digit[ax2] = r % taps[ax2]
            r = r // taps[ax2]
            ax2 -= 1
        var off = 0
        var stride = 1
        var aw = rank - 1
        while aw >= 0:  # small-loop(rank <= IMG_MAX_RANK)
            var n = Int(pi[unsafe_offset=IW_IN + aw])
            var pos = start[aw] + digit[aw]
            if Int(pi[unsafe_offset=IW_ACT + aw]) != 0:
                pos = img_fold_tap(pos, n, IMG_MODE_NEAREST)
            off += pos * stride
            stride *= n
            aw -= 1
        var w = Float32(1)
        for ax3 in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
            if taps[ax3] > 1:
                w = img_mul(w, img_bspline(1, img_sub(cpos[ax3], Float32(start[ax3] + digit[ax3]))))
        var lab = src[unsafe_offset=off]
        var found = -1
        for j in range(nl):  # small-loop(the distinct labels among at most 32 taps)
            if labels[j] == lab:
                found = j
        if found < 0:
            labels[nl] = lab
            sums[nl] = w
            nl += 1
        else:
            sums[found] = img_add(sums[found], w)
    var best = Float32(0)
    var have = False
    for j in range(nl):  # small-loop(the distinct labels among at most 32 taps)
        var passes = sums[j] > Float32(0.5) if rule_thr == 1 else sums[j] >= Float32(0.5)
        if passes and (not have or labels[j] > best):
            best = labels[j]
            have = True
    return best


# ---------------------------------------------------------------------------------------------------- label splines
# The label resample at spline orders 2..5 (lane ref-gaps-2, 2026-11-29), nnU-Net v2's own rule
# (nnunetv2/preprocessing/resampling/default_resampling.py:130-192 with batchgenerators `resize_segmentation`): each
# label's one-hot mask is resampled with the spline of that order (skimage resize, mode 'edge', the prefilter, no
# anti-aliasing), and the output starts at 0 and takes, label by label in ascending order, the label wherever its
# resampled mask is >= 0.5 (`reshaped[reshaped_multihot >= 0.5] = c`): the LARGEST passing label wins, 0 where none
# passes. The out-of-plane stage of the separate-z form (default_resampling.py:183-187) tests
# `np.round(map_coordinates(mask, order=order_z, mode='nearest')) > 0.5`, which is `> 0.5` (NumPy rounds 0.5 to 0).
# The labels are the integers between the smallest and the largest label word (a label absent from the data has an
# all-zero mask, whose spline is exactly 0 and never passes, so it changes nothing): a stack of K one-hot masks is
# one array (label index slowest), resampled by the image gather, then picked.

@always_inline
def img_reduce_point(src: ImgF32Ptr, pi: ImgI32Ptr, t: Int) -> Float32:
    """Output element `t` of Pillow's `Image.reduce(factor, box)` (the first step of `resize(reducing_gap=...)`,
    PIL/Image.py:2422-2438), on every axis: the block [start + o f, min(start + (o + 1) f, stop)) of each axis
    (the plan words IW_CDIM: start, IW_ACT: stop, IW_ORD: factor; IW_IN the input's lengths, IW_OUT the reduced
    ones), its elements summed in C order from the first, times 1 / (the block's element count): Pillow's last
    partial block is averaged over the samples it holds. Pillow sums an 'F' block into a double; this sum is float32
    (a tolerance, never bits, against Pillow)."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var lo = Array[Int, IMG_MAX_RANK](fill=0)
    var span = Array[Int, IMG_MAX_RANK](fill=1)
    var rest = t
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(pi[unsafe_offset=IW_OUT + a])
        var o = rest % d
        rest = rest // d
        var fac = Int(pi[unsafe_offset=IW_ORD + a])
        var start = Int(pi[unsafe_offset=IW_CDIM + a]) + o * fac
        var stop = min(start + fac, Int(pi[unsafe_offset=IW_ACT + a]))
        lo[a] = start
        span[a] = stop - start
        a -= 1
    var count = 1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        count *= span[ax]
    var acc = Float32(0)
    for k in range(count):  # small-loop(the block's samples: the product of the reduce factors)
        var r = k
        var off = 0
        var stride = 1
        var aw = rank - 1
        while aw >= 0:  # small-loop(rank <= IMG_MAX_RANK)
            var digit = r % span[aw]
            r = r // span[aw]
            off += (lo[aw] + digit) * stride
            stride *= Int(pi[unsafe_offset=IW_IN + aw])
            aw -= 1
        acc = src[unsafe_offset=off] if k == 0 else img_add(acc, src[unsafe_offset=off])
    return img_mul(acc, img_div(Float32(1), Float32(count)))


#: The largest label magnitude the label splines take: labels are compared as float32 words, exact below 2^24.
comptime IMG_LABEL_MAX_ABS = Float32(16777216.0)


@always_inline
def img_label_ok(v: Float32) -> Bool:
    """Whether `v` is a label word the label splines take: a finite integer of magnitude below 2^24 (the bound is
    tested first, so the integer conversion never overflows)."""
    if not img_finite(v):
        return False
    if not (v > -IMG_LABEL_MAX_ABS and v < IMG_LABEL_MAX_ABS):
        return False
    return Float32(Int(v)) == v


@always_inline
def img_onehot_value(src: ImgF32Ptr, t: Int, n_in: Int, first_label: Float32) -> Float32:
    """Element `t` of the one-hot stack of K masks over an `n_in`-element label array (mask j slowest): 1 where the
    label word is first_label + j, else 0 (exact: integers below 2^24)."""
    var j = t // n_in
    var i = t - j * n_in
    return Float32(1) if src[unsafe_offset=i] == first_label + Float32(j) else Float32(0)


@always_inline
def img_label_pick(stack: ImgF32Ptr, prev: Float32, t: Int, n_out: Int, k: Int, first_label: Float32,
                   rule: Int) -> Float32:
    """Output element `t` after one chunk of K resampled masks (mask j at stack[j n_out + t]): `prev` (0 before the
    first chunk) replaced by first_label + j for every j, ascending, whose value passes the threshold (>= 0.5 for
    rule 0, > 0.5 for rule 1): the largest passing label of the chunk, chunks in ascending label order."""
    var best = prev
    for j in range(k):  # small-loop(the chunk's labels)
        var v = stack[unsafe_offset=j * n_out + t]
        var passes = v > Float32(0.5) if rule == 1 else v >= Float32(0.5)
        if passes:
            best = first_label + Float32(j)
    return best


@always_inline
def img_pad_value(src: ImgF32Ptr, pi: ImgI32Ptr, pf: ImgF32Ptr, t: Int) -> Float32:
    """Coefficient element `t` of a padded copy of the input (scipy `_prepad_for_spline_filter`): an active axis
    whose coefficient length exceeds its input length is padded by npad on both sides, 'nearest' with the edge
    sample, 'grid-constant' with cval."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var npad = Int(pi[unsafe_offset=IW_NPAD])
    var mode = Int(pi[unsafe_offset=IW_MODE])
    var rest = t
    var off = 0
    var stride = 1
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var cd = Int(pi[unsafe_offset=IW_CDIM + a])
        var n = Int(pi[unsafe_offset=IW_IN + a])
        var q = rest % cd
        rest = rest // cd
        if cd != n:
            q -= npad
            if q < 0 or q >= n:
                if mode == IMG_MODE_GRID_CONSTANT:
                    return pf[unsafe_offset=FW_CVAL]
                q = 0 if q < 0 else n - 1
        off += q * stride
        stride *= n
        a -= 1
    return src[unsafe_offset=off]


# ---------------------------------------------------------------------------------------------------- correlate


@always_inline
def img_correlate_point(src: ImgF32Ptr, w: ImgF32Ptr, radius: Int, axis: Int, pi: ImgI32Ptr, fmode: Int,
                        cval: Float32, t: Int) -> Float32:
    """Element `t` of a symmetric 1-D correlation along `axis` (scipy `correlate1d`'s symmetric branch, the
    Gaussian of skimage's anti-aliasing): w[radius] * x[i], then for j = radius .. 1 the pair
    (x[i - j] + x[i + j]) * w[radius - j], in that order. Taps outside the line follow NI_ExtendLine."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var n = Int(pi[unsafe_offset=IW_IN + axis])
    var stride = img_axis_stride(axis, rank, pi, IW_IN)
    var i = (t // stride) % n
    var base = t - i * stride
    return img_pair_fold[False](src, base, stride, n, i, img_mul(src[unsafe_offset=t], w[unsafe_offset=radius]), w, radius, fmode, cval)


@always_inline
def img_pair_fold[ODD: Bool](src: ImgF32Ptr, base: Int, stride: Int, n: Int, i: Int, centre: Float32, w: ImgF32Ptr,
                             radius: Int, fmode: Int, cval: Float32) -> Float32:
    """scipy `correlate1d`'s paired sum about position `i` of the line src[base + j * stride], j in [0, n): `centre` (the
    centre tap's product), then for j = radius .. 1 the pair (x[i - j] + x[i + j]) * w[radius - j], in that order; ODD:
    the weights are antisymmetric and the pair is x[i - j] - x[i + j]. (lane w753: moved out of `img_correlate_point`,
    which image/ndi_body.mojo's line filters share it with.)"""
    var acc = centre
    var j = radius
    while j >= 1:  # small-loop(the filter radius: the taps of one output element)
        var lo = img_fold_filter(i - j, n, fmode)
        var hi = img_fold_filter(i + j, n, fmode)
        var vlo = cval if lo < 0 else src[unsafe_offset=base + lo * stride]
        var vhi = cval if hi < 0 else src[unsafe_offset=base + hi * stride]
        comptime if ODD:
            acc = img_add(acc, img_mul(img_sub(vlo, vhi), w[unsafe_offset=radius - j]))
        else:
            acc = img_add(acc, img_mul(img_add(vlo, vhi), w[unsafe_offset=radius - j]))
        j -= 1
    return acc


# ---------------------------------------------------------------------------------------------------- Pillow


@always_inline
def img_pil_support(kind: Int) -> Float32:
    if kind == IMG_PIL_BOX:
        return Float32(0.5)
    if kind == IMG_PIL_BILINEAR or kind == IMG_PIL_HAMMING:
        return Float32(1)
    if kind == IMG_PIL_BICUBIC:
        return Float32(2)
    return Float32(3)


comptime _IMG_PI = Float32(3.14159265358979323846)


@always_inline
def _img_sinc(x: Float32) -> Float32:
    if x == Float32(0):
        return Float32(1)
    var y = img_mul(x, _IMG_PI)
    return img_div(portable_sinf(y), y)


@always_inline
def img_pil_filter(kind: Int, x_in: Float32) -> Float32:
    """Pillow's filter functions (Resample.c), in float32."""
    if kind == IMG_PIL_BOX:
        return Float32(1) if (x_in > Float32(-0.5) and x_in <= Float32(0.5)) else Float32(0)
    var x = x_in if x_in >= Float32(0) else -x_in
    if kind == IMG_PIL_BILINEAR:
        return img_sub(Float32(1), x) if x < Float32(1) else Float32(0)
    if kind == IMG_PIL_HAMMING:
        if x == Float32(0):
            return Float32(1)
        if x >= Float32(1):
            return Float32(0)
        var y = img_mul(x, _IMG_PI)
        return img_mul(img_div(portable_sinf(y), y), img_add(Float32(0.54), img_mul(Float32(0.46), portable_cosf(y))))
    if kind == IMG_PIL_BICUBIC:
        # a = -0.5: ((a + 2) x - (a + 3)) x^2 + 1 inside 1, (((x - 5) x + 8) x - 4) a inside 2
        if x < Float32(1):
            var p = img_sub(img_mul(Float32(1.5), x), Float32(2.5))
            return img_add(img_mul(img_mul(p, x), x), Float32(1))
        if x < Float32(2):
            var p = img_add(img_mul(img_sub(x, Float32(5)), x), Float32(8))
            p = img_sub(img_mul(p, x), Float32(4))
            return img_mul(p, Float32(-0.5))
        return Float32(0)
    # lanczos (a = 3)
    if x_in >= Float32(-3) and x_in < Float32(3):
        return img_mul(_img_sinc(x_in), _img_sinc(img_div(x_in, Float32(3))))
    return Float32(0)


@always_inline
def img_pil_coeffs(o: Int, in_size: Int, in0: Float32, scale: Float32, kind: Int, ksize: Int,
                   bounds: ImgI32Ptr, kk: ImgF32Ptr):
    """Pillow `precompute_coeffs` for output index `o` of one axis: bounds[2 o] = xmin, bounds[2 o + 1] = the tap
    count, kk[o * ksize + x] the normalised weights (zero past the count). center = in0 + (o + 0.5) scale;
    filterscale = max(scale, 1); support = filter support * filterscale; xmin = (int)(center - support + 0.5)
    clamped to 0, xmax = (int)(center + support + 0.5) clamped to in_size; weight x = filter((x + xmin - center
    + 0.5) / filterscale), divided by their sum when it is not zero. NEAREST is Pillow's affine rule: one tap at
    (int)(in0 + (o + 0.5) scale), weight 1."""
    var center = img_add(in0, img_mul(img_add(Float32(o), Float32(0.5)), scale))
    if kind == IMG_PIL_NEAREST:
        var idx = Int(center) if center >= Float32(0) else -1
        if idx < 0:
            idx = 0
        if idx > in_size - 1:
            idx = in_size - 1
        bounds[unsafe_offset=2 * o] = Int32(idx)
        bounds[unsafe_offset=2 * o + 1] = Int32(1)
        kk[unsafe_offset=o * ksize] = Float32(1)
        for x in range(1, ksize):  # small-loop(the tap bound of one output index)
            kk[unsafe_offset=o * ksize + x] = Float32(0)
        return
    var filterscale = scale if scale >= Float32(1) else Float32(1)
    var support = img_mul(img_pil_support(kind), filterscale)
    var ss = img_div(Float32(1), filterscale)
    var xmin = Int(img_add(img_sub(center, support), Float32(0.5)))
    if xmin < 0:
        xmin = 0
    var xmax = Int(img_add(img_add(center, support), Float32(0.5)))
    if xmax > in_size:
        xmax = in_size
    var count = xmax - xmin
    if count > ksize:
        count = ksize
    if count < 0:
        count = 0
    var ww = Float32(0)
    for x in range(count):  # small-loop(the taps of one output index)
        var arg = img_mul(img_add(img_sub(Float32(x + xmin), center), Float32(0.5)), ss)
        var w = img_pil_filter(kind, arg)
        kk[unsafe_offset=o * ksize + x] = w
        ww = img_add(ww, w)
    for x in range(count):  # small-loop(the taps of one output index)
        if ww != Float32(0):
            kk[unsafe_offset=o * ksize + x] = img_div(kk[unsafe_offset=o * ksize + x], ww)
    for x in range(count, ksize):  # small-loop(the tap bound of one output index)
        kk[unsafe_offset=o * ksize + x] = Float32(0)
    bounds[unsafe_offset=2 * o] = Int32(xmin)
    bounds[unsafe_offset=2 * o + 1] = Int32(count)


@always_inline
def img_pass_inner(axis: Int, pi: ImgI32Ptr) -> Int:
    """The stride of `axis` in a separable pass's arrays. Passes run from the last axis to the first (Pillow's
    horizontal pass, then its vertical one), so every axis after `axis` already has its output length and every
    axis before it still has its input length."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var s = 1
    var a = rank - 1
    while a > axis:  # small-loop(rank <= IMG_MAX_RANK)
        s *= Int(pi[unsafe_offset=IW_OUT + a])
        a -= 1
    return s


@always_inline
def img_pass_count(axis: Int, pi: ImgI32Ptr) -> Int:
    """The element count of the array a pass along `axis` writes (`img_pass_inner`'s lengths, the output length
    on `axis`)."""
    var rank = Int(pi[IW_RANK])
    var n = 1
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        n *= Int(pi[IW_OUT + a]) if a >= axis else Int(pi[IW_IN + a])
    return n


@always_inline
def img_pass_point(src: ImgF32Ptr, bounds: ImgI32Ptr, kk: ImgF32Ptr, ksize: Int, axis: Int, pi: ImgI32Ptr,
                   kind: Int, t: Int) -> Float32:
    """Element `t` of one Pillow pass along `axis` (lengths: `img_pass_inner`). Pillow's 'F' accumulation:
    ss = 0, then ss += x * k in tap order. NEAREST copies its one sample's bits."""
    var n_out = Int(pi[unsafe_offset=IW_OUT + axis])
    var s_out = img_pass_inner(axis, pi)
    var o = (t // s_out) % n_out
    var outer = t // (s_out * n_out)
    var inner = t - (outer * n_out + o) * s_out
    var n_in = Int(pi[unsafe_offset=IW_IN + axis])
    var base = outer * n_in * s_out + inner
    var xmin = Int(bounds[unsafe_offset=2 * o])
    var count = Int(bounds[unsafe_offset=2 * o + 1])
    if kind == IMG_PIL_NEAREST:
        return src[unsafe_offset=base + xmin * s_out]
    var ss = Float32(0)
    for x in range(count):  # small-loop(the taps of one output element)
        ss = img_add(ss, img_mul(src[unsafe_offset=base + (xmin + x) * s_out], kk[unsafe_offset=o * ksize + x]))
    return ss


@always_inline
def img_area_point(src: ImgF32Ptr, axis: Int, pi: ImgI32Ptr, t: Int) -> Float32:
    """Element `t` of one area (adaptive average) pass along `axis` (lengths: `img_pass_inner`): the mean of
    input samples [floor(o n / m), ceil((o + 1) n / m)), summed from the first, divided by the count."""
    var m = Int(pi[unsafe_offset=IW_OUT + axis])
    var s_out = img_pass_inner(axis, pi)
    var o = (t // s_out) % m
    var outer = t // (s_out * m)
    var inner = t - (outer * m + o) * s_out
    var n = Int(pi[unsafe_offset=IW_IN + axis])
    var base = outer * n * s_out + inner
    var lo = (o * n) // m
    var hi = ((o + 1) * n + m - 1) // m
    var acc = src[unsafe_offset=base + lo * s_out]
    for i in range(lo + 1, hi):  # small-loop(the window of one output element)
        acc = img_add(acc, src[unsafe_offset=base + i * s_out])
    if hi - lo == 1:
        return acc
    return img_div(acc, Float32(hi - lo))


# ---------------------------------------------------------------------------------------------------- clip groups
# skimage clips the output of one `resize` call to that call's input range. nnU-Net resizes each channel (and, in
# its separate-z form, each slice) with its own call, so its clip range is per group: the axes of `mask` (bit a)
# index the groups, the other axes run inside a group. mask 0 is one group, the whole array.


@always_inline
def img_group_count(mask: Int, pi: ImgI32Ptr, dims_at: Int) -> Int:
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var g = 1
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if (mask >> a) & 1 == 1:
            g *= Int(pi[unsafe_offset=dims_at + a])
    return g


@always_inline
def img_group_of(t: Int, mask: Int, pi: ImgI32Ptr, dims_at: Int) -> Int:
    """The group of flat element `t` of the C-ordered array with lengths pi[dims_at ...]: its indices on the
    group axes, in C order."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var rest = t
    var g = 0
    var gs = 1
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(pi[unsafe_offset=dims_at + a])
        var q = rest % d
        rest = rest // d
        if (mask >> a) & 1 == 1:
            g += q * gs
            gs *= d
        a -= 1
    return g


@always_inline
def img_group_flat(g: Int, j: Int, mask: Int, pi: ImgI32Ptr, dims_at: Int) -> Int:
    """The flat index of the j-th element (the non-group axes in C order) of group g."""
    var rank = Int(pi[unsafe_offset=IW_RANK])
    var rg = g
    var rj = j
    var off = 0
    var stride = 1
    var a = rank - 1
    while a >= 0:  # small-loop(rank <= IMG_MAX_RANK)
        var d = Int(pi[unsafe_offset=dims_at + a])
        var q: Int
        if (mask >> a) & 1 == 1:
            q = rg % d
            rg = rg // d
        else:
            q = rj % d
            rj = rj // d
        off += q * stride
        stride *= d
        a -= 1
    return off


# ---------------------------------------------------------------------------------------------------- clip


@always_inline
def img_total_less(a: Float32, b: Float32) -> Bool:
    """a < b with -0 below +0 (so a minimum or maximum is the same word in any grouping)."""
    if a < b:
        return True
    if a == b:
        return (bitcast[DType.uint32](a) & UInt32(0x80000000)) != UInt32(0) and (
            bitcast[DType.uint32](b) & UInt32(0x80000000)) == UInt32(0)
    return False


@always_inline
def img_min_step(m: Float32, v: Float32) -> Float32:
    """The running minimum, NaN skipped (NumPy's nanmin; skimage takes the NaN-safe bound): a NaN `m` means none
    seen yet."""
    if v != v:
        return m
    if m != m or img_total_less(v, m):
        return v
    return m


@always_inline
def img_max_step(m: Float32, v: Float32) -> Float32:
    if v != v:
        return m
    if m != m or img_total_less(m, v):
        return v
    return m


@always_inline
def img_clip_value(v: Float32, lo: Float32, hi: Float32) -> Float32:
    """np.clip(v, lo, hi): a NaN bound makes NaN (np.maximum / np.minimum propagate it), a NaN v stays NaN."""
    if lo != lo or hi != hi:
        return img_nan()
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def img_clip_bounds(lo: Float32, hi: Float32, olo: Float32, ohi: Float32, cval: Float32, preserve: Bool,
                    mut out_lo: Float32, mut out_hi: Float32):
    """skimage `_clip_warp_output`: the input's range, widened to cval when the mode is 'constant', cval lies
    outside the input's range and inside the output's."""
    out_lo = lo
    out_hi = hi
    if preserve and not (lo <= cval and cval <= hi) and (olo <= cval and cval <= ohi):
        if img_total_less(cval, lo):
            out_lo = cval
        if img_total_less(hi, cval):
            out_hi = cval
