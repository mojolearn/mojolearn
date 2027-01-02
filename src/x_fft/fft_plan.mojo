# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FFT family's plans (lane fft-1, 2026-11-29): the radix rule, the one twiddle rule, Bluestein's sizes and
chirp, and the typed program the door hands to RUN. Host code only (no GPU import); both bindings compile it.

THE TWIDDLE RULE (the same words on every vendor, because the table is made here, on the host, and uploaded):
W_n^t = exp(-2 pi i t / n) for 0 <= t < n is computed in float64 as follows and rounded once to float32, or for a float64
transform (x_fft/fft_body.mojo THE WORD W) taken as it is: the same operations in the same order on every host, so the same words.
  q = floor(4 t / n), r = 4 t - q n (0 <= r < n): the angle is (pi / 2) (q + r / n).
  If 2 r <= n the reduced angle is x = (r / n) (pi / 2) and (c, s) = (cos x, sin x); otherwise
  x = ((n - r) / n) (pi / 2) and (c, s) = (sin x, cos x). So 0 <= x <= pi / 4 always.
  cos x and sin x are their Taylor polynomials through x^18 and x^17 (truncation below 1e-19 on [0, pi/4]),
  evaluated by Horner in x^2 with the pinned float64 product (no fused multiply-add on any host).
  The quadrant rotates (c, s): q = 0 (c, s), 1 (-s, c), 2 (-c, -s), 3 (s, -c); the table holds (cos, -sin).
Integer arithmetic places the angle, so no float64 reduction error enters; each table word is within
0.5 ulp(float32) + 2e-16 of exp(-2 pi i t / n).

THE RADIX RULE. n = 4^a 2^b 3^c 5^d r with b <= 1 and r coprime to 30: the stages are a fours, then b twos, then c
threes, then d fives, in that order. When r = 1 that is the whole transform. When r > 1 the pass is Bluestein's
(chirp-z): m = the smallest power of two >= 2 n - 1, chirp_k = W_{2n}^{k^2 mod 2n} (its conjugate for the inverse
transform), a_k = x_k chirp_k zero-padded to m, b = conj(chirp) wrapped (b_k and b_{m-k}), y_k = chirp_k (1/m)
IDFT_m(DFT_m(a) DFT_m(b))_k. Every DFT_m is the Stockham sequence of the power of two m.

ERROR BOUND (stated, not a measurement). With u = 2^-24, a radix stage adds at most about 4 u relative error per
value (two roundings per product, one per sum, the twiddle's 0.5 u), so a length-n pass of S stages has relative
RMS error below about (4 S + 1) u: n = 1024 (five radix-4 stages) about 21 u ~ 1.3e-6. A Bluestein pass is three
such transforms of length m plus two chirp products: about (12 log4(m) + 8) u. The bound covers the transform;
`ortho` and the inverse scaling add one rounding (u). Every vendor and the host return the same words: the bound
is about the distance to the exact DFT, not between devices. A float64 transform has u = 2^-53 and a twiddle's error is about
3 u (the reduced angle's three roundings and the polynomial's), not 0.5 u: (7 S + 1) u in the place of (4 S + 1) u.
"""
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.d64_words import dw
from core.host_parallel import host_parallelize
from core.width_words import uneg
from x_fft.fft_body import Cx

# ---------------------------------------------------------------- the spec words (door -> RUN)
# A program crosses from the door (UNPACK, bindings side) to RUN as Int64 words at one address. The layout:
#   transform: [OP_TRANSFORM, in_addr, out_addr, in_real, out_real, pre_conj, post_conj, rank, npass,
#               dims[rank], then per pass FFT_PASS_WORDS words: axis, n, keep, inverse, herm, scale_bits]
#              with FFT_WORDS_F64 a float64 transform: both arrays hold float64 numbers, and scale_bits are a float64's
#   shift:     [OP_SHIFT, in_addr, out_addr, rank, dims[rank], shifts[rank]]
#   freq:      [OP_FREQ, 0, out_addr, n, count, positive, val_bits]  (fftfreq / rfftfreq; val = float32(1 / (n d)))
#              with FFT_IN_ON_DEVICE word 1 is the device address of d, one float32, and the run makes val there (lane w1327)
comptime FFT_OP_TRANSFORM = 1
comptime FFT_OP_SHIFT = 2
comptime FFT_OP_FREQ = 3
#   sht:       [OP_SHT_FORWARD or OP_SHT_INVERSE, in_addr, out_addr, table_addr, batch, nlat, nlon, lmax, mmax,
#               scale_bits, lease]  (x_fft/sht_plan.mojo; the table is the transform object's, mmax x lmax x nlat
#               float32; `lease` (lane fft-2) names its device-resident copy on the GPU column, 0 for none)
comptime FFT_OP_SHT_FORWARD = 4
comptime FFT_OP_SHT_INVERSE = 5
#   vsht:      the sht words with OP_VSHT_FORWARD or OP_VSHT_INVERSE (lane ref-gaps-2): `batch` counts vector fields
#              (two components each), the table is 2 x mmax x lmax x nlat (x_fft/sht_plan.mojo `vsht_table`). Read
#              into the sht program with `sht_vector` set, so RUN's dispatch is the scalar one's.
comptime FFT_OP_VSHT_FORWARD = 6
comptime FFT_OP_VSHT_INVERSE = 7
#: lane w701b: or-ed into a transform program's op word: out_addr is the caller's DEVICE array (fft's `out=` a CUDA /
#: ROCm tensor; x_fft/fn_entry.mojo writes it, on a GPU column only)
comptime FFT_OUT_ON_DEVICE = 256
#: lane w880: or-ed into any program's op word: in_addr is device memory too (an array lent where it lies: a Session's
#: function node, a CUDA / ROCm tensor); the program runs on the session's queue
comptime FFT_IN_ON_DEVICE = 512
#: lane w880: or-ed into a shift program's op word beside FFT_OUT_ON_DEVICE: what its words are when they are not
#: float32 (the shift moves any dtype's bits, and a float answer leaves with the one NaN word of its width): halves of
#: float64 values, or integers. FFT_WORDS_F64 or-ed into a transform program's op word (lane w1471): the transform is float64
comptime FFT_WORDS_F64 = 1024
comptime FFT_WORDS_INT = 2048
comptime FFT_SHT_WORDS = 11
comptime FFT_HEAD_WORDS = 9
comptime FFT_PASS_WORDS = 6
#: float32 1.0: a pass whose scale word is this one is not scaled at all.
comptime FFT_SCALE_ONE = 0x3F800000
#: and float64 1.0, of a float64 transform's pass.
comptime FFT_SCALE_ONE64 = 0x3FF0000000000000
#: The largest word count any buffer of a pass may hold (the kernels index with 32-bit counts).
comptime FFT_MAX_WORDS = 2147483647
#: The largest transform length (Bluestein squares the index below 2 n).
comptime FFT_MAX_N = 1 << 30


#: of a float32 transform
comptime FftPass = FftPassOf[DType.float32]


@fieldwise_init
struct FftPassOf[W: DType](Copyable, Movable):
    """One transform along one axis: crop or zero-pad the axis to `n`, transform (forward or `inverse`, `herm`
    for complex-to-real), keep the first `keep` outputs, multiply by `scale` when `scaled`. W: the transform's word
    (x_fft/fft_body.mojo THE WORD W)."""
    var axis: Int
    var n: Int
    var keep: Int
    var inverse: Bool
    var herm: Bool
    var scale: Scalar[Self.W]
    var scaled: Bool


struct FftProgram(Movable):
    """The typed request RUN executes: no Python object."""
    var op: Int
    var in_addr: Int
    var out_addr: Int
    var in_real: Bool
    var out_real: Bool
    var pre_conj: Bool
    var post_conj: Bool
    var dims: List[Int]
    var passes: List[FftPass]
    var wide_passes: List[FftPassOf[DType.uint64]]  # a float64 transform's (float_bits 64), `passes` then empty
    var shifts: List[Int]
    var freq_n: Int
    var freq_count: Int
    var freq_positive: Int
    var freq_val: Float32
    var sht_table: Int
    var sht_batch: Int
    var sht_nlat: Int
    var sht_nlon: Int
    var sht_lmax: Int
    var sht_mmax: Int
    var sht_scale: Float32
    var sht_lease: Int
    var sht_vector: Bool
    var out_device: Bool  # lane w701b: out_addr is device memory (FFT_OUT_ON_DEVICE)
    var in_device: Bool  # lane w880: in_addr is device memory (FFT_IN_ON_DEVICE)
    var float_bits: Int  # lane w880: the width of the answer's floats, 0 for integers (FFT_WORDS_*)

    def __init__(out self):
        self.out_device = False
        self.in_device = False
        self.float_bits = 32
        self.sht_vector = False
        self.sht_table = 0
        self.sht_batch = 0
        self.sht_nlat = 0
        self.sht_nlon = 0
        self.sht_lmax = 0
        self.sht_mmax = 0
        self.sht_scale = Float32(1)
        self.sht_lease = 0
        self.freq_n = 0
        self.freq_count = 0
        self.freq_positive = 0
        self.freq_val = Float32(0)
        self.op = 0
        self.in_addr = 0
        self.out_addr = 0
        self.in_real = False
        self.out_real = False
        self.pre_conj = False
        self.post_conj = False
        self.dims = List[Int]()
        self.passes = List[FftPass]()
        self.wide_passes = List[FftPassOf[DType.uint64]]()
        self.shifts = List[Int]()

    def count(self) -> Int:
        var c = 1
        for i in range(len(self.dims)):  # driver-loop: over the array's axes
            c *= self.dims[i]
        return c


def _word(addr: Int, i: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_load(i))


def _read_sht(addr: Int, length: Int, mut p: FftProgram, comps: Int) raises:
    """The sht words (scalar: comps 1; vector: comps 2, `batch` vector fields of two components and a table of two
    planes), checked for the shapes RUN relies on."""
    if length != FFT_SHT_WORDS:
        raise Error("RuntimeError: x_fft: sht program length")
    p.in_addr = _word(addr, 1)
    p.out_addr = _word(addr, 2)
    p.sht_table = _word(addr, 3)
    p.sht_batch = _word(addr, 4)
    p.sht_nlat = _word(addr, 5)
    p.sht_nlon = _word(addr, 6)
    p.sht_lmax = _word(addr, 7)
    p.sht_mmax = _word(addr, 8)
    p.sht_scale = bitcast[DType.float32](UInt32(_word(addr, 9)))
    p.sht_lease = _word(addr, 10)
    if (p.sht_batch < 1 or p.sht_nlat < 1 or p.sht_nlon < 1 or p.sht_lmax < 1 or p.sht_mmax < 1
            or p.sht_mmax > p.sht_nlon // 2 + 1 or p.sht_table == 0):
        raise Error("RuntimeError: x_fft: sht program outside its grid")
    var grid = comps * p.sht_batch * p.sht_nlat * max(p.sht_nlon, 2 * (p.sht_nlon // 2 + 1))
    var coeffs = 2 * comps * p.sht_batch * p.sht_lmax * p.sht_mmax
    var table = comps * p.sht_mmax * p.sht_lmax * p.sht_nlat
    if grid > FFT_MAX_WORDS or coeffs > FFT_MAX_WORDS or table > FFT_MAX_WORDS:
        raise Error("ValueError: mojolearn.fft: the transform needs more than 2**31 - 1 words of storage")


def fft_program_read(addr: Int, length: Int) raises -> FftProgram:
    """The program at `addr` (`length` Int64 words, the door's), checked for the shapes RUN relies on."""
    if addr == 0 or length < 1:
        raise Error("RuntimeError: x_fft: empty program")
    var p = FftProgram()
    var head = _word(addr, 0)
    p.op = head & ~(FFT_OUT_ON_DEVICE | FFT_IN_ON_DEVICE | FFT_WORDS_F64 | FFT_WORDS_INT)
    if p.op != head:
        p.out_device = (head & FFT_OUT_ON_DEVICE) != 0
        p.in_device = (head & FFT_IN_ON_DEVICE) != 0
        p.float_bits = 0 if (head & FFT_WORDS_INT) != 0 else (64 if (head & FFT_WORDS_F64) != 0 else 32)
    if p.op == FFT_OP_SHT_FORWARD or p.op == FFT_OP_SHT_INVERSE:
        _read_sht(addr, length, p, 1)
        return p^
    if p.op == FFT_OP_FREQ:
        if length != 7:
            raise Error("RuntimeError: x_fft: freq program length")
        p.in_addr = _word(addr, 1)
        p.out_addr = _word(addr, 2)
        p.freq_n = _word(addr, 3)
        p.freq_count = _word(addr, 4)
        p.freq_positive = _word(addr, 5)
        p.freq_val = bitcast[DType.float32](UInt32(_word(addr, 6)))
        if p.freq_n < 1 or p.freq_n > FFT_MAX_N or p.freq_count < 1 or p.freq_count > p.freq_n:
            raise Error("RuntimeError: x_fft: freq program outside its window")
        p.dims.append(p.freq_count)
        return p^
    if p.op == FFT_OP_SHIFT:
        if length < 4:
            raise Error("RuntimeError: x_fft: short shift program")
        p.in_addr = _word(addr, 1)
        p.out_addr = _word(addr, 2)
        var rank = _word(addr, 3)
        if rank < 0 or length != 4 + 2 * rank:
            raise Error("RuntimeError: x_fft: shift program length")
        for i in range(rank):  # driver-loop: over the array's axes
            p.dims.append(_word(addr, 4 + i))
        for i in range(rank):  # driver-loop: over the array's axes
            var s = _word(addr, 4 + rank + i)
            if p.dims[i] < 1 or s < 0 or s >= p.dims[i]:
                raise Error("RuntimeError: x_fft: shift outside its axis")
            p.shifts.append(s)
        if p.count() > FFT_MAX_WORDS:
            raise Error("ValueError: mojolearn.fft: the array has more than 2**31 - 1 elements")
        return p^
    if p.op != FFT_OP_TRANSFORM or length < FFT_HEAD_WORDS:
        # the vector transforms (lane ref-gaps-2), tested after every older program: read as the sht program with
        # `sht_vector` set and the sht op code, so RUN's dispatch makes no new compare
        if p.op == FFT_OP_VSHT_FORWARD or p.op == FFT_OP_VSHT_INVERSE:
            p.op = FFT_OP_SHT_FORWARD if p.op == FFT_OP_VSHT_FORWARD else FFT_OP_SHT_INVERSE
            p.sht_vector = True
            _read_sht(addr, length, p, 2)
            return p^
        raise Error("RuntimeError: x_fft: unknown program")
    p.in_addr = _word(addr, 1)
    p.out_addr = _word(addr, 2)
    p.in_real = _word(addr, 3) != 0
    p.out_real = _word(addr, 4) != 0
    p.pre_conj = _word(addr, 5) != 0
    p.post_conj = _word(addr, 6) != 0
    var rank = _word(addr, 7)
    var npass = _word(addr, 8)
    if rank < 1 or npass < 0 or length != FFT_HEAD_WORDS + rank + FFT_PASS_WORDS * npass:
        raise Error("RuntimeError: x_fft: transform program length")
    for i in range(rank):  # driver-loop: over the array's axes
        var d = _word(addr, FFT_HEAD_WORDS + i)
        if d < 1:
            raise Error("RuntimeError: x_fft: empty axis")
        p.dims.append(d)
    var at = FFT_HEAD_WORDS + rank
    var wide = p.float_bits == 64
    for _ in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var axis = _word(addr, at)
        var n = _word(addr, at + 1)
        var keep = _word(addr, at + 2)
        var bits = _word(addr, at + 5)
        if axis < 0 or axis >= rank or n < 1 or n > FFT_MAX_N or keep < 1 or keep > n:
            raise Error("RuntimeError: x_fft: pass outside its array")
        if wide:
            p.wide_passes.append(FftPassOf[DType.uint64](axis, n, keep, _word(addr, at + 3) != 0, _word(addr, at + 4) != 0,
                                                         UInt64(bits), bits != FFT_SCALE_ONE64))
        else:
            var scale = bitcast[DType.float32](UInt32(bits))
            p.passes.append(FftPass(axis, n, keep, _word(addr, at + 3) != 0, _word(addr, at + 4) != 0, scale,
                                    bits != FFT_SCALE_ONE))
        at += FFT_PASS_WORDS
    return p^


# ---------------------------------------------------------------- the radix rule and the twiddle rule


def fft_radices(n: Int, mut rest: Int) -> List[Int]:
    """The stage radices of length n by the radix rule (module note); `rest` receives the factor left over (1
    when n is 2-3-5 smooth)."""
    var out = List[Int]()
    var m = n
    while m % 4 == 0:  # driver-loop: over the length's factors of four
        out.append(4)
        m = m // 4
    if m % 2 == 0:
        out.append(2)
        m = m // 2
    while m % 3 == 0:  # driver-loop: over the length's factors of three
        out.append(3)
        m = m // 3
    while m % 5 == 0:  # driver-loop: over the length's factors of five
        out.append(5)
        m = m // 5
    rest = m
    return out^


def fft_bluestein_length(n: Int) -> Int:
    """The smallest power of two >= 2 n - 1."""
    var m = 1
    while m < 2 * n - 1:  # driver-loop: over the doublings (at most 32)
        m = m * 2
    return m


# Taylor coefficients (exact rationals rounded once to float64 at compile time).
comptime _S1: Float64 = -1.0 / 6.0
comptime _S2: Float64 = 1.0 / 120.0
comptime _S3: Float64 = -1.0 / 5040.0
comptime _S4: Float64 = 1.0 / 362880.0
comptime _S5: Float64 = -1.0 / 39916800.0
comptime _S6: Float64 = 1.0 / 6227020800.0
comptime _S7: Float64 = -1.0 / 1307674368000.0
comptime _S8: Float64 = 1.0 / 355687428096000.0
comptime _C1: Float64 = -1.0 / 2.0
comptime _C2: Float64 = 1.0 / 24.0
comptime _C3: Float64 = -1.0 / 720.0
comptime _C4: Float64 = 1.0 / 40320.0
comptime _C5: Float64 = -1.0 / 3628800.0
comptime _C6: Float64 = 1.0 / 479001600.0
comptime _C7: Float64 = -1.0 / 87178291200.0
comptime _C8: Float64 = 1.0 / 20922789888000.0
comptime _C9: Float64 = -1.0 / 6402373705728000.0
comptime _HALF_PI: Float64 = 1.5707963267948966


@always_inline
def _horner(p: Float64, x2: Float64, c: Float64) -> Float64:
    return identical_mul64(p, x2) + c


def _sin_cos_reduced(a: Int, n: Int) -> SIMD[DType.float64, 2]:
    """(sin x, cos x) for x = (a / n) (pi / 2), 0 <= a <= n / 2."""
    var x = identical_mul64(Float64(a) / Float64(n), _HALF_PI)
    var x2 = identical_mul64(x, x)
    var ps = _horner(_S8, x2, _S7)
    ps = _horner(ps, x2, _S6)
    ps = _horner(ps, x2, _S5)
    ps = _horner(ps, x2, _S4)
    ps = _horner(ps, x2, _S3)
    ps = _horner(ps, x2, _S2)
    ps = _horner(ps, x2, _S1)
    ps = _horner(ps, x2, Float64(1))
    var pc = _horner(_C9, x2, _C8)
    pc = _horner(pc, x2, _C7)
    pc = _horner(pc, x2, _C6)
    pc = _horner(pc, x2, _C5)
    pc = _horner(pc, x2, _C4)
    pc = _horner(pc, x2, _C3)
    pc = _horner(pc, x2, _C2)
    pc = _horner(pc, x2, _C1)
    pc = _horner(pc, x2, Float64(1))
    return SIMD[DType.float64, 2](identical_mul64(x, ps), pc)


def fft_cos_sin64(t: Int, n: Int) -> SIMD[DType.float64, 2]:
    """(cos, sin) of 2 pi t / n in float64, 0 <= t < n, by the twiddle rule (module note): the words every table of
    the family is made from (the FFT twiddles, Bluestein's chirp, the spherical grids)."""
    var q = (4 * t) // n
    var r = 4 * t - q * n
    var c: Float64
    var s: Float64
    if 2 * r <= n:
        var sc = _sin_cos_reduced(r, n)
        s = sc[0]
        c = sc[1]
    else:
        var sc = _sin_cos_reduced(n - r, n)
        c = sc[0]
        s = sc[1]
    var cq: Float64
    var sq: Float64
    if q == 0:
        cq = c
        sq = s
    elif q == 1:
        cq = -s
        sq = c
    elif q == 2:
        cq = -c
        sq = -s
    else:
        cq = s
        sq = -c
    return SIMD[DType.float64, 2](cq, sq)


@always_inline
def _rounded[W: DType](x: Float64) -> Scalar[W]:
    """A number of a table as the transform's word."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


def fft_twiddle[W: DType = DType.float32](t: Int, n: Int) -> Cx[W]:
    """W_n^t = exp(-2 pi i t / n), 0 <= t < n, by the twiddle rule (module note)."""
    var cs = fft_cos_sin64(t, n)
    return Cx[W](_rounded[W](cs[0]), _rounded[W](-cs[1]))


def fft_one_over[W: DType](n: Int) -> Scalar[W]:
    """1 / n as the transform's word, from one float64 quotient (exact for a power of two)."""
    return _rounded[W](Float64(1) / Float64(n))


# ---------------------------------------------------------------- one pass's geometry


@fieldwise_init
struct FftGeometry(Copyable, Movable):
    """Where a pass's lines are: `outer` blocks of `src_len` x `inner` elements; `batch` = outer x inner lines,
    each `line_len` complex words: the transform length `size` (n, or h = n / 2 for a `packed` real pass,
    x_fft/fft_body.mojo "the real transforms at half size"), or Bluestein's m for it."""
    var outer: Int
    var inner: Int
    var src_len: Int
    var batch: Int
    var line_len: Int
    var bluestein: Bool
    var packed: Bool
    var size: Int


def fft_pass_packed[W: DType, //](p: FftPassOf[W], src_real: Bool, dst_real: Bool) -> Bool:
    """True when the pass runs at half size: an even length whose input is real (a forward-style pass, `herm`
    False) or whose output is real (a complex-to-real pass, `herm` True). Decided once per pass."""
    if p.n < 2 or p.n % 2 != 0:
        return False
    if p.herm:
        return dst_real
    return src_real


def fft_geometry[W: DType, //](dims: List[Int], p: FftPassOf[W], packed: Bool) raises -> FftGeometry:
    var outer = 1
    for i in range(p.axis):  # driver-loop: over the axes before the transformed one
        outer *= dims[i]
    var inner = 1
    for i in range(p.axis + 1, len(dims)):  # driver-loop: over the axes after the transformed one
        inner *= dims[i]
    var size = p.n // 2 if packed else p.n
    var rest = 1
    _ = fft_radices(size, rest)
    var blue = rest != 1
    var line_len = fft_bluestein_length(size) if blue else size
    var batch = outer * inner
    if 2 * batch * line_len > FFT_MAX_WORDS or 2 * batch * p.keep > FFT_MAX_WORDS:
        raise Error("ValueError: mojolearn.fft: the transform needs more than 2**31 - 1 words of work storage")
    return FftGeometry(outer, inner, dims[p.axis], batch, line_len, blue, packed, size)


# ---------------------------------------------------------------- the tables, made on the host for either column

#: Elements per host task of the table builders and the host column's splits (a task count that depends only on
#: the size, never on the machine; the words do not depend on it at all).
comptime FFT_HOST_CHUNK = 4096
#: One twiddle's scalar operations (`fft_twiddle` on Float64: two integer divisions, one division, the seventeen
#: products and sums of `_sin_cos_reduced`, two roundings): the binary64 unit, never software arithmetic.
comptime FFT_TWIDDLE_WORK = 64


def fft_chunks(total: Int) -> Int:
    """The number of host tasks over `total` independent units (at least one)."""
    if total <= 0:
        return 1
    return (total + FFT_HOST_CHUNK - 1) // FFT_HOST_CHUNK


def fft_twiddle_table[W: DType = DType.float32](n: Int) -> List[Scalar[W]]:
    """The n words W_n^t (t = 0 .. n - 1) as 2 n numbers (re, im), split across the host's cores."""
    var table = List[Scalar[W]](length=2 * n, fill=Scalar[W](0))
    var tp = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def task(c: Int) {imm tp, imm n}:
        var hi = min(n, (c + 1) * FFT_HOST_CHUNK)
        for t in range(c * FFT_HOST_CHUNK, hi):  # the task's table words
            var w = fft_twiddle[W](t, n)
            tp.unsafe_store(2 * t, w[0])
            tp.unsafe_store(2 * t + 1, w[1])

    host_parallelize(task, fft_chunks(n), FFT_TWIDDLE_WORK * n)
    return table^


def fft_chirp_table[W: DType = DType.float32](n: Int, inverse: Bool) -> List[Scalar[W]]:
    """Bluestein's chirp of length n: chirp_k = W_{2n}^{k^2 mod 2n} (the conjugate for the inverse transform),
    2 n numbers (re, im). k^2 is formed in 64-bit integers (n <= FFT_MAX_N)."""
    var table = List[Scalar[W]](length=2 * n, fill=Scalar[W](0))
    var tp = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var two_n = 2 * n

    def task(c: Int) {imm tp, imm n, imm two_n, imm inverse}:
        var hi = min(n, (c + 1) * FFT_HOST_CHUNK)
        for k in range(c * FFT_HOST_CHUNK, hi):  # the task's chirp words
            var w = fft_twiddle[W]((k * k) % two_n, two_n)
            tp.unsafe_store(2 * k, w[0])
            tp.unsafe_store(2 * k + 1, uneg(w[1]) if inverse else w[1])

    host_parallelize(task, fft_chunks(n), FFT_TWIDDLE_WORK * n)
    return table^


def fft_real_twiddle_table[W: DType = DType.float32](n: Int) -> List[Scalar[W]]:
    """The h + 1 words W_n^t (t = 0 .. h, h = n / 2, n even) of a half-size real pass, 2 (h + 1) numbers (re, im),
    by the one twiddle rule, split across the host's cores."""
    var h = n // 2
    var count = h + 1
    var table = List[Scalar[W]](length=2 * count, fill=Scalar[W](0))
    var tp = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def task(c: Int) {imm tp, imm n, imm count}:
        var hi = min(count, (c + 1) * FFT_HOST_CHUNK)
        for t in range(c * FFT_HOST_CHUNK, hi):  # the task's table words
            var w = fft_twiddle[W](t, n)
            tp.unsafe_store(2 * t, w[0])
            tp.unsafe_store(2 * t + 1, w[1])

    host_parallelize(task, fft_chunks(count), FFT_TWIDDLE_WORK * count)
    return table^


# ---------------------------------------------------------------- the table keys (lane fft-2)
# The twiddles, chirps and real twiddles of a length depend on nothing but the length (and the chirp's direction),
# so each column keeps the ones it made (x_fft/host/fft_host.mojo, x_fft/device/fft_device.mojo: a small store
# per process and tier, least recently used first out past its byte cap) and a later call of the same length reads
# them instead of running the twiddle rule again. One key word per table:
comptime FFT_TABLE_TWIDDLE = 0
comptime FFT_TABLE_CHIRP = 1
comptime FFT_TABLE_REAL_TWIDDLE = 2
comptime FFT_TABLE_FILTER = 3
#: The byte cap of each column's table store (memory reasoning: every table of every length up to 2**21 points
#: fits a few times over, a small share of any host or device; a larger table is made per call and not kept).
comptime FFT_TABLE_CAP_BYTES = 64 << 20


def fft_table_key[W: DType = DType.float32](kind: Int, n: Int, inverse: Bool) -> Int:
    """The store key of table `kind` of length `n` (n <= 2**31; the chirp and the filter carry the direction, a float64
    transform's tables a bit above every length)."""
    return (n << 3) | (kind << 1) | (1 if inverse else 0) | (1 << 40 if W == DType.uint64 else 0)


def fft_table_make[W: DType = DType.float32](kind: Int, n: Int, inverse: Bool) -> List[Scalar[W]]:
    """The host words of table `kind` (not the filter, which each column transforms itself)."""
    if kind == FFT_TABLE_CHIRP:
        return fft_chirp_table[W](n, inverse)
    if kind == FFT_TABLE_REAL_TWIDDLE:
        return fft_real_twiddle_table[W](n)
    return fft_twiddle_table[W](n)


def fft_complex_copy[W: DType = DType.float32](src_addr: Int, dst_addr: Int, count: Int) raises:
    """`count` real words W as (x, +0) pairs (fftn of a real input over no axes, which transforms nothing; lane
    fft-2), split across the host's cores on either column, as that case's complex copy always ran. A copy: no
    arithmetic on values."""
    if src_addr == 0 or dst_addr == 0:
        raise Error("RuntimeError: x_fft: null buffer address")
    var src = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=src_addr)
    var dst = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=dst_addr)

    def task(c: Int) {imm src, imm dst, imm count}:
        var hi = min(count, (c + 1) * FFT_HOST_CHUNK)
        for i in range(c * FFT_HOST_CHUNK, hi):  # the task's words
            dst.unsafe_store(2 * i, src.unsafe_load(i))
            dst.unsafe_store(2 * i + 1, Scalar[W](0))

    host_parallelize(task, fft_chunks(count), 2 * count)
