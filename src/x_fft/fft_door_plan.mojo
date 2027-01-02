# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed decisions of the `mojolearn.fft` door (lane oracle-G3, 2026-12-04): numpy.fft's defaults, axis and
shape rules, the norm words and the pass order, as Int64 program words. No Python object is read here.

bindings/x_fft_door.mojo (UNPACK) reads the Python arguments into Ints (`n`, `axis`, `s`, `axes`, the norm word),
admits the input and calls these functions once per public call, exactly where it formed the same words inline
before; checks/native_tests/oracle_fft.mojo calls the same functions with a fixture's words, then RUN
(x_fft/host/fft_host.mojo `fft_run_host`), and compares with numpy.fft. The operation codes are the door's
(python/mojolearn/fft.py's literals).
"""
from std.math import sqrt
from std.memory import bitcast
from core.d64_words import dsqrt64
from x_fft.fft_plan import (
    FFT_OP_TRANSFORM, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_MAX_N, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE,
    FFT_OP_VSHT_FORWARD, FFT_OP_VSHT_INVERSE, FFT_SCALE_ONE64, FFT_WORDS_F64,
)
from x_fft.sht_plan import SHT_GRID_EQUIANGULAR, SHT_GRID_LOBATTO

comptime FFT_DOOR_FFT = 1
comptime FFT_DOOR_IFFT = 2
comptime FFT_DOOR_RFFT = 3
comptime FFT_DOOR_IRFFT = 4
comptime FFT_DOOR_HFFT = 5
comptime FFT_DOOR_IHFFT = 6
comptime FFT_DOOR_FFTN = 7
comptime FFT_DOOR_IFFTN = 8
comptime FFT_DOOR_RFFTN = 9
comptime FFT_DOOR_IRFFTN = 10
comptime FFT_DOOR_FFT2 = 11
comptime FFT_DOOR_IFFT2 = 12
comptime FFT_DOOR_RFFT2 = 13
comptime FFT_DOOR_IRFFT2 = 14
comptime FFT_DOOR_FFTFREQ = 15
comptime FFT_DOOR_RFFTFREQ = 16
comptime FFT_DOOR_FFTSHIFT = 17
comptime FFT_DOOR_IFFTSHIFT = 18
comptime FFT_DOOR_SHT_INIT = 19
comptime FFT_DOOR_SHT_APPLY = 20
comptime FFT_DOOR_VSHT_INIT = 21  # lane ref-gaps-2: RealVectorSHT / InverseRealVectorSHT
comptime FFT_DOOR_VSHT_APPLY = 22
# lane w752: the Hermitian transforms over several axes
comptime FFT_DOOR_HFFTN = 23
comptime FFT_DOOR_IHFFTN = 24
comptime FFT_DOOR_HFFT2 = 25
comptime FFT_DOOR_IHFFT2 = 26

comptime FFT_NORM_BACKWARD = 0
comptime FFT_NORM_ORTHO = 1
comptime FFT_NORM_FORWARD = 2


def fft_op_name(op: Int) -> String:
    if op == FFT_DOOR_FFT:
        return "fft"
    if op == FFT_DOOR_IFFT:
        return "ifft"
    if op == FFT_DOOR_RFFT:
        return "rfft"
    if op == FFT_DOOR_IRFFT:
        return "irfft"
    if op == FFT_DOOR_HFFT:
        return "hfft"
    if op == FFT_DOOR_IHFFT:
        return "ihfft"
    if op == FFT_DOOR_FFTN:
        return "fftn"
    if op == FFT_DOOR_IFFTN:
        return "ifftn"
    if op == FFT_DOOR_RFFTN:
        return "rfftn"
    if op == FFT_DOOR_IRFFTN:
        return "irfftn"
    if op == FFT_DOOR_FFT2:
        return "fft2"
    if op == FFT_DOOR_IFFT2:
        return "ifft2"
    if op == FFT_DOOR_RFFT2:
        return "rfft2"
    if op == FFT_DOOR_IRFFT2:
        return "irfft2"
    if op == FFT_DOOR_FFTFREQ:
        return "fftfreq"
    if op == FFT_DOOR_RFFTFREQ:
        return "rfftfreq"
    if op == FFT_DOOR_FFTSHIFT:
        return "fftshift"
    if op == FFT_DOOR_HFFTN:
        return "hfftn"
    if op == FFT_DOOR_IHFFTN:
        return "ihfftn"
    if op == FFT_DOOR_HFFT2:
        return "hfft2"
    if op == FFT_DOOR_IHFFT2:
        return "ihfft2"
    return "ifftshift"


def fft_swap_norm(norm: Int) -> Int:
    """numpy's `_swap_direction`: hfft and ihfft are irfft and rfft with the norm's direction swapped."""
    if norm == FFT_NORM_BACKWARD:
        return FFT_NORM_FORWARD
    if norm == FFT_NORM_FORWARD:
        return FFT_NORM_BACKWARD
    return FFT_NORM_ORTHO


def fft_scale_bits(norm: Int, n: Int, inverse: Bool, wide: Bool = False) -> Int:
    """The float32 scale word of a length-n pass: 1 / n, 1 / sqrt(n) or 1, formed in float64 on the host and rounded
    once (the same word on every vendor, because it is made here). `wide`: a float64 transform's, as it was formed."""
    var one = 0x3F800000
    if wide:
        if norm == FFT_NORM_ORTHO:
            return Int(bitcast[DType.uint64](Float64(1) / dsqrt64(Float64(n))))
        if (norm == FFT_NORM_BACKWARD and inverse) or (norm == FFT_NORM_FORWARD and not inverse):
            return Int(bitcast[DType.uint64](Float64(1) / Float64(n)))
        return FFT_SCALE_ONE64
    if norm == FFT_NORM_ORTHO:
        return Int(bitcast[DType.uint32](Float32(Float64(1) / sqrt(Float64(n)))))
    if (norm == FFT_NORM_BACKWARD and inverse) or (norm == FFT_NORM_FORWARD and not inverse):
        return Int(bitcast[DType.uint32](Float32(Float64(1) / Float64(n))))
    return one


def fft_points(n: Int) raises -> Int:
    if n < 1:
        raise Error("ValueError: Invalid number of FFT data points (" + String(n) + ") specified.")
    if n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft: " + String(n) + " points is above the largest length, 2**30")
    return n


def fft_axis(axis: Int, rank: Int) raises -> Int:
    """numpy's axis normalisation and refusal."""
    var a = axis + rank if axis < 0 else axis
    if a < 0 or a >= rank:
        raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
    return a


struct FftPlanWords(Movable):
    """A transform program's words (x_fft/fft_plan.mojo `fft_program_read`'s layout; the input and output addresses
    are words 1 and 2, set at the call) and the result's logical shape. `wide`: a float64 transform's."""
    var words: List[Int64]
    var dims: List[Int]
    var npass: Int
    var wide: Bool

    def __init__(out self, in_real: Bool, out_real: Bool, pre_conj: Bool, post_conj: Bool, dims: List[Int], wide: Bool = False):
        self.wide = wide
        self.words = List[Int64]()
        self.words.append(Int64(FFT_OP_TRANSFORM | (FFT_WORDS_F64 if wide else 0)))
        self.words.append(0)  # in_addr, set at the call
        self.words.append(0)  # out_addr
        self.words.append(Int64(1 if in_real else 0))
        self.words.append(Int64(1 if out_real else 0))
        self.words.append(Int64(1 if pre_conj else 0))
        self.words.append(Int64(1 if post_conj else 0))
        self.words.append(Int64(len(dims)))
        self.words.append(0)  # npass
        for i in range(len(dims)):  # driver-loop: over the array's axes
            self.words.append(Int64(dims[i]))
        self.dims = dims.copy()
        self.npass = 0

    def add(mut self, axis: Int, n: Int, keep: Int, inverse: Bool, herm: Bool, norm: Int):
        self.words.append(Int64(axis))
        self.words.append(Int64(n))
        self.words.append(Int64(keep))
        self.words.append(Int64(1 if inverse else 0))
        self.words.append(Int64(1 if herm else 0))
        self.words.append(Int64(fft_scale_bits(norm, n, inverse, self.wide)))
        self.dims[axis] = keep
        self.npass += 1
        self.words[8] = Int64(self.npass)


def fft_plan_one_axis(op: Int, in_real: Bool, dims: List[Int], axis_given: Int, has_n: Bool, n_given: Int,
                      norm: Int, wide: Bool = False) raises -> FftPlanWords:
    """fft, ifft, rfft, irfft, hfft, ihfft: numpy's default n (the axis length; 2 (m - 1) for a real result), the
    axis rule and the one pass, of a float64 transform where `wide`. `in_real` is the admitted input's form (a real input of a complex transform runs as
    a real pass)."""
    var real_out = op == FFT_DOOR_IRFFT or op == FFT_DOOR_HFFT
    var axis = fft_axis(axis_given, len(dims))
    var length = dims[axis]
    var n: Int
    if not has_n:
        n = 2 * (length - 1) if real_out else length
    else:
        n = n_given
    n = fft_points(n)
    var prog = FftPlanWords(in_real, real_out, op == FFT_DOOR_HFFT, op == FFT_DOOR_IHFFT, dims, wide)
    if op == FFT_DOOR_FFT:
        prog.add(axis, n, n, False, False, norm)
    elif op == FFT_DOOR_IFFT:
        prog.add(axis, n, n, True, False, norm)
    elif op == FFT_DOOR_RFFT:
        prog.add(axis, n, n // 2 + 1, False, False, norm)
    elif op == FFT_DOOR_IRFFT:
        prog.add(axis, n, n, True, True, norm)
    elif op == FFT_DOOR_HFFT:
        prog.add(axis, n, n, True, True, fft_swap_norm(norm))
    else:
        prog.add(axis, n, n // 2 + 1, False, False, fft_swap_norm(norm))
    return prog^


def fft_plan_many_axes(op: Int, in_real: Bool, dims: List[Int], has_s: Bool, s_given: List[Int], has_axes: Bool,
                       axes_given: List[Int], norm_given: Int, wide: Bool = False) raises -> FftPlanWords:
    """fftn, ifftn, rfftn, irfftn and the 2-D forms: numpy's `_cook_nd_args` for s and axes, and its pass order
    (fftn / ifftn: the axes last to first; rfftn: rfft on the last axis, then fft on the others last to first;
    irfftn: ifft on all but the last axis first to last, then irfft on the last). hfftn is irfftn of the conjugate and
    ihfftn the conjugate of rfftn, the norm's direction swapped, as hfft and ihfft (lane w752)."""
    var fname = fft_op_name(op)
    var from_hermitian = op == FFT_DOOR_HFFTN or op == FFT_DOOR_HFFT2
    var to_hermitian = op == FFT_DOOR_IHFFTN or op == FFT_DOOR_IHFFT2
    var norm = fft_swap_norm(norm_given) if from_hermitian or to_hermitian else norm_given
    var real_in = op == FFT_DOOR_RFFTN or op == FFT_DOOR_RFFT2 or to_hermitian
    var real_out = op == FFT_DOOR_IRFFTN or op == FFT_DOOR_IRFFT2 or from_hermitian
    var inverse = op == FFT_DOOR_IFFTN or op == FFT_DOOR_IFFT2
    var rank = len(dims)
    var axes = List[Int]()
    var s = List[Int]()
    if has_axes:
        for i in range(len(axes_given)):  # driver-loop: over the caller's axes
            axes.append(fft_axis(axes_given[i], rank))
    if not has_s:
        if not has_axes:
            for i in range(rank):  # driver-loop: over the array's axes
                axes.append(i)
        for i in range(len(axes)):  # driver-loop: over the transformed axes
            s.append(dims[axes[i]])
    else:
        s = s_given.copy()
        if not has_axes:
            if len(s) > rank:
                raise Error("ValueError: mojolearn.fft." + fname + ": s has " + String(len(s))
                            + " entries for an array of dimension " + String(rank))
            for i in range(len(s)):  # driver-loop: over the transformed axes
                axes.append(rank - len(s) + i)
    if len(s) != len(axes):
        raise Error("ValueError: Shape and axes have different lengths.")
    var k = len(axes)
    if (real_in or real_out) and k == 0:
        raise Error("ValueError: mojolearn.fft." + fname + ": axes must name at least one axis")
    if real_out and not has_s:
        s[k - 1] = (dims[axes[k - 1]] - 1) * 2
    for i in range(k):  # driver-loop: over the transformed axes
        if s[i] == -1:
            s[i] = dims[axes[i]]
        s[i] = fft_points(s[i])
    var prog = FftPlanWords(in_real, real_out, from_hermitian, to_hermitian, dims, wide)
    if real_in:
        prog.add(axes[k - 1], s[k - 1], s[k - 1] // 2 + 1, False, False, norm)
        for i in range(k - 2, -1, -1):  # driver-loop: over the transformed axes, last to first
            prog.add(axes[i], s[i], s[i], False, False, norm)
    elif real_out:
        for i in range(k - 1):  # driver-loop: over the transformed axes, first to last
            prog.add(axes[i], s[i], s[i], True, False, norm)
        prog.add(axes[k - 1], s[k - 1], s[k - 1], True, True, norm)
    else:
        for i in range(k - 1, -1, -1):  # driver-loop: over the transformed axes, last to first
            prog.add(axes[i], s[i], s[i], inverse, False, norm)
    return prog^


def fft_freq_words(op: Int, n: Int, d: Float64) raises -> List[Int64]:
    """fftfreq(n, d) and rfftfreq(n, d): the program words (output address word 2, set at the call)."""
    var fname = fft_op_name(op)
    if n < 1 or n > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft." + fname + ": n must be a positive integer up to 2**30, got "
                    + String(n))
    if d == Float64(0):
        raise Error("ZeroDivisionError: mojolearn.fft." + fname + ": d must not be zero")
    var real = op == FFT_DOOR_RFFTFREQ
    var count = n // 2 + 1 if real else n
    var positive = count if real else (n - 1) // 2 + 1
    # numpy forms 1 / (n d) once and multiplies; here it is formed in float64 on the host and rounded once to
    # float32, the one word both columns multiply by.
    var val = Float32(Float64(1) / (Float64(n) * d))
    var words = List[Int64]()
    words.append(Int64(FFT_OP_FREQ))
    words.append(0)
    words.append(0)
    words.append(Int64(n))
    words.append(Int64(count))
    words.append(Int64(positive))
    words.append(Int64(Int(bitcast[DType.uint32](val))))
    return words^


def fft_shift_words(op: Int, item_words: Int, dims: List[Int], has_axes: Bool,
                    axes_given: List[Int]) raises -> List[Int64]:
    """fftshift / ifftshift of an array of any rank: the roll of every named axis (all of them by default). An
    element of `item_words` 32-bit words (lane w649, item 3: 1 for float32 / int32 / uint32, 2 for complex64 /
    float64 / int64 / uint64, 4 for complex128; was a Bool, real or complex64) rolls whole: a last word axis of
    `item_words` that is never shifted, so every element's bytes move unchanged (a roll computes nothing; the
    program only loads and stores words)."""
    var rank = len(dims)
    var shifts = List[Int](length=rank, fill=0)
    var axes = List[Int]()
    if not has_axes:
        for i in range(rank):  # driver-loop: over the array's axes
            axes.append(i)
    else:
        for i in range(len(axes_given)):  # driver-loop: over the caller's axes
            axes.append(axes_given[i])
    for i in range(len(axes)):  # driver-loop: over the shifted axes
        var a = fft_axis(axes[i], rank)
        var d = dims[a]
        var by = d // 2 if op == FFT_DOOR_FFTSHIFT else d - d // 2
        shifts[a] = (shifts[a] + by) % d
    var whole = item_words > 1
    var wrank = rank + 1 if whole else rank
    var words = List[Int64]()
    words.append(Int64(FFT_OP_SHIFT))
    words.append(0)
    words.append(0)
    words.append(Int64(wrank))
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(dims[i]))
    if whole:
        words.append(Int64(item_words))
    for i in range(rank):  # driver-loop: over the array's axes
        words.append(Int64(shifts[i]))
    if whole:
        words.append(0)
    return words^


# ---------------------------------------------------------------- the spherical harmonic transforms (typed-core L6b)
# The construction's size defaults and refusals and the call's operation, shape and scale words, moved out of
# bindings/x_fft_door.mojo `_sht_init` / `_sht_apply` (same expressions); checks/native_tests/oracle_sht.mojo
# builds its program words with the same functions.

@fieldwise_init
struct ShtSizes(ImplicitlyCopyable, Movable):
    var lmax: Int
    var mmax: Int


def fft_sht_extent_admit(nlat: Int, nlon: Int) raises:
    if nlat < 1 or nlon < 1:
        raise Error("ValueError: mojolearn.fft: nlat and nlon must be positive, got " + String(nlat) + " and "
                    + String(nlon))


def fft_sht_sizes(nlat: Int, nlon: Int, lmax_given: Int, mmax_given: Int, grid: Int) raises -> ShtSizes:
    """torch_harmonics' defaults (torch_harmonics/sht.py:92,97,103,111 and :197-215): `lmax or nlat`, but
    `lmax or nlat - 1` on the Lobatto grid (its quadrature is exact to degree 2 * nlat - 3); `mmax or nlon // 2 + 1`.
    0 (or an absent word, which UNPACK reads as 0) takes the default, as `or` does there; then the range refusals."""
    var lmax = lmax_given
    var mmax = mmax_given
    if lmax == 0:
        lmax = nlat - 1 if grid == SHT_GRID_LOBATTO else nlat
    if mmax == 0:
        mmax = nlon // 2 + 1
    if lmax < 1:
        raise Error("ValueError: mojolearn.fft: lmax must be positive, got " + String(lmax))
    if mmax < 1 or mmax > nlon // 2 + 1:
        raise Error("ValueError: mojolearn.fft: mmax must be between 1 and nlon // 2 + 1 = " + String(nlon // 2 + 1)
                    + ", got " + String(mmax))
    return ShtSizes(lmax, mmax)


def fft_sht_table_admit(grid: Int, nlat: Int, vector: Bool, lmax: Int, mmax: Int) raises:
    """The grid's latitude floor and the table's word bound (two planes for a vector transform)."""
    if (grid == SHT_GRID_EQUIANGULAR or grid == SHT_GRID_LOBATTO) and nlat < 2:
        raise Error("ValueError: mojolearn.fft: an equiangular or Lobatto grid needs at least 2 latitudes")
    var planes = 2 if vector else 1
    if planes * mmax * lmax * nlat > FFT_MAX_N:
        raise Error("ValueError: mojolearn.fft: the transform's table of mmax x lmax x nlat words is above 2**30")


def fft_sht_name(inverse: Bool, vector: Bool) -> String:
    """The public class name a spherical transform's words use."""
    if vector:
        return String("InverseRealVectorSHT") if inverse else String("RealVectorSHT")
    return String("InverseRealSHT") if inverse else String("RealSHT")


def fft_sht_op(inverse: Bool, vector: Bool) -> Int:
    if vector:
        return FFT_OP_VSHT_INVERSE if inverse else FFT_OP_VSHT_FORWARD
    return FFT_OP_SHT_INVERSE if inverse else FFT_OP_SHT_FORWARD


def fft_sht_scale(inverse: Bool, nlon: Int) -> Float32:
    """torch-harmonics' 2 pi rfft(norm="forward") of a forward transform: one factor 2 pi / nlon, formed in float64
    and rounded once; 1 for an inverse transform."""
    var scale = Float32(1)
    if not inverse:
        scale = Float32(Float64(6.283185307179586) / Float64(nlon))
    return scale


def fft_sht_output_shape(lead: List[Int], vector: Bool, inverse: Bool, nlat: Int, nlon: Int, lmax: Int,
                         mmax: Int) -> List[Int]:
    """The output's shape: the input's leading (batch) axes, the component axis of a vector transform, then
    (nlat, nlon) fields or (lmax, mmax) coefficients."""
    var shape = lead.copy()
    if vector:
        shape.append(2)
    if inverse:
        shape.append(nlat)
        shape.append(nlon)
    else:
        shape.append(lmax)
        shape.append(mmax)
    return shape^
