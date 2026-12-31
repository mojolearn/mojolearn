# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW FILTERS' ARITHMETIC (lane w753, 2026-12-23): scipy.ndimage's linear, rank, minimum / maximum and
morphology filters, one element's arithmetic written once. The device kernels (image/ndi_device.mojo) and the host
column (image/host/ndi_host.mojo) call these bodies per output element, so the columns agree bit for bit. No launch, no
allocation. A filter is a program of these (image/ndi_program.mojo); the binary morphology has its own body over uint8
words (image/ndi_binary.mojo), and scipy.signal's 2-D convolution its own (signal/samples_cells.mojo: it sums binary64
words, for float32 inputs too, and answers other shapes than its input's).

  `ndi_line_point`    one output element of a filter along one axis (correlate1d, uniform_filter1d, the 1-D minimum and
                      maximum): the taps in ascending position, or scipy's paired sum for symmetric and antisymmetric
                      weights (image/resample_body.mojo `img_pair_fold`)
  `ndi_window_point`  one output element of a filter over an N-d footprint (correlate, minimum, maximum, grey erosion
                      and dilation): the footprint's kept elements in ROW-MAJOR order, the sum from the first term
  `ndi_rank_point`    the element of a given rank in an N-d footprint, float32 or binary64 words
  `ndi_blend_point`   one element of two arrays (sums, differences, magnitudes)

The sums are float32, flushed, products pinned (image/resample_body.mojo's `img_add` / `img_mul`). Outside the array an
element is read by `img_fold_filter`'s five extension modes; an element whose whole window lies inside reads it by flat
offsets. A minimum and a maximum skip NaN; a rank orders the words by their bits (-0 below +0, NaN last), so the word
picked is unique whatever the way it is found, and it is the element itself."""
from std.memory import bitcast

from checks.numerics import ftz, identical_sqrt
from image.resample_body import (
    ImgF32Ptr, ImgI32Ptr, img_add, img_div, img_fold_filter, img_max_step, img_min_step, img_mul, img_pair_fold, img_sub,
)

#: The largest rank an array function takes (core/fn_entry_kit.mojo FN_SHAPE_WORDS - 1).
comptime NDI_MAX_RANK = 8

# ---- the filters along one axis
comptime NDI_LINE_TAPS = 0
comptime NDI_LINE_EVEN = 1  # symmetric weights, an odd count
comptime NDI_LINE_ODD = 2  # antisymmetric weights, an odd count
comptime NDI_LINE_MEAN = 3  # every weight 1 / size: the sum over the size
comptime NDI_LINE_MIN = 4
comptime NDI_LINE_MAX = 5

# ---- the filters over a footprint
comptime NDI_WINDOW_SUM = 0
comptime NDI_WINDOW_MIN = 1  # the minimum of element + value (a grey erosion's value is the structure's negative)
comptime NDI_WINDOW_MAX = 2
comptime NDI_WINDOW_RANK_FEW = 3  # at most `ndi_rank_few` elements: sorted in the thread's own words
comptime NDI_WINDOW_RANK_MANY = 4  # any count: the word found bit by bit, a pass over the window a bit
comptime NDI_WINDOW_GIVEN = 5  # the sum over weights that lie on the device: the ones SUM's words leave out are passed over
#: scipy drops weights of this size or less from a correlation (DBL_EPSILON, 2^-52: a float32 number too).
comptime NDI_WEIGHT_NONE = Float32(2.220446049250313e-16)

#: The most float32 elements the sorting rank body holds.
comptime NDI_RANK_FEW = 32

# ---- elementwise: `a` is the array written
comptime NDI_BLEND_COPY = 0  # b
comptime NDI_BLEND_ADD = 1  # a + b
comptime NDI_BLEND_LESS = 2  # a - b
comptime NDI_BLEND_FROM = 3  # b - a
comptime NDI_BLEND_SQUARE = 4  # b b
comptime NDI_BLEND_ADD_SQUARE = 5  # a + b b
comptime NDI_BLEND_ROOT = 6  # sqrt(a)


# ---------------------------------------------------------------------------------------------------- one axis


@always_inline
def _line_read(src: ImgF32Ptr, base: Int, stride: Int, n: Int, j: Int, fmode: Int, cval: Float32) -> Float32:
    """The sample at position j of the line, extended past its ends."""
    var k = img_fold_filter(j, n, fmode)
    return cval if k < 0 else src[unsafe_offset=base + k * stride]


@always_inline
def ndi_line_point[KIND: Int](src: ImgF32Ptr, w: ImgF32Ptr, size: Int, lead: Int, stride: Int, n: Int, fmode: Int,
                              cval: Float32, t: Int) -> Float32:
    """Element `t` of a filter of `size` taps along the axis of length `n` and step `stride`: tap k reads position
    i - lead + k (lead = size // 2 + origin). `w` holds the weights of the weighted kinds."""
    var i = (t // stride) % n
    var base = t - i * stride
    comptime if KIND == NDI_LINE_EVEN or KIND == NDI_LINE_ODD:
        var r = size // 2
        var c = i - lead + r
        var centre = img_mul(_line_read(src, base, stride, n, c, fmode, cval), w[unsafe_offset=r])
        return img_pair_fold[KIND == NDI_LINE_ODD](src, base, stride, n, c, centre, w, r, fmode, cval)
    else:
        var first = i - lead
        var acc = ftz(_line_read(src, base, stride, n, first, fmode, cval))
        comptime if KIND == NDI_LINE_TAPS:
            acc = img_mul(acc, w[unsafe_offset=0])
        for k in range(1, size):  # small-loop(the filter's taps: one output element)
            var v = ftz(_line_read(src, base, stride, n, first + k, fmode, cval))
            comptime if KIND == NDI_LINE_TAPS:
                acc = img_add(acc, img_mul(v, w[unsafe_offset=k]))
            elif KIND == NDI_LINE_MEAN:
                acc = img_add(acc, v)
            elif KIND == NDI_LINE_MIN:
                acc = img_min_step(acc, v)
            else:
                acc = img_max_step(acc, v)
        comptime if KIND == NDI_LINE_MEAN:
            acc = img_div(acc, Float32(size))
        return acc


# ---------------------------------------------------------------------------------------------------- a footprint
# THE WINDOW'S WORDS, `g` (int32; built once per call by image/ndi_program.mojo): the array's `rank` lengths, its `rank`
# steps, the footprint's smallest and largest offset on each axis (`rank` words each), then for each kept element, in
# row-major order, its `rank` offsets and the flat offset they make.


@always_inline
def ndi_window_inside(g: ImgI32Ptr, rank: Int, t: Int, mut c: Array[Int, NDI_MAX_RANK]) -> Bool:
    """Element `t`'s coordinates in `c`, and whether its whole window lies on the array."""
    var inside = True
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        var d = Int(g[unsafe_offset=a])
        var i = (t // Int(g[unsafe_offset=rank + a])) % d
        c[a] = i
        if i + Int(g[unsafe_offset=2 * rank + a]) < 0 or i + Int(g[unsafe_offset=3 * rank + a]) >= d:
            inside = False
    return inside


@always_inline
def _window_read[E: DType](src: MutPointer[Scalar[E], MutAnyOrigin], g: ImgI32Ptr, rank: Int, k: Int,
                           c: Array[Int, NDI_MAX_RANK], inside: Bool, fmode: Int, cval: Scalar[E], t: Int) -> Scalar[E]:
    var row = 4 * rank + k * (rank + 1)
    if inside:
        return src[unsafe_offset=t + Int(g[unsafe_offset=row + rank])]
    var at = 0
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        var j = img_fold_filter(c[a] + Int(g[unsafe_offset=row + a]), Int(g[unsafe_offset=a]), fmode)
        if j < 0:
            return cval
        at += j * Int(g[unsafe_offset=rank + a])
    return src[unsafe_offset=at]


# THE RANK takes its elements by their BITS, so one body serves float32 (E float32, its key K uint32) and binary64 (E
# uint64, the value's own words, K uint64: a GPU without float64 orders them as well): no arithmetic, nothing rounded and
# nothing flushed. scipy.signal's order_filter, medfilt and medfilt2d are SciPy's rank_filter with the mode 'constant',
# and run this body through image/ndi_program.mojo too.


@always_inline
def ndi_rank_key[E: DType, K: DType](v: Scalar[E]) -> Scalar[K]:
    """The word whose unsigned order is the value's: -0 below +0, every NaN one word above +inf."""
    comptime SIGN = (UInt64(0x80000000) if K == DType.uint32 else UInt64(0x8000000000000000)).cast[K]()
    comptime INF = (UInt64(0x7F800000) if K == DType.uint32 else UInt64(0x7FF0000000000000)).cast[K]()
    comptime NAN = (UInt64(0xFFC00000) if K == DType.uint32 else UInt64(0xFFF8000000000000)).cast[K]()
    var b = bitcast[K](v)
    if (b & ~SIGN) > INF:
        return NAN
    if (b & SIGN) != Scalar[K](0):
        return ~b
    return b | SIGN


@always_inline
def ndi_rank_value[E: DType, K: DType](key: Scalar[K]) -> Scalar[E]:
    comptime SIGN = (UInt64(0x80000000) if K == DType.uint32 else UInt64(0x8000000000000000)).cast[K]()
    if (key & SIGN) != Scalar[K](0):
        return bitcast[E](key ^ SIGN)
    return bitcast[E](~key)


@always_inline
def ndi_rank_few[E: DType]() -> Int:
    """The most elements the sorting body holds for words of type E: as many as the other body takes passes."""
    return NDI_RANK_FEW if E == DType.float32 else 2 * NDI_RANK_FEW


@always_inline
def ndi_rank_point[KIND: Int, E: DType, K: DType](src: MutPointer[Scalar[E], MutAnyOrigin], g: ImgI32Ptr, rank: Int,
                                                  m: Int, pick: Int, fmode: Int, cval: Scalar[E], t: Int) -> Scalar[E]:
    """Element `t` of a rank filter over the `m` kept elements of a footprint; `pick`: the rank wanted, from 0."""
    comptime assert (E == DType.float32 and K == DType.uint32) or (E == DType.uint64 and K == DType.uint64), "image/ndi_body.mojo: a rank is of float32 or of binary64 words"
    var c = Array[Int, NDI_MAX_RANK](fill=0)
    var inside = ndi_window_inside(g, rank, t, c)
    comptime if KIND == NDI_WINDOW_RANK_FEW:
        comptime FEW = ndi_rank_few[E]()
        var keys = Array[Scalar[K], FEW](fill=Scalar[K](0))
        for k in range(m):  # small-loop(at most FEW elements, sorted as they come)
            var key = ndi_rank_key[E, K](_window_read[E](src, g, rank, k, c, inside, fmode, cval, t))
            var j = k
            while j > 0 and keys[j - 1] > key:
                keys[j] = keys[j - 1]
                j -= 1
            keys[j] = key
        return ndi_rank_value[E, K](keys[pick])
    else:
        comptime assert KIND == NDI_WINDOW_RANK_MANY, "image/ndi_body.mojo: a kind of rank"
        comptime BITS = 32 if K == DType.uint32 else 64
        var found = Scalar[K](0)
        var left = pick
        for step in range(BITS):  # small-loop(the key's bits, the highest first)
            var bit = Scalar[K](BITS - 1 - step)
            var wanted = found >> bit  # the bits found so far, then a 0
            var below = 0
            for k in range(m):  # small-loop(the window's elements)
                if (ndi_rank_key[E, K](_window_read[E](src, g, rank, k, c, inside, fmode, cval, t)) >> bit) == wanted:
                    below += 1
            if left >= below:
                left -= below
                found |= Scalar[K](1) << bit
        return ndi_rank_value[E, K](found)


@always_inline
def ndi_window_point[KIND: Int](src: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr, rank: Int, m: Int, fmode: Int, cval: Float32,
                                t: Int) -> Float32:
    """Element `t` of a filter over the `m` kept elements of a footprint. `v`: the weight (SUM) or the value added
    (MIN, MAX) of each; GIVEN: the weight of each, one too small to count passed over, and at v[m] the place of the one that
    stands for them when none counts (image/ndi_pairs.mojo `ndi_taps_kernel`): SUM's terms in SUM's order."""
    var c = Array[Int, NDI_MAX_RANK](fill=0)
    var inside = ndi_window_inside(g, rank, t, c)
    comptime if KIND == NDI_WINDOW_GIVEN:
        var total = Float32(0)
        var some = False
        for k in range(m):  # small-loop(the window's elements)
            var w = v[unsafe_offset=k]
            if abs(w) <= NDI_WEIGHT_NONE:
                continue
            var term = img_mul(_window_read[DType.float32](src, g, rank, k, c, inside, fmode, cval, t), w)
            total = img_add(total, term) if some else term
            some = True
        if not some:
            var k = Int(v[unsafe_offset=m])
            total = img_mul(_window_read[DType.float32](src, g, rank, k, c, inside, fmode, cval, t), v[unsafe_offset=k])
        return total
    var acc = _window_read[DType.float32](src, g, rank, 0, c, inside, fmode, cval, t)
    comptime if KIND == NDI_WINDOW_SUM:
        acc = img_mul(acc, v[unsafe_offset=0])
    else:
        acc = img_add(acc, v[unsafe_offset=0])
    for k in range(1, m):  # small-loop(the window's elements)
        var x = _window_read[DType.float32](src, g, rank, k, c, inside, fmode, cval, t)
        comptime if KIND == NDI_WINDOW_SUM:
            acc = img_add(acc, img_mul(x, v[unsafe_offset=k]))
        elif KIND == NDI_WINDOW_MIN:
            acc = img_min_step(acc, img_add(x, v[unsafe_offset=k]))
        else:
            acc = img_max_step(acc, img_add(x, v[unsafe_offset=k]))
    return acc


# ---------------------------------------------------------------------------------------------------- elementwise


@always_inline
def ndi_blend_point[KIND: Int](a: Float32, b: Float32) -> Float32:
    comptime if KIND == NDI_BLEND_COPY:
        return b
    elif KIND == NDI_BLEND_ADD:
        return img_add(a, b)
    elif KIND == NDI_BLEND_LESS:
        return img_sub(a, b)
    elif KIND == NDI_BLEND_FROM:
        return img_sub(b, a)
    elif KIND == NDI_BLEND_SQUARE:
        return img_mul(b, b)
    elif KIND == NDI_BLEND_ADD_SQUARE:
        return img_add(a, img_mul(b, b))
    else:
        return ftz(identical_sqrt(ftz(a)))
