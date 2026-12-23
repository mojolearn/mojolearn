# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medical imaging family's arithmetic for the segmentation metrics (lane nf-medimg, 2026-12-01), written ONCE:
the device kernels (medimg/seg_device.mojo) and the host column (medimg/host/seg_host.mojo) call these bodies per
element, per line or per lane, so the two columns agree bit for bit ("One body per operation", AGENTS.md part 2).
No GPU import, no allocation, no launch, no Python.

REFERENCES (semantics; read for names, defaults and meaning, never a dependency):
- MONAI `get_confusion_matrix`, `compute_dice` (DiceHelper.compute_channel), `compute_iou`: counts of a binarized
  one-hot (B, C, *spatial) prediction against its label.
- MONAI `compute_hausdorff_distance`, `compute_average_surface_distance` (monai/metrics/utils.py `get_mask_edges`,
  `get_surface_distance`): the edges are a mask XOR its scipy `binary_erosion` (the face-connected cross, border
  value 0), the distances scipy `distance_transform_edt(~edges_gt, sampling=spacing)` read at the other mask's edges.

IDENTITY. Every product goes through `img_mul` (no contraction into a neighbouring add), every quotient through
`img_div`, every word through `ftz` (image/resample_body.mojo's pinned helpers, called, never copied); the square
root is `identical_sqrt`. Counts are integers (exact in any order). Every float sum has ONE fixed order, the same on
every column: a chunk is MI_CHUNK consecutive elements; lane t of MI_TPB sums elements t, t + MI_TPB, ... of the
chunk in that order from 0.0; the MI_TPB lane words fold in the binary tree `lane[t] += lane[t + w]` for w = 128, 64,
.., 1; the chunk words of a volume fold in chunk order from the first. Maxima are taken on the uint32 words of
non-negative floats (+inf included): exact in any grouping.

THE PINNED DECISIONS (the family's hazard rows):
- binarized input: a word other than 0.0 / -0.0 and 1.0 (NaN included) is refused, never thresholded;
- edge: a foreground voxel (word 1.0) with a face neighbour outside the volume or not 1.0 (scipy's border value 0);
- distance transform: Felzenszwalb-Huttenlocher lower envelopes, axis by axis in ascending axis order; a site whose
  word is +inf is no parabola; a new parabola replaces the last one when their meeting point s satisfies
  `s <= z[k]` (the later site wins a tie of meeting points); a sample x stays on parabola j while `z[j + 1] < x` is
  false (the earlier site wins a sample exactly on a meeting point);
- the percentile (medimg/finish.mojo): rank = (percentile / 100) * (n - 1) in binary64, lower index its truncation,
  weight the remainder rounded to float32, torch's two-branch lerp; infinite lower word: +inf.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_sqrt
from image.resample_body import ImgF32Ptr, ImgI32Ptr, img_add, img_sub, img_mul, img_div

comptime MiF32Ptr = ImgF32Ptr
comptime MiI32Ptr = ImgI32Ptr
comptime MiU8Ptr = MutPointer[UInt8, MutAnyOrigin]
comptime MiU32Ptr = MutPointer[UInt32, MutAnyOrigin]
comptime MiI64Ptr = MutPointer[Int64, MutAnyOrigin]

#: The largest spatial rank the family reads (a 3-D volume); fewer axes are padded at the front with length 1.
comptime MI_MAX_RANK = 3
#: Threads of one reduction block, and the lanes of the fixed sum tree (a power of two).
comptime MI_TPB = 256
#: Elements one lane reads of a chunk.
comptime MI_LANE_STEPS = 16
#: Elements of one reduction chunk.
comptime MI_CHUNK = MI_TPB * MI_LANE_STEPS

comptime MI_INF_BITS: UInt32 = 0x7F800000
comptime MI_NAN_BITS: UInt32 = 0x7FC00000
#: The sort key of an element that is not sampled: above every non-negative float word, +inf included.
comptime MI_KEY_NONE: UInt32 = 0xFFFFFFFF


@always_inline
def mi_inf() -> Float32:
    return bitcast[DType.float32](MI_INF_BITS)


@always_inline
def mi_nan() -> Float32:
    return bitcast[DType.float32](MI_NAN_BITS)


@always_inline
def mi_is_inf(x: Float32) -> Bool:
    """+inf, by its word (no float compare with an infinity)."""
    return bitcast[DType.uint32](x) == MI_INF_BITS


@always_inline
def mi_bits(x: Float32) -> UInt32:
    return bitcast[DType.uint32](x)


@always_inline
def mi_word(bits: UInt32) -> Float32:
    return bitcast[DType.float32](bits)


@always_inline
def mi_sq(i: Int) -> Float32:
    """i * i as one pinned float32 product of the exact words Float32(i)."""
    return img_mul(Float32(i), Float32(i))


@always_inline
def mi_sqrt(x: Float32) -> Float32:
    """The pinned square root of a non-negative word; +inf stays +inf."""
    if mi_is_inf(x):
        return x
    return ftz(identical_sqrt(ftz(x)))


@always_inline
def mi_binary(v: Float32) -> Int:
    """1 for the word 1.0, 0 for 0.0 or -0.0, -1 for any other word (NaN included): refused by the caller."""
    if v == Float32(1):
        return 1
    if v == Float32(0):
        return 0
    return -1


@always_inline
def mi_volume(g: Int, cs: Int, c: Int, c0: Int) -> Int:
    """The slab index b * C + c of volume g of G = B * cs (cs = C - c0 channels read from c0)."""
    return (g // cs) * c + c0 + g % cs


@always_inline
def mi_chunks(n: Int) -> Int:
    """The reduction chunks of an n-element volume (at least one)."""
    return max(1, (n + MI_CHUNK - 1) // MI_CHUNK)


# ---------------------------------------------------------------------------------------------------- overlap


@always_inline
def mi_overlap_lane(yp: MiF32Ptr, yt: MiF32Ptr, base: Int, start: Int, stop: Int, t: Int, mut tp: Int32,
                    mut fp: Int32, mut fneg: Int32, mut bad: Int32):
    """Lane t's counts over elements start + t, start + t + MI_TPB, .. < stop of the volume at `base`: true positive,
    false positive, false negative, and any word that is not 0 or 1 (`bad`)."""
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        var p = mi_binary(yp[base + j])
        var y = mi_binary(yt[base + j])
        if p < 0 or y < 0:
            bad = 1
        elif p == 1 and y == 1:
            tp += 1
        elif p == 1:
            fp += 1
        elif y == 1:
            fneg += 1
        j += MI_TPB


# ---------------------------------------------------------------------------------------------------- edges


@always_inline
def mi_edge(src: MiF32Ptr, base: Int, i: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Bool:
    """Whether element i of the volume at `base` (padded lengths d0, d1, d2; the last `rank` axes real) is an edge:
    a word 1.0 with a face neighbour along a real axis that lies outside the volume or is not 1.0 (MONAI
    `get_mask_edges`: the mask XOR its scipy `binary_erosion` with the cross and border value 0)."""
    if src[base + i] != Float32(1):
        return False
    var i2 = i % d2
    var r = i // d2
    var i1 = r % d1
    var i0 = r // d1
    var s0 = d1 * d2
    if rank >= 3:
        if i0 == 0 or i0 == d0 - 1:
            return True
        if src[base + i - s0] != Float32(1) or src[base + i + s0] != Float32(1):
            return True
    if rank >= 2:
        if i1 == 0 or i1 == d1 - 1:
            return True
        if src[base + i - d2] != Float32(1) or src[base + i + d2] != Float32(1):
            return True
    if i2 == 0 or i2 == d2 - 1:
        return True
    if src[base + i - 1] != Float32(1) or src[base + i + 1] != Float32(1):
        return True
    return False


# ---------------------------------------------------------------------------------------------------- distance transform


@always_inline
def mi_line_base(line: Int, stride: Int, n: Int) -> Int:
    """The flat offset of line `line` along an axis of length n and element stride `stride` of a C-ordered array:
    the lines enumerate the other axes in C order."""
    return (line // stride) * (n * stride) + line % stride


@always_inline
def _mi_meet(src: MiF32Ptr, base: Int, stride: Int, q: Int, v: Int, w: Float32) -> Float32:
    """Where the parabolas w (x - q)^2 + f(q) and w (x - v)^2 + f(v) meet (v < q):
    ((f(q) + w q^2) - (f(v) + w v^2)) / (2 (q - v) w)."""
    var hq = img_add(src[base + q * stride], img_mul(w, mi_sq(q)))
    var hv = img_add(src[base + v * stride], img_mul(w, mi_sq(v)))
    return img_div(img_sub(hq, hv), img_mul(Float32(2 * (q - v)), w))


@always_inline
def mi_edt_line(src: MiF32Ptr, dst: MiF32Ptr, v: MiI32Ptr, z: MiF32Ptr, base: Int, stride: Int, n: Int,
                w: Float32):
    """`mi_edt_line_from` without the sites' numbers."""
    mi_edt_line_from[False](src, dst, v, v, v, z, base, stride, n, w)


@always_inline
def mi_edt_line_from[FROM: Bool](src: MiF32Ptr, dst: MiF32Ptr, near: MiI32Ptr, nearest: MiI32Ptr, v: MiI32Ptr,
                                 z: MiF32Ptr, base: Int, stride: Int, n: Int, w: Float32):
    """One line of the squared Euclidean distance transform along an axis of n elements with weight w (the axis'
    spacing squared): dst[x] = min over sites q of w (x - q)^2 + src[q], a site being a word that is not +inf
    (Felzenszwalb and Huttenlocher's lower envelope; the tie rules are the module docstring's). `v` (n words) and
    `z` (n + 1 words) are this line's own scratch. A line with no site is +inf throughout. FROM (lane w753:
    ndimage.distance_transform_edt's indices): nearest[x] = near[q] of the site taken, -1 without one."""
    var k = -1
    for q in range(n):  # native data loop (the sites of one line: serial along the line by nature)
        if mi_is_inf(src[base + q * stride]):
            continue
        if k < 0:
            k = 0
            v[0] = Int32(q)
            continue
        var s = _mi_meet(src, base, stride, q, Int(v[k]), w)
        while k > 0 and s <= z[k]:  # native data loop (the envelope's popped parabolas)
            k -= 1
            s = _mi_meet(src, base, stride, q, Int(v[k]), w)
        k += 1
        v[k] = Int32(q)
        z[k] = s
    if k < 0:
        for x in range(n):  # native data loop (one line)
            dst[base + x * stride] = mi_inf()
            comptime if FROM:
                nearest[base + x * stride] = Int32(-1)
        return
    var j = 0
    for x in range(n):  # native data loop (the samples of one line)
        var xf = Float32(x)
        while j < k and z[j + 1] < xf:  # native data loop (the envelope's parabolas, each passed once)
            j += 1
        var q = Int(v[j])
        dst[base + x * stride] = img_add(img_mul(w, mi_sq(x - q)), src[base + q * stride])
        comptime if FROM:
            nearest[base + x * stride] = near[base + q * stride]


# ---------------------------------------------------------------------------------------------------- reductions


@always_inline
def mi_surface_lane(dist: MiF32Ptr, flags: MiU8Ptr, base: Int, start: Int, stop: Int, t: Int, mut cnt: Int32,
                    mut s: Float32, mut mx: UInt32):
    """Lane t's sampled count, distance sum (in element order from 0.0) and largest distance word over elements
    start + t, start + t + MI_TPB, .. < stop of the volume at `base`."""
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        if flags[base + j] != 0:
            var d = dist[base + j]
            cnt += 1
            s = img_add(s, d)
            var bits = mi_bits(d)
            if bits > mx:
                mx = bits
        j += MI_TPB


@always_inline
def mi_tree_add(a: Float32, b: Float32) -> Float32:
    """One step of the fixed lane tree (lane t takes lane t + w)."""
    return img_add(a, b)


@always_inline
def mi_fold_f32(part: MiF32Ptr, at: Int, k: Int) -> Float32:
    """The chunk words part[at .. at + k) folded in chunk order from the first."""
    var acc = part[at]
    for c in range(1, k):  # small-loop(the chunks of one volume)
        acc = img_add(acc, part[at + c])
    return acc
