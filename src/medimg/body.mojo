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

IDENTITY. Every product goes through `img_mul` (no contraction into a neighbouring add) and every quotient through
`img_div` (image/resample_body.mojo's pinned helpers, called, never copied); a distance is the correctly rounded
binary64 root of a whole number, rounded to float32 (`mi_distance`). Counts are integers (exact in any order). Every float sum has ONE fixed order, the same on
every column: a chunk is MI_CHUNK consecutive elements; lane t of MI_TPB sums elements t, t + MI_TPB, ... of the
chunk in that order from 0.0; the MI_TPB lane words fold in the binary tree `lane[t] += lane[t + w]` for w = 128, 64,
.., 1; the chunk words of a volume fold in chunk order from the first. Maxima are taken on the uint32 words of
non-negative floats (+inf included): exact in any grouping.

THE PINNED DECISIONS (the family's hazard rows):
- binarized input: a word other than 0.0 / -0.0 and 1.0 (NaN included) is refused, never thresholded;
- edge: a foreground voxel (word 1.0) with a face neighbour outside the volume or not 1.0 (scipy's border value 0);
- distance transform: Felzenszwalb-Huttenlocher lower envelopes, axis by axis in ascending axis order, over whole
  numbers: image/ndi_distance.mojo `ndi_envelope_line` with each axis' weight of medimg/plan.mojo `MiSquares`, so no
  meeting point is rounded whatever the line's length (float32 meeting points gave a mask a distance of 1 to itself on
  lines longer than 4096: lane w762, 2026-12-23); -1 is an element with no site;
- the percentile (medimg/finish.mojo): rank = (percentile / 100) * (n - 1) in binary64, lower index its truncation,
  weight the remainder rounded to float32, torch's two-branch lerp; infinite lower word: +inf.
"""
from std.memory import bitcast
from core.d64_words import dto_f32
from image.ndi_distance import (
    NDI_EUCLIDEAN, NDI_TAXICAB, ndi_chessboard_line, ndi_distance_root, ndi_envelope_line, ndi_taxicab_line,
)
from image.resample_body import ImgF32Ptr, ImgI32Ptr, img_add, img_mul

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
def mi_distance(d: Int, root: Float32) -> Float32:
    """The distance of a whole-number squared one (medimg/plan.mojo `MiSquares`): its square root rounded to float32
    times `root`; +inf for none (-1)."""
    if d < 0:
        return mi_inf()
    return img_mul(dto_f32(ndi_distance_root(d)), root)


@always_inline
def mi_distance_in[METRIC: Int](d: Int, root: Float32) -> Float32:
    """The distance a transform's word stands for: `mi_distance` of a squared Euclidean one; a taxicab or chessboard word is
    the distance itself, in elements; +inf for none (-1)."""
    comptime if METRIC == NDI_EUCLIDEAN:
        return mi_distance(d, root)
    else:
        return mi_inf() if d < 0 else Float32(d)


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
        var p = mi_binary(yp[unsafe_offset=base + j])
        var y = mi_binary(yt[unsafe_offset=base + j])
        if p < 0 or y < 0:
            bad = 1
        elif p == 1 and y == 1:
            tp += 1
        elif p == 1:
            fp += 1
        elif y == 1:
            fneg += 1
        j += MI_TPB


#: compute_dice's word OW_MAPS (medimg/plan.mojo): y_pred, and y, is a label map, one channel of class numbers
comptime OM_PRED = 1
comptime OM_TRUE = 2
#: both sides are maps and class 1 alone is counted: where every word is 0 or 1 the one channel read as one-hot counts the same
comptime OM_ONE = 4
#: a one-hot word that is neither 0 nor 1 is no refusal: the volumes are folded again by MONAI's reading (`mi_raw_lane`)
comptime OM_RAW = 8


@always_inline
def mi_side_base(is_map: Bool, item: Int, label: Int, channels: Int, n: Int) -> Int:
    """Where the words of batch item `item` for class `label` start in a side of `channels` channels (a map has one)."""
    return (item if is_map else item * channels + label) * n


@always_inline
def mi_in_class[IS_MAP: Bool](v: Float32, label: Float32) -> Int:
    """Whether a side's word puts its voxel in the class: a map's where it is the class's number, a one-hot one by `mi_binary`."""
    comptime if IS_MAP:
        return 1 if v == label else 0
    else:
        return mi_binary(v)


@always_inline
def mi_label_lane[PRED_MAP: Bool, TRUE_MAP: Bool](yp: MiF32Ptr, yt: MiF32Ptr, pred_c: Int, true_c: Int, item: Int, which: Int,
                                                  n: Int, start: Int, stop: Int, t: Int, mut tp: Int32, mut fp: Int32,
                                                  mut fneg: Int32, mut bad: Int32):
    """`mi_overlap_lane` where a side is a label map (PRED_MAP, TRUE_MAP: OW_MAPS, chosen once a call) or the two differ in their
    channels (`pred_c`, `true_c`): the class `which` of batch item `item` is in a map where its word is that number (a word that
    names no class is in none), in a one-hot side where its channel holds 1."""
    var label = Float32(which)
    var pred_base = mi_side_base(PRED_MAP, item, which, pred_c, n)
    var true_base = mi_side_base(TRUE_MAP, item, which, true_c, n)
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        var p = mi_in_class[PRED_MAP](yp[unsafe_offset=pred_base + j], label)
        var y = mi_in_class[TRUE_MAP](yt[unsafe_offset=true_base + j], label)
        if p < 0 or y < 0:
            bad = 1
        elif p == 1 and y == 1:
            tp += 1
        elif p == 1:
            fp += 1
        elif y == 1:
            fneg += 1
        j += MI_TPB


@always_inline
def mi_raw_lane[PRED_MAP: Bool, TRUE_MAP: Bool](yp: MiF32Ptr, yt: MiF32Ptr, pred_c: Int, true_c: Int, item: Int, which: Int, n: Int,
                                                start: Int, stop: Int, t: Int, mut truth: Float32, mut both: Float32,
                                                mut count: Int32):
    """Lane t of MONAI's Dice for any words (DiceHelper.compute_channel, run where a one-hot word is neither 0 nor 1): the
    prediction holds a voxel where a one-hot word is not 0 (a NaN is not) or a map's is the class, and the truth's word is a
    one-hot side's own value, or 1 or 0 of a map: the truth's sum, its sum under the prediction, the prediction's count. PRED_MAP,
    TRUE_MAP: which sides are maps, chosen once a call."""
    var label = Float32(which)
    var pred_base = mi_side_base(PRED_MAP, item, which, pred_c, n)
    var true_base = mi_side_base(TRUE_MAP, item, which, true_c, n)
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        var pv = yp[unsafe_offset=pred_base + j]
        var y = yt[unsafe_offset=true_base + j]
        comptime if TRUE_MAP:
            y = Float32(1) if y == label else Float32(0)
        truth = mi_tree_add(truth, y)
        if (pv == label) if PRED_MAP else (pv != Float32(0)):
            both = mi_tree_add(both, y)
            count += 1
        j += MI_TPB


# ---------------------------------------------------------------------------------------------------- edges


@always_inline
def mi_edge(src: MiF32Ptr, base: Int, i: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Bool:
    """Whether element i of the volume at `base` (padded lengths d0, d1, d2; the last `rank` axes real) is an edge:
    a word 1.0 with a face neighbour along a real axis that lies outside the volume or is not 1.0 (MONAI
    `get_mask_edges`: the mask XOR its scipy `binary_erosion` with the cross and border value 0)."""
    if src[unsafe_offset=base + i] != Float32(1):
        return False
    var i2 = i % d2
    var r = i // d2
    var i1 = r % d1
    var i0 = r // d1
    var s0 = d1 * d2
    if rank >= 3:
        if i0 == 0 or i0 == d0 - 1:
            return True
        if src[unsafe_offset=base + i - s0] != Float32(1) or src[unsafe_offset=base + i + s0] != Float32(1):
            return True
    if rank >= 2:
        if i1 == 0 or i1 == d1 - 1:
            return True
        if src[unsafe_offset=base + i - d2] != Float32(1) or src[unsafe_offset=base + i + d2] != Float32(1):
            return True
    if i2 == 0 or i2 == d2 - 1:
        return True
    if src[unsafe_offset=base + i - 1] != Float32(1) or src[unsafe_offset=base + i + 1] != Float32(1):
        return True
    return False


# ---------------------------------------------------------------------------------------------------- distance transform


@always_inline
def mi_line_base(line: Int, stride: Int, n: Int) -> Int:
    """The flat offset of line `line` along an axis of length n and element stride `stride` of a C-ordered array:
    the lines enumerate the other axes in C order."""
    return (line // stride) * (n * stride) + line % stride


@always_inline
def mi_axis_line[T: DType, METRIC: Int](src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin],
                                        v: MiI32Ptr, z: MiI32Ptr, base: Int, stride: Int, n: Int, weight: Int):
    """One line of the transform along one axis, by scipy.ndimage's bodies (image/ndi_distance.mojo): the squared Euclidean
    distance, a step along this axis counting `weight` squared, or the taxicab or chessboard one in elements, whose words are
    int32 and which reads neither `weight` nor `z`. `v` and `z`: the line's own scratch, n words each."""
    comptime if METRIC == NDI_EUCLIDEAN:
        ndi_envelope_line[T, False, False](src, dst, v, v, v, z, base, stride, n, weight)
    elif METRIC == NDI_TAXICAB:
        ndi_taxicab_line[False](rebind[MiI32Ptr](src), rebind[MiI32Ptr](dst), v, v, v, base, stride, n)
    else:
        ndi_chessboard_line(rebind[MiI32Ptr](src), rebind[MiI32Ptr](dst), base, stride, n)


# ---------------------------------------------------------------------------------------------------- reductions


@always_inline
def mi_surface_lane(dist: MiF32Ptr, flags: MiU8Ptr, base: Int, start: Int, stop: Int, t: Int, mut cnt: Int32,
                    mut s: Float32, mut mx: UInt32):
    """Lane t's sampled count, distance sum (in element order from 0.0) and largest distance word over elements
    start + t, start + t + MI_TPB, .. < stop of the volume at `base`."""
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        if flags[unsafe_offset=base + j] != 0:
            var d = dist[unsafe_offset=base + j]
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
    var acc = part[unsafe_offset=at]
    for c in range(1, k):  # small-loop(the chunks of one volume)
        acc = img_add(acc, part[unsafe_offset=at + c])
    return acc
