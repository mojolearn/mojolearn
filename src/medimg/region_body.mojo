# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The medimg family's connected regions and binary morphology (lane nf-medimg, 2026-12-01), written ONCE: the device
kernels (medimg/region_device.mojo) and the host column (medimg/host/region_host.mojo) call these bodies per voxel.
No GPU import, no allocation, no launch, no Python.

REFERENCES (semantics, never a dependency): skimage.measure.label (equal-valued neighbours join, `background`,
`connectivity` 1..ndim, default ndim; labels numbered 1, 2, .. in raster order of each region's first voxel);
scipy.ndimage binary_erosion / binary_dilation / binary_opening / binary_closing (the structure about its centre,
`iterations`, `border_value`) and binary_fill_holes (background regions that do not reach the border);
MONAI get_largest_connected_component_mask (the `num_components` largest regions of a binary image).

A NEIGHBOURHOOD is a list of offset codes, code = (o0 + 1) 9 + (o1 + 1) 3 + (o2 + 1) with every o in {-1, 0, 1}
over the three padded axes (a padding axis only ever has o = 0; the door builds the list from `connectivity` or
from a 3^ndim `structure`).

THE PINNED DECISIONS (the family's hazard rows): labels are integers and every decision is an integer compare, so
the result is unique and every column gives it: a region's provisional label is the smallest flat index of its
voxels (min-label propagation with pointer jumping, Jacobi: every step reads the last step's words only, so the
thread order changes nothing); the final labels number the regions by that smallest index (raster order: skimage's
numbering); the largest regions are taken by size, a tie going to the smaller label; the propagation stops at the
first step that changes no word (a decision on integers). Morphology reads a voxel as foreground when its word is
not 0.0 (scipy's bool cast: NaN is foreground).
"""
from std.memory import bitcast
from medimg.body import MiF32Ptr, MiI32Ptr, MiU8Ptr

#: The label of a voxel that takes no part in a propagation.
comptime MI_LAB_NONE = Int32(2147483647)
#: The label every voxel of a background region reaching the border converges to (fill_holes).
comptime MI_LAB_BORDER = Int32(-1)
#: The most offset codes of one neighbourhood (3^3).
comptime MI_MAX_OFFSETS = 27
#: The largest label magnitude the float32 words of a label image hold exactly.
comptime MI_LABEL_MAX_ABS = Float32(16777216.0)


@always_inline
def mi_decode(code: Int, mut o0: Int, mut o1: Int, mut o2: Int):
    o0 = code // 9 - 1
    o1 = (code // 3) % 3 - 1
    o2 = code % 3 - 1


@always_inline
def mi_neighbor(t: Int, code: Int, sign: Int, d0: Int, d1: Int, d2: Int) -> Int:
    """The flat index of voxel t moved by `sign` times the offset `code`, or -1 outside the volume."""
    var o0 = 0
    var o1 = 0
    var o2 = 0
    mi_decode(code, o0, o1, o2)
    var i2 = t % d2 + sign * o2
    var r = t // d2
    var i1 = r % d1 + sign * o1
    var i0 = r // d1 + sign * o0
    if i0 < 0 or i0 >= d0 or i1 < 0 or i1 >= d1 or i2 < 0 or i2 >= d2:
        return -1
    return (i0 * d1 + i1) * d2 + i2


@always_inline
def mi_on_border(t: Int, rank: Int, d0: Int, d1: Int, d2: Int) -> Bool:
    """Whether voxel t lies on the first or last plane of a real axis."""
    var i2 = t % d2
    var r = t // d2
    var i1 = r % d1
    var i0 = r // d1
    if i2 == 0 or i2 == d2 - 1:
        return True
    if rank >= 2 and (i1 == 0 or i1 == d1 - 1):
        return True
    if rank >= 3 and (i0 == 0 or i0 == d0 - 1):
        return True
    return False


@always_inline
def mi_label_ok(v: Float32) -> Bool:
    """A finite integral word below 2^24 in magnitude (exact as a float32 label)."""
    if not (v == v):
        return False
    if v >= MI_LABEL_MAX_ABS or v <= -MI_LABEL_MAX_ABS:
        return False
    return Float32(Int(v)) == v


@always_inline
def mi_prop_point(val: MiF32Ptr, src: MiI32Ptr, t: Int, offs: MiI32Ptr, n_off: Int, same_value: Bool, d0: Int,
                  d1: Int, d2: Int) -> Int32:
    """One propagation step at voxel t: the smallest label of t and its neighbours that take part (and, with
    `same_value`, hold t's word), then one pointer jump (the label's own voxel's label, never larger). A voxel
    that takes no part keeps MI_LAB_NONE."""
    var m = src[unsafe_offset=t]
    if m == MI_LAB_NONE:
        return m
    for k in range(n_off):  # small-loop(at most MI_MAX_OFFSETS neighbours)
        var j = mi_neighbor(t, Int(offs[unsafe_offset=k]), 1, d0, d1, d2)
        if j < 0:
            continue
        var lj = src[unsafe_offset=j]
        if lj == MI_LAB_NONE:
            continue
        if same_value and val[unsafe_offset=j] != val[unsafe_offset=t]:
            continue
        if lj < m:
            m = lj
    if m >= 0:
        var jump = src[unsafe_offset=Int(m)]
        if jump < m:
            m = jump
    return m


@always_inline
def mi_erode_point(src: MiU8Ptr, t: Int, offs: MiI32Ptr, n_off: Int, border: UInt8, d0: Int, d1: Int,
                   d2: Int) -> UInt8:
    """scipy binary_erosion at voxel t: 1 when every structure offset lands on a 1 (outside the volume reads
    `border`)."""
    for k in range(n_off):  # small-loop(at most MI_MAX_OFFSETS structure offsets)
        var j = mi_neighbor(t, Int(offs[unsafe_offset=k]), 1, d0, d1, d2)
        var v = border if j < 0 else src[unsafe_offset=j]
        if v == UInt8(0):
            return UInt8(0)
    return UInt8(1)


@always_inline
def mi_dilate_point(src: MiU8Ptr, t: Int, offs: MiI32Ptr, n_off: Int, border: UInt8, d0: Int, d1: Int,
                    d2: Int) -> UInt8:
    """scipy binary_dilation at voxel t (the reflected structure): 1 when some offset o has a 1 at t - o (outside
    the volume reads `border`)."""
    for k in range(n_off):  # small-loop(at most MI_MAX_OFFSETS structure offsets)
        var j = mi_neighbor(t, Int(offs[unsafe_offset=k]), -1, d0, d1, d2)
        var v = border if j < 0 else src[unsafe_offset=j]
        if v != UInt8(0):
            return UInt8(1)
    return UInt8(0)


@always_inline
def mi_region_key(size: Int32, label: Int) -> UInt64:
    """The order of the largest-region pick as one word: a larger size first, then the smaller label."""
    return (UInt64(Int(size)) << 32) | UInt64(4294967295 - label)


@always_inline
def mi_key_label(key: UInt64) -> Int:
    return 4294967295 - Int(key & UInt64(4294967295))


@always_inline
def mi_key_size(key: UInt64) -> Int:
    return Int(key >> 32)
