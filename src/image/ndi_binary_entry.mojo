# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's BINARY MORPHOLOGY (lane w753, 2026-12-23): SciPy 1.18.1's scipy/ndimage/_morphology.py binary_erosion,
binary_dilation, binary_opening, binary_closing, binary_hit_or_miss, binary_propagation, generate_binary_structure and
iterate_structure (core/schema/functions/ndimage_binary.json), formed once per call into a program of passes
(image/ndi_program.mojo) that both columns run, on the instance of image/ndi_entry.mojo's column.

An erosion is NDI_WINDOW_ALL over the structure's elements, a dilation NDI_WINDOW_ANY over the structure read back to
front; past the edges both read border_value. Iterations are passes; below 1 they repeat until nothing changes. An
element where the mask is 0 keeps its word at every iteration. Any structure, of any lengths, over any of the axes.

The request's own words (image/ndi_admit.mojo): arrays 1 the structure, 2 the second structure, 3 the mask; list 3 the
second structure's origin; ints 0 iterations or rank, 1 border_value, 2 connectivity.
binary_fill_holes and label keep their region labelling (medimg/fn_entry.mojo)."""
from core.fn_entry_kit import FN_F32, FN_I64, FN_U8, FnArray, FnF32Ptr, FnResult, fn_shape_text
from image.host.ndi_host import ndi_run_host
from image.ndi_admit import (
    NDI_FORM_NONE, NDI_LIST_ORDER, NDI_LIST_ORIGIN, NDI_MAX_ELEMENTS, NdiRequest, ndi_all_kept, ndi_check_origins,
    ndi_input, ndi_kept, ndi_mirrored_origins, ndi_spread, ndi_window,
)
from image.ndi_body import NDI_BLEND_WITHOUT, NDI_MAX_RANK, NDI_WINDOW_ALL, NDI_WINDOW_ANY
from image.ndi_device import ndi_run_device
from image.ndi_program import NdiProgram
from image.resample_body import IMG_FMODE_CONSTANT


@fieldwise_init
struct _Element(Copyable, Movable):
    """A structuring element over the filtered axes."""
    var axes: List[Int]
    var lengths: List[Int]
    var kept: List[Bool]
    var origins: List[Int]


def _cross(rank: Int, connectivity: Int) -> List[Bool]:
    """scipy `generate_binary_structure`: of 3^rank elements in row-major order the ones at most `connectivity` steps
    from the centre along the axes."""
    var n = 1
    for _ in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        n *= 3
    var kept = List[Bool](length=n, fill=False)
    for k in range(n):  # driver-loop: over a structure's elements (a parameter, not data)
        var rest = k
        var away = 0
        for _ in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
            if rest % 3 != 1:
                away += 1
            rest = rest // 3
        kept[k] = away <= max(connectivity, 1)
    return kept^


def _structure(given: FnArray, axes: List[Int], var origins: List[Int], rank: Int) raises -> _Element:
    """The structure given, or the cross of the filtered axes."""
    var n = len(axes)
    if not given.given():
        return _checked(_Element(axes.copy(), List[Int](length=n, fill=3), _cross(n, 1), origins^))
    if given.rank() != n:
        if n < rank:
            raise Error("RuntimeError: structure.ndim (" + String(given.rank()) + ") must match len(axes) ("
                        + String(n) + ")")
        raise Error("RuntimeError: structure and input must have same dimensionality")
    if given.count() < 1:
        raise Error("RuntimeError: structure must not be empty")
    return _checked(_Element(axes.copy(), given.dims.copy(), ndi_kept(given), origins^))


def _checked(var e: _Element) raises -> _Element:
    ndi_check_origins(e.lengths, e.origins, "invalid origin")
    return e^


def _pass(mut p: NdiProgram, e: _Element, grow: Bool, src: Int, dst: Int):
    """One dilation (`grow`) or erosion by the element."""
    var rank = len(p.dims)
    var origins = ndi_mirrored_origins(e.lengths, e.origins) if grow else e.origins.copy()
    p.window(NDI_WINDOW_ANY if grow else NDI_WINDOW_ALL, src, dst,
             ndi_window(e.lengths, e.kept, 0, Float32(1), e.axes, rank, grow), ndi_spread(origins, e.axes, rank, 0),
             IMG_FMODE_CONSTANT)


def _repeated(mut p: NdiProgram, e: _Element, grow: Bool, iterations: Int, mask: Int, src: Int, first: Int,
              second: Int) -> Int:
    """`iterations` dilations or erosions from `src` by way of `first` and `second`, or below 1 until nothing changes:
    the buffer the answer is in."""
    var cur = src
    var to = second if src == first else first
    _pass(p, e, grow, cur, to)
    if iterations < 1:
        p.settle(mask)
        return to
    p.keep(cur, to, mask)
    for _ in range(1, iterations):  # driver-loop: over the iterations (a parameter)
        cur = to
        to = second if cur == first else first
        p.again(cur, to)
        p.keep(cur, to, mask)
    return to


def _answer[DEVICE: Bool](srcs: List[Int], p: NdiProgram, mut result: FnResult) raises:
    """The program's answer as the RESULT's bool field."""
    var dst = result.alloc(0, p.dims)
    if p.n == 0:
        return
    comptime if DEVICE:
        ndi_run_device(srcs, p, dst, True)
    else:
        ndi_run_host(srcs, p, dst, True)


def _bool_field() -> FnResult:
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_U8]
    return FnResult(names^, dtypes^)


def ndi_morphology_call[DEVICE: Bool](r: NdiRequest, shrink_first: Bool, both: Bool, iterations: Int,
                                      where: String) raises -> Int:
    """binary_erosion (shrink_first), binary_dilation, and with `both` binary_opening and binary_closing."""
    var x = ndi_input(r, where)
    var rank = x.rank()
    var axes = r.axes(rank)
    var e = _structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), rank)
    var mask = r.array(3)
    if mask.given() and mask.dims != x.dims:
        raise Error("RuntimeError: mask and input must have equal sizes")
    var inputs = 2 if mask.given() else 1
    var p = NdiProgram(x.dims, Float64(1.0 if r.option(1) != 0 else 0.0), inputs)
    var masked = 1 if mask.given() else -1
    var cur = _repeated(p, e, not shrink_first, iterations, masked, 0, inputs, inputs + 1)
    if both:
        _ = _repeated(p, e, shrink_first, iterations, masked, cur, inputs, inputs + 1)
    var result = _bool_field()
    var srcs: List[Int] = [x.address]
    if mask.given():
        srcs.append(mask.address)
    _answer[DEVICE](srcs, p, result)
    return result.mint()


def ndi_hit_or_miss_call[DEVICE: Bool](r: NdiRequest) raises -> Int:
    """The elements where the first structure fits the image and the second fits its background: an erosion by the
    first, without the places where an element of the second lies on the image."""
    var x = ndi_input(r, "mojolearn.ndimage.binary_hit_or_miss")
    var rank = x.rank()
    var axes = r.axes(rank)
    var hit = _structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), rank)
    var second = r.array(2)
    var origins = hit.origins.copy()
    if r.form(NDI_LIST_ORDER) != NDI_FORM_NONE:
        origins = r.ints(NDI_LIST_ORDER, len(axes))
    var miss: _Element
    if second.given():
        miss = _structure(second, axes, origins^, rank)
    else:
        var left = List[Bool]()
        for k in range(len(hit.kept)):  # driver-loop: over a structure's elements (a parameter, not data)
            left.append(not hit.kept[k])
        miss = _checked(_Element(axes.copy(), hit.lengths.copy(), left^, origins^))
    var p = NdiProgram(x.dims, Float64(0))
    _pass(p, hit, False, 0, 1)
    p.window(NDI_WINDOW_ANY, 0, 2, ndi_window(miss.lengths, miss.kept, 0, Float32(1), axes, rank, False),
             ndi_spread(miss.origins, axes, rank, 0), IMG_FMODE_CONSTANT)
    p.blend(NDI_BLEND_WITHOUT, 1, 2)
    var result = _bool_field()
    _answer[DEVICE]([x.address], p, result)
    return result.mint()


def ndi_generate_structure_call(r: NdiRequest) raises -> Int:
    """generate_binary_structure: a structure's 3^rank elements, a parameter-sized answer formed on the host."""
    var rank = r.option(0)
    if rank > NDI_MAX_RANK:
        raise Error("ValueError: mojolearn.ndimage.generate_binary_structure: rank must be at most "
                    + String(NDI_MAX_RANK) + ", got " + String(rank))
    var kept = _cross(max(rank, 0), r.option(2))
    var result = _bool_field()
    var dst = MutPointer[UInt8, MutUntrackedOrigin](
        unsafe_from_address=result.alloc(0, List[Int](length=max(rank, 0), fill=3)))
    for k in range(len(kept)):  # driver-loop: over a structure's elements (a parameter, not data)
        dst[k] = UInt8(1) if kept[k] else UInt8(0)
    return result.mint()


def ndi_iterate_structure_call[DEVICE: Bool](r: NdiRequest) raises -> Int:
    """iterate_structure: the structure dilated by itself iterations - 1 times in an array large enough for it, and with
    an origin given the origin the result has."""
    var s = ndi_input(r, "mojolearn.ndimage.iterate_structure")
    if s.count() < 1:
        raise Error("RuntimeError: structure must not be empty")
    var rank = s.rank()
    var iterations = r.option(0)
    var times = max(iterations - 1, 0)
    var shape = List[Int]()
    var n = 1
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        if times > NDI_MAX_ELEMENTS // s.dims[a]:
            raise Error("ValueError: mojolearn.ndimage.iterate_structure: " + String(iterations)
                        + " iterations of a structure of shape " + fn_shape_text(s.dims) + " are too many")
        var length = s.dims[a] + times * (s.dims[a] - 1)
        if n > NDI_MAX_ELEMENTS // length:
            raise Error("ValueError: mojolearn.ndimage.iterate_structure: the result would have more than "
                        + String(NDI_MAX_ELEMENTS) + " elements")
        shape.append(length)
        n *= length
    var p = NdiProgram(shape, Float64(0))
    var kept = ndi_kept(s)
    var x = List[Float32](length=n, fill=Float32(0))
    for k in range(len(kept)):  # driver-loop: over the structure's elements (a parameter, not data)
        var rest = k
        var at = 0
        for a in range(rank - 1, -1, -1):  # small-loop(rank <= NDI_MAX_RANK)
            at += (rest % s.dims[a] + times * (s.dims[a] // 2)) * p.strides[a]
            rest = rest // s.dims[a]
        x[at] = Float32(1) if kept[k] else Float32(0)
    if times > 0:
        var axes = List[Int]()
        for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
            axes.append(a)
        var e = _Element(axes^, s.dims.copy(), kept^, List[Int](length=rank, fill=0))
        _ = _repeated(p, e, True, times, -1, 0, 1, 2)
    var names: List[String] = [String("structure"), String("origin")]
    var dtypes: List[Int] = [FN_U8, FN_I64]
    var result = FnResult(names^, dtypes^)
    _answer[DEVICE]([Int(x.unsafe_ptr())], p, result)
    _ = len(x)  # read through its address above
    if r.form(NDI_LIST_ORIGIN) != NDI_FORM_NONE:
        var origins = r.ints(NDI_LIST_ORIGIN, rank)
        var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result.alloc(1, [rank]))
        for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
            dst[a] = Int64(max(iterations, 1) * origins[a])
    return result.mint()
