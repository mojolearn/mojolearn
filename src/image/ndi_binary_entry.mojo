# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's BINARY MORPHOLOGY (lane w753, 2026-12-23): SciPy 1.18.1's scipy/ndimage/_morphology.py binary_erosion,
binary_dilation, binary_opening, binary_closing, binary_hit_or_miss, binary_propagation, generate_binary_structure and
iterate_structure (core/schema/functions/ndimage.json, ndimage_binary.json), on the instance of image/ndi_entry.mojo's
column. Two routes, chosen once per call (`_tuned`): a structure of length 3 on every axis of an image of 1 to 3
dimensions, about its centre and without a mask, runs medimg's own erosion and dilation kernels (operation 8 of
medimg/plan.mojo); any other structure, origin, mask or axes a program of image/ndi_binary.mojo.

The request's own words (image/ndi_admit.mojo): arrays 1 the structure, 2 the second structure, 3 the mask; list 3 the
second structure's origin; ints 0 iterations or rank, 1 border_value, 2 connectivity.
binary_fill_holes and label keep their region labelling (medimg/fn_entry.mojo)."""
from core.fn_entry_kit import FN_I64, FN_U8, FnArray, FnResult, fn_shape_text
from image.host.ndi_binary_host import ndi_run_binary_host
from image.ndi_admit import (
    NDI_FORM_NONE, NDI_LIST_ORDER, NDI_LIST_ORIGIN, NDI_MAX_ELEMENTS, NdiRequest, ndi_check_origins, ndi_input, ndi_kept,
)
from image.ndi_binary import (
    NDI_BINARY_WITHOUT, NdiElement, ndi_element_pass, ndi_morphology_program, ndi_repeated,
)
from image.ndi_binary_device import ndi_run_binary_device
from image.ndi_body import NDI_MAX_RANK
from image.ndi_program import NdiProgram
from medimg.body import MI_MAX_RANK
from medimg.fn_entry import _region_words
from medimg.host.region_host import medimg_morph_host
from medimg.plan import MI_MORPH_CLOSE, MI_MORPH_DILATE, MI_MORPH_ERODE, MI_MORPH_OPEN
from medimg.region_device import medimg_morph_device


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


def _structure(given: FnArray, axes: List[Int], var origins: List[Int], rank: Int) raises -> NdiElement:
    """The structure given, or the cross of the filtered axes."""
    var n = len(axes)
    if not given.given():
        return _checked(NdiElement(axes.copy(), List[Int](length=n, fill=3), _cross(n, 1), origins^))
    if given.rank() != n:
        if n < rank:
            raise Error("RuntimeError: structure.ndim (" + String(given.rank()) + ") must match len(axes) ("
                        + String(n) + ")")
        raise Error("RuntimeError: structure and input must have same dimensionality")
    if given.count() < 1:
        raise Error("RuntimeError: structure must not be empty")
    return _checked(NdiElement(axes.copy(), given.dims.copy(), ndi_kept(given), origins^))


def _checked(var e: NdiElement) raises -> NdiElement:
    ndi_check_origins(e.lengths, e.origins, "invalid origin")
    return e^


def _answer[DEVICE: Bool](srcs: List[Int], p: NdiProgram, mut result: FnResult) raises:
    """The program's answer as the RESULT's bool field."""
    var dst = result.alloc(0, p.dims)
    if p.n == 0:
        return
    comptime if DEVICE:
        ndi_run_binary_device(srcs, p, dst)
    else:
        ndi_run_binary_host(srcs, p, dst)


def _tuned(e: NdiElement, rank: Int, iterations: Int) -> Bool:
    """Whether medimg's erosion and dilation kernels serve the element: 3 long on each of the image's 1 to 3 axes, in
    their order, about its centre. They repeat until nothing changes without looking for a cycle, so below 1 iterations
    only for an element that holds its centre."""
    if rank > MI_MAX_RANK or len(e.axes) != rank:
        return False
    for k in range(rank):  # small-loop(rank <= MI_MAX_RANK)
        if e.axes[k] != k or e.lengths[k] != 3 or e.origins[k] != 0:
            return False
    return iterations >= 1 or e.holds_centre()


def _tuned_words(dims: List[Int], e: NdiElement, shrink_first: Bool, both: Bool, iterations: Int,
                 border: Bool) -> List[Int]:
    """The words of medimg's operation 8 (medimg/plan.mojo RW_*): an element's code is its place in the 3 x 3 x 3 cube
    whose leading axes the image does not have."""
    var first = 13 - len(e.kept) // 2
    var codes = List[Int]()
    for k in range(len(e.kept)):  # small-loop(at most 27 elements)
        if e.kept[k]:
            codes.append(first + k)
    var words = _region_words(dims, codes)
    if both:
        words.append(MI_MORPH_OPEN if shrink_first else MI_MORPH_CLOSE)
    else:
        words.append(MI_MORPH_ERODE if shrink_first else MI_MORPH_DILATE)
    words.append(iterations)
    words.append(1 if border else 0)
    return words^


def _bool_field() -> FnResult:
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_U8]
    return FnResult(names^, dtypes^)


def ndi_morphology_call[DEVICE: Bool](r: NdiRequest, shrink_first: Bool, both: Bool, iterations: Int,
                                      where: String) raises -> Int:
    """binary_erosion (shrink_first), binary_dilation, and with `both` binary_opening and binary_closing."""
    var x = ndi_input(r, where)
    var axes = r.axes(x.rank())
    var e = _structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), x.rank())
    var mask = r.array(3)
    if mask.given() and mask.dims != x.dims:
        raise Error("RuntimeError: mask and input must have equal sizes")
    var border = r.option(1) != 0
    var result = _bool_field()
    if x.count() > 0 and not mask.given() and _tuned(e, x.rank(), iterations):
        var words = _tuned_words(x.dims, e, shrink_first, both, iterations, border)
        var dst = result.alloc(0, x.dims)
        comptime if DEVICE:
            medimg_morph_device([x.address, dst], words, List[Float64]())
        else:
            medimg_morph_host([x.address, dst], words, List[Float64]())
        return result.mint()
    var p = ndi_morphology_program(x.dims, e, shrink_first, both, iterations, border, mask.given())
    var srcs: List[Int] = [x.address]
    if mask.given():
        srcs.append(mask.address)
    _answer[DEVICE](srcs, p, result)
    return result.mint()


def ndi_hit_or_miss_call[DEVICE: Bool](r: NdiRequest) raises -> Int:
    """The elements where the first structure fits the image and the second fits its background: an erosion by the
    first, without the places where an element of the second lies on the image."""
    var x = ndi_input(r, "mojolearn.ndimage.binary_hit_or_miss")
    var axes = r.axes(x.rank())
    var hit = _structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), x.rank())
    var second = r.array(2)
    var origins = hit.origins.copy()
    if r.form(NDI_LIST_ORDER) != NDI_FORM_NONE:
        origins = r.ints(NDI_LIST_ORDER, len(axes))
    var miss: NdiElement
    if second.given():
        miss = _structure(second, axes, origins^, x.rank())
    else:
        var left = List[Bool]()
        for k in range(len(hit.kept)):  # driver-loop: over a structure's elements (a parameter, not data)
            left.append(not hit.kept[k])
        miss = _checked(NdiElement(axes.copy(), hit.lengths.copy(), left^, origins^))
    var p = NdiProgram(x.dims, Float64(0))
    ndi_element_pass(p, hit, False, False, 0, 1)
    ndi_element_pass(p, miss, True, False, 0, 2)
    p.blend(NDI_BINARY_WITHOUT, 1, 2)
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
        var e = NdiElement(axes^, s.dims.copy(), kept^, List[Int](length=rank, fill=0))
        _ = ndi_repeated(p, e, True, times, -1, 0, 1, 2)
    var names: List[String] = [String("iterated_structure"), String("modified_origin")]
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
