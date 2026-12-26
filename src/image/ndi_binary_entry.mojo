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
from core.device_write import on_device
from core.fn_entry_kit import FN_I64, FN_U8, FnResult, fn_shape_text
from core.fn_f5_shared import f5_text_field
from core.host_ran import HOST_RAN_REPORTS
from image.host.ndi_binary_host import ndi_run_binary_host
from image.ndi_admit import (
    NDI_A_OUTPUT, NDI_FORM_NONE, NDI_LIST_ORDER, NDI_LIST_ORIGIN, NDI_MAX_ELEMENTS, NdiRequest, ndi_input, ndi_kept,
)
from image.ndi_binary import (
    NDI_BINARY_WITHOUT, NdiElement, ndi_checked, ndi_cross, ndi_element_pass, ndi_morphology_program, ndi_repeated,
    ndi_structure,
)
from image.ndi_binary_device import ndi_run_binary_device
from image.ndi_body import NDI_MAX_RANK
from image.ndi_lent import ImageFields, image_arg32
from image.ndi_program import NdiProgram
from medimg.body import MI_MAX_RANK
from medimg.fn_entry import _region_words
from medimg.host.region_host import medimg_morph_host
from medimg.plan import MI_MORPH_CLOSE, MI_MORPH_DILATE, MI_MORPH_ERODE, MI_MORPH_OPEN
from medimg.region_device import medimg_morph_device


def _answer[DEVICE: Bool](srcs: List[Int], p: NdiProgram, mut result: ImageFields, lent: Int = 0) raises:
    """The program's answer as the RESULT's bool field. Bit k of `lent`: srcs[k] is device memory."""
    var dst = result.alloc(0, p.dims)
    if p.n == 0:
        return
    comptime if DEVICE:
        ndi_run_binary_device(srcs, p, dst, lent, result.there())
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


def _bool_field(there: Bool = False) -> ImageFields:
    """The one bool field of a call; `there`: it stays on the device (an array was lent there and no `output` given)."""
    var names: List[String] = [String("out")]
    var dtypes: List[Int] = [FN_U8]
    return ImageFields(FnResult(names^, dtypes^), there)


def ndi_morphology_call[DEVICE: Bool](r: NdiRequest, shrink_first: Bool, both: Bool, iterations: Int,
                                      where: String) raises -> Int:
    """binary_erosion (shrink_first), binary_dilation, and with `both` binary_opening and binary_closing."""
    var x = ndi_input(r, where)
    var axes = r.axes(x.rank())
    var e = ndi_structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), x.rank())
    var mask = r.array(3)
    if mask.given() and mask.dims != x.dims:
        raise Error("RuntimeError: mask and input must have equal sizes")
    var border = r.option(1) != 0
    var result = _bool_field((on_device(x.dtype) or on_device(mask.dtype)) and r.a[NDI_A_OUTPUT] == 0)
    var xf = image_arg32(x)
    if x.count() > 0 and not mask.given() and _tuned(e, x.rank(), iterations):
        var words = _tuned_words(x.dims, e, shrink_first, both, iterations, border)
        var dst = result.alloc(0, x.dims)
        comptime if DEVICE:
            medimg_morph_device([xf.address, dst], words, List[Float64](), xf.bit(0) | (2 if result.there() else 0))
        else:
            medimg_morph_host([xf.address, dst], words, List[Float64]())
        xf.keep()  # read through its address above
        return result.mint()
    var p = ndi_morphology_program(x.dims, e, shrink_first, both, iterations, border, mask.given())
    var srcs: List[Int] = [xf.address]
    var mf = image_arg32(mask)
    if mask.given():
        srcs.append(mf.address)
    _answer[DEVICE](srcs, p, result, xf.bit(0) | mf.bit(1))
    xf.keep()  # read through their addresses above
    mf.keep()
    return result.mint()


def ndi_hit_or_miss_call[DEVICE: Bool](r: NdiRequest) raises -> Int:
    """The elements where the first structure fits the image and the second fits its background: an erosion by the
    first, without the places where an element of the second lies on the image."""
    var x = ndi_input(r, "mojolearn.ndimage.binary_hit_or_miss")
    var axes = r.axes(x.rank())
    var hit = ndi_structure(r.array(1), axes, r.ints(NDI_LIST_ORIGIN, len(axes)), x.rank())
    var second = r.array(2)
    var origins = hit.origins.copy()
    if r.form(NDI_LIST_ORDER) != NDI_FORM_NONE:
        origins = r.ints(NDI_LIST_ORDER, len(axes))
    var miss: NdiElement
    if second.given():
        miss = ndi_structure(second, axes, origins^, x.rank())
    else:
        var left = List[Bool]()
        for k in range(len(hit.kept)):  # driver-loop: over a structure's elements (a parameter, not data)
            left.append(not hit.kept[k])
        miss = ndi_checked(NdiElement(axes.copy(), hit.lengths.copy(), left^, origins^))
    var p = NdiProgram(x.dims, Float64(0))
    ndi_element_pass(p, hit, False, False, 0, 1)
    ndi_element_pass(p, miss, True, False, 0, 2)
    p.blend(NDI_BINARY_WITHOUT, 1, 2)
    var result = _bool_field(on_device(x.dtype) and r.a[NDI_A_OUTPUT] == 0)
    var xf = image_arg32(x)
    _answer[DEVICE]([xf.address], p, result, xf.bit(0))
    xf.keep()  # read through its address above
    return result.mint()


def ndi_generate_structure_call(r: NdiRequest) raises -> Int:
    """generate_binary_structure: a structure's 3^rank elements, a parameter-sized answer formed on the host."""
    var rank = r.option(0)
    if rank > NDI_MAX_RANK:
        raise Error("ValueError: mojolearn.ndimage.generate_binary_structure: rank must be at most "
                    + String(NDI_MAX_RANK) + ", got " + String(rank))
    var kept = ndi_cross(max(rank, 0), r.option(2))
    var result = _bool_field()
    var dst = MutPointer[UInt8, MutUntrackedOrigin](
        unsafe_from_address=result.alloc(0, List[Int](length=max(rank, 0), fill=3)))
    for k in range(len(kept)):  # driver-loop: over a structure's elements (a parameter, not data)
        dst[k] = UInt8(1) if kept[k] else UInt8(0)
    # lane w912a: a session's record says where the body ran; no notice, for the 3^rank elements are a parameter and no array
    # of data (core/host_ran.mojo A FUNCTION OF A FEW NUMBERS). The field's name is lane w922's, its reader autograd/
    # function_node.mojo `fn_ran_gpu`; it moves to core/host_ran.mojo with interpolate/admit.mojo's IP_RAN_ON_CPU
    comptime if HOST_RAN_REPORTS:
        var why: List[String] = [String("a structure's elements, a few numbers, are written out")]
        result.fields.fields.append(f5_text_field("@ran_on_cpu", why, 0))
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
    var result = ImageFields(FnResult(names^, dtypes^), False)
    _answer[DEVICE]([Int(x.unsafe_ptr())], p, result)
    _ = len(x)  # read through its address above
    if r.form(NDI_LIST_ORIGIN) != NDI_FORM_NONE:
        var origins = r.ints(NDI_LIST_ORIGIN, rank)
        var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=result.alloc(1, [rank]))
        for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
            dst[a] = Int64(max(iterations, 1) * origins[a])
    return result.mint()
