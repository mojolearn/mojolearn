# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's DISTANCE TRANSFORMS (lane w753, 2026-12-23): SciPy 1.18.1's distance_transform_edt, distance_transform_cdt
and distance_transform_bf (scipy/ndimage/_morphology.py; core/schema/functions/ndimage_distance.json), formed once per
call and run on the column of image/ndi_entry.mojo's instance. The passes: image/ndi_distance.mojo.

The request's own ints (image/ndi_admit.mojo NDI_Q_OPTION): 0 the metric (NDI_EUCLIDEAN .., NDI_CHAMFER a structure of
the caller's), 1 return_distances, 2 return_indices; list 0 is sampling or that structure's elements in row-major order,
its rank and lengths at _Q_STRUCTURE."""
from core.d64_words import dw
from core.device_write import on_device
from core.fn_entry_kit import FN_F64, FN_I32, FN_U32, FnResult
from core.fn_words import fn_word_int
from image.host.ndi_distance_host import ndi_distance_host
from image.ndi_admit import (
    NDI_A_OUTPUT, NDI_FORM_NONE, NDI_F_SCALAR, NDI_LIST_FIRST, NDI_MAX_ELEMENTS, NDI_Q_OPTION, NdiRequest, ndi_input,
)
from image.ndi_binary import ndi_cross
from image.ndi_distance import NDI_CHAMFER, NDI_CHESSBOARD, NDI_EUCLIDEAN, NdiDistance
from image.ndi_distance_device import ndi_distance_device
from image.ndi_lent import ImageFields, image_arg32
from image.ndi_program import NdiProgram, NdiWindow
from image.resample_body import IMG_FMODE_CONSTANT

comptime _Q_STRUCTURE = 20  # where the third array's words are (these functions take one array)


def _structure(r: NdiRequest, rank: Int) raises -> List[Bool]:
    """The elements of a metric given as a structure of length 3 on every axis."""
    var given = r.items(NDI_LIST_FIRST)
    var axes = fn_word_int(r.q, _Q_STRUCTURE)
    var count = 1
    for a in range(axes):  # small-loop(the structure's axes: at most eight)
        if fn_word_int(r.q, _Q_STRUCTURE + 1 + a) != 3:
            raise Error("ValueError: metric sizes must be equal to 3")
        count *= 3
    if axes != rank or len(given) != count:
        raise Error("RuntimeError: structure and input must have same dimensionality")
    var kept = List[Bool]()
    for k in range(count):  # driver-loop: over a structure's elements (a parameter, not data)
        kept.append(given[k] != Float64(0))
    return kept^


def _steps(dims: List[Int], kept: List[Bool], turned: Bool) -> NdiProgram:
    """The words of the structure's first half, for `turned` that half turned about the centre, in the half's order."""
    var rank = len(dims)
    var places = List[Int]()
    for k in range(len(kept) // 2):  # driver-loop: over a structure's elements (a parameter, not data)
        if kept[k]:
            places.append(len(kept) - 1 - k if turned else k)
    var p = NdiProgram(dims, Float64(0))
    p.window(0, 0, 1, NdiWindow(List[Int](length=rank, fill=3), places^, List[Float32]()),
             List[Int](length=rank, fill=0), IMG_FMODE_CONSTANT)
    return p^


def ndi_distance_call[DEVICE: Bool](r: NdiRequest, metric: Int, brute: Bool, where: String) raises -> Int:
    """One call: the distance transform (float64 for the Euclidean metric, int32 for distance_transform_cdt, uint32 for
    distance_transform_bf's other two) and the feature transform (int32, one array of positions for each axis), as
    asked."""
    var distances = r.option(1) != 0
    var indices = r.option(2) != 0
    if not distances and not indices:
        raise Error("RuntimeError: at least one of return_distances/return_indices must be True")
    if r.a[unsafe_offset=NDI_A_OUTPUT] != 0 and not distances:
        raise Error("RuntimeError: return_distances must be True if distances is supplied")
    if r.a[unsafe_offset=NDI_A_OUTPUT + 1] != 0 and not indices:
        raise Error("RuntimeError: return_indices must be True if indices is supplied")
    var x = ndi_input(r, where)
    var rank = x.rank()
    var euclidean = metric == NDI_EUCLIDEAN
    var sampled = metric != NDI_CHAMFER and r.form(NDI_LIST_FIRST) != NDI_FORM_NONE
    var spacing = List[UInt64]()
    if sampled:
        var given = r.reals(NDI_LIST_FIRST, r.f[unsafe_offset=NDI_F_SCALAR], rank)
        # (scipy: "only used when `metric` is 'euclidean'"; another metric's sampling has its length checked and no more)
        for a in range(rank if euclidean else 0):  # small-loop(the array's axes)
            if not (given[a] > Float64(0) and given[a] < Float64.MAX):
                raise Error("ValueError: " + where + ": sampling must be positive, got " + String(given[a]))
            spacing.append(dw(given[a]))
    if indices and x.count() > NDI_MAX_ELEMENTS // rank:
        raise Error("ValueError: " + where + ": the indices would have more than " + String(NDI_MAX_ELEMENTS)
                    + " elements")
    # distance_transform_cdt's nearest zeros are the ones scipy's two raster passes carry: a named metric asked for them
    # takes the steps of its structure
    var chamfer = metric == NDI_CHAMFER or (indices and not euclidean and not brute)
    var kept = List[Bool]()
    if metric == NDI_CHAMFER:
        kept = _structure(r, rank)
    elif chamfer:
        kept = ndi_cross(rank, rank if metric == NDI_CHESSBOARD else 1)
    var names: List[String] = [String("distance_transform"), String("feature_transform")]
    var dtypes: List[Int] = [FN_F64 if euclidean else (FN_U32 if brute else FN_I32), FN_I32]
    var result = ImageFields(FnResult(names^, dtypes^),
                             on_device(x.dtype) and r.a[unsafe_offset=NDI_A_OUTPUT] == 0 and r.a[unsafe_offset=NDI_A_OUTPUT + 1] == 0)
    var far = 0
    if distances:
        far = result.alloc(0, x.dims)
    var at = 0
    if indices:
        var shape: List[Int] = [rank]
        for a in range(rank):  # small-loop(the array's axes)
            shape.append(x.dims[a])
        at = result.alloc(1, shape)
    if x.count() > 0:
        var p = NdiDistance(x.dims, NDI_CHAMFER if chamfer else metric, brute, far, at)
        p.steps = spacing^
        if chamfer:
            var first = _steps(x.dims, kept, False)
            p.count = first.passes[0].size
            p.before = first.words.copy()
            p.after = _steps(x.dims, kept, True).words.copy()
        var xf = image_arg32(x)
        p.lent = xf.there
        p.stays = result.there()
        comptime if DEVICE:
            ndi_distance_device(xf.address, p)
        else:
            ndi_distance_host(xf.address, p)
        xf.keep()  # read through its address above
    return result.mint()


def ndi_chamfer_metric(r: NdiRequest) -> Int:
    """distance_transform_cdt's metric word: a name's, or NDI_CHAMFER for a structure (written by the value's form)."""
    return fn_word_int(r.q, NDI_Q_OPTION)
