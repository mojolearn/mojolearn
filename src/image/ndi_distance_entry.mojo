# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's DISTANCE TRANSFORMS (lane w753, 2026-12-23): SciPy 1.18.1's distance_transform_edt, distance_transform_cdt
and distance_transform_bf (scipy/ndimage/_morphology.py; core/schema/functions/ndimage_distance.json), formed once per
call and run on the column of image/ndi_entry.mojo's instance. The passes: image/ndi_distance.mojo.

The request's own ints (image/ndi_admit.mojo NDI_Q_OPTION): 0 the metric (NDI_EUCLIDEAN ..), 1 return_distances,
2 return_indices; list 0 is sampling."""
from checks.numerics import ftz, identical_mul
from core.fn_entry_kit import FN_F32, FN_I32, FN_U32, FnResult, fn_result_widen_f64
from image.host.ndi_distance_host import ndi_distance_host
from image.ndi_admit import NDI_FORM_NONE, NDI_F_SCALAR, NDI_LIST_FIRST, NDI_MAX_ELEMENTS, NdiRequest, ndi_input
from image.ndi_distance import NDI_EUCLIDEAN, NdiDistance
from image.ndi_distance_device import ndi_distance_device


def ndi_distance_call[DEVICE: Bool](r: NdiRequest, metric: Int, brute: Bool, where: String) raises -> Int:
    """One distance transform: `distances` (float64 for the Euclidean metric, int32 for distance_transform_cdt, uint32 for
    distance_transform_bf's other two) and `indices` (int32, one array of positions for each axis), as asked."""
    var distances = r.option(1) != 0
    var indices = r.option(2) != 0
    if not distances and not indices:
        raise Error("RuntimeError: at least one of return_distances/return_indices must be True")
    var x = ndi_input(r, where)
    var rank = x.rank()
    var sampled = r.form(NDI_LIST_FIRST) != NDI_FORM_NONE
    if sampled and metric != NDI_EUCLIDEAN:
        raise Error("ValueError: " + where + ": sampling is the spacing of the euclidean metric; leave it None for "
                    + "another")
    var weights = List[Float32](length=rank, fill=Float32(1))
    if sampled:
        var given = r.reals(NDI_LIST_FIRST, r.f[NDI_F_SCALAR], rank)
        for a in range(rank):  # small-loop(the array's axes)
            var s = Float32(given[a])
            if not (s > Float32(0)):
                raise Error("ValueError: " + where + ": sampling must be positive, got " + String(given[a]))
            weights[a] = ftz(identical_mul(s, s))
    if indices and x.count() > NDI_MAX_ELEMENTS // rank:
        raise Error("ValueError: " + where + ": the indices would have more than " + String(NDI_MAX_ELEMENTS)
                    + " elements")
    var names: List[String] = [String("distances"), String("indices")]
    var dtypes: List[Int] = [FN_F32 if metric == NDI_EUCLIDEAN else (FN_U32 if brute else FN_I32), FN_I32]
    var result = FnResult(names^, dtypes^)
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
        var p = NdiDistance(x.dims, metric, weights^, far, at)
        comptime if DEVICE:
            ndi_distance_device(x.address, p)
        else:
            ndi_distance_host(x.address, p)
    if distances and metric == NDI_EUCLIDEAN:
        fn_result_widen_f64(Int(MutPointer(to=result)), 0)
    return result.mint()
