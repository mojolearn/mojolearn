# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The geostat family's door (lane nf-kriging, 2026-12-01): `x_geostat_call(op, args, context)`, registered by the
family's host binding (bindings/geostat_host_door.mojo). Every public operation of python/mojolearn/geostat.py is
one call here.

UNPACK: every argument and constructor field, once, before any work: the coordinates and values as float32 words
(refused when not finite or of the wrong length), the options, the refusals of the parameters the reference
libraries document that are not available (by name, with the supported alternative), the `device` and from it the
image of the call. The kriging objects' input preparation (PyKrige's anisotropy centre and transform, the drift
rows, simple kriging's z - mean) is a request of its own on the image (RUN_PREP; lane nf-leftovers, 2026-12-02);
the parameters' own words (direction vectors, bin edges and centres) are formed here with the family's pinned
arithmetic, so both columns are handed the same words. RUN: one request (geostat/run.mojo) on the host cores with the GIL released, or the GPU image's
`x_geostat_native_api_v1` (was `x_geostat_run`). PACK: float32 Arrays, int64 counts, tuples; the fitted attributes on the estimator.
No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_IMPORT, ERR_NOT_IMPLEMENTED, ERR_PENDING, ERR_RUNTIME, ERR_TYPE
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_contains
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.admitted_family_door import admit_family
from bindings.family_common_pack import family_array
from bindings.function_device_boundary_door import function_device_admit
from bindings.family_common_unpack import family_type_name
from bindings.family_image_vendor_pack import family_image_vendor
from geostat.items import MODEL_NUGGET, NU_THREE_HALVES
from geostat.native_abi import GEOSTAT_NATIVE_ABI, GEOSTAT_NATIVE_COUNT, GEOSTAT_OP_DEVICE_RUN
from bindings.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from geostat.fit import GEO_LOSS_SOFT_L1
from geostat.run import (
    Words, ModelWords, VarioRequest, FactorRequest, PredictRequest, LocalRequest, BinsRequest,
    EvalRequest, FitRequest, ExpFitRequest, PrepRequest, run_host,
)
from geostat.door_run import (
    GEO_UNIVERSAL, GEO_DRIFT_REGIONAL_LINEAR, GEO_DRIFT_SPECIFIED, geo_refuse_if, geo_f32, geo_words,
    geo_list_head, geo_store_words, geo_pos_rows, geo_coords_length, geo_interleave_axis, geo_model_kind, geo_nu_code,
    geo_check_params, geo_fit_status_check, geo_sill, geo_bins_check_max_dist, geo_bins_check_bin_no,
    geo_bins_need_pos, geo_bin_count, geo_bins_points, geo_vario_check_no_data, geo_vario_estimator,
    geo_vario_check_points, geo_vario_check_field, geo_vario_check_edges, geo_vario_check_angles_dim,
    geo_vario_dirs_from_angles, geo_vario_direction_count, geo_vario_direction_width, geo_vario_dirs_normalised,
    geo_vario_check_tol, geo_vario_cos_tol, geo_vario_bandwidth2, geo_bin_centers, geo_fit_loss,
    geo_fit_check_lengths, geo_fit_weight_mode, geo_fit_check_weight_count, geo_fit_check_weights,
    geo_eval_check_distances, geo_krige_check_aniso3, geo_krige_check_points, geo_krige_check_values, geo_aniso,
    geo_krige_check_aniso, geo_krige_check_nlags, geo_krige_weight_mode, geo_krige_fits, geo_vparams_check_keys,
    geo_vparams_check_count, geo_psill_from_sill, geo_drift_term, geo_check_drift_values, geo_drift_m,
    geo_drift_width, geo_krige_uses_mean, geo_krige_needs_prep, geo_spec_copy, geo_exec_style,
    geo_exec_check_backend, geo_exec_check_axes, geo_exec_targets, geo_exec_rank, geo_exec_dim, geo_target_rows,
    geo_exec_check_spec_count, geo_exec_check_spec_size, geo_exec_needs_prep, geo_exec_check_closest,
    geo_exec_check_local_status, geo_factor_rhs, geo_exec_check_factor,
)

#: The operation words of `x_geostat_call(op, args, context)`; bindings/mojolearn/_geostat_door.py spells the same.
comptime GEO_OP_VARIO = 0
comptime GEO_OP_STANDARD_BINS = 1
comptime GEO_OP_MODEL_FIT = 2
comptime GEO_OP_MODEL_EVAL = 3
comptime GEO_OP_KRIGE_INIT = 4
comptime GEO_OP_KRIGE_EXEC = 5
comptime GEO_OP_VENDOR_USED = 6

#: the kriging kinds of GEO_OP_KRIGE_INIT: geostat/door_run.mojo GEO_SIMPLE, GEO_ORDINARY, GEO_UNIVERSAL

#: every operation with a pair pass or a kriging system runs on the host cores and on the device
comptime _GEO_HAS_GPU = True


# ================================================================ errors, devices, RUN


def geostat_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a geostat error: the class its text names, once without the prefix (ValueError for a
    text that names none), as every family door maps it."""
    return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_RUNTIME)


def _image(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """The image that runs the call, decided once from the admitted device: None for the host column (an explicit
    device="cpu" beside a GPU set, or a CPU-only installation), else the GPU image `_mojolearn_geostat` connected at
    import (python/mojolearn/_geostat_door.py). A GPU installation whose geostat GPU image did not load refuses in
    words; the call never runs the host column in its place."""
    var device = function_device_admit(word, who, _GEO_HAS_GPU, True, context, b)
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("geostat_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_geostat: " + String(image))
    return image


def _run(image: PythonObject, words: Words) raises:
    """RUN of a request: on the host cores with the GIL released, or the GPU image's typed table
    (`x_geostat_native_api_v1`, operation 0, geostat/native_entry.mojo) with the GIL released, connected once per
    process (a hit is one entry read and one identity compare); its refusal propagates in its own words. The request
    words and every buffer they name stay alive in the caller through this call. Lane typed-core-L8 wave 4g: was the
    by-name `x_geostat_run` export called with two boxed integers, which returned its error text."""
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                run_host(words.address(), words.count())
            except error:
                failure = String(error)
        if failure != "":
            raise Error(failure)
        return
    var provider = neural_descriptor_connect_once(image, "x_geostat_native_api_v1", String(GEOSTAT_NATIVE_ABI),
                                                  GEOSTAT_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, GEOSTAT_OP_DEVICE_RUN, [words.address()], [words.count()],
                                  List[Float64]())
    _ = words.count()  # the words were read in place by the entry above


# ================================================================ UNPACK helpers


def _addr(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


def _text(value: PythonObject, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        return String("")
    return String(value)


def _f64(value: PythonObject, b: PythonObject) raises -> Float64:
    """A Python real as Float64 (`float(value)`); RUN's `geo_f32` is the named conversion to the float32 word."""
    return Float64(py=py_call(b.float, value))


def _f32(value: PythonObject, b: PythonObject) raises -> Float32:
    return geo_f32(_f64(value, b))


def _vec(source: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """A one-dimensional input as float32 words (an Array the call keeps alive), refused when not finite."""
    return admit_family(source, 1, name, context, finite=True).array


def _len(array: PythonObject) raises -> Int:
    return Int(py=array.shape[0])


def _out(count: Int, context: PythonObject) raises -> PythonObject:
    return family_array(Python.tuple(count), "<f4", context)


def _store_list(values: List[Float32], context: PythonObject) raises -> PythonObject:
    """A float32 Array holding `values`."""
    var arr = _out(len(values), context)
    geo_store_words(_addr(arr), values, len(values))
    return arr


def _list(array: PythonObject, count: Int) raises -> List[Float32]:
    return geo_words(_addr(array), count)  # the caller holds `array` (its words) through the copy


def _nu_code(value: PythonObject, b: PythonObject, who: String) raises -> Int:
    return geo_nu_code(_f64(value, b), who)


def _refuse_if(cond: Bool, who: String, text: String) raises:
    geo_refuse_if(cond, who, text)


def _pos_rows(source: PythonObject, who: String, context: PythonObject, mut n: Int, mut d: Int) raises -> List[Float32]:
    """GSTools' `pos`: an array of shape (dim, n) (or one coordinate array of shape (n,) for dim 1), as n x dim
    row-major float32 words."""
    var ax = admit_family(source, -1, "pos", context, finite=True)
    if ax.ndim <= 1:
        d = 1
        n = ax.rows
    else:
        d = ax.rows
        n = ax.cols
    var rows = geo_pos_rows(ax.address, n, d)
    _ = ax.array
    return rows^


def _coords(coords: PythonObject, who: String, context: PythonObject, b: PythonObject, mut n: Int,
            mut d: Int) raises -> List[Float32]:
    """PyKrige's coordinate arrays (x, y[, z]), each one-dimensional of one length, as n x d row-major words."""
    d = Int(py=py_call(b.len, coords))
    var arrays = List[PythonObject]()
    n = -1
    for f in range(d):  # driver-loop: over the coordinate axes
        var name = String("x") if f == 0 else (String("y") if f == 1 else String("z"))
        var arr = _vec(coords[f], name, context)
        n = geo_coords_length(n, _len(arr), who)
        arrays.append(arr)
    var rows = List[Float32](length=n * d, fill=Float32(0.0))
    for f in range(d):  # driver-loop: over the coordinate axes (each address read once)
        geo_interleave_axis(rows, f, _addr(arrays[f]), n, d)
    _ = len(arrays)  # the admitted arrays own the words the copy reads: keep them alive past it
    return rows^


def _f32_array(rows: List[Float32], r: Int, c: Int, context: PythonObject) raises -> PythonObject:
    var arr = family_array(Python.tuple(r, c), "<f4", context)
    geo_store_words(_addr(arr), rows, r * c)
    return arr


# ================================================================ GEO_OP_STANDARD_BINS and GEO_OP_VARIO


def _bins(image: PythonObject, rows: List[Float32], n: Int, d: Int, bin_no: Int, max_dist: Float32) raises -> List[Float32]:
    """GSTools' `standard_bins` as a request (BinsRequest; geostat/items.mojo `bins_chunk_item`,
    `bins_finish_item`) on the image of the call: bin_no + 1 edges from 0 to max_dist evenly; max_dist < 0 is a third of
    the diagonal of the points' bounding box (computed by the request), bin_no < 1 GSTools' Sturges rule over the
    pairs, ceil(2 log2 n + 1) (geostat/run.mojo `standard_bin_count`, exact in integers, from the count only).
    Lane oracle-G2b, 2026-12-04: was ceil(log2 n) + 1, which is not GSTools 1.5's `_sturges`."""
    var nb = geo_bin_count(bin_no, n)
    var edges = List[Float32](length=nb + 1, fill=Float32(0.0))
    var req = BinsRequest(geo_bins_points(n, max_dist), d, Int(rows.unsafe_ptr()), nb, max_dist,
                          Int(edges.unsafe_ptr()))
    var words = req.write()
    _run(image, words)
    _ = words^
    _ = len(rows)
    return edges^


def geo_standard_bins(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """standard_bins: args = (pos, dim, latlon, mesh_type, field_shape, max_dist, bin_no, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("standard_bins")
    var image = _image(args[7], "mojolearn." + who, context, b)
    _refuse_if(Bool(py=py_call(b.bool, args[2])), who, "latlon=True (great-circle distances) is not available; "
               + "pass projected coordinates")
    _refuse_if(_text(args[3], b) != "unstructured", who, "mesh_type must be 'unstructured'; pass the points of a "
               + "structured mesh as pos")
    _refuse_if(args[4] is not None, who, "field_shape belongs to mesh_type 'structured', which is not available")
    var md = Float32(-1.0)
    if args[5] is not None:
        md = _f32(args[5], b)
        geo_bins_check_max_dist(md, who)
    var nb = -1
    if args[6] is not None:
        nb = Int(py=py_call(b.int, args[6]))
        geo_bins_check_bin_no(nb, who)
    var n = 0
    var d = 0
    var rows = List[Float32]()
    if geo_bins_need_pos(md, nb):
        _refuse_if(args[0] is None, who, "pos is needed unless max_dist and bin_no are both given")
        rows = _pos_rows(args[0], who, context, n, d)
    var edges = _bins(image, rows, n, d, nb, md)
    mods.released()
    return _store_list(edges, context)


def geo_vario(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """vario_estimate: args = (pos, field, bin_edges, estimator, direction, angles, angles_tol, bandwidth,
    return_counts, device, sampling_size, sampling_seed, latlon, no_data, mask, mesh_type, mean, normalizer, trend,
    fit_normalizer)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("vario_estimate")
    # the GSTools parameters that are not available, refused by name before any work
    _refuse_if(args[10] is not None, who, "sampling_size (a random subset of the points) is not available; pass the "
               + "points to use")
    _refuse_if(args[12] is not None and Bool(py=py_call(b.bool, args[12])), who,
               "latlon=True (great-circle distances) is not available; pass projected coordinates")
    geo_vario_check_no_data(_f64(args[13], b), who)
    _refuse_if(args[14] is not None, who, "mask is not available; pass the unmasked points")
    _refuse_if(_text(args[15], b) != "unstructured", who, "mesh_type must be 'unstructured'")
    _refuse_if(args[16] is not None or args[17] is not None or args[18] is not None, who,
               "mean, normalizer and trend are not available; pass the residual field")
    _refuse_if(Bool(py=py_call(b.bool, args[19])), who, "fit_normalizer is not available")
    var cressie = geo_vario_estimator(_text(args[3], b))
    var image = _image(args[9], "mojolearn." + who, context, b)
    var n = 0
    var d = 0
    var rows = _pos_rows(args[0], who, context, n, d)
    geo_vario_check_points(n, who)
    var field = _vec(args[1], "field", context)
    geo_vario_check_field(_len(field), n, who)
    var edges = List[Float32]()
    if args[2] is None:
        edges = _bins(image, rows, n, d, -1, Float32(-1.0))
        mods.released()
    else:
        var ea = _vec(args[2], "bin_edges", context)
        edges = _list(ea, _len(ea))
    var nb = geo_vario_check_edges(edges, who)
    # directions: unit vectors (groups x d); none is the isotropic variogram (one group that takes every pair)
    _refuse_if(args[4] is not None and args[5] is not None, who, "give direction or angles, not both")
    var iso = 1
    var groups = 1
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    if args[5] is not None:
        geo_vario_check_angles_dim(d, who)
        var aa = admit_family(args[5], -1, "angles", context, finite=True).array
        var na = Int(py=aa.size)
        iso = 0
        groups = na
        dirs = geo_vario_dirs_from_angles(_addr(aa), na)
        _ = aa^  # keep the admitted angles alive past the copy's last read (Mojo frees a local at its last named use)
    elif args[4] is not None:
        var da = admit_family(args[4], -1, "direction", context, finite=True)
        var nd = geo_vario_direction_count(da.ndim, da.rows)
        var dw = geo_vario_direction_width(da.ndim, da.rows, da.cols)
        iso = 0
        groups = nd
        dirs = geo_vario_dirs_normalised(da.address, nd, dw, d, who)
        _ = da.array
    var tol = _f32(args[6], b)
    geo_vario_check_tol(tol, who)
    var bw2 = Float32(0.0)
    var use_bw = 0
    if args[7] is not None:
        bw2 = geo_vario_bandwidth2(_f32(args[7], b), who)
        use_bw = 1
    var cells = groups * nb
    var gshape = Python.tuple(cells) if iso != 0 else Python.tuple(groups, nb)
    var gamma = family_array(gshape, "<f4", context)
    var mean_h = _out(cells, context)
    var counts = family_array(gshape, "<i8", context)
    var req = VarioRequest(n, d, Int(rows.unsafe_ptr()), _addr(field), nb, Int(edges.unsafe_ptr()), groups, iso,
                           Int(dirs.unsafe_ptr()), geo_vario_cos_tol(tol), bw2, use_bw, cressie, _addr(gamma),
                           _addr(mean_h), _addr(counts))
    var words = req.write()
    _run(image, words)
    mods.released()
    _ = words^
    _ = len(rows)
    _ = len(dirs)
    _ = field
    _ = mean_h^  # the request names mean_h's words; the run writes them, so it lives past _run
    b = mods.module("builtins")
    var bc = _store_list(geo_bin_centers(edges, nb), context)
    if Bool(py=py_call(b.bool, args[8])):
        return Python.tuple(bc, gamma, counts)
    return Python.tuple(bc, gamma)


# ================================================================ GEO_OP_MODEL_FIT and GEO_OP_MODEL_EVAL


def _model_params(model: PythonObject, b: PythonObject) raises -> ModelWords:
    """The parameters of a VariogramModel: the fitted ones when fit has run, else the constructor's."""
    var who = String("VariogramModel")
    var kind = geo_model_kind(_text(family_raw_get(model, "model"), b), who)
    var nu = _nu_code(family_raw_get(model, "nu"), b, who)
    var fitted = family_raw_get_or(model, "psill_", PythonObject(None))
    var psill: Float32
    var rng: Float32
    var nugget: Float32
    if fitted is not None:
        psill = _f32(fitted, b)
        rng = _f32(family_raw_get(model, "range_"), b)
        nugget = _f32(family_raw_get(model, "nugget_"), b)
    else:
        psill = _f32(family_raw_get(model, "psill"), b)
        rng = _f32(family_raw_get(model, "range"), b)
        nugget = _f32(family_raw_get(model, "nugget"), b)
    geo_check_params(kind, psill, rng, nugget, who)
    return ModelWords(kind, nu, psill, rng, nugget)


def _fit_status(stat: List[Int64], model: PythonObject, who: String) raises:
    """The fit's status words: a refusal in words (RUN `geo_fit_status_check`), else `n_iter_` and `converged_` on
    `model`."""
    geo_fit_status_check(stat[0], who)
    py_setattr(model, "n_iter_", PythonObject(Int(stat[1])))
    py_setattr(model, "converged_", PythonObject(stat[2] != Int64(0)))


def geo_model_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """VariogramModel.fit: args = (model, lags, semivariance, weights). The fit is one FitRequest on the model's
    device (geostat/fit.mojo `fit_item`: one device thread, or the host column)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("VariogramModel.fit")
    var model = args[0]
    var image = _image(family_raw_get_or(model, "device", PythonObject(None)), "mojolearn." + who, context, b)
    var kind = geo_model_kind(_text(family_raw_get(model, "model"), b), who)
    var nu = _nu_code(family_raw_get(model, "nu"), b, who)
    var loss = geo_fit_loss(_text(family_raw_get(model, "loss"), b), who)
    var weight = Bool(py=py_call(b.bool, family_raw_get(model, "weight")))
    var la = _vec(args[1], "lags", context)
    var sa = _vec(args[2], "semivariance", context)
    var nl = _len(la)
    geo_fit_check_lengths(nl, _len(sa), who)
    var lags = _list(la, nl)
    var sv = _list(sa, nl)
    var weights = List[Float32](length=nl, fill=Float32(1.0))
    var wmode = geo_fit_weight_mode(args[3] is not None, weight, who)
    if args[3] is not None:
        var wa = _vec(args[3], "weights", context)
        geo_fit_check_weight_count(_len(wa), nl, who)
        weights = _list(wa, nl)
        geo_fit_check_weights(weights, who)
    var theta = List[Float32](length=3, fill=Float32(0.0))
    var stat = List[Int64](length=3, fill=Int64(0))
    var req = FitRequest(kind, nu, nl, Int(lags.unsafe_ptr()), Int(sv.unsafe_ptr()), Int(weights.unsafe_ptr()), wmode,
                         loss, Int(theta.unsafe_ptr()), Int(stat.unsafe_ptr()))
    var words = req.write()
    _run(image, words)
    mods.released()
    _ = words^
    _ = len(lags)
    _ = len(sv)
    _ = len(weights)
    _fit_status(stat, model, who)
    py_setattr(model, "psill_", PythonObject(theta[0].cast[DType.float64]()))
    py_setattr(model, "range_", PythonObject(theta[1].cast[DType.float64]()))
    py_setattr(model, "nugget_", PythonObject(theta[2].cast[DType.float64]()))
    py_setattr(model, "sill_", PythonObject(geo_sill(theta).cast[DType.float64]()))
    py_setattr(model, "variogram_model_parameters_", _store_list(theta, context))
    return model


def geo_model_eval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """VariogramModel.variogram (which 0) and .covariance (which 1): args = (model, h, which)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var mw = _model_params(args[0], b)
    var image = _image(family_raw_get_or(args[0], "device", PythonObject(None)), "mojolearn.VariogramModel", context,
                       b)
    var which = Int(py=py_call(b.int, args[2]))
    var ha = admit_family(args[1], -1, "h", context, finite=True).array
    var count = Int(py=ha.size)
    geo_eval_check_distances(_addr(ha), count)  # RUN: the refusal of a negative distance, before any work
    var res = family_array(ha.shape, "<f4", context)
    # RUN: one EvalRequest (geostat/items.mojo `eval_item`, one distance per device thread or host item)
    var req = EvalRequest(mw.copy(), which, count, _addr(ha), _addr(res))
    var words = req.write()
    _run(image, words)
    mods.released()
    _ = words^
    _ = ha
    return res


# ================================================================ GEO_OP_KRIGE_INIT


def _variogram_parameters(value: PythonObject, kind: Int, b: PythonObject, who: String,
                          mut nu: Int) raises -> List[Float32]:
    """PyKrige's `variogram_parameters`: a list [psill, range, nugget] ([nugget] for the pure nugget; a fourth
    entry nu for Matern), or a dict with 'psill' or 'sill', 'range', 'nugget' (and 'nu')."""
    var out_p: List[Float32] = [Float32(0.0), Float32(1.0), Float32(0.0)]
    if py_type(value) is b.dict:
        # the keys are read lazily, in the old order (a key's comparison can call Python): the pure nugget reads
        # only 'nugget'; else 'range', then 'nugget' when 'range' is there, then 'psill' and 'sill' when both are.
        # RUN `geo_vparams_check_keys` judges them (a key not read is one its refusal does not need).
        if kind == MODEL_NUGGET:
            geo_vparams_check_keys(kind, py_contains(value, PythonObject("nugget")), False, False, False, who)
            out_p[2] = _f32(value[PythonObject("nugget")], b)
            return out_p^
        var has_range = py_contains(value, PythonObject("range"))
        var has_nugget = has_range and py_contains(value, PythonObject("nugget"))
        var has_psill = False
        var has_sill = False
        if has_nugget:
            has_psill = py_contains(value, PythonObject("psill"))
            has_sill = py_contains(value, PythonObject("sill"))
        geo_vparams_check_keys(kind, has_nugget, has_range, has_psill, has_sill, who)
        out_p[1] = _f32(value[PythonObject("range")], b)
        out_p[2] = _f32(value[PythonObject("nugget")], b)
        if has_psill:
            out_p[0] = _f32(value[PythonObject("psill")], b)
        else:
            out_p[0] = geo_psill_from_sill(_f32(value[PythonObject("sill")], b), out_p[2])
        if py_contains(value, PythonObject("nu")):
            nu = _nu_code(value[PythonObject("nu")], b, who)
        return out_p^
    var count = Int(py=py_call(b.len, value))
    geo_vparams_check_count(count, kind, who)
    if kind == MODEL_NUGGET:
        out_p[2] = _f32(value[0], b)
        return out_p^
    out_p[0] = _f32(value[0], b)
    out_p[1] = _f32(value[1], b)
    out_p[2] = _f32(value[2], b)
    if count == 4:
        nu = _nu_code(value[3], b, who)
    return out_p^


def _spec_words(spec: List[PythonObject], n: Int) raises -> List[Float32]:
    """The specified drifts' admitted words stacked (len(spec) rows of n), for the preparation request."""
    var words = List[Float32](length=max(len(spec) * n, 1), fill=Float32(0.0))
    for s in range(len(spec)):  # driver-loop: over the specified drifts (each address read once)
        geo_spec_copy(words, s, _addr(spec[s]), n)
    return words^


def _prep(image: PythonObject, mut pos: List[Float32], n: Int, d: Int, aniso: Bool, centre_given: Bool,
          mut cxy: List[Float32], scaling: Float32, angle: Float32, m: Int, linear: Bool, spec: List[PythonObject],
          mut fm: List[Float32], mut z: List[Float32], offset: Bool, off: Float32) raises:
    """RUN_PREP on the image of the call (geostat/run.mojo `prep_host`, geostat/device.mojo `prep_device`):
    PyKrige's anisotropy transform of pos (about cxy, computed first unless `centre_given`), the drift rows into fm
    and, with `offset`, z - off. Lane nf-leftovers, 2026-12-02: before, this door did all three in UNPACK."""
    var sw = _spec_words(spec, n) if m > 0 else List[Float32](length=1, fill=Float32(0.0))
    var req = PrepRequest(n, d, Int(pos.unsafe_ptr()), Int(aniso), Int(centre_given), Int(cxy.unsafe_ptr()), scaling,
                          angle, m, Int(linear), len(spec), Int(sw.unsafe_ptr()), Int(fm.unsafe_ptr()),
                          Int(z.unsafe_ptr()) if offset else 0, off)
    var words = req.write()
    _run(image, words)
    _ = words^
    _ = len(sw)
    _ = len(pos)
    _ = len(cxy)
    _ = len(fm)
    _ = len(z)


def geo_krige_init(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The kriging constructors: args = (model, kind, coords, values, mean, drift_terms, specified_drift)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var obj = args[0]
    var kind = Int(py=py_call(b.int, args[1]))
    var who = String(py_call(b.getattr, py_type(obj), PythonObject("__name__")))
    # the PyKrige parameters that are not available, refused by name before any work
    _refuse_if(family_raw_get_or(obj, "variogram_function", PythonObject(None)) is not None, who,
               "variogram_function calls a Python function during the computation, which is not available; use a "
               + "named variogram_model")
    _refuse_if(Bool(py=py_call(b.bool, family_raw_get_or(obj, "verbose", PythonObject(False)))), who,
               "verbose=True is not available")
    _refuse_if(Bool(py=py_call(b.bool, family_raw_get_or(obj, "enable_plotting", PythonObject(False)))), who,
               "enable_plotting=True is not available; plot lags and semivariance yourself")
    _refuse_if(Bool(py=py_call(b.bool, family_raw_get_or(obj, "enable_statistics", PythonObject(False)))), who,
               "enable_statistics=True (PyKrige's cross-validation statistics) is not available")
    _refuse_if(Bool(py=py_call(b.bool, family_raw_get_or(obj, "pseudo_inv", PythonObject(False)))), who,
               "pseudo_inv=True is not available: the system is solved by Cholesky; a singular system is refused "
               + "(add a nugget)")
    _refuse_if(_text(family_raw_get_or(obj, "coordinates_type", PythonObject("euclidean")), b) != "euclidean", who,
               "coordinates_type must be 'euclidean' (geographic coordinates are not available)")
    var unavailable: List[String] = ["point_drift", "external_drift", "external_drift_x", "external_drift_y",
                                     "functional_drift"]
    for u in range(len(unavailable)):  # driver-loop: over the named parameters of the unavailable drift terms
        _refuse_if(family_raw_get_or(obj, unavailable[u], PythonObject(None)) is not None, who,
                   unavailable[u] + " belongs to a drift term that is not available; give its values as a "
                   + "'specified' drift")
    var aniso3: List[String] = ["anisotropy_scaling_y", "anisotropy_scaling_z", "anisotropy_angle_x",
                                "anisotropy_angle_y", "anisotropy_angle_z"]
    for u in range(len(aniso3)):  # driver-loop: over the three-dimensional anisotropy parameters
        var v = family_raw_get_or(obj, aniso3[u], PythonObject(None))
        if v is not None:
            geo_krige_check_aniso3(u, _f64(v, b), who)
    var vkind = geo_model_kind(_text(family_raw_get(obj, "variogram_model"), b), who)
    var image = _image(family_raw_get(obj, "device"), "mojolearn." + who, context, b)
    var n = 0
    var d = 0
    var pos = _coords(args[2], who, context, b, n, d)
    geo_krige_check_points(n, who)
    var za = _vec(args[3], "z" if d == 2 else "val", context)
    geo_krige_check_values(_len(za), n, who)
    var z = _list(za, n)
    # anisotropy (two dimensions; the three-dimensional angles are not available)
    var scaling = _f32(family_raw_get_or(obj, "anisotropy_scaling", PythonObject(1.0)), b)
    var angle = _f32(family_raw_get_or(obj, "anisotropy_angle", PythonObject(0.0)), b)
    var cxy = List[Float32](length=2, fill=Float32(0.0))
    var aniso = geo_aniso(scaling, angle)
    var none_fm = List[Float32](length=1, fill=Float32(0.0))
    if aniso:
        geo_krige_check_aniso(d, scaling, who)
        # the centre and the transform: a request on the image (RUN_PREP), before the variogram reads pos
        _prep(image, pos, n, d, True, False, cxy, scaling, angle, 0, False, List[PythonObject](), none_fm, z, False,
              Float32(0.0))
    var cx = cxy[0]
    var cy = cxy[1]
    # the experimental variogram (PyKrige's bins: nlags even bins from the smallest to the largest pair distance,
    # the last edge 0.001 past it; the lags are the mean distances of the bins that hold pairs)
    var nlags = Int(py=py_call(b.int, family_raw_get_or(obj, "nlags", PythonObject(6))))
    geo_krige_check_nlags(nlags, who)
    # the experimental variogram and, without variogram_parameters, the model fit: ONE request on the image
    # (geostat/run.mojo `expfit_host`, geostat/device.mojo `expfit_device`: the pair range, PyKrige's bins, the pair
    # pass, the bins that hold pairs and the fit, with no host step between; lane cov-nf-d, 2026-12-01)
    var nu = NU_THREE_HALVES
    var given = family_raw_get_or(obj, "variogram_parameters", PythonObject(None))
    var wmode = geo_krige_weight_mode(Bool(py=py_call(b.bool, family_raw_get_or(obj, "weight", PythonObject(False)))))
    var lagbuf = List[Float32](length=nlags, fill=Float32(0.0))
    var svbuf = List[Float32](length=nlags, fill=Float32(0.0))
    var fitted = List[Float32](length=3, fill=Float32(0.0))
    var stat = List[Int64](length=4, fill=Int64(0))
    var eq = ExpFitRequest(n, d, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), nlags, vkind, nu,
                           geo_krige_fits(given is not None), wmode, GEO_LOSS_SOFT_L1, Int(lagbuf.unsafe_ptr()),
                           Int(svbuf.unsafe_ptr()), Int(fitted.unsafe_ptr()), Int(stat.unsafe_ptr()))
    var ewords = eq.write()
    _run(image, ewords)
    mods.released()
    b = mods.module("builtins")
    _ = ewords^
    var nl = Int(stat[3])
    # the bins that hold pairs (PyKrige's lags), copies of the request's words
    var lags = geo_list_head(lagbuf, nl)
    var sv = geo_list_head(svbuf, nl)
    var theta: List[Float32]
    if given is not None:
        theta = _variogram_parameters(given, vkind, b, who, nu)
    else:
        _fit_status(stat, obj, who)
        theta = fitted.copy()
    geo_check_params(vkind, theta[0], theta[1], theta[2], who)
    # drift (universal kriging)
    var linear = False
    var spec = List[PythonObject]()
    if kind == GEO_UNIVERSAL:
        var terms = args[5]
        if terms is not None:
            var nterms = Int(py=py_call(b.len, terms))
            for t in range(nterms):  # driver-loop: over the named drift terms
                var term = geo_drift_term(_text(terms[t], b), who)
                if term == GEO_DRIFT_REGIONAL_LINEAR:
                    linear = True
                elif term == GEO_DRIFT_SPECIFIED:
                    var sd = args[6]
                    _refuse_if(sd is None, who, "drift term 'specified' needs specified_drift")
                    var ns = Int(py=py_call(b.len, sd))
                    for s in range(ns):  # driver-loop: over the specified drifts
                        var arr = _vec(sd[s], "specified_drift", context)
                        geo_check_drift_values(_len(arr), n, who)
                        spec.append(arr)
    var m = geo_drift_m(kind, linear, len(spec), d)
    var fm = List[Float32](length=n * geo_drift_width(m), fill=Float32(0.0))
    var offset = Float32(0.0)
    var uses_mean = geo_krige_uses_mean(kind)
    if uses_mean:
        offset = _f32(args[4], b)
    if geo_krige_needs_prep(m, kind):
        # the drift rows and simple kriging's z - mean: a request on the image (RUN_PREP)
        _prep(image, pos, n, d, False, False, cxy, scaling, angle, m, linear, spec, fm, z, uses_mean, offset)
    # PACK: PyKrige's attributes, then the words every execute reads
    py_setattr(obj, "lags", _store_list(lags, context))
    py_setattr(obj, "semivariance", _store_list(sv, context))
    py_setattr(obj, "variogram_model_parameters", _store_list(theta, context))
    py_setattr(obj, "XCENTER", PythonObject(cx.cast[DType.float64]()))
    py_setattr(obj, "YCENTER", PythonObject(cy.cast[DType.float64]()))
    py_setattr(obj, "_geo_pos", _f32_array(pos, n, d, context))
    py_setattr(obj, "_geo_z", _store_list(z, context))
    py_setattr(obj, "_geo_fm", _f32_array(fm, n, geo_drift_width(m), context))
    py_setattr(obj, "_geo_words", Python.tuple(kind, vkind, nu, m, Int(linear), len(spec), offset.cast[DType.float64](),
                                              scaling.cast[DType.float64](), angle.cast[DType.float64](), Int(aniso)))
    py_setattr(obj, "_geo_factor", PythonObject(None))
    # fitted from construction (PyKrige fits in the constructor): `digest_` hashes the fields above
    # (bindings/mojolearn/_digest_rows_geostat.py); lane cov-nf-d, 2026-12-01
    py_setattr(obj, "_mojolearn_fitted", PythonObject(True))
    _ = za
    return PythonObject(None)


# ================================================================ GEO_OP_KRIGE_EXEC


def geo_krige_exec(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """execute: args = (model, style, points, mask, backend, n_closest_points, specified_drift_arrays)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var obj = args[0]
    var who = String(py_call(b.getattr, py_type(obj), PythonObject("__name__"))) + ".execute"
    var w = family_raw_get(obj, "_geo_words")
    var kind = Int(py=w[0])
    var vkind = Int(py=w[1])
    var nu = Int(py=w[2])
    var m = Int(py=w[3])
    var linear = Int(py=w[4]) != 0
    var n_spec = Int(py=w[5])
    var offset = geo_f32(Float64(py=w[6]))
    var scaling = geo_f32(Float64(py=w[7]))
    var angle = geo_f32(Float64(py=w[8]))
    var aniso = Int(py=w[9]) != 0
    var grid = geo_exec_style(_text(args[1], b), who)
    _refuse_if(args[3] is not None, who, "mask belongs to style 'masked', which is not available")
    geo_exec_check_backend(_text(args[4], b), who)
    var image = _image(family_raw_get(obj, "device"), "mojolearn." + who, context, b)
    var posa = family_raw_get(obj, "_geo_pos")
    var n = Int(py=posa.shape[0])
    var d = Int(py=posa.shape[1])
    var theta = _list(family_raw_get(obj, "variogram_model_parameters"), 3)
    var model = ModelWords(vkind, nu, theta[0], theta[1], theta[2])
    var exact = 1 if Bool(py=py_call(b.bool, family_raw_get_or(obj, "exact_values", PythonObject(True)))) else 0
    # the targets
    var pts = args[2]
    geo_exec_check_axes(Int(py=py_call(b.len, pts)), d, who)
    var axes = List[PythonObject]()
    var lens = List[Int]()
    for f in range(d):  # driver-loop: over the coordinate axes
        var name = String("xpoints") if f == 0 else (String("ypoints") if f == 1 else String("zpoints"))
        var arr = _vec(pts[f], name, context)
        lens.append(_len(arr))
        axes.append(arr)
    var nt = geo_exec_targets(lens, d, grid, who)
    # PACK's shape: the rank and axes RUN names (geo_exec_rank, geo_exec_dim)
    var rank = geo_exec_rank(d, grid)
    var shape = PythonObject(None)
    if rank == 3:
        shape = Python.tuple(geo_exec_dim(lens, rank, grid, nt, 0), geo_exec_dim(lens, rank, grid, nt, 1),
                             geo_exec_dim(lens, rank, grid, nt, 2))
    elif rank == 2:
        shape = Python.tuple(geo_exec_dim(lens, rank, grid, nt, 0), geo_exec_dim(lens, rank, grid, nt, 1))
    else:
        shape = Python.tuple(geo_exec_dim(lens, rank, grid, nt, 0))
    var axes_p = List[Int]()
    for f in range(d):  # driver-loop: over the coordinate axes (each address read once)
        axes_p.append(_addr(axes[f]))
    var tg = geo_target_rows(axes_p, lens, d, nt, grid)  # RUN: the target rows (grid: x fastest)
    _ = len(axes)  # the admitted axes own the words axes_p names: keep them alive past the copy
    var cxy = List[Float32](length=2, fill=Float32(0.0))
    if aniso:
        cxy[0] = Float64(py=family_raw_get(obj, "XCENTER")).cast[DType.float32]()
        cxy[1] = Float64(py=family_raw_get(obj, "YCENTER")).cast[DType.float32]()
    # the targets' drift rows
    var spec = List[PythonObject]()
    if n_spec > 0:
        var sa = args[6]
        geo_exec_check_spec_count(-1 if sa is None else Int(py=py_call(b.len, sa)), n_spec, who)
        for s in range(n_spec):  # driver-loop: over the specified drifts
            var arr = admit_family(sa[s], -1, "specified_drift_arrays", context, finite=True).array
            geo_exec_check_spec_size(Int(py=arr.size), nt, who)
            spec.append(arr)
    # the targets' anisotropy transform and drift rows: a request on the image (RUN_PREP)
    var f0 = List[Float32](length=nt * geo_drift_width(m), fill=Float32(0.0))
    if geo_exec_needs_prep(aniso, m):
        var none_z = List[Float32](length=1, fill=Float32(0.0))
        _prep(image, tg, nt, d, aniso, True, cxy, scaling, angle, m, linear, spec, f0, none_z, False, Float32(0.0))
    var zvals = family_array(shape, "<f4", context)
    var sig = family_array(shape, "<f4", context)
    var za = family_raw_get(obj, "_geo_z")
    var fma_ = family_raw_get(obj, "_geo_fm")
    var k_word = args[5]
    if k_word is not None:
        var k = Int(py=py_call(b.int, k_word))
        geo_exec_check_closest(k, m, n, who)
        var status = List[Int32](length=nt, fill=Int32(0))
        var lq = LocalRequest(n, d, _addr(posa), m, _addr(fma_), _addr(za), model.copy(), exact, offset, k, nt,
                              Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()), _addr(zvals), _addr(sig),
                              Int(status.unsafe_ptr()))
        var lwords = lq.write()
        _run(image, lwords)
        mods.released()
        _ = lwords^
        # every buffer the request names lives past _run (the local path returns below)
        _ = posa
        _ = fma_
        _ = za
        _ = len(tg)
        _ = len(f0)
        geo_exec_check_local_status(status, nt, who)
        return Python.tuple(zvals, sig)
    # global kriging: the factor of the data covariance, computed once per estimator and kept
    var factor = family_raw_get_or(obj, "_geo_factor", PythonObject(None))
    if factor is None:
        var w1 = m + 1
        var gr = family_array(Python.tuple(n, w1), "<f4", context)
        geo_factor_rhs(_addr(gr), _addr(fma_), _addr(za), n, m)  # RUN: [F | z], the words the solve overwrites
        _ = fma_  # the copy read these words: keep them alive past it
        _ = za
        var la = family_array(Python.tuple(max(m * m, 1)), "<f4", context)
        var beta = family_array(Python.tuple(geo_drift_width(m)), "<f4", context)
        var lmat = family_array(Python.tuple(n, n), "<f4", context)
        var info = List[Int64](length=1, fill=Int64(0))
        var fq = FactorRequest(n, d, _addr(posa), m, _addr(gr), model.copy(), _addr(lmat), _addr(beta), _addr(la),
                               Int(info.unsafe_ptr()))
        var fwords = fq.write()
        _run(image, fwords)
        mods.released()
        b = mods.module("builtins")
        _ = fwords^
        geo_exec_check_factor(info[0], who)
        factor = Python.tuple(lmat, gr, beta, la)
        py_setattr(obj, "_geo_factor", factor)
    var pq = PredictRequest(n, d, _addr(posa), m, _addr(factor[0]), _addr(factor[1]), _addr(factor[2]),
                            _addr(factor[3]), model.copy(), exact, offset, nt, Int(tg.unsafe_ptr()),
                            Int(f0.unsafe_ptr()), _addr(zvals), _addr(sig))
    var pwords = pq.write()
    _run(image, pwords)
    mods.released()
    _ = pwords^
    _ = len(tg)
    _ = len(f0)
    _ = posa
    _ = factor
    return Python.tuple(zvals, sig)


# ================================================================ the entry


def geo_vendor_used(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of VariogramModel and the kriging classes: args = (model,). The image their calls run on,
    selected as each operation selects it (`_image` over the model's `device`): "cpu" for the host column, else the
    GPU image's own vendor word (lane PYFIX-E, 2026-12-05). Metadata, no input."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var who = "mojolearn." + family_type_name(model)
    var image = _image(family_raw_get_or(model, "device", PythonObject(None)), who, context, b)
    return family_image_vendor(image, "geostat")


def geostat_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if op == GEO_OP_VARIO:
        return geo_vario(args, context)
    if op == GEO_OP_STANDARD_BINS:
        return geo_standard_bins(args, context)
    if op == GEO_OP_MODEL_FIT:
        return geo_model_fit(args, context)
    if op == GEO_OP_MODEL_EVAL:
        return geo_model_eval(args, context)
    if op == GEO_OP_KRIGE_INIT:
        return geo_krige_init(args, context)
    if op == GEO_OP_KRIGE_EXEC:
        return geo_krige_exec(args, context)
    if op == GEO_OP_VENDOR_USED:
        return geo_vendor_used(args, context)
    raise Error("RuntimeError: unknown native geostat operation " + String(op))


def x_geostat_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_geostat_call(op, args, context)`: one public geostat operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = geostat_call(op, args, context)
        return result.steal_data()
    except error:
        return geostat_python_error(error^)
