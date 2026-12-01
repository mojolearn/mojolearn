# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The geostat family's door (lane nf-kriging, 2026-12-01): `x_geostat_call(op, args, context)`, registered by the
family's host binding (bindings/geostat_host_door.mojo). Every public operation of python/mojolearn/geostat.py is
one call here.

UNPACK: every argument and constructor field, once, before any work: the coordinates and values as float32 words
(refused when not finite or of the wrong length), the options, the refusals of the parameters the reference
libraries document that are not available (by name, with the supported alternative), the `device` and from it the
image of the call. The coordinate work that is the same on every column (PyKrige's anisotropy transform, the drift
rows, the bin edges) is done here in Mojo with the family's pinned arithmetic, so both columns are handed the same
words. RUN: one request (geostat/run.mojo) on the host cores with the GIL released, or the GPU image's
`x_geostat_run`. PACK: float32 Arrays, int64 counts, tuples; the fitted attributes on the estimator.
No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_contains
from bindings.py_attr import py_attr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.admitted_family_door import admit_family
from bindings.family_common_pack import family_array
from bindings.native_error_class import error_without_class
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from providers.python.function_device_boundary_door import function_device_admit
from checks.numerics import identical_cos, identical_sin
from geostat.items import (
    FP, gadd, gsub, gmul, gdiv, gsqrt, gfma, model_gamma, model_cov, MODEL_NUGGET, MODEL_SPHERICAL,
    MODEL_EXPONENTIAL, MODEL_GAUSSIAN, MODEL_MATERN, NU_HALF, NU_THREE_HALVES, NU_FIVE_HALVES,
)
from geostat.fit import fit_variogram, pykrige_weights, GEO_LOSS_LINEAR, GEO_LOSS_SOFT_L1
from geostat.run import (
    Words, ModelWords, RangeRequest, VarioRequest, FactorRequest, PredictRequest, LocalRequest, run_host,
)

#: The operation words of `x_geostat_call(op, args, context)`; python/mojolearn/_geostat_door.py spells the same.
comptime GEO_OP_VARIO = 0
comptime GEO_OP_STANDARD_BINS = 1
comptime GEO_OP_MODEL_FIT = 2
comptime GEO_OP_MODEL_EVAL = 3
comptime GEO_OP_KRIGE_INIT = 4
comptime GEO_OP_KRIGE_EXEC = 5

#: the kriging kinds of GEO_OP_KRIGE_INIT
comptime GEO_SIMPLE = 0
comptime GEO_ORDINARY = 1
comptime GEO_UNIVERSAL = 2

#: every operation with a pair pass or a kriging system runs on the host cores and on the device
comptime _GEO_HAS_GPU = True

#: pi / 180 (PyKrige's anisotropy angle is in degrees)
comptime _DEG = Float32(0.017453292519943295)


# ================================================================ errors, devices, RUN


def geostat_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a geostat error: the class its text names, once without the prefix (ValueError for a
    text that names none), as every family door maps it."""
    if String(error) == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error^)
    if String(error).startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if String(error).startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    if String(error).startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if String(error).startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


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
    """RUN of a request: on the host cores with the GIL released, or the GPU image's `x_geostat_run` (it releases
    the GIL itself and returns None or the error's text). The request words and every buffer they name stay alive
    in the caller through this call."""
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
    var got = py_call(py_attr(image, "x_geostat_run"), PythonObject(words.address()), PythonObject(words.count()))
    if got is not None:
        raise Error(String(got))


# ================================================================ UNPACK helpers


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


def _addr(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


def _text(value: PythonObject, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        return String("")
    return String(value)


def _f32(value: PythonObject, b: PythonObject) raises -> Float32:
    return Float64(py=py_call(b.float, value)).cast[DType.float32]()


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
    var p = _fp(_addr(arr))
    for i in range(len(values)):  # PACK: the words of a short result
        p.unsafe_store(i, values[i])
    return arr


def _list(array: PythonObject, count: Int) raises -> List[Float32]:
    var p = _fp(_addr(array))
    var out_values = List[Float32](length=count, fill=Float32(0.0))
    for i in range(count):  # UNPACK: the words of a short admitted input
        out_values[i] = p.unsafe_load(i)
    return out_values^


def _model_kind(word: String, who: String) raises -> Int:
    if word == "nugget":
        return MODEL_NUGGET
    if word == "spherical":
        return MODEL_SPHERICAL
    if word == "exponential":
        return MODEL_EXPONENTIAL
    if word == "gaussian":
        return MODEL_GAUSSIAN
    if word == "matern":
        return MODEL_MATERN
    if word == "linear" or word == "power" or word == "hole-effect":
        raise Error("ValueError: " + who + ": variogram_model '" + word + "' is unbounded or periodic and has no "
                    + "covariance; kriging here solves the covariance form. Use 'spherical', 'exponential', "
                    + "'gaussian', 'matern' or 'nugget'")
    if word == "custom":
        raise Error("ValueError: " + who + ": variogram_model 'custom' calls a Python function during the "
                    + "computation, which is not available. Use one of 'spherical', 'exponential', 'gaussian', "
                    + "'matern' or 'nugget'")
    raise Error("ValueError: " + who + ": unknown variogram_model '" + word + "'; use 'spherical', 'exponential', "
                + "'gaussian', 'matern' or 'nugget'")


def _nu_code(value: PythonObject, b: PythonObject, who: String) raises -> Int:
    var nu = Float64(py=py_call(b.float, value))
    if nu == 0.5:
        return NU_HALF
    if nu == 1.5:
        return NU_THREE_HALVES
    if nu == 2.5:
        return NU_FIVE_HALVES
    raise Error("ValueError: " + who + ": nu must be 0.5, 1.5 or 2.5 (the Matern closed forms), got " + String(nu))


def _refuse_if(cond: Bool, who: String, text: String) raises:
    if cond:
        raise Error("ValueError: " + who + ": " + text)


def _pos_rows(source: PythonObject, who: String, context: PythonObject, mut n: Int, mut d: Int) raises -> List[Float32]:
    """GSTools' `pos`: an array of shape (dim, n) (or one coordinate array of shape (n,) for dim 1), as n x dim
    row-major float32 words."""
    var ax = admit_family(source, -1, "pos", context, finite=True)
    var p = _fp(ax.address)
    if ax.ndim <= 1:
        d = 1
        n = ax.rows
    else:
        d = ax.rows
        n = ax.cols
    var rows = List[Float32](length=n * d, fill=Float32(0.0))
    for f in range(d):  # UNPACK: (dim, n) -> (n, dim), a copy of the admitted words
        for i in range(n):
            rows[i * d + f] = p.unsafe_load(f * n + i)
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
        var len_f = _len(arr)
        if n < 0:
            n = len_f
        elif len_f != n:
            raise Error("ValueError: " + who + ": the coordinate arrays must have one length, got " + String(n)
                        + " and " + String(len_f))
        arrays.append(arr)
    var rows = List[Float32](length=n * d, fill=Float32(0.0))
    for f in range(d):  # UNPACK: the coordinate arrays interleaved into rows
        var p = _fp(_addr(arrays[f]))
        for i in range(n):
            rows[i * d + f] = p.unsafe_load(i)
    return rows^


def _anisotropy(mut rows: List[Float32], n: Int, cx: Float32, cy: Float32, scaling: Float32, angle: Float32):
    """PyKrige's `_adjust_for_anisotropy` in two dimensions: about the centre (cx, cy), rotate by -angle (degrees)
    and stretch the second axis by `scaling`: x' = cos a dx + sin a dy + cx, y' = s (cos a dy - sin a dx) + cy."""
    var a = gmul(angle, _DEG)
    var ca = identical_cos(a)
    var sa = identical_sin(a)
    for i in range(n):  # the transform of each point (host Mojo, the same words on every column)
        var dx = gsub(rows[i * 2], cx)
        var dy = gsub(rows[i * 2 + 1], cy)
        var xr = gfma(sa, dy, gmul(ca, dx))
        var yr = gsub(gmul(ca, dy), gmul(sa, dx))
        rows[i * 2] = gadd(xr, cx)
        rows[i * 2 + 1] = gadd(gmul(scaling, yr), cy)


def _f32_array(rows: List[Float32], r: Int, c: Int, context: PythonObject) raises -> PythonObject:
    var arr = family_array(Python.tuple(r, c), "<f4", context)
    var p = _fp(_addr(arr))
    for i in range(r * c):  # PACK: the words of a kept input
        p.unsafe_store(i, rows[i])
    return arr


# ================================================================ GEO_OP_STANDARD_BINS and GEO_OP_VARIO


def _standard_edges(rows: List[Float32], n: Int, d: Int, bin_no: Int, max_dist: Float32) -> List[Float32]:
    """GSTools' `standard_bins`: bin_no + 1 edges from 0 to max_dist evenly (the last edge is max_dist itself);
    max_dist defaults (< 0) to half the diagonal of the points' bounding box, bin_no (< 0) to Sturges' rule
    ceil(log2 n) + 1 (exact in integers)."""
    var md = max_dist
    if md < Float32(0.0):
        var diag2 = Float32(0.0)
        for f in range(d):  # driver-loop: over the coordinate axes
            var mn = rows[f]
            var mx = rows[f]
            for i in range(n):
                var v = rows[i * d + f]
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
            var w = gsub(mx, mn)
            diag2 = gfma(w, w, diag2)
        md = gmul(Float32(0.5), gsqrt(diag2))
    var nb = bin_no
    if nb < 1:
        var c = 0
        while (1 << c) < n:
            c += 1
        nb = c + 1
    var step = gdiv(md, Float32(nb))
    var edges = List[Float32](length=nb + 1, fill=Float32(0.0))
    for k in range(nb):
        edges[k] = gmul(step, Float32(k))
    edges[nb] = md
    return edges^


# CPU ONLY (lane cov-nf-d, 2026-12-01): `standard_bins` has no `device` (GSTools has none): its work is one bounding
# box scan of the points and bin_no + 1 multiplies, done here in the door with the family's pinned arithmetic, so
# both sides of a process run this same code and give the same edges (fn-geostat-variogram records it).
def geo_standard_bins(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """standard_bins: args = (pos, dim, latlon, mesh_type, field_shape, max_dist, bin_no)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("standard_bins")
    _refuse_if(Bool(py=py_call(b.bool, args[2])), who, "latlon=True (great-circle distances) is not available; "
               + "pass projected coordinates")
    _refuse_if(_text(args[3], b) != "unstructured", who, "mesh_type must be 'unstructured'; pass the points of a "
               + "structured mesh as pos")
    _refuse_if(args[4] is not None, who, "field_shape belongs to mesh_type 'structured', which is not available")
    var md = Float32(-1.0)
    if args[5] is not None:
        md = _f32(args[5], b)
        _refuse_if(not (md > Float32(0.0)), who, "max_dist must be positive")
    var nb = -1
    if args[6] is not None:
        nb = Int(py=py_call(b.int, args[6]))
        _refuse_if(nb < 1, who, "bin_no must be at least 1")
    var n = 0
    var d = 0
    var rows = List[Float32]()
    if md < Float32(0.0) or nb < 1:
        _refuse_if(args[0] is None, who, "pos is needed unless max_dist and bin_no are both given")
        rows = _pos_rows(args[0], who, context, n, d)
    var edges = _standard_edges(rows, n, d, nb, md)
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
    var no_data = Float64(py=py_call(b.float, args[13]))
    _refuse_if(no_data == no_data, who, "no_data must be NaN; the field must be finite (a NaN is refused)")
    _refuse_if(args[14] is not None, who, "mask is not available; pass the unmasked points")
    _refuse_if(_text(args[15], b) != "unstructured", who, "mesh_type must be 'unstructured'")
    _refuse_if(args[16] is not None or args[17] is not None or args[18] is not None, who,
               "mean, normalizer and trend are not available; pass the residual field")
    _refuse_if(Bool(py=py_call(b.bool, args[19])), who, "fit_normalizer is not available")
    var estimator = _text(args[3], b)
    var cressie = 0
    if estimator == "cressie":
        cressie = 1
    elif estimator != "matheron":
        raise Error("ValueError: vario_estimate: estimator must be 'matheron' or 'cressie'")
    var image = _image(args[9], "mojolearn." + who, context, b)
    var n = 0
    var d = 0
    var rows = _pos_rows(args[0], who, context, n, d)
    _refuse_if(n < 2, who, "pos must hold at least two points")
    var field = _vec(args[1], "field", context)
    _refuse_if(_len(field) != n, who, "field has " + String(_len(field)) + " values for " + String(n) + " points")
    var edges = List[Float32]()
    if args[2] is None:
        edges = _standard_edges(rows, n, d, -1, Float32(-1.0))
    else:
        var ea = _vec(args[2], "bin_edges", context)
        edges = _list(ea, _len(ea))
    var nb = len(edges) - 1
    _refuse_if(nb < 1, who, "bin_edges must hold at least two edges")
    for k in range(nb):
        _refuse_if(not (edges[k] < edges[k + 1]), who, "bin_edges must be strictly increasing")
    # directions: unit vectors (groups x d); none is the isotropic variogram (one group that takes every pair)
    _refuse_if(args[4] is not None and args[5] is not None, who, "give direction or angles, not both")
    var iso = 1
    var groups = 1
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    if args[5] is not None:
        _refuse_if(d != 2, who, "angles describe a direction in two dimensions; give direction vectors in "
                   + String(d))
        var aa = admit_family(args[5], -1, "angles", context, finite=True).array
        var na = Int(py=aa.size)
        var ap = _fp(_addr(aa))
        iso = 0
        groups = na
        dirs = List[Float32](length=na * 2, fill=Float32(0.0))
        for g in range(na):
            dirs[g * 2] = identical_cos(ap.unsafe_load(g))
            dirs[g * 2 + 1] = identical_sin(ap.unsafe_load(g))
    elif args[4] is not None:
        var da = admit_family(args[4], -1, "direction", context, finite=True)
        var nd = 1 if da.ndim <= 1 else da.rows
        var dw = da.rows if da.ndim <= 1 else da.cols
        _refuse_if(dw != d, who, "each direction must have " + String(d) + " components")
        var dp = _fp(da.address)
        iso = 0
        groups = nd
        dirs = List[Float32](length=nd * d, fill=Float32(0.0))
        for g in range(nd):
            var nrm2 = Float32(0.0)
            for f in range(d):
                var v = dp.unsafe_load(g * d + f)
                nrm2 = gfma(v, v, nrm2)
            _refuse_if(not (nrm2 > Float32(0.0)), who, "a direction vector must not be zero")
            var nrm = gsqrt(nrm2)
            for f in range(d):
                dirs[g * d + f] = gdiv(dp.unsafe_load(g * d + f), nrm)
        _ = da.array
    var tol = _f32(args[6], b)
    _refuse_if(not (tol > Float32(0.0)), who, "angles_tol must be positive")
    var bw2 = Float32(0.0)
    var use_bw = 0
    if args[7] is not None:
        var bw = _f32(args[7], b)
        _refuse_if(not (bw > Float32(0.0)), who, "bandwidth must be positive")
        bw2 = gmul(bw, bw)
        use_bw = 1
    var cells = groups * nb
    var gshape = Python.tuple(cells) if iso != 0 else Python.tuple(groups, nb)
    var gamma = family_array(gshape, "<f4", context)
    var mean_h = _out(cells, context)
    var counts = family_array(gshape, "<i8", context)
    var req = VarioRequest(n, d, Int(rows.unsafe_ptr()), _addr(field), nb, Int(edges.unsafe_ptr()), groups, iso,
                           Int(dirs.unsafe_ptr()), identical_cos(tol), bw2, use_bw, cressie, _addr(gamma),
                           _addr(mean_h), _addr(counts))
    var words = req.write()
    _run(image, words)
    mods.released()
    _ = words^
    _ = len(rows)
    _ = len(dirs)
    _ = field
    b = mods.module("builtins")
    var centers = List[Float32](length=nb, fill=Float32(0.0))
    for k in range(nb):
        centers[k] = gmul(Float32(0.5), gadd(edges[k], edges[k + 1]))
    var bc = _store_list(centers, context)
    if Bool(py=py_call(b.bool, args[8])):
        return Python.tuple(bc, gamma, counts)
    return Python.tuple(bc, gamma)


# ================================================================ GEO_OP_MODEL_FIT and GEO_OP_MODEL_EVAL


def _model_params(model: PythonObject, b: PythonObject) raises -> ModelWords:
    """The parameters of a VariogramModel: the fitted ones when fit has run, else the constructor's."""
    var who = String("VariogramModel")
    var kind = _model_kind(_text(family_raw_get(model, "model"), b), who)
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
    _check_params(kind, psill, rng, nugget, who)
    return ModelWords(kind, nu, psill, rng, nugget)


def _check_params(kind: Int, psill: Float32, rng: Float32, nugget: Float32, who: String) raises:
    _refuse_if(not (psill >= Float32(0.0)) or not (nugget >= Float32(0.0)), who,
               "psill and nugget must be finite and non-negative")
    _refuse_if(kind != MODEL_NUGGET and not (rng > Float32(0.0)), who, "range must be positive")
    _refuse_if(psill > Float32(3.0e38) or rng > Float32(3.0e38) or nugget > Float32(3.0e38), who,
               "psill, range and nugget must be finite")


def _fit_lags(lags: List[Float32], sv: List[Float32], weights: List[Float32], kind: Int, nu: Int, loss: Int,
              model: PythonObject, who: String) raises -> List[Float32]:
    """The fit and its attributes on `model`; returns (psill, range, nugget)."""
    var res = fit_variogram(kind, nu, lags, sv, weights, loss)
    py_setattr(model, "n_iter_", PythonObject(res.iterations))
    py_setattr(model, "converged_", PythonObject(res.converged))
    return res.theta.copy()


# CPU ONLY (lane cov-nf-d, 2026-12-01): `VariogramModel` has no `device` (PyKrige's model functions have none). The
# fit is a sequential Levenberg-Marquardt over a few lags (geostat/fit.mojo, one step after another, each decided
# on the last), and `variogram` / `covariance` evaluate a few distances with the same `model_gamma` / `model_cov`
# bodies the kernels call; both run here in the door, the same code on both sides of a process
# (fn-geostat-fit records it).
def geo_model_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """VariogramModel.fit: args = (model, lags, semivariance, weights)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("VariogramModel.fit")
    var model = args[0]
    var kind = _model_kind(_text(family_raw_get(model, "model"), b), who)
    var nu = _nu_code(family_raw_get(model, "nu"), b, who)
    var loss_word = _text(family_raw_get(model, "loss"), b)
    var loss = GEO_LOSS_SOFT_L1
    if loss_word == "linear":
        loss = GEO_LOSS_LINEAR
    elif loss_word != "soft_l1":
        raise Error("ValueError: " + who + ": loss must be 'soft_l1' or 'linear'")
    var weight = Bool(py=py_call(b.bool, family_raw_get(model, "weight")))
    var la = _vec(args[1], "lags", context)
    var sa = _vec(args[2], "semivariance", context)
    var nl = _len(la)
    _refuse_if(_len(sa) != nl, who, "lags and semivariance must have one length")
    _refuse_if(nl < 1, who, "lags must hold at least one value")
    var lags = _list(la, nl)
    var sv = _list(sa, nl)
    var weights = List[Float32](length=nl, fill=Float32(1.0))
    if args[3] is not None:
        _refuse_if(weight, who, "give weights or weight=True, not both")
        var wa = _vec(args[3], "weights", context)
        _refuse_if(_len(wa) != nl, who, "weights must have one value per lag")
        weights = _list(wa, nl)
        for i in range(nl):
            _refuse_if(not (weights[i] >= Float32(0.0)), who, "weights must be non-negative")
    elif weight:
        weights = pykrige_weights(lags)
    var theta = _fit_lags(lags, sv, weights, kind, nu, loss, model, who)
    py_setattr(model, "psill_", PythonObject(theta[0].cast[DType.float64]()))
    py_setattr(model, "range_", PythonObject(theta[1].cast[DType.float64]()))
    py_setattr(model, "nugget_", PythonObject(theta[2].cast[DType.float64]()))
    py_setattr(model, "sill_", PythonObject(gadd(theta[0], theta[2]).cast[DType.float64]()))
    py_setattr(model, "variogram_model_parameters_", _store_list(theta, context))
    return model


def geo_model_eval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """VariogramModel.variogram (which 0) and .covariance (which 1): args = (model, h, which)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var mw = _model_params(args[0], b)
    var which = Int(py=py_call(b.int, args[2]))
    var ha = admit_family(args[1], -1, "h", context, finite=True).array
    var count = Int(py=ha.size)
    var hp = _fp(_addr(ha))
    var res = family_array(ha.shape, "<f4", context)
    var rp = _fp(_addr(res))
    for i in range(count):  # the model at each distance (host Mojo; a few values per call)
        var h = hp.unsafe_load(i)
        _refuse_if(h < Float32(0.0), "VariogramModel", "distances must be non-negative")
        if which == 0:
            rp.unsafe_store(i, model_gamma(mw.kind, mw.nu, mw.psill, mw.rng, mw.nugget, h))
        elif h == Float32(0.0):
            rp.unsafe_store(i, mw.sill())
        else:
            rp.unsafe_store(i, model_cov(mw.kind, mw.nu, mw.psill, mw.rng, h))
    return res


# ================================================================ GEO_OP_KRIGE_INIT


def _variogram_parameters(value: PythonObject, kind: Int, b: PythonObject, who: String,
                          mut nu: Int) raises -> List[Float32]:
    """PyKrige's `variogram_parameters`: a list [psill, range, nugget] ([nugget] for the pure nugget; a fourth
    entry nu for Matern), or a dict with 'psill' or 'sill', 'range', 'nugget' (and 'nu')."""
    var out_p: List[Float32] = [Float32(0.0), Float32(1.0), Float32(0.0)]
    if py_type(value) is b.dict:
        if kind == MODEL_NUGGET:
            _refuse_if(not py_contains(value, PythonObject("nugget")), who, "variogram_parameters needs 'nugget'")
            out_p[2] = _f32(value[PythonObject("nugget")], b)
            return out_p^
        _refuse_if(not py_contains(value, PythonObject("range")) or not py_contains(value, PythonObject("nugget")),
                   who, "variogram_parameters needs 'range' and 'nugget'")
        var has_psill = py_contains(value, PythonObject("psill"))
        var has_sill = py_contains(value, PythonObject("sill"))
        _refuse_if(has_psill == has_sill, who, "variogram_parameters needs one of 'psill' and 'sill'")
        out_p[1] = _f32(value[PythonObject("range")], b)
        out_p[2] = _f32(value[PythonObject("nugget")], b)
        if has_psill:
            out_p[0] = _f32(value[PythonObject("psill")], b)
        else:
            out_p[0] = gsub(_f32(value[PythonObject("sill")], b), out_p[2])
        if py_contains(value, PythonObject("nu")):
            nu = _nu_code(value[PythonObject("nu")], b, who)
        return out_p^
    var count = Int(py=py_call(b.len, value))
    if kind == MODEL_NUGGET:
        _refuse_if(count != 1, who, "variogram_parameters for 'nugget' is [nugget]")
        out_p[2] = _f32(value[0], b)
        return out_p^
    _refuse_if(count != 3 and not (count == 4 and kind == MODEL_MATERN), who,
               "variogram_parameters is [psill, range, nugget] (and nu for 'matern')")
    out_p[0] = _f32(value[0], b)
    out_p[1] = _f32(value[1], b)
    out_p[2] = _f32(value[2], b)
    if count == 4:
        nu = _nu_code(value[3], b, who)
    return out_p^


def _drift_rows(pos: List[Float32], n: Int, d: Int, kind: Int, linear: Bool, spec: List[PythonObject]) raises -> List[Float32]:
    """The drift rows (n x m): simple kriging has none; ordinary and universal kriging the constant 1, then the
    coordinates (PyKrige's 'regional_linear', on the adjusted coordinates), then each specified drift."""
    var m = _drift_m(kind, linear, len(spec), d)
    var f = List[Float32](length=n * max(m, 1), fill=Float32(0.0))
    if m == 0:
        return f^
    var spec_p = List[Int]()
    for sidx in range(len(spec)):  # driver-loop: over the specified drifts (each address read once)
        spec_p.append(_addr(spec[sidx]))
    for i in range(n):  # UNPACK: the drift rows, copies of admitted words
        var c = 0
        f[i * m] = Float32(1.0)
        c = 1
        if linear:
            for k in range(d):
                f[i * m + c] = pos[i * d + k]
                c += 1
        for s in range(len(spec)):
            f[i * m + c] = _fp(spec_p[s]).unsafe_load(i)
            c += 1
    return f^


def _drift_m(kind: Int, linear: Bool, n_spec: Int, d: Int) -> Int:
    if kind == GEO_SIMPLE:
        return 0
    var m = 1
    if linear:
        m += d
    return m + n_spec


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
            var want = Float64(1.0) if u < 2 else Float64(0.0)
            _refuse_if(Float64(py=py_call(b.float, v)) != want, who, "three-dimensional anisotropy is not "
                       + "available; transform the coordinates before kriging")
    var vkind = _model_kind(_text(family_raw_get(obj, "variogram_model"), b), who)
    var image = _image(family_raw_get(obj, "device"), "mojolearn." + who, context, b)
    var n = 0
    var d = 0
    var pos = _coords(args[2], who, context, b, n, d)
    _refuse_if(n < 2, who, "at least two data points are needed")
    var za = _vec(args[3], "z" if d == 2 else "val", context)
    _refuse_if(_len(za) != n, who, "the values have " + String(_len(za)) + " entries for " + String(n) + " points")
    var z = _list(za, n)
    # anisotropy (two dimensions; the three-dimensional angles are not available)
    var scaling = _f32(family_raw_get_or(obj, "anisotropy_scaling", PythonObject(1.0)), b)
    var angle = _f32(family_raw_get_or(obj, "anisotropy_angle", PythonObject(0.0)), b)
    var cx = Float32(0.0)
    var cy = Float32(0.0)
    var aniso = not (scaling == Float32(1.0) and angle == Float32(0.0))
    if aniso:
        _refuse_if(d != 2, who, "anisotropy is available in two dimensions only")
        _refuse_if(not (scaling > Float32(0.0)), who, "anisotropy_scaling must be positive")
        var xmn = pos[0]
        var xmx = pos[0]
        var ymn = pos[1]
        var ymx = pos[1]
        for i in range(n):
            xmn = min(xmn, pos[i * 2])
            xmx = max(xmx, pos[i * 2])
            ymn = min(ymn, pos[i * 2 + 1])
            ymx = max(ymx, pos[i * 2 + 1])
        cx = gmul(Float32(0.5), gadd(xmx, xmn))
        cy = gmul(Float32(0.5), gadd(ymx, ymn))
        _anisotropy(pos, n, cx, cy, scaling, angle)
    # the experimental variogram (PyKrige's bins: nlags even bins from the smallest to the largest pair distance,
    # the last edge 0.001 past it; the lags are the mean distances of the bins that hold pairs)
    var nlags = Int(py=py_call(b.int, family_raw_get_or(obj, "nlags", PythonObject(6))))
    _refuse_if(nlags < 1, who, "nlags must be at least 1")
    var range2 = List[Float32](length=2, fill=Float32(0.0))
    var rq = RangeRequest(n, d, Int(pos.unsafe_ptr()), Int(range2.unsafe_ptr()))
    var rwords = rq.write()
    _run(image, rwords)
    mods.released()
    b = mods.module("builtins")
    var dmin = range2[0]
    var dmax = range2[1]
    var dd = gdiv(gsub(dmax, dmin), Float32(nlags))
    var edges = List[Float32](length=nlags + 1, fill=Float32(0.0))
    for k in range(nlags):
        edges[k] = gfma(Float32(k), dd, dmin)
    edges[nlags] = gadd(dmax, Float32(0.001))
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    var gamma = List[Float32](length=nlags, fill=Float32(0.0))
    var mean_h = List[Float32](length=nlags, fill=Float32(0.0))
    var counts = List[Int64](length=nlags, fill=Int64(0))
    var vq = VarioRequest(n, d, Int(pos.unsafe_ptr()), Int(z.unsafe_ptr()), nlags, Int(edges.unsafe_ptr()), 1, 1,
                          Int(dirs.unsafe_ptr()), Float32(0.0), Float32(0.0), 0, 0, Int(gamma.unsafe_ptr()),
                          Int(mean_h.unsafe_ptr()), Int(counts.unsafe_ptr()))
    var vwords = vq.write()
    _run(image, vwords)
    mods.released()
    b = mods.module("builtins")
    var lags = List[Float32]()
    var sv = List[Float32]()
    for k in range(nlags):
        if counts[k] > 0:
            lags.append(mean_h[k])
            sv.append(gamma[k])
    # the model's parameters: given, or fitted (PyKrige's soft_l1 least squares, logistic weights with weight=True)
    var nu = NU_THREE_HALVES
    var given = family_raw_get_or(obj, "variogram_parameters", PythonObject(None))
    var theta: List[Float32]
    if given is not None:
        theta = _variogram_parameters(given, vkind, b, who, nu)
    else:
        _refuse_if(len(lags) < 1, who, "no pair falls in a lag bin; give variogram_parameters")
        var weights = List[Float32](length=len(lags), fill=Float32(1.0))
        if Bool(py=py_call(b.bool, family_raw_get_or(obj, "weight", PythonObject(False)))):
            weights = pykrige_weights(lags)
        theta = _fit_lags(lags, sv, weights, vkind, nu, GEO_LOSS_SOFT_L1, obj, who)
    _check_params(vkind, theta[0], theta[1], theta[2], who)
    # drift (universal kriging)
    var linear = False
    var spec = List[PythonObject]()
    if kind == GEO_UNIVERSAL:
        var terms = args[5]
        if terms is not None:
            var nterms = Int(py=py_call(b.len, terms))
            for t in range(nterms):  # driver-loop: over the named drift terms
                var term = _text(terms[t], b)
                if term == "regional_linear":
                    linear = True
                elif term == "specified":
                    var sd = args[6]
                    _refuse_if(sd is None, who, "drift term 'specified' needs specified_drift")
                    var ns = Int(py=py_call(b.len, sd))
                    for s in range(ns):
                        var arr = _vec(sd[s], "specified_drift", context)
                        _refuse_if(_len(arr) != n, who, "each specified drift needs one value per data point")
                        spec.append(arr)
                elif term == "point_log" or term == "external_Z":
                    raise Error("ValueError: " + who + ": drift term '" + term + "' is not available; give its "
                                + "values at the data and the targets as a 'specified' drift")
                elif term == "functional":
                    raise Error("ValueError: " + who + ": drift term 'functional' calls Python functions during "
                                + "the computation, which is not available; give its values as a 'specified' drift")
                else:
                    raise Error("ValueError: " + who + ": unknown drift term '" + term + "'")
    var m = _drift_m(kind, linear, len(spec), d)
    var fm = _drift_rows(pos, n, d, kind, linear, spec)
    var offset = Float32(0.0)
    if kind == GEO_SIMPLE:
        offset = _f32(args[4], b)
        for i in range(n):  # simple kriging works on z - mean
            z[i] = gsub(z[i], offset)
    # PACK: PyKrige's attributes, then the words every execute reads
    py_setattr(obj, "lags", _store_list(lags, context))
    py_setattr(obj, "semivariance", _store_list(sv, context))
    py_setattr(obj, "variogram_model_parameters", _store_list(theta, context))
    py_setattr(obj, "XCENTER", PythonObject(cx.cast[DType.float64]()))
    py_setattr(obj, "YCENTER", PythonObject(cy.cast[DType.float64]()))
    py_setattr(obj, "_geo_pos", _f32_array(pos, n, d, context))
    py_setattr(obj, "_geo_z", _store_list(z, context))
    py_setattr(obj, "_geo_fm", _f32_array(fm, n, max(m, 1), context))
    py_setattr(obj, "_geo_words", Python.tuple(kind, vkind, nu, m, Int(linear), len(spec), offset.cast[DType.float64](),
                                              scaling.cast[DType.float64](), angle.cast[DType.float64](), Int(aniso)))
    py_setattr(obj, "_geo_factor", PythonObject(None))
    # fitted from construction (PyKrige fits in the constructor): `digest_` hashes the fields above
    # (python/mojolearn/_digest_rows_geostat.py); lane cov-nf-d, 2026-12-01
    py_setattr(obj, "_mojolearn_fitted", PythonObject(True))
    _ = rwords^
    _ = vwords^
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
    var offset = Float64(py=w[6]).cast[DType.float32]()
    var scaling = Float64(py=w[7]).cast[DType.float32]()
    var angle = Float64(py=w[8]).cast[DType.float32]()
    var aniso = Int(py=w[9]) != 0
    var style = _text(args[1], b)
    _refuse_if(style == "masked", who, "style 'masked' returns masked arrays, which are not available; use 'grid' "
               + "or 'points' and mask the result")
    _refuse_if(style != "grid" and style != "points", who, "style must be 'grid' or 'points'")
    _refuse_if(args[3] is not None, who, "mask belongs to style 'masked', which is not available")
    var backend = _text(args[4], b)
    _refuse_if(backend != "vectorized" and backend != "loop" and backend != "C", who,
               "backend must be 'vectorized', 'loop' or 'C'")
    var image = _image(family_raw_get(obj, "device"), "mojolearn." + who, context, b)
    var posa = family_raw_get(obj, "_geo_pos")
    var n = Int(py=posa.shape[0])
    var d = Int(py=posa.shape[1])
    var theta = _list(family_raw_get(obj, "variogram_model_parameters"), 3)
    var model = ModelWords(vkind, nu, theta[0], theta[1], theta[2])
    var exact = 1 if Bool(py=py_call(b.bool, family_raw_get_or(obj, "exact_values", PythonObject(True)))) else 0
    # the targets
    var pts = args[2]
    _refuse_if(Int(py=py_call(b.len, pts)) != d, who, "give " + String(d) + " coordinate arrays of points")
    var axes = List[PythonObject]()
    var lens = List[Int]()
    for f in range(d):  # driver-loop: over the coordinate axes
        var name = String("xpoints") if f == 0 else (String("ypoints") if f == 1 else String("zpoints"))
        var arr = _vec(pts[f], name, context)
        lens.append(_len(arr))
        axes.append(arr)
    var nt = 1
    var shape = PythonObject(None)
    if style == "grid":
        for f in range(d):
            nt *= lens[f]
        if d == 2:
            shape = Python.tuple(lens[1], lens[0])
        elif d == 3:
            shape = Python.tuple(lens[2], lens[1], lens[0])
        else:
            shape = Python.tuple(lens[0])
    else:
        nt = lens[0]
        for f in range(d):
            _refuse_if(lens[f] != nt, who, "the point arrays must have one length")
        shape = Python.tuple(nt)
    _refuse_if(nt < 1, who, "there must be at least one point")
    var grid = style == "grid"
    var axes_p = List[Int]()
    for f in range(d):  # driver-loop: over the coordinate axes (each address read once)
        axes_p.append(_addr(axes[f]))
    var tg = List[Float32](length=nt * d, fill=Float32(0.0))
    for t in range(nt):  # UNPACK: the target rows (grid: x fastest), copies of admitted words
        var rest = t
        for f in range(d):
            var ix = rest % lens[f] if grid else t
            if grid:
                rest = rest // lens[f]
            tg[t * d + f] = _fp(axes_p[f]).unsafe_load(ix)
    if aniso:
        _anisotropy(tg, nt, Float64(py=family_raw_get(obj, "XCENTER")).cast[DType.float32](),
                    Float64(py=family_raw_get(obj, "YCENTER")).cast[DType.float32](), scaling, angle)
    # the targets' drift rows
    var spec = List[PythonObject]()
    if n_spec > 0:
        var sa = args[6]
        _refuse_if(sa is None or Int(py=py_call(b.len, sa)) != n_spec, who, "give one specified_drift_arrays "
                   + "entry per specified drift (" + String(n_spec) + ")")
        for s in range(n_spec):
            var arr = admit_family(sa[s], -1, "specified_drift_arrays", context, finite=True).array
            _refuse_if(Int(py=arr.size) != nt, who, "each specified drift array needs one value per point")
            spec.append(arr)
    var f0 = _drift_rows(tg, nt, d, kind, linear, spec)
    var zvals = family_array(shape, "<f4", context)
    var sig = family_array(shape, "<f4", context)
    var za = family_raw_get(obj, "_geo_z")
    var fma_ = family_raw_get(obj, "_geo_fm")
    var k_word = args[5]
    if k_word is not None:
        var k = Int(py=py_call(b.int, k_word))
        _refuse_if(k < max(m + 1, 1) or k > n, who, "n_closest_points must be between " + String(max(m + 1, 1))
                   + " and the number of data points (" + String(n) + ")")
        var status = List[Int32](length=nt, fill=Int32(0))
        var lq = LocalRequest(n, d, _addr(posa), m, _addr(fma_), _addr(za), model.copy(), exact, offset, k, nt,
                              Int(tg.unsafe_ptr()), Int(f0.unsafe_ptr()), _addr(zvals), _addr(sig),
                              Int(status.unsafe_ptr()))
        var lwords = lq.write()
        _run(image, lwords)
        mods.released()
        _ = lwords^
        for t in range(nt):  # the status words of the targets' systems
            if status[t] != 0:
                raise Error("ValueError: " + who + ": the local system of point " + String(t) + " is not positive "
                            + "definite (coincident data points need a nugget, or the drift terms are dependent "
                            + "among its neighbours)")
        return Python.tuple(zvals, sig)
    # global kriging: the factor of the data covariance, computed once per estimator and kept
    var factor = family_raw_get_or(obj, "_geo_factor", PythonObject(None))
    if factor is None:
        var w1 = m + 1
        var gr = family_array(Python.tuple(n, w1), "<f4", context)
        var grp = _fp(_addr(gr))
        var fp_ = _fp(_addr(fma_))
        var zp = _fp(_addr(za))
        for i in range(n):  # UNPACK: [F | z], a copy of the kept words the solve overwrites
            for a in range(m):
                grp.unsafe_store(i * w1 + a, fp_.unsafe_load(i * max(m, 1) + a))
            grp.unsafe_store(i * w1 + m, zp.unsafe_load(i))
        var la = family_array(Python.tuple(max(m * m, 1)), "<f4", context)
        var beta = family_array(Python.tuple(max(m, 1)), "<f4", context)
        var lmat = family_array(Python.tuple(n, n), "<f4", context)
        var info = List[Int64](length=1, fill=Int64(0))
        var fq = FactorRequest(n, d, _addr(posa), m, _addr(gr), model.copy(), _addr(lmat), _addr(beta), _addr(la),
                               Int(info.unsafe_ptr()))
        var fwords = fq.write()
        _run(image, fwords)
        mods.released()
        b = mods.module("builtins")
        _ = fwords^
        if info[0] > 0:
            raise Error("ValueError: " + who + ": the covariance matrix of the data is not positive definite (order "
                        + String(info[0]) + "): coincident data points need a nugget, or the model is numerically "
                        + "singular at this range (add a nugget)")
        if info[0] < 0:
            raise Error("ValueError: " + who + ": the drift terms are linearly dependent at the data points")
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
    return Python.tuple(zvals, sig)


# ================================================================ the entry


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
