# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK helpers every mixed-models door shares (lane nf-mixed, 2026-12-01): admitted float64 vectors and
matrices (refused when not finite or of the wrong rank), the group labels as int32 codes and the group layout, the
family and working-correlation words, float64 Array results, the `device` rule and the RUN wrapper that releases the
GIL. Python objects live here and in the doors only; RUN (mixedmodels/*.mojo) takes typed values. No module state.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_labels_door import classical_encode_labels, labels_type_name
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from providers.python.function_device_boundary_door import function_device_admit
from core.host_finite_scan import host_all_finite_f64
from mixedmodels.common import (
    F64P, I32P, MM_FAMILY_GAUSSIAN, MM_FAMILY_BINOMIAL, MM_FAMILY_POISSON, sqrtd, mm_canon_nan, mm_two_sided,
)
from mixedmodels.gee import MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1

#: the family has a CPU implementation only (float64 on the host cores; see docs/families/mixedmodels.md)
comptime _MM_HAS_GPU = False
comptime _MM_HAS_CPU = True


struct MmArr(Movable):
    """One admitted float64 input: the array whose words are read (kept alive by the caller through RUN), its
    address, rows and columns (1 for a vector)."""
    var array: PythonObject
    var address: Int
    var rows: Int
    var cols: Int

    def __init__(out self, array: PythonObject, address: Int, rows: Int, cols: Int):
        self.array = array
        self.address = address
        self.rows = rows
        self.cols = cols

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def mm_vec(source: PythonObject, who: String, name: String, context: PythonObject) raises -> MmArr:
    """`source` as float64 words: one-dimensional (or an (n, 1) column), refused when not finite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    var rows = Int(py=arr.shape[0]) if nd >= 1 else 1
    var cols = Int(py=arr.shape[1]) if nd == 2 else 1
    if nd == 0 or nd > 2 or cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return MmArr(arr, address, rows, 1)


def mm_mat(source: PythonObject, who: String, name: String, context: PythonObject) raises -> MmArr:
    """`source` as float64 rows: two-dimensional, or one-dimensional as one column; refused when not finite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    if nd == 0 or nd > 2:
        raise Error("ValueError: " + who + ": " + name + " must be one- or two-dimensional")
    var rows = Int(py=arr.shape[0])
    var cols = Int(py=arr.shape[1]) if nd == 2 else 1
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows * cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return MmArr(arr, address, rows, cols)


struct MmGroups(Movable):
    """The admitted group labels: the label list (`classes`), the int32 codes (an Array, kept alive) and the count."""
    var classes: PythonObject
    var codes: PythonObject
    var address: Int
    var count: Int

    def __init__(out self, classes: PythonObject, codes: PythonObject, address: Int, count: Int):
        self.classes = classes
        self.codes = codes
        self.address = address
        self.count = count

    def ptr(self) -> I32P:
        return I32P(unsafe_from_address=self.address)


def mm_groups(source: PythonObject, n: Int, who: String, context: PythonObject, b: PythonObject) raises -> MmGroups:
    """The group labels of the n rows as codes 0 .. groups - 1 (the one label encoder: sorted classes)."""
    if source is None:
        raise Error("ValueError: " + who + ": groups is required")
    var labels = classical_encode_labels(source, context)
    if labels.n != n:
        raise Error("ValueError: " + who + ": groups has " + String(labels.n) + " labels for " + String(n) + " rows")
    var count = Int(py=py_call(b.len, labels.classes))
    return MmGroups(labels.classes, labels.codes, Int(py=classical_address(labels.codes)), count)


def mm_text(value: PythonObject, b: PythonObject) raises -> String:
    """The word of a str value; "" for anything else."""
    if py_type(value) is not b.str:
        return String("")
    return String(value)


def _class_word(value: PythonObject, b: PythonObject) raises -> String:
    """A str value as given, else the name of the value's class (a statsmodels family or covariance object, or this
    package's), lower case."""
    if py_type(value) is b.str:
        return String(value).lower()
    return labels_type_name(py_type(value)).lower()


def mm_family_code(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    """`family`: None (Gaussian), "gaussian" / "binomial" / "poisson", or an object of a class of that name
    (statsmodels' `families.Binomial()` or `mojolearn.mixedmodels.families.Binomial()`). Only the canonical link:
    an object's `link` attribute, when present and not None, must name it (its class name or a str)."""
    if value is None:
        return MM_FAMILY_GAUSSIAN
    var word = _class_word(value, b)
    var code = -1
    var canonical = String("")
    if word == "gaussian":
        code = MM_FAMILY_GAUSSIAN
        canonical = String("identity")
    elif word == "binomial":
        code = MM_FAMILY_BINOMIAL
        canonical = String("logit")
    elif word == "poisson":
        code = MM_FAMILY_POISSON
        canonical = String("log")
    else:
        raise Error("ValueError: " + who + ": family must be Gaussian, Binomial or Poisson (got " + word + ")")
    if py_type(value) is not b.str:
        var link = family_raw_get_or(value, "link", PythonObject(None))
        if link is not None:
            var link_word = _class_word(link, b)
            if link_word != canonical:
                raise Error("ValueError: " + who + ": only the canonical link is available (" + canonical + " for "
                            + word + "; got " + link_word + ")")
    return code


def mm_cov_code(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    """`cov_struct`: None (independence), "independence" / "exchangeable" / "autoregressive" (or "ar1"), or an
    object of a class of that name. An Autoregressive object whose `grid` is True is refused (the moment estimator
    is the one available)."""
    if value is None:
        return MM_COV_INDEPENDENCE
    var word = _class_word(value, b)
    if word == "independence":
        return MM_COV_INDEPENDENCE
    if word == "exchangeable":
        return MM_COV_EXCHANGEABLE
    if word == "autoregressive" or word == "ar1":
        if py_type(value) is not b.str:
            var grid = family_raw_get_or(value, "grid", PythonObject(None))
            if grid is not None and Bool(py=py_call(b.bool, grid)):
                raise Error("ValueError: " + who + ": Autoregressive(grid=True) is not available; the moment "
                            + "estimator of the autoregressive parameter is used: pass Autoregressive(grid=False)")
        return MM_COV_AR1
    raise Error("ValueError: " + who + ": cov_struct must be Independence, Exchangeable or Autoregressive (got "
                + word + ")")


def mm_device(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises:
    """The `device` rule: None and "cpu" run on the host cores; "gpu" is refused by name."""
    _ = function_device_admit(word, who, _MM_HAS_GPU, _MM_HAS_CPU, context, b)


def mm_f64_out(values: List[Float64], count: Int, shape: PythonObject, module: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding the first `count` words of `values` (one memcpy)."""
    var flat = _py_array(module, "d", values.unsafe_ptr().bitcast[UInt8](), count * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def mm_int(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Int:
    if value is None or py_type(value) is b.bool or py_type(value) is b.float or py_type(value) is b.str:
        raise Error("TypeError: " + who + ": " + name + " must be an int")
    return Int(py=py_call(b.int, value))


def mm_float(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Float64:
    var v = Float64(py=py_call(b.float, value))
    if v != v:
        raise Error("ValueError: " + who + ": " + name + " must not be NaN")
    return v


def mm_fixed_none(model: PythonObject, name: String, who: String, why: String) raises:
    """A reference parameter this family accepts by name and requires at its default None."""
    if family_raw_get(model, name) is not None:
        raise Error("ValueError: " + who + ": " + name + " is not available (" + why + "); leave it None")


def mm_publish_coefs(results: PythonObject, params: List[Float64], cov: List[Float64], p: Int, module: PythonObject,
                     context: PythonObject) raises:
    """PACK of the coefficient table (statsmodels' result names): `params`, `bse` (the square roots of the
    covariance's diagonal), `tvalues` (params / bse), `pvalues` (two-sided normal) and `cov_params_default`."""
    var bse = List[Float64](length=p if p > 0 else 1, fill=0.0)
    var tv = List[Float64](length=p if p > 0 else 1, fill=0.0)
    var pv = List[Float64](length=p if p > 0 else 1, fill=0.0)
    for k in range(p):  # small-loop(coefficients)
        bse[k] = sqrtd(cov[k * p + k])
        tv[k] = mm_canon_nan(params[k] / bse[k])
        pv[k] = mm_two_sided(tv[k])
    var shape = Python.tuple(p)
    py_setattr(results, "params", mm_f64_out(params, p, shape, module, context))
    py_setattr(results, "bse", mm_f64_out(bse, p, shape, module, context))
    py_setattr(results, "tvalues", mm_f64_out(tv, p, shape, module, context))
    py_setattr(results, "pvalues", mm_f64_out(pv, p, shape, module, context))
    py_setattr(results, "cov_params_default", mm_f64_out(cov, p * p, Python.tuple(p, p), module, context))
