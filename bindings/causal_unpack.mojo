# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK helpers every causal door shares (lane nf-causal, 2026-12-01): admitted float64 vectors (refused
when not one-dimensional or not finite), the 0/1 treatment, admitted float32 matrices, the nuisance models' fit
arguments read from a mojolearn LogisticRegression, LinearRegression or Ridge (or the family's own propensity
model), the `device` rule and the image that runs a call (the GPU binding or the host cores) and the float64 / float32 / int64 / uint8 Array
results. Python objects live only here and in the doors' UNPACK and PACK; RUN takes typed values. No module state.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64, admit_family
from bindings.admitted_input_unpack import AdmittedX
from bindings.family_common_array_pack import _xc_array
from bindings.x_cluster_out_pyapi_pack import _py_array
from bindings.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from core.device_work_lock import device_work_at
from causal.request import Words
from causal.native_abi import CAUSAL_NATIVE_ABI, CAUSAL_NATIVE_COUNT, CAUSAL_OP_DEVICE_RUN
from bindings.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from core.host_finite_scan import host_all_finite_f64
from causal.common import F64P, F32P, any_not_binary, count_treated
from causal.nuisance import LogitSpec, LinearSpec, REG_OLS, REG_RIDGE

#: The device rule (lane cov-nf-c-gpu-causal, 2026-12-01): every public name of the family has a device column (the
#: GPU binding `_mojolearn_x_causal`, causal/device*.mojo; the fits are the linear family's members on the call's
#: column, bindings/causal_members_unpack.mojo).
comptime _CAUSAL_HAS_GPU = True
comptime _CAUSAL_HAS_CPU = True


struct CVec(Movable):
    """One admitted float64 vector: the array whose words are read (kept alive by the caller through the run), its
    address and its length."""
    var array: PythonObject
    var address: Int
    var n: Int

    def __init__(out self, array: PythonObject, address: Int, n: Int):
        self.array = array
        self.address = address
        self.n = n

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def vec64(source: PythonObject, who: String, name: String, context: PythonObject) raises -> CVec:
    """`source` as float64 words: a one-dimensional input (or an (n, 1) column), refused when any word is NaN or
    infinite or when it is empty."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    var rows = 1
    var cols = 1
    if nd >= 1:
        rows = Int(py=arr.shape[0])
    if nd == 2:
        cols = Int(py=arr.shape[1])
    if nd == 0 or nd > 2 or cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if rows < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return CVec(arr, address, rows)


def vec64_n(source: PythonObject, n: Int, who: String, name: String, context: PythonObject) raises -> CVec:
    """`vec64` of exactly n values."""
    var v = vec64(source, who, name, context)
    if v.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(v.n) + " values for " + String(n) + " rows")
    return v^


def treatment64(source: PythonObject, n: Int, who: String, context: PythonObject,
                name: String = "treatment") raises -> CVec:
    """The 0/1 treatment of n rows (n < 0: any length), with both arms present."""
    var t = vec64(source, who, name, context)
    if n >= 0 and t.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(t.n) + " values for " + String(n) + " rows")
    if any_not_binary(t.ptr(), t.n):
        raise Error("ValueError: " + who + ": " + name + " must be binary (0 for control, 1 for treated)")
    var treated = count_treated(t.ptr(), t.n)
    if treated == 0 or treated == t.n:
        raise Error("ValueError: " + who + ": " + name + " must hold both treated (1) and control (0) rows")
    return t^


def mat32(source: PythonObject, who: String, name: String, context: PythonObject) raises -> AdmittedX:
    """`source` as finite float32 C-order rows of a two-dimensional input."""
    var x = admit_family(source, 2, name, context, finite=True)
    if x.rows < 1 or x.cols < 1:
        raise Error("ValueError: " + who + ": " + name + " must have at least one row and one column")
    return x^


def x_ptr(x: AdmittedX) -> F32P:
    return F32P(unsafe_from_address=x.address)


def f64_out(values: List[Float64], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding `values` (one memcpy into an `array.array`, which becomes its store)."""
    var flat = _py_array(module, "d", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def f32_out(values: List[Float32], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    var flat = _py_array(module, "f", values.unsafe_ptr().bitcast[UInt8](), len(values) * 4)
    return _xc_array(flat, shape, "<f4", "f", context)


def i64_out(values: List[Int64], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    var flat = _py_array(module, "q", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<i8", "q", context)


def u8_out(values: List[UInt8], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    var flat = _py_array(module, "B", values.unsafe_ptr().bitcast[UInt8](), len(values))
    return _xc_array(flat, shape, "<u1", "B", context)


def causal_device(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> FunctionDevice:
    """The `device` rule of a name with a device column: None runs on this installation's device (the GPU when
    there is one), "gpu" on the GPU (refused on a CPU-only installation), "cpu" on the host cores."""
    return function_device_admit(word, who, _CAUSAL_HAS_GPU, _CAUSAL_HAS_CPU, context, b)


def causal_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a call, decided once per call from the admitted device: None for the host column (an
    explicit device="cpu" beside a GPU set, or a CPU-only installation, whose context holds no GPU image), else the
    GPU image `_mojolearn_x_causal` connected at import. A GPU installation whose image did not load refuses in
    words; the call never runs the host column in its place (bindings/bayes_mcmc_door.mojo `bayes_image`'s rule)."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("causal_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_causal: " + String(image))
    return image


def causal_run(image: PythonObject, words: Words) raises:
    """RUN of a device request through the GPU image's typed table (`x_causal_native_api_v1`, operation 0,
    causal/native_entry.mojo), the GIL released; its refusal propagates in its own words. The provider is connected
    once per process (a hit is one entry read and one identity compare). The door owns every buffer the words address
    until this returns. Lane typed-core-L8 wave 4f: was the by-name `x_causal_run` export called with two boxed
    integers, which returned its error text."""
    var provider = neural_descriptor_connect_once(image, "x_causal_native_api_v1", String(CAUSAL_NATIVE_ABI),
                                                  CAUSAL_NATIVE_COUNT)
    # THE DEVICE WORK WORD (lane audit-tfix4, 2026-12-06; core/device_work_lock.mojo THE RULE): the GPU image's
    # request runs on its process DeviceContext with the GIL released; TFIX4 gave the word to the causal doors'
    # member fits only, so two threads' device requests (or one's request and another's member fit) enqueued at
    # once. This door is reached only with a GPU image (`causal_image` answers None for the host column): one slot
    # read per request, the word held inside the release. Lane device-lock: the core call
    # (core/neural_descriptor_run.mojo `neural_descriptor_record_call`) holds the device's lock; this door names
    # only the table (any GPU vendor word: the table is one per process).
    _ = neural_descriptor_execute(provider, CAUSAL_OP_DEVICE_RUN, [words.address()], [words.count()], List[Float64](),
                                  True, device_work_at(1))
    _ = words.count()  # the words were read in place by the entry above


def as_float(value: PythonObject, b: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, value))


def as_int(value: PythonObject, b: PythonObject) raises -> Int:
    return Int(py=py_call(b.int, value))


def as_bool(value: PythonObject, b: PythonObject) raises -> Bool:
    return Bool(py=py_call(b.bool, value))


def class_name(obj: PythonObject) raises -> String:
    return String(py_attr(py_type(obj), "__name__"))


def is_mojolearn(obj: PythonObject) raises -> Bool:
    return String(py_attr(py_type(obj), "__module__")).startswith("mojolearn")


def float_pair(pair: PythonObject, who: String, name: String, b: PythonObject) raises -> Tuple[Float64, Float64]:
    """Two floats (a tuple or list of two numbers)."""
    if Int(py=py_call(b.len, pair)) != 2:
        raise Error("ValueError: " + who + ": " + name + " must be a pair of numbers")
    var lo = as_float(pair[0], b)
    var hi = as_float(pair[1], b)
    return (lo, hi)


def clip_pair(pair: PythonObject, who: String, b: PythonObject) raises -> Tuple[Float64, Float64]:
    """causalml's `clip_bounds`: 0 < lower <= upper < 1."""
    var lh = float_pair(pair, who, "clip_bounds", b)
    if not (lh[0] > 0.0 and lh[0] <= lh[1] and lh[1] < 1.0):
        raise Error("ValueError: " + who + ": clip_bounds must satisfy 0 < lower <= upper < 1")
    return lh


def logit_spec(model: PythonObject, who: String, name: String, b: PythonObject) raises -> LogitSpec:
    """The fit arguments of a propensity model: None (or econml's 'auto') is LogisticRegression() (C 1, penalty 'l2', tol 1e-4,
    max_iter 1000, fit_intercept True); a mojolearn LogisticRegression or LogisticRegressionPropensityModel is read
    for C, penalty, tol, max_iter and fit_intercept. Anything else is refused: a causal fit runs no Python
    estimator."""
    if model is None or (py_type(model) is b.str and String(model) == "auto"):
        return LogitSpec(1.0, 1.0e-4, 1000, True)
    var cls = class_name(model)
    if not is_mojolearn(model) or (cls != "LogisticRegression" and cls != "LogisticRegressionPropensityModel"):
        raise Error("TypeError: " + who + ": " + name + " must be None, a mojolearn LogisticRegression or a "
                    + "mojolearn LogisticRegressionPropensityModel; a causal fit runs no other estimator "
                    + "(got " + cls + ")")
    var c = as_float(py_attr(model, "C"), b)
    if not (c > 0.0):
        raise Error("ValueError: " + who + ": " + name + ".C must be positive")
    var penalty = py_attr(model, "penalty")
    var l2 = 1.0 / c
    if penalty is None:
        l2 = 0.0
    elif py_type(penalty) is not b.str or String(penalty) != "l2":
        raise Error("NotImplementedError: " + who + ": " + name + ".penalty must be 'l2' or None in a causal fit")
    if cls == "LogisticRegression" and py_attr(model, "class_weight") is not None:
        raise Error("NotImplementedError: " + who + ": " + name + ".class_weight must be None in a causal fit")
    var tol = as_float(py_attr(model, "tol"), b)
    if not (tol > 0.0):
        raise Error("ValueError: " + who + ": " + name + ".tol must be positive")
    var max_iter = as_int(py_attr(model, "max_iter"), b)
    if max_iter < 1:
        raise Error("ValueError: " + who + ": " + name + ".max_iter must be at least 1")
    return LogitSpec(l2, tol, max_iter, as_bool(py_attr(model, "fit_intercept"), b))


def linear_spec(model: PythonObject, who: String, name: String, b: PythonObject) raises -> LinearSpec:
    """The fit arguments of an outcome model: None (or econml's 'auto') is LinearRegression(); a mojolearn LinearRegression (its
    fit_intercept) or Ridge (alpha >= 0, fit_intercept). Anything else is refused."""
    if model is None or (py_type(model) is b.str and String(model) == "auto"):
        return LinearSpec(REG_OLS, 0.0, True)
    var cls = class_name(model)
    if not is_mojolearn(model) or (cls != "LinearRegression" and cls != "Ridge"):
        raise Error("TypeError: " + who + ": " + name + " must be None, a mojolearn LinearRegression or a "
                    + "mojolearn Ridge; a causal fit runs no other estimator (got " + cls + ")")
    var intercept = as_bool(py_attr(model, "fit_intercept"), b)
    if cls == "Ridge":
        var alpha = as_float(py_attr(model, "alpha"), b)
        if not (alpha >= 0.0):
            raise Error("ValueError: " + who + ": " + name + ".alpha must be non-negative")
        return LinearSpec(REG_RIDGE, alpha, intercept)
    return LinearSpec(REG_OLS, 0.0, intercept)


def alpha_level(value: PythonObject, who: String, b: PythonObject) raises -> Float64:
    var alpha = as_float(value, b)
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: " + who + ": alpha must be in (0, 1)")
    return alpha
