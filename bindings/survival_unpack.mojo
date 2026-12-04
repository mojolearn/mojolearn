# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK helpers every survival door shares (lane survival-1, 2026-11-29; moved here by lane survival-2 so
the Kaplan-Meier / log-rank door, the Cox door and the metrics door read one copy): admitted float64 inputs refused
when not one-dimensional or not finite, the event and weight vectors, float64 Array results, the `device` rule and
the band level. No module state."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_get, py_type
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from core.host_finite_scan import host_all_finite_f64
from survival.common import F64P, any_not_positive
from survival.run import Words, run_host
from survival.native_abi import SURVIVAL_NATIVE_ABI, SURVIVAL_NATIVE_COUNT, SURVIVAL_OP_DEVICE_RUN
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute

# REMOVED (lane gpu-owed, 2026-12-02; not an experiment): `_SURV_HAS_GPU = False` and `_device`, the refusal of
# device='gpu' for Kaplan-Meier: every survival call now admits its device with `surv_device` and runs on the image
# `surv_image` picks (Kaplan-Meier: survival/km_device.mojo).


struct _Vec(Movable):
    """One admitted float64 input: the array whose words are read (kept alive by the caller through the run), its
    address, its length and whether it was a scalar."""
    var array: PythonObject
    var address: Int
    var n: Int
    var scalar: Bool

    def __init__(out self, array: PythonObject, address: Int, n: Int, scalar: Bool):
        self.array = array
        self.address = address
        self.n = n
        self.scalar = scalar

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _vec(source: PythonObject, who: String, name: String, context: PythonObject, scalar_ok: Bool = False) raises -> _Vec:
    """`source` as float64 words: a one-dimensional input (or an (n, 1) column; a scalar where `scalar_ok`),
    refused when any word is NaN or infinite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    var rows = 1
    var cols = 1
    if nd >= 1:
        rows = Int(py=arr.shape[0])
    if nd == 2:
        cols = Int(py=arr.shape[1])
    if (nd == 0 and not scalar_ok) or nd > 2 or cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return _Vec(arr, address, rows, nd == 0)


def _ones(n: Int) -> List[Float64]:
    return List[Float64](length=n, fill=1.0)


def _f64_out(values: List[Float64], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding `values` (one memcpy into an `array.array`, which becomes its store)."""
    var flat = _py_array(module, "d", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def _alpha(value: PythonObject, who: String, b: PythonObject) raises -> Float64:
    var alpha = Float64(py=py_call(b.float, value))
    # lifelines 0.30.3 fitters/__init__.py:48: `if not (0 < alpha <= 1.0)` (alpha = 1 is the zero-width band)
    if not (alpha > 0.0 and alpha <= 1.0):
        raise Error("ValueError: " + who + ": alpha parameter must be between 0 and 1.")
    return alpha


def _events(source: PythonObject, n: Int, who: String, name: String, context: PythonObject) raises -> _Vec:
    """The event flags: None is every subject observed (a fresh vector of ones, held by the returned array)."""
    if source is None:
        return _Vec(PythonObject(None), 0, n, False)
    var ev = _vec(source, who, name, context)
    if ev.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(ev.n) + " values for " + String(n)
                    + " durations")
    return ev^


def _weights(source: PythonObject, n: Int, who: String, name: String, context: PythonObject) raises -> _Vec:
    if source is None:
        return _Vec(PythonObject(None), 0, n, False)
    var wt = _vec(source, who, name, context)
    if wt.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(wt.n) + " values for " + String(n)
                    + " durations")
    if any_not_positive(wt.ptr(), n):
        raise Error("ValueError: " + who + ": " + name + " must be positive")
    return wt^



def surv_device(word: PythonObject, who: String, has_gpu: Bool, context: PythonObject,
                b: PythonObject) raises -> FunctionDevice:
    """The `device` of a Cox or metric call (lane survival-2): admitted once, before any work, in the shared words
    (providers/python/function_device_boundary_door.mojo); `has_gpu` is the operation's constant."""
    return function_device_admit(word, who, has_gpu, True, context, b)


def _f64_out_n(address: Int, count: Int, shape: PythonObject, module: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding the first `count` words at `address` (one memcpy; lane survival-3)."""
    var flat = _py_array(module, "d", F64P(unsafe_from_address=address).bitcast[UInt8](), count * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def surv_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a Cox or metric call (lane survival-3), decided once per call from the admitted device:
    None for the host column (an explicit device="cpu" beside a GPU set, or a CPU-only installation, whose context
    holds no GPU image), else the GPU image `_mojolearn_x_survival` connected at import
    (python/mojolearn/_survival_door.py). A GPU installation whose survival GPU image did not load refuses in words;
    the call never runs the host column in its place."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("survival_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_survival: " + String(image))
    return image


def surv_run(image: PythonObject, words: Words) raises:
    """RUN of a request (survival/run.mojo): on the host cores with the GIL released, or the GPU image's typed table
    (`x_survival_native_api_v1`, operation 0, survival/native_entry.mojo) with the GIL released, connected once per
    process (a hit is one entry read and one identity compare); its refusal propagates in its own words. Lane
    typed-core-L8 wave 4g: was the by-name `x_survival_run` export called with two boxed integers, which returned
    its error text."""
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
    var provider = neural_descriptor_connect_once(image, "x_survival_native_api_v1", String(SURVIVAL_NATIVE_ABI),
                                                  SURVIVAL_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, SURVIVAL_OP_DEVICE_RUN, [words.address()], [words.count()],
                                  List[Float64]())
    _ = words.count()  # the words were read in place by the entry above
