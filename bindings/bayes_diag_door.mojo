# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the convergence diagnostics `mojolearn.bayes.rhat`, `ess`, `mcse` and `summary` (and
`MCMC.summary`) (lane nf-mcmc, 2026-12-01), reached from the family's entry for BAYES_OP_RHAT .. BAYES_OP_SUMMARY.

UNPACK: the data (one array of shape (chain, draw, *shape), or a dict of such arrays as `MCMC.get_samples(
group_by_chain=True)` returns), `var_names` (the dict's keys to read; None: all, in the dict's order), `method` and
`relative` and, for `ess`, `prob` (ArviZ's names and values: None, one number or a (low, high) pair, read once
per call and checked by bayes/diagnostics.mojo `ess_prob_words`), and `device` (None: this installation's device;
"gpu"; "cpu"; for `MCMC.summary` the MCMC object's own `device`). Every array is read as float64 (float64 as it is, any other numeric
dtype converted once) and refused when not finite or with fewer than 4 draws. RUN, on the column the admitted device
selects (the same image choice as the samplers, bindings/bayes_mcmc_door.mojo `bayes_image`): the host column
bayes/diagnostics.mojo `diag_run` on the host cores with the GIL released, or operation 1 of the GPU image's typed
table `x_bayes_native_api_v1` (bayes/diag_device.mojo, one thread per parameter, the same body). PACK: a float for a (chain, draw) array, else a
float64 Array of the parameter shape; a dict of those for a dict.
No module state.
"""
from std.memory import unsafe_memcpy, bitcast
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_get, py_item, py_setitem
from bindings.py_attr import py_attr
from bindings.family_raw_attr_pack import family_raw_get
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_storage_native,
)
from bindings.admitted_input_run import admitted_view_kind
from bindings.function_device_boundary_door import function_device_admit
from core.host_finite_scan import host_all_finite_f64
from bayes.native_abi import BAYES_NATIVE_ABI, BAYES_NATIVE_COUNT, BAYES_OP_DEVICE_DIAG
from bindings.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from bindings.bayes_mcmc_door import bayes_image
from bayes.diagnostics import (
    diag_run, DIAG_SUMMARY, DIAG_RHAT, DIAG_ESS, DIAG_MCSE, RHAT_RANK, RHAT_SPLIT, RHAT_FOLDED, RHAT_Z_SCALE, RHAT_IDENTITY,
    ESS_BULK, ESS_TAIL, ESS_MEAN, ESS_SD, ESS_MEDIAN, ESS_IDENTITY, ESS_QUANTILE, ESS_LOCAL, ESS_Z_SCALE, ESS_FOLDED,
    ESS_MAD, ESS_PROB_NONE, ESS_PROB_ONE, ESS_PROB_PAIR, MCSE_MEAN, MCSE_SD, SUM_COUNT, ess_prob_words,
)

#: the diagnostics run on the host cores and on the device (one body; lane cov-nf-c-gpu-bayesbe, 2026-12-01)
comptime _DIAG_HAS_GPU = True
#: the words of one device request (bayes/native_entry.mojo `_bayes_diag_words` reads them in order)
comptime _DIAG_WORDS = 10


def _fname(which: Int) -> String:
    if which == DIAG_RHAT:
        return "rhat"
    if which == DIAG_ESS:
        return "ess"
    return "mcse"


def _method(which: Int, word: PythonObject, b: PythonObject) raises -> Int:
    if py_type(word) is not b.str:
        raise Error("TypeError: mojolearn.bayes." + _fname(which) + ": method must be a string")
    var m = String(word)
    if which == DIAG_RHAT:
        if m == "rank":
            return RHAT_RANK
        if m == "split":
            return RHAT_SPLIT
        if m == "folded":
            return RHAT_FOLDED
        if m == "z_scale":
            return RHAT_Z_SCALE
        if m == "identity":
            return RHAT_IDENTITY
        raise Error("ValueError: mojolearn.bayes.rhat: method must be 'rank', 'split', 'folded', 'z_scale' or "
                    + "'identity', not '" + m + "'")
    if which == DIAG_ESS:
        if m == "bulk":
            return ESS_BULK
        if m == "tail":
            return ESS_TAIL
        if m == "mean":
            return ESS_MEAN
        if m == "sd":
            return ESS_SD
        if m == "median":
            return ESS_MEDIAN
        if m == "identity":
            return ESS_IDENTITY
        if m == "quantile":
            return ESS_QUANTILE
        if m == "local":
            return ESS_LOCAL
        if m == "z_scale":
            return ESS_Z_SCALE
        if m == "folded":
            return ESS_FOLDED
        if m == "mad":
            return ESS_MAD
        raise Error("ValueError: mojolearn.bayes.ess: method must be 'bulk', 'tail', 'quantile', 'local', 'mean', "
                    + "'sd', 'median', 'mad', 'z_scale', 'folded' or 'identity', not '" + m + "'")
    if m == "mean":
        return MCSE_MEAN
    if m == "sd":
        return MCSE_SD
    raise Error("ValueError: mojolearn.bayes.mcse: method must be 'mean' or 'sd' ('median' and 'quantile' are not "
                + "available), not '" + m + "'")


struct _Draws(Movable):
    """One admitted (chain, draw, *shape) array as float64 words."""
    var buf: AdmittedBuf
    var m: Int
    var n: Int
    var k: Int

    def __init__(out self, var buf: AdmittedBuf, m: Int, n: Int, k: Int):
        self.buf = buf^
        self.m = m
        self.n = n
        self.k = k


def _draws(source: PythonObject, who: String, name: String, context: PythonObject) raises -> _Draws:
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    _ = admitted_view_kind(view, name)
    var buf = admitted_typed_c(view, hold^, "<f8", name, context)
    if len(buf.shape) < 2:
        raise Error("ValueError: " + who + ": " + name + " must have shape (chain, draw, *shape)")
    var m = buf.shape[0]
    var n = buf.shape[1]
    var k = 1
    for i in range(2, len(buf.shape)):  # driver-loop: over the parameter axes
        k *= buf.shape[i]
    if m < 1 or n < 4:
        raise Error("ValueError: " + who + ": " + name + " needs at least one chain and 4 draws, got shape ("
                    + String(m) + ", " + String(n) + ", ...)")
    if k < 1:
        raise Error("ValueError: " + who + ": " + name + " has no parameters")
    if not host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=buf.addr), m * n * k):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return _Draws(buf^, m, n, k)


def _pack(values: List[Float64], dr: _Draws, context: PythonObject) raises -> PythonObject:
    """A float for a (chain, draw) array, else a float64 array of the parameter shape."""
    if len(dr.buf.shape) == 2:
        return PythonObject(values[0])
    var shape = List[Int]()
    for i in range(2, len(dr.buf.shape)):  # driver-loop: over the parameter axes
        shape.append(dr.buf.shape[i])
    var res = admitted_storage_native(shape, "<f8", context)
    unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(res))),
                  src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                  count=dr.k)
    _ = len(values)
    return res


def _prob_number(v: PythonObject, b: PythonObject) raises -> Float64:
    if py_type(v) is b.bool or py_type(v) is b.str:
        raise Error("TypeError: mojolearn.bayes.ess: prob must be a number or a pair of numbers")
    return Float64(py=py_call(b.float, v))


def _prob_words(which: Int, method: Int, word: PythonObject, b: PythonObject) raises -> Tuple[UInt64, UInt64]:
    """UNPACK of `prob`, once per call: None, one number, or a tuple / list of two numbers (ArviZ: a Sequence),
    handed as (kind, a, b) to bayes/diagnostics.mojo `ess_prob_words`, whose checks and texts decide and which
    answers the (q_low, q_high) words. A bool or a string is not a number."""
    if which != DIAG_ESS:
        return (UInt64(0), UInt64(0))
    var kind = ESS_PROB_NONE
    var a = 0.0
    var c = 0.0
    if word is None:
        kind = ESS_PROB_NONE
    elif py_type(word) is b.tuple or py_type(word) is b.list:
        if Int(py=py_call(b.len, word)) != 2:
            raise Error("ValueError: mojolearn.bayes.ess: prob as a sequence must hold two probabilities (lower, "
                        + "upper)")
        kind = ESS_PROB_PAIR
        a = _prob_number(py_item(word, PythonObject(0)), b)
        c = _prob_number(py_item(word, PythonObject(1)), b)
    else:
        kind = ESS_PROB_ONE
        a = _prob_number(word, b)
    return ess_prob_words(method, kind, a, c)


def _run(image: PythonObject, which: Int, method: Int, relative: Bool, q_low: UInt64, q_high: UInt64, dr: _Draws,
         width: Int) raises -> List[Float64]:
    """RUN on the selected column: the host cores with the GIL released (image None), or operation 1 of the GPU
    image's typed table `x_bayes_native_api_v1` with the GIL released. Both write the same words."""
    var res = List[Float64](length=dr.k * width, fill=0.0)
    var dst = Int(res.unsafe_ptr())
    var addr = dr.buf.addr
    var m = dr.m
    var n = dr.n
    var k = dr.k
    if image is None:
        with GILReleased(Python()):
            diag_run(which, method, relative, q_low, q_high, addr, m, n, k, dst)
        return res^
    var words: List[Int64] = [Int64(which), Int64(method), Int64(1) if relative else Int64(0), Int64(addr),
                              Int64(m), Int64(n), Int64(k), Int64(dst), bitcast[DType.int64](q_low),
                              bitcast[DType.int64](q_high)]
    # Lane typed-core-L8 wave 5: operation 1 of the image's typed table (`x_bayes_native_api_v1`,
    # bayes/native_entry.mojo), GIL released, connected once per process; its refusal propagates in its own words
    # (was the by-name `x_bayes_diag` export called with two boxed integers, which returned its error text).
    var provider = neural_descriptor_connect_once(image, "x_bayes_native_api_v1", String(BAYES_NATIVE_ABI),
                                                  BAYES_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, BAYES_OP_DEVICE_DIAG, [Int(words.unsafe_ptr())], [_DIAG_WORDS],
                                  List[Float64]())
    _ = len(words)  # read in place by the entry above
    return res^


def _names(data: PythonObject, var_names: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The keys to read: `var_names` (each one a key of the dict), else every key in the dict's order."""
    if var_names is None:
        return py_call(b.list, data)
    var names = py_call(b.list, var_names)
    var count = Int(py=py_call(b.len, names))
    var contains = py_attr(data, "__contains__")  # lane loop-calls: resolved once before the loop (was one lookup per iteration)
    for i in range(count):  # admission: every name is a key
        if not Bool(py=py_call(contains, names[i])):
            raise Error("ValueError: " + who + ": var_names names " + String(names[i]) + ", which is not in the data")
    return names


def bayes_diagnostic(which: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """rhat / ess / mcse: args = (data, var_names, method, relative, device), and for ess a sixth, prob."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("mojolearn.bayes.") + _fname(which)
    var device = function_device_admit(args[4], who, _DIAG_HAS_GPU, True, context, b)
    var image = bayes_image(device, context, who, b)
    var method = _method(which, args[2], b)
    var relative = Bool(py=py_call(b.bool, args[3]))
    var prob_word = args[5] if which == DIAG_ESS else PythonObject(None)
    var probs = _prob_words(which, method, prob_word, b)
    var q_low = probs[0]
    var q_high = probs[1]
    var data = args[0]
    if py_type(data) is b.dict:
        var names = _names(data, args[1], who, b)
        var count = Int(py=py_call(b.len, names))
        var res = Python.dict()
        for i in range(count):  # driver-loop: over the named arrays
            var key = names[i]
            var dr = _draws(py_get(data, key), who, String(key), context)
            var values = _run(image, which, method, relative, q_low, q_high, dr, 1)
            py_setitem(res, key, _pack(values, dr, context))
        return res
    if args[1] is not None:
        raise Error("ValueError: " + who + ": var_names selects keys of a dict of arrays; leave it None for one array")
    var dr = _draws(data, who, "data", context)
    var values = _run(image, which, method, relative, q_low, q_high, dr, 1)
    return _pack(values, dr, context)


def _column(i: Int) -> String:
    if i == 0:
        return "mean"
    if i == 1:
        return "sd"
    if i == 2:
        return "mcse_mean"
    if i == 3:
        return "mcse_sd"
    if i == 4:
        return "ess_bulk"
    if i == 5:
        return "ess_tail"
    return "r_hat"


def bayes_summary(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """summary / MCMC.summary: args = (data, var_names, device, from_mcmc). The answer is a dict of names, each a
    dict of ArviZ's summary columns (mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("mojolearn.bayes.summary")
    var data = args[0]
    var device_word = args[2]
    var from_mcmc = Bool(py=py_call(b.bool, args[3]))
    if from_mcmc:
        # MCMC.summary runs where the MCMC object runs (its own `device`): a GPU run's summary runs on the GPU
        device_word = family_raw_get(data, "device")
    var device = function_device_admit(device_word, who, _DIAG_HAS_GPU, True, context, b)
    var image = bayes_image(device, context, who, b)
    if from_mcmc:
        data = py_get(py_attr(data, "__dict__"), PythonObject("_samples"), PythonObject(None))
        if data is None:
            raise Error("RuntimeError: MCMC: no samples yet; call run() first")
    var single = not (py_type(data) is b.dict)
    if single:
        if args[1] is not None:
            raise Error("ValueError: " + who + ": var_names selects keys of a dict of arrays; leave it None for one "
                        + "array")
        var wrap = Python.dict()
        py_setitem(wrap, PythonObject("x"), data)
        data = wrap
    var names = _names(data, args[1], who, b)
    var count = Int(py=py_call(b.len, names))
    var res = Python.dict()
    for i in range(count):  # driver-loop: over the named arrays
        var key = names[i]
        var dr = _draws(py_get(data, key), who, String(key), context)
        var values = _run(image, DIAG_SUMMARY, 0, False, UInt64(0), UInt64(0), dr, SUM_COUNT)
        var cols = Python.dict()
        for c in range(SUM_COUNT):  # driver-loop: over the summary's columns
            var col = List[Float64](length=dr.k, fill=0.0)
            for j in range(dr.k):  # small-loop(parameters: one word each, column c)
                col[j] = values[j * SUM_COUNT + c]
            py_setitem(cols, PythonObject(_column(c)), _pack(col, dr, context))
        py_setitem(res, key, cols)
    return res
