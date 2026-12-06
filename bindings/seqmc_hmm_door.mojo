# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the hidden Markov models (lane nf-particle-hmm, 2026-12-01), reached from the family's entry
(bindings/seqmc_family_door.mojo `x_seqmc_c`) for SEQ_OP_HMM_FIT and SEQ_OP_HMM_INFER.

UNPACK: the estimator's fields (hmmlearn's names: n_components, startprob_prior, transmat_prior, emissionprob_prior
or the Gaussian means/covars priors, covariance_type, min_covar, algorithm, random_state, n_iter, tol, verbose,
params, init_params, implementation, device), the observations (int32 symbols, or float32 rows refused when not
finite), `lengths`, and the model's fitted parameters rounded once to float32. RUN: one request (seqmc/hmm_run.mojo)
on the host cores or the GPU image (bindings/seqmc_unpack.mojo `seq_image`, `seq_run`). PACK: the fitted parameters
widened to float64 Arrays on the estimator and the convergence monitor's fields, or the call's result.

Every hmmlearn parameter is read by name; the ones this implementation cannot honour are refused in words
(covariance_type 'full' and 'tied', a NumPy random_state, verbose=True). No module state.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_setattr, py_contains
from bindings.native_loaded_module_door import NativeModules
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.seqmc_unpack import (
    SeqIn, seq_f32, seq_f64, seq_f64_to_f32, seq_symbols, seq_lengths, seq_f64_out, seq_f32_wide, seq_i64_out,
    seq_device, seq_image, seq_run, seq_float, seq_int, seq_seed,
)
from seqmc.words import Words
from seqmc.hmm import EMIT_CATEGORICAL, EMIT_GAUSSIAN
from seqmc.hmm_run import (
    RUN_HMM_FIT, RUN_HMM_POSTERIOR, RUN_HMM_VITERBI, HMM_OUT_ITER, HMM_OUT_CONVERGED, HMM_OUT_WORDS,
)
from seqmc.hmm_em import HMM_P_START, HMM_P_TRANS, HMM_P_EMIT, HMM_P_COVARS

#: the `what` words of SEQ_OP_HMM_INFER (bindings/mojolearn/_seqmc_hmm.py spells the same numbers)
comptime HMM_SCORE = 0
comptime HMM_SCORE_SAMPLES = 1
comptime HMM_PREDICT_PROBA = 2
comptime HMM_PREDICT = 3
comptime HMM_DECODE = 4


def _class_name(kind: Int) -> String:
    return String("CategoricalHMM") if kind == EMIT_CATEGORICAL else String("GaussianHMM")


def _letters(value: PythonObject, kind: Int, who: String, name: String, b: PythonObject) raises -> Int:
    """The bits of the letters of `params` / `init_params` that this model has (hmmlearn ignores other letters)."""
    if py_type(value) is not b.str:
        raise Error("ValueError: " + who + ": " + name + " must be a string of parameter letters")
    var bits = 0
    if py_contains(value, PythonObject("s")):
        bits |= HMM_P_START
    if py_contains(value, PythonObject("t")):
        bits |= HMM_P_TRANS
    if kind == EMIT_CATEGORICAL:
        if py_contains(value, PythonObject("e")):
            bits |= HMM_P_EMIT
    else:
        if py_contains(value, PythonObject("m")):
            bits |= HMM_P_EMIT
        if py_contains(value, PythonObject("c")):
            bits |= HMM_P_COVARS
    return bits


struct _Obs(Movable):
    """The admitted observations: symbols (categorical) or float32 rows (Gaussian), the sequence bounds."""
    var sym: List[Int32]
    var x: SeqIn
    var top: Int
    var n: Int
    var d: Int
    var off: List[Int32]
    var lens: List[Int32]

    def __init__(out self):
        self.sym = List[Int32]()
        self.x = SeqIn(PythonObject(None), 0, 0, 0, 0)
        self.top = -1
        self.n = 0
        self.d = 1
        self.off = List[Int32]()
        self.lens = List[Int32]()

    def x_address(self) -> Int:
        return self.x.address

    def sym_address(self) -> Int:
        return Int(self.sym.unsafe_ptr()) if len(self.sym) > 0 else 0


def _observations(kind: Int, source: PythonObject, lengths: PythonObject, who: String,
                  context: PythonObject) raises -> _Obs:
    var o = _Obs()
    if kind == EMIT_CATEGORICAL:
        o.top = seq_symbols(source, who, context, o.sym)
        o.n = len(o.sym) if o.top >= 0 else 0
    else:
        o.x = seq_f32(source, who, "X", context)
        o.n = o.x.rows
        o.d = o.x.cols
    if o.n < 1:
        raise Error("ValueError: " + who + ": X must hold at least one observation")
    seq_lengths(lengths, o.n, who, context, o.off, o.lens)
    return o^


struct _Params(Movable):
    """The model's parameters as float32 words the door owns for the call (in and out for a fit)."""
    var pi: List[Float32]
    var a: List[Float32]
    var emit: List[Float32]
    var var_: List[Float32]

    def __init__(out self, k: Int, dm: Int):
        self.pi = List[Float32](length=max(k, 1), fill=Float32(0.0))
        self.a = List[Float32](length=max(k * k, 1), fill=Float32(0.0))
        self.emit = List[Float32](length=max(k * dm, 1), fill=Float32(0.0))
        self.var_ = List[Float32](length=max(k * dm, 1), fill=Float32(0.0))


def _check_sum(p: SeqIn, rows: Int, cols: Int, who: String, name: String) raises:
    """hmmlearn's `_check`: every row of a probability parameter sums to 1 (numpy.allclose's tolerances)."""
    var w = p.f64()
    for r in range(rows):  # small-loop(a K-sized parameter's rows; admission)
        var total = 0.0
        for c in range(cols):  # small-loop(the row's words)
            if w[r * cols + c] < 0.0:
                raise Error("ValueError: " + who + ": " + name + " must be non-negative")
            total += w[r * cols + c]
        if abs(total - 1.0) > 1.0e-8 + 1.0e-5:
            raise Error("ValueError: " + who + ": " + name + " must sum to 1 (got " + String(total) + ")")


def _attr_param(model: PythonObject, name: String, rows: Int, cols: Int, who: String, context: PythonObject,
                probability: Bool) raises -> List[Float32]:
    """A fitted parameter of shape (rows, cols) (or (rows,) when cols is 0) as float32 words."""
    var value = family_raw_get_or(model, name, PythonObject(None))
    if value is None:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments "
                    + "before using this estimator (" + name + " is not set).")
    var p = seq_f64(value, who, name, context)
    var want_cols = cols if cols > 0 else 1
    if p.rows != rows or p.cols != want_cols or (cols == 0 and p.nd != 1) or (cols > 0 and p.nd != 2):
        raise Error("ValueError: " + who + ": " + name + " must have shape " + (
            "(" + String(rows) + ",)" if cols == 0 else "(" + String(rows) + ", " + String(cols) + ")"))
    if probability:
        if cols == 0:
            _check_sum(p, 1, rows, who, name)  # a distribution vector: its words together
        else:
            _check_sum(p, rows, cols, who, name)  # every row a distribution
    var out = seq_f64_to_f32(p, rows * want_cols)
    _ = p^
    return out^


def _attr_covars(model: PythonObject, k: Int, d: Int, spherical: Bool, who: String,
                 context: PythonObject) raises -> List[Float32]:
    """`covars_` as K x D float32 variances: hmmlearn's full form (K, D, D) (its diagonal), the diagonal form
    (K, D), or the spherical form (K,) (one variance per state)."""
    var value = family_raw_get_or(model, "covars_", PythonObject(None))
    if value is None:
        raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate arguments "
                    + "before using this estimator (covars_ is not set).")
    var p = seq_f64(value, who, "covars_", context, 3)
    var w = p.f64()
    var out = List[Float32](length=max(k * d, 1), fill=Float32(0.0))
    if p.nd == 3 and p.rows == k and p.cols == d * d:
        for j in range(k):  # small-loop(states)
            for c in range(d):  # small-loop(features)
                out[j * d + c] = Float32(w[j * d * d + c * d + c])
    elif p.nd == 2 and p.rows == k and p.cols == d:
        for i in range(k * d):  # small-loop(K x D)
            out[i] = Float32(w[i])
    elif p.nd == 1 and p.rows == k:
        for j in range(k):  # small-loop(states)
            for c in range(d):  # small-loop(features)
                out[j * d + c] = Float32(w[j])
    else:
        raise Error("ValueError: " + who + ": covars_ must have shape (" + String(k) + ", " + String(d) + ", "
                    + String(d) + "), (" + String(k) + ", " + String(d) + ") or (" + String(k) + ",)")
    for i in range(k * d):  # small-loop(K x D)
        if not (out[i] > Float32(0.0)):
            raise Error("ValueError: " + who + ": covars must be positive")
    _ = p^
    return out^


def _covariance_type(model: PythonObject, who: String, b: PythonObject) raises -> Bool:
    """True for 'spherical'; 'diag' is False; 'full' and 'tied' are refused by name."""
    var ct = family_raw_get(model, "covariance_type")
    if py_type(ct) is b.str:
        var text = String(ct)
        if text == "diag":
            return False
        if text == "spherical":
            return True
        if text == "full" or text == "tied":
            raise Error("ValueError: " + who + ": covariance_type='" + text + "' is not available; use 'diag' or "
                        + "'spherical'")
    raise Error("ValueError: " + who + ": covariance_type must be 'spherical', 'diag', 'full' or 'tied'")


def _check_implementation(model: PythonObject, who: String, b: PythonObject) raises:
    """`implementation`: 'log' and 'scaling' are accepted and give the same result here (the recursions are the
    scaled form with log-shifted emissions on every device)."""
    var impl = family_raw_get_or(model, "implementation", PythonObject("log"))
    if py_type(impl) is not b.str or (String(impl) != "log" and String(impl) != "scaling"):
        raise Error("ValueError: " + who + ": implementation must be 'log' or 'scaling'")


def _header(mut words: Words, kind: Int, k: Int, dm: Int, o: _Obs, mut prm: _Params, out_loglik: Int,
            out_post: Int, out_path: Int, want_map: Bool, out_mapsum: Int, out_total: Int, spherical: Bool):
    words.put(kind)
    words.put(k)
    words.put(dm)
    words.put(len(o.lens))
    words.put(o.n)
    words.put(o.x_address() if kind == EMIT_GAUSSIAN else 0)
    words.put(o.sym_address() if kind == EMIT_CATEGORICAL else 0)
    words.put(Int(o.off.unsafe_ptr()))
    words.put(Int(o.lens.unsafe_ptr()))
    words.put(Int(prm.pi.unsafe_ptr()))
    words.put(Int(prm.a.unsafe_ptr()))
    words.put(Int(prm.emit.unsafe_ptr()))
    words.put(Int(prm.var_.unsafe_ptr()) if kind == EMIT_GAUSSIAN else 0)
    words.put(out_loglik)
    words.put(out_post)
    words.put(out_path)
    words.putb(want_map)
    words.put(out_mapsum)
    words.put(out_total)


def _publish_params(model: PythonObject, kind: Int, k: Int, dm: Int, prm: _Params, context: PythonObject) raises:
    py_setattr(model, "startprob_", seq_f32_wide(prm.pi, k, Python.tuple(k), context))
    py_setattr(model, "transmat_", seq_f32_wide(prm.a, k * k, Python.tuple(k, k), context))
    if kind == EMIT_CATEGORICAL:
        py_setattr(model, "emissionprob_", seq_f32_wide(prm.emit, k * dm, Python.tuple(k, dm), context))
        py_setattr(model, "n_features", PythonObject(dm))
        return
    py_setattr(model, "means_", seq_f32_wide(prm.emit, k * dm, Python.tuple(k, dm), context))
    # hmmlearn's `covars_` reads back in the full form (K, D, D): the variances on each state's diagonal
    var full = List[Float64](length=k * dm * dm, fill=0.0)
    for j in range(k):  # small-loop(states)
        for c in range(dm):  # small-loop(features)
            full[j * dm * dm + c * dm + c] = Float64(prm.var_[j * dm + c])
    py_setattr(model, "covars_", seq_f64_out(full, Python.tuple(k, dm, dm), context))
    py_setattr(model, "n_features", PythonObject(dm))


# ---------------------------------------------------------------- fit


def seqmc_hmm_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CategoricalHMM.fit / GaussianHMM.fit(X, lengths): args = (model, X, lengths, monitor, kind)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var kind = Int(py=args[4])
    var who = _class_name(kind)
    var device = seq_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var k = seq_int(family_raw_get(model, "n_components"), who, "n_components", b)
    if k < 1:
        raise Error("ValueError: " + who + ": n_components must be at least 1")
    var n_iter = seq_int(family_raw_get(model, "n_iter"), who, "n_iter", b)
    if n_iter < 0:
        raise Error("ValueError: " + who + ": n_iter must be non-negative")
    var tol = seq_float(family_raw_get(model, "tol"), who, "tol", b)
    if Bool(py=py_call(b.bool, family_raw_get(model, "verbose"))):
        raise Error("ValueError: " + who + ": verbose must be False; read monitor_ after the fit")
    _check_implementation(model, who, b)
    var pflags = _letters(family_raw_get(model, "params"), kind, who, "params", b)
    var iflags = _letters(family_raw_get(model, "init_params"), kind, who, "init_params", b)
    var seed = seq_seed(family_raw_get(model, "random_state"), who, b)
    var sp = seq_float(family_raw_get(model, "startprob_prior"), who, "startprob_prior", b)
    var tp = seq_float(family_raw_get(model, "transmat_prior"), who, "transmat_prior", b)
    var ep = 1.0
    var mp = 0.0
    var mw = 0.0
    var cp = 0.0
    var cw = 0.0
    var min_covar = 0.0
    var spherical = False
    if kind == EMIT_CATEGORICAL:
        ep = seq_float(family_raw_get(model, "emissionprob_prior"), who, "emissionprob_prior", b)
    else:
        spherical = _covariance_type(model, who, b)
        mp = seq_float(family_raw_get(model, "means_prior"), who, "means_prior", b)
        mw = seq_float(family_raw_get(model, "means_weight"), who, "means_weight", b)
        cp = seq_float(family_raw_get(model, "covars_prior"), who, "covars_prior", b)
        cw = seq_float(family_raw_get(model, "covars_weight"), who, "covars_weight", b)
        min_covar = seq_float(family_raw_get(model, "min_covar"), who, "min_covar", b)
    var o = _observations(kind, args[1], args[2], who, context)
    # hmmlearn's `_needs_init`: a letter in init_params, or a parameter that is not set yet
    if family_raw_get_or(model, "startprob_", PythonObject(None)) is None:
        iflags |= HMM_P_START
    if family_raw_get_or(model, "transmat_", PythonObject(None)) is None:
        iflags |= HMM_P_TRANS
    var dm = o.d
    if kind == EMIT_CATEGORICAL:
        var nf = family_raw_get_or(model, "n_features", PythonObject(None))
        if family_raw_get_or(model, "emissionprob_", PythonObject(None)) is None:
            iflags |= HMM_P_EMIT
        if nf is None:
            dm = o.top + 1
        else:
            dm = seq_int(nf, who, "n_features", b)
            if dm - 1 < o.top:
                raise Error("ValueError: " + who + ": Largest symbol is " + String(o.top) + " but the model only "
                            + "emits symbols up to " + String(dm - 1))
    else:
        if family_raw_get_or(model, "means_", PythonObject(None)) is None:
            iflags |= HMM_P_EMIT
        if family_raw_get_or(model, "covars_", PythonObject(None)) is None:
            iflags |= HMM_P_COVARS
    var prm = _Params(k, dm)
    if (iflags & HMM_P_START) == 0:
        prm.pi = _attr_param(model, "startprob_", k, 0, who, context, True)
    if (iflags & HMM_P_TRANS) == 0:
        prm.a = _attr_param(model, "transmat_", k, k, who, context, True)
    if kind == EMIT_CATEGORICAL:
        if (iflags & HMM_P_EMIT) == 0:
            prm.emit = _attr_param(model, "emissionprob_", k, dm, who, context, True)
    else:
        if (iflags & HMM_P_EMIT) == 0:
            prm.emit = _attr_param(model, "means_", k, dm, who, context, False)
        if (iflags & HMM_P_COVARS) == 0:
            prm.var_ = _attr_covars(model, k, dm, spherical, who, context)
    var hist = List[Float32](length=max(n_iter, 1), fill=Float32(0.0))
    var ints = List[Int64](length=HMM_OUT_WORDS, fill=Int64(0))
    var words = Words(RUN_HMM_FIT)
    _header(words, kind, k, dm, o, prm, 0, 0, 0, False, 0, 0, spherical)
    words.put(n_iter)
    words.putf(tol)
    words.put(pflags)
    words.put(iflags)
    words.put(seed)
    words.putf(sp)
    words.putf(tp)
    words.putf(ep)
    words.putf(mp)
    words.putf(mw)
    words.putf(cp)
    words.putf(cw)
    words.putf(min_covar)
    words.putb(spherical)
    words.put(Int(hist.unsafe_ptr()))
    words.put(Int(ints.unsafe_ptr()))
    var image = seq_image(device, context, "mojolearn." + who, b)
    # RUN
    seq_run(image, words)
    mods.released()  # the run above released the GIL: the next request re-checks
    _ = o.x.address  # the admitted inputs stay alive through the run above
    # PACK
    _publish_params(model, kind, k, dm, prm, context)
    var iterations = Int(ints[HMM_OUT_ITER])
    var monitor = args[3]
    var keep = min(iterations, 2)  # hmmlearn's history is a deque of the last two values
    var last = List[Float64](length=keep, fill=0.0)
    for i in range(keep):  # small-loop(at most two words)
        last[i] = Float64(hist[iterations - keep + i])
    py_setattr(monitor, "history", seq_f64_out(last, Python.tuple(keep), context))
    py_setattr(monitor, "iter", PythonObject(iterations))
    py_setattr(monitor, "converged", PythonObject(ints[HMM_OUT_CONVERGED] != Int64(0)))
    py_setattr(model, "monitor_", monitor)
    _ = len(o.sym)
    _ = len(o.off)
    _ = len(o.lens)
    return model


# ---------------------------------------------------------------- inference


def seqmc_hmm_infer(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """score, score_samples, predict_proba, predict, decode: args = (model, X, lengths, what, algorithm, kind)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = args[0]
    var what = Int(py=args[3])
    var kind = Int(py=args[5])
    var who = _class_name(kind)
    # hmmlearn's `check_is_fitted(self, "startprob_")`, before any argument is read, as its score, predict and
    # decode run it: an unfitted model raises NotFittedError (the context's class, through the family entry's
    # ERR_NOT_FITTED_CTX), whatever X is (lane tfix-c, 2026-12-05; before, a CategoricalHMM refused X's shape first
    # and the not-fitted refusals were plain ValueError). One attribute read per call.
    if family_raw_get_or(model, "startprob_", PythonObject(None)) is None:
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var device = seq_device(family_raw_get(model, "device"), "mojolearn." + who, context, b)
    var k = seq_int(family_raw_get(model, "n_components"), who, "n_components", b)
    var viterbi = False
    if what == HMM_PREDICT or what == HMM_DECODE:
        var algorithm = args[4]
        if algorithm is None:
            algorithm = family_raw_get(model, "algorithm")
        if py_type(algorithm) is not b.str or (String(algorithm) != "viterbi" and String(algorithm) != "map"):
            raise Error("ValueError: " + who + ": algorithm must be 'viterbi' or 'map'")
        viterbi = String(algorithm) == "viterbi"
    _check_implementation(model, who, b)
    var spherical = False
    if kind == EMIT_GAUSSIAN:
        spherical = _covariance_type(model, who, b)
    var o = _observations(kind, args[1], args[2], who, context)
    var dm = o.d
    if kind == EMIT_CATEGORICAL:
        var nf = family_raw_get_or(model, "n_features", PythonObject(None))
        if nf is None:
            raise Error("ValueError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                        + "arguments before using this estimator (n_features is not set).")
        dm = seq_int(nf, who, "n_features", b)
        if dm - 1 < o.top:
            raise Error("ValueError: " + who + ": Largest symbol is " + String(o.top) + " but the model only "
                        + "emits symbols up to " + String(dm - 1))
    var prm = _Params(k, dm)
    prm.pi = _attr_param(model, "startprob_", k, 0, who, context, True)
    prm.a = _attr_param(model, "transmat_", k, k, who, context, True)
    if kind == EMIT_CATEGORICAL:
        prm.emit = _attr_param(model, "emissionprob_", k, dm, who, context, True)
    else:
        prm.emit = _attr_param(model, "means_", k, dm, who, context, False)
        prm.var_ = _attr_covars(model, k, dm, spherical, who, context)
    var s = len(o.lens)
    var n = o.n
    var loglik = List[Float32](length=max(s, 1), fill=Float32(0.0))
    var total = List[Float32](length=1, fill=Float32(0.0))
    var mapsum = List[Float32](length=1, fill=Float32(0.0))
    var want_post = what == HMM_SCORE_SAMPLES or what == HMM_PREDICT_PROBA
    var want_path = what == HMM_PREDICT or what == HMM_DECODE
    var want_map = want_path and not viterbi
    var post = List[Float32](length=max(n * k, 1) if want_post else 1, fill=Float32(0.0))
    var path = List[Int32](length=max(n, 1) if want_path else 1, fill=Int32(0))
    var words = Words(RUN_HMM_VITERBI if (want_path and viterbi) else RUN_HMM_POSTERIOR)
    _header(words, kind, k, dm, o, prm, Int(loglik.unsafe_ptr()), Int(post.unsafe_ptr()) if want_post else 0,
            Int(path.unsafe_ptr()) if want_path else 0, want_map, Int(mapsum.unsafe_ptr()) if want_map else 0,
            Int(total.unsafe_ptr()), spherical)
    var image = seq_image(device, context, "mojolearn." + who, b)
    # RUN
    seq_run(image, words)
    mods.released()
    _ = o.x.address
    _ = len(o.sym)
    _ = len(o.off)
    _ = len(o.lens)
    _ = len(prm.pi)
    _ = len(prm.a)
    _ = len(prm.emit)
    _ = len(prm.var_)
    _ = len(loglik)  # the run writes loglik through its address: keep it alive past the call
    # PACK
    var logprob = PythonObject(Float64(total[0]))
    if what == HMM_SCORE:
        return logprob
    if what == HMM_SCORE_SAMPLES:
        return Python.tuple(logprob, seq_f32_wide(post, n * k, Python.tuple(n, k), context))
    if what == HMM_PREDICT_PROBA:
        return seq_f32_wide(post, n * k, Python.tuple(n, k), context)
    var states = seq_i64_out(path, n, Python.tuple(n), context)
    if what == HMM_PREDICT:
        return states
    if want_map:
        # hmmlearn's `_decode_map`: the sum of every observation's largest posterior
        logprob = PythonObject(Float64(mapsum[0]))
    return Python.tuple(logprob, states)
