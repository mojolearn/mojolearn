# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the particle filters (lane nf-particle-hmm, 2026-12-01), reached from the family's entry
(bindings/seqmc_family_door.mojo `x_seqmc_c`) for SEQ_OP_PF_FILTER.

UNPACK: the filter's fields (the `particles` library's names: N, resampling, ESSrmin, store_history, verbose, qmc,
collect; and auxiliary, random_state, device), the model (its kind `_KIND` and its parameters by name, rounded once
to float32 into the model words of seqmc/pf_run.mojo), and the observations (float32, refused when not finite):
shape (T,) or (T, dy) for one filter, (B, T, dy) for B independent filters. RUN: one request on the host cores or
the GPU image. PACK: the results on the filter object (float64 Arrays widened exactly from float32; for one filter
without the leading axis).

A model is one of the built-in parameter sets, or UserStateSpace: its transition and observation are user programs
(saved mojolearn.ops Programs or their record tuples, lowered once here; usermodel/eval.mojo evaluates them per
particle; lane nf-leftovers, 2026-12-02). A Python callable (a custom `particles` model or Feynman-Kac class) is
never called: it is refused by name. No module state.
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.native_loaded_module_door import NativeModules
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.seqmc_unpack import (
    SeqIn, seq_f32, seq_f64, seq_f64_out, seq_f32_wide, seq_i64_out, seq_device, seq_image, seq_run, seq_float,
    seq_int, seq_seed, SEQ_INDEX_LIMIT,
)
from seqmc.arith import ml, sb, dv, sq
from seqmc.words import Words
from seqmc.pf import SEQ_PF_DIM, OBS_LINEAR, OBS_SV, OBS_BEARING, OBS_USER, RESAMPLE_SYSTEMATIC, RESAMPLE_STRATIFIED
from bindings.usermodel_unpack import usermodel_plan
from usermodel.lower import um_plan_header
from usermodel.words import UH_NIN, UH_IN_SIZE, UH_OUTN, UH_SLOTS
from seqmc.pf_run import (
    RUN_PF_FILTER, PM_C, PM_F, PM_COVX, PM_MU0, PM_COV0, PM_G, PM_COVY, PM_SX, PM_SY, PM_WORDS,
)

#: the model kinds (bindings/mojolearn/_seqmc_pf.py `_KIND`)
comptime MODEL_LINEAR_GAUSS = 0
comptime MODEL_MV_LINEAR_GAUSS = 1
comptime MODEL_STOCH_VOL = 2
comptime MODEL_BEARINGS = 3
comptime MODEL_USER = 4


struct _Model(Movable):
    """The model words of seqmc/pf_run.mojo and the model's shape."""
    var w: List[Float32]
    var dx: Int
    var dy: Int
    var obs: Int
    var factor_x: Bool
    var ut: List[Float32]  # UserStateSpace: the transition's plan words (empty: built in)
    var uo: List[Float32]  # UserStateSpace: the observation's plan words
    var user_w: Int        # the programs' scratch words per particle

    def __init__(out self):
        self.w = List[Float32](length=PM_WORDS, fill=Float32(0.0))
        self.dx = 1
        self.dy = 1
        self.obs = OBS_LINEAR
        self.factor_x = False
        self.ut = List[Float32]()
        self.uo = List[Float32]()
        self.user_w = 0


def _scalar32(model: PythonObject, name: String, who: String, b: PythonObject) raises -> Float32:
    return Float32(seq_float(family_raw_get(model, name), who, name, b))


def _matrix(model: PythonObject, name: String, rows: Int, cols: Int, mut dst: List[Float32], at: Int, who: String,
            context: PythonObject) raises:
    """A (rows, cols) parameter into the words at `at`, row stride SEQ_PF_DIM; a (rows,) vector when cols is 0, into
    `rows` consecutive words (the layout of PM_MU0, seqmc/pf_run.mojo `pf_prepare`).

    AUDIT-PYE (2026-12-05): a vector was written at the matrix row stride, so x0 / mu0[i] went to word at + 4 i: the
    mean kept only its first coordinate and x0 / mu0 coordinates 1-3 landed in cov0's first column (PM_COV0 = 40 is
    PM_MU0 + 4). BearingsOnly's default x0 put -0.05 at cov0[2, 0], whose Cholesky then refused "a covariance matrix
    of the model is not positive definite" (test_seqmc_pf.py::test_batch_and_models, every run since 71f364bf2a)."""
    var p = seq_f64(family_raw_get(model, name), who, name, context)
    var want = cols if cols > 0 else 1
    if p.rows != rows or p.cols != want or (cols == 0 and p.nd > 1):
        raise Error("ValueError: " + who + ": " + name + " must have shape (" + String(rows)
                    + (",)" if cols == 0 else ", " + String(cols) + ")"))
    var stride = SEQ_PF_DIM if cols > 0 else 1
    var src = p.f64()
    for i in range(rows):  # small-loop(a model parameter's rows, at most SEQ_PF_DIM)
        for j in range(want):  # small-loop(its columns)
            dst[at + i * stride + j] = Float32(src[i * want + j])
    _ = p^


def _dims(model: PythonObject, name: String, who: String, context: PythonObject) raises -> Tuple[Int, Int]:
    var p = seq_f64(family_raw_get(model, name), who, name, context)
    var shape = (p.rows, p.cols if p.nd == 2 else 1)
    _ = p^
    return shape


def _stationary(sigma: Float32, rho: Float32, who: String) raises -> Float32:
    """sigma^2 / (1 - rho^2), the stationary variance of an AR(1) state (|rho| < 1)."""
    if not (rho < Float32(1.0) and rho > Float32(-1.0)):
        raise Error("ValueError: " + who + ": rho must be strictly between -1 and 1 for the stationary start")
    return dv(ml(sigma, sigma), sb(Float32(1.0), ml(rho, rho)))


def _read_model(model: PythonObject, context: PythonObject, b: PythonObject) raises -> _Model:
    var m = _Model()
    var kind_word = family_raw_get_or(model, "_KIND", PythonObject(None))
    if kind_word is None:
        raise Error("TypeError: ParticleFilter: model must be one of mojolearn.seqmc.LinearGauss, MVLinearGauss, "
                    + "StochVol, BearingsOnly or UserStateSpace; a Python model class is never called")
    var kind = Int(py=kind_word)
    if kind == MODEL_LINEAR_GAUSS:
        var who = String("LinearGauss")
        var sx = _scalar32(model, "sigmaX", who, b)
        var sy = _scalar32(model, "sigmaY", who, b)
        var rho = _scalar32(model, "rho", who, b)
        m.w[PM_F] = rho
        m.w[PM_COVX] = ml(sx, sx)
        m.w[PM_G] = Float32(1.0)
        m.w[PM_COVY] = ml(sy, sy)
        var s0 = family_raw_get(model, "sigma0")
        if s0 is None:
            m.w[PM_COV0] = _stationary(sx, rho, who)
        else:
            var v = Float32(seq_float(s0, who, "sigma0", b))
            m.w[PM_COV0] = ml(v, v)
        return m^
    if kind == MODEL_STOCH_VOL:
        var who = String("StochVol")
        var mu = _scalar32(model, "mu", who, b)
        var rho = _scalar32(model, "rho", who, b)
        var sigma = _scalar32(model, "sigma", who, b)
        m.obs = OBS_SV
        m.w[PM_C] = ml(mu, sb(Float32(1.0), rho))
        m.w[PM_F] = rho
        m.w[PM_COVX] = ml(sigma, sigma)
        m.w[PM_MU0] = mu
        m.w[PM_COV0] = _stationary(sigma, rho, who)
        return m^
    if kind == MODEL_BEARINGS:
        var who = String("BearingsOnly")
        var sx = _scalar32(model, "sigmaX", who, b)
        var sy = _scalar32(model, "sigmaY", who, b)
        var dt = _scalar32(model, "dt", who, b)
        m.dx = 4
        m.obs = OBS_BEARING
        m.factor_x = True
        # constant velocity over dt: position += dt velocity; the noise enters as an acceleration held over the step,
        # so the factor of cov_X is sigmaX (dt^2 / 2, dt) per axis (lower triangular in the order x, y, vx, vy)
        for i in range(4):  # small-loop(the state's four coordinates)
            m.w[PM_F + i * SEQ_PF_DIM + i] = Float32(1.0)
        m.w[PM_F + 0 * SEQ_PF_DIM + 2] = dt
        m.w[PM_F + 1 * SEQ_PF_DIM + 3] = dt
        var half = ml(sx, ml(Float32(0.5), ml(dt, dt)))
        var full = ml(sx, dt)
        m.w[PM_COVX + 0 * SEQ_PF_DIM + 0] = half
        m.w[PM_COVX + 1 * SEQ_PF_DIM + 1] = half
        m.w[PM_COVX + 2 * SEQ_PF_DIM + 0] = full
        m.w[PM_COVX + 3 * SEQ_PF_DIM + 1] = full
        m.w[PM_COVY] = ml(sy, sy)
        _matrix(model, "x0", 4, 0, m.w, PM_MU0, who, context)
        var s0 = seq_f64(family_raw_get(model, "sigma0"), who, "sigma0", context, 1)
        var sp = s0.f64()
        for i in range(4):  # small-loop(the state's four coordinates)
            var v = Float32(sp[0] if s0.rows == 1 else sp[i])
            m.w[PM_COV0 + i * SEQ_PF_DIM + i] = ml(v, v)
        if s0.rows != 1 and s0.rows != 4:
            raise Error("ValueError: BearingsOnly: sigma0 must be a number or four numbers")
        _ = s0^
        var sensor = seq_f64(family_raw_get(model, "sensor"), who, "sensor", context, 1)
        if sensor.rows != 2:
            raise Error("ValueError: BearingsOnly: sensor must be two numbers (x, y)")
        m.w[PM_SX] = Float32(sensor.f64()[0])
        m.w[PM_SY] = Float32(sensor.f64()[1])
        _ = sensor^
        return m^
    if kind == MODEL_MV_LINEAR_GAUSS:
        var who = String("MVLinearGauss")
        var fd = _dims(model, "F", who, context)
        var gd = _dims(model, "G", who, context)
        var dx = fd[0]
        var dy = gd[0]
        if dx < 1 or dx > SEQ_PF_DIM or fd[1] != dx or dy < 1 or dy > SEQ_PF_DIM or gd[1] != dx:
            raise Error("ValueError: MVLinearGauss: F must be (dx, dx) and G (dy, dx) with dx and dy at most "
                        + String(SEQ_PF_DIM))
        m.dx = dx
        m.dy = dy
        _matrix(model, "F", dx, dx, m.w, PM_F, who, context)
        _matrix(model, "G", dy, dx, m.w, PM_G, who, context)
        _matrix(model, "covX", dx, dx, m.w, PM_COVX, who, context)
        _matrix(model, "covY", dy, dy, m.w, PM_COVY, who, context)
        if family_raw_get(model, "mu0") is not None:
            _matrix(model, "mu0", dx, 0, m.w, PM_MU0, who, context)
        if family_raw_get(model, "cov0") is not None:
            _matrix(model, "cov0", dx, dx, m.w, PM_COV0, who, context)
        else:
            for i in range(SEQ_PF_DIM * SEQ_PF_DIM):  # small-loop(the 4 x 4 block: particles' default cov0 = covX)
                m.w[PM_COV0 + i] = m.w[PM_COVX + i]
        return m^
    if kind == MODEL_USER:
        var who = String("UserStateSpace")
        m.ut = usermodel_plan(family_raw_get(model, "transition"), who, "the transition", context, b)
        m.uo = usermodel_plan(family_raw_get(model, "observation"), who, "the observation log-density", context, b)
        var dx = um_plan_header(m.ut, UH_IN_SIZE)
        var t_ok = (um_plan_header(m.ut, UH_NIN) == 2 and dx >= 1 and dx <= SEQ_PF_DIM
                    and um_plan_header(m.ut, UH_IN_SIZE + 1) == dx and um_plan_header(m.ut, UH_OUTN) == dx)
        if not t_ok:
            raise Error("ValueError: " + who + ": the transition program takes two inputs, the state x and the "
                        + "standard normal noise z (each dx numbers, dx at most " + String(SEQ_PF_DIM) + "), and "
                        + "returns the next state (dx numbers)")
        var dy = um_plan_header(m.uo, UH_IN_SIZE + 1)
        var o_ok = (um_plan_header(m.uo, UH_NIN) == 2 and um_plan_header(m.uo, UH_IN_SIZE) == dx and dy >= 1
                    and dy <= SEQ_PF_DIM and um_plan_header(m.uo, UH_OUTN) == 1)
        if not o_ok:
            raise Error("ValueError: " + who + ": the observation program takes two inputs, the state x (" + String(dx)
                        + " numbers) and the observation y (at most " + String(SEQ_PF_DIM) + " numbers), and "
                        + "returns one number, log p(y | x)")
        m.dx = dx
        m.dy = dy
        m.obs = OBS_USER
        m.user_w = max(2 * um_plan_header(m.ut, UH_SLOTS), 2 * um_plan_header(m.uo, UH_SLOTS))
        if family_raw_get(model, "mu0") is not None:
            _matrix(model, "mu0", dx, 0, m.w, PM_MU0, who, context)
        if family_raw_get(model, "cov0") is not None:
            _matrix(model, "cov0", dx, dx, m.w, PM_COV0, who, context)
        else:
            for i in range(dx):  # small-loop(state dimensions: the default cov0 is the identity)
                m.w[PM_COV0 + i * SEQ_PF_DIM + i] = Float32(1.0)
        return m^
    raise Error("TypeError: ParticleFilter: unknown model kind " + String(kind))


def _flag_false(owner: PythonObject, name: String, who: String, why: String, b: PythonObject) raises:
    if Bool(py=py_call(b.bool, family_raw_get(owner, name))):
        raise Error("ValueError: " + who + ": " + name + "=True is not available; " + why)


def seqmc_pf_filter(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ParticleFilter.filter(data): args = (filter, data)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var pf = args[0]
    var who = String("ParticleFilter")
    var device = seq_device(family_raw_get(pf, "device"), "mojolearn." + who, context, b)
    var n = seq_int(family_raw_get(pf, "N"), who, "N", b)
    if n < 1 or n >= SEQ_INDEX_LIMIT:
        raise Error("ValueError: " + who + ": N must be between 1 and " + String(SEQ_INDEX_LIMIT - 1))
    var scheme_word = family_raw_get(pf, "resampling")
    var scheme = RESAMPLE_SYSTEMATIC
    if py_type(scheme_word) is b.str and String(scheme_word) == "stratified":
        scheme = RESAMPLE_STRATIFIED
    elif not (py_type(scheme_word) is b.str and String(scheme_word) == "systematic"):
        raise Error("ValueError: " + who + ": resampling must be 'systematic' or 'stratified' (the schemes whose "
                    + "particle choice is pinned on every device)")
    var essmin = seq_float(family_raw_get(pf, "ESSrmin"), who, "ESSrmin", b)
    if not (essmin >= 0.0):
        raise Error("ValueError: " + who + ": ESSrmin must be non-negative")
    var aux = Bool(py=py_call(b.bool, family_raw_get(pf, "auxiliary")))
    _flag_false(pf, "store_history", who, "read X_ and lw_ (the final particles) and the per-step summaries", b)
    _flag_false(pf, "verbose", who, "read the per-step summaries after the run", b)
    _flag_false(pf, "qmc", who, "the draws are a counter-based pseudo-random stream", b)
    if family_raw_get(pf, "collect") is not None:
        raise Error("ValueError: " + who + ": collect must be None; the weighted means and variances are always "
                    + "kept (means_, vars_)")
    var seed = seq_seed(family_raw_get(pf, "random_state"), who, b)
    var m = _read_model(family_raw_get(pf, "model"), context, b)
    var data = seq_f32(args[1], who, "data", context, 3)
    var shape = data.array.shape
    var nb = 1
    var nt = data.rows
    var dy = 1
    if data.nd == 3:
        nb = Int(py=shape[0])
        nt = Int(py=shape[1])
        dy = Int(py=shape[2])
    elif data.nd == 2:
        dy = Int(py=shape[1])
    if nt < 1 or nb < 1:
        raise Error("ValueError: " + who + ": data must hold at least one step")
    if dy != m.dy:
        raise Error("ValueError: " + who + ": data has " + String(dy) + " numbers per step; the model observes "
                    + String(m.dy))
    if nb * n >= SEQ_INDEX_LIMIT * 8:
        raise Error("ValueError: " + who + ": too many particles over every filter (" + String(nb * n) + ")")
    var dx = m.dx
    var steps = nb * nt
    var units = nb * n
    var loglts = List[Float32](length=steps, fill=Float32(0.0))
    var ess = List[Float32](length=steps, fill=Float32(0.0))
    var rs = List[Int32](length=steps, fill=Int32(0))
    var means = List[Float32](length=steps * dx, fill=Float32(0.0))
    var vars_ = List[Float32](length=steps * dx, fill=Float32(0.0))
    var xs = List[Float32](length=units * dx, fill=Float32(0.0))
    var lws = List[Float32](length=units, fill=Float32(0.0))
    var words = Words(RUN_PF_FILTER)
    words.put(nb)
    words.put(nt)
    words.put(n)
    words.put(dx)
    words.put(m.dy)
    words.put(m.obs)
    words.putb(m.factor_x)
    words.putb(aux)
    words.put(scheme)
    words.putf(essmin)
    words.put(seed)
    words.put(data.address)
    words.put(Int(m.w.unsafe_ptr()))
    words.put(Int(loglts.unsafe_ptr()))
    words.put(Int(ess.unsafe_ptr()))
    words.put(Int(rs.unsafe_ptr()))
    words.put(Int(means.unsafe_ptr()))
    words.put(Int(vars_.unsafe_ptr()))
    words.put(Int(xs.unsafe_ptr()))
    words.put(Int(lws.unsafe_ptr()))
    words.put(Int(m.ut.unsafe_ptr()) if len(m.ut) > 0 else 0)
    words.put(len(m.ut))
    words.put(Int(m.uo.unsafe_ptr()) if len(m.uo) > 0 else 0)
    words.put(len(m.uo))
    words.put(m.user_w)
    var image = seq_image(device, context, "mojolearn." + who, b)
    # RUN
    seq_run(image, words)
    mods.released()
    _ = data.address  # the admitted inputs stay alive through the run above
    _ = len(m.w)
    _ = len(m.ut)
    _ = len(m.uo)
    # PACK
    var one = data.nd < 3
    var final_lt = List[Float64](length=nb, fill=0.0)
    for f in range(nb):  # small-loop(filters: one word each, the last step's estimate)
        final_lt[f] = Float64(loglts[f * nt + nt - 1])
    if one:
        py_setattr(pf, "logLt_", PythonObject(final_lt[0]))
    else:
        py_setattr(pf, "logLt_", seq_f64_out(final_lt, Python.tuple(nb), context))
    py_setattr(pf, "logLts_", seq_f32_wide(loglts, steps, Python.tuple(nt) if one else Python.tuple(nb, nt), context))
    py_setattr(pf, "ESSs_", seq_f32_wide(ess, steps, Python.tuple(nt) if one else Python.tuple(nb, nt), context))
    py_setattr(pf, "rs_flags_", seq_i64_out(rs, steps, Python.tuple(nt) if one else Python.tuple(nb, nt), context))
    py_setattr(pf, "means_", seq_f32_wide(means, steps * dx, Python.tuple(nt, dx) if one
                                          else Python.tuple(nb, nt, dx), context))
    py_setattr(pf, "vars_", seq_f32_wide(vars_, steps * dx, Python.tuple(nt, dx) if one
                                         else Python.tuple(nb, nt, dx), context))
    py_setattr(pf, "X_", seq_f32_wide(xs, units * dx, Python.tuple(n, dx) if one else Python.tuple(nb, n, dx), context))
    py_setattr(pf, "lw_", seq_f32_wide(lws, units, Python.tuple(n) if one else Python.tuple(nb, n), context))
    return pf
