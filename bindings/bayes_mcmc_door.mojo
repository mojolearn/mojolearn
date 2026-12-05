# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.bayes.MCMC` (lane nf-mcmc, 2026-12-01), reached from the family's entry
(bindings/bayes_family_door.mojo) for BAYES_OP_RUN, BAYES_OP_GET_SAMPLES and BAYES_OP_GET_EXTRA.

UNPACK (the only place a Python object is read): the MCMC object's fields (num_warmup, num_samples, num_chains,
thinning, chain_method, postprocess_fn, progress_bar, jit_model_args, device), its sampler's (the kind and its
NumPyro parameters), the sampler's model (the kind, its arrays as float32, its prior scales) and the call's
arguments (rng_key, init_params, extra_fields), every one ONCE, before any work, every refusal first. The door then
allocates the outputs, writes ONE request (bayes/run.mojo `McmcRequest`) and RUN is that request on the column the
admitted device selects: the host column with the GIL released, or the GPU image `_mojolearn_x_bayes` connected at
import (python/mojolearn/_bayes_door.py). PACK: the samples, the extra fields and the last state as attributes of the
MCMC object.

`get_samples` and `get_extra_fields` (PACK only): the stored (chains, draws, ...) arrays, or with
group_by_chain=False new (chains * draws, ...) arrays, one copy each.
No module state.
"""
from std.math import isfinite
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.py_attr import py_attr
from bindings.family_raw_attr_pack import family_raw_get
from bindings.classical_arrays_door import classical_address
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_storage_native,
)
from bindings.admitted_input_run import admitted_view_kind
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from core.host_finite_scan import host_all_finite_f32
from bayes.native_abi import BAYES_NATIVE_ABI, BAYES_NATIVE_COUNT, BAYES_OP_DEVICE_RUN
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from bayes.models import MODEL_MVN, MODEL_LINREG, MODEL_LOGREG, MODEL_HIER, MODEL_MAX_SITES, model_dim, model_sites
from bayes.samplers import (
    ALGO_RWM, ALGO_HMC, ALGO_NUTS, PL_ALGO, PL_KIND, PL_N, PL_P, PL_D, PL_INTERCEPT, PL_S0, PL_S1, PL_S2, PL_CHAINS,
    PL_WARMUP, PL_SAMPLES, PL_THIN, PL_KEPT, PL_SEED_LO, PL_SEED_HI, PL_EPS0, PL_ADAPT_STEP, PL_ADAPT_MASS,
    PL_TARGET, PL_DEPTH, PL_NSTEPS, PL_TRAJ, PL_SCALE, PL_HAS_INIT, PL_STRIDE, EF_ACCEPT, EF_ENERGY, EF_COUNT,
    EI_DIVERGING, EI_STEPS, EI_DEPTH, EI_COUNT, BAYES_MAX_HMC_STEPS, workspace_stride, word_of,
)
from bayes.run import McmcRequest, Words, run_host
# lane nf-usermodels (2026-12-01): mojolearn.bayes.UserModel (a log density stated as a program)
from bayes.usermodel_body import MODEL_USER, user_scratch_words, user_site_size
from bindings.bayes_usermodel_door import (
    bayes_usermodel_buf, bayes_usermodel_dim, bayes_usermodel_inputs, bayes_usermodel_site_name,
)

#: the samplers run on the host cores and on the device
comptime _BAYES_HAS_GPU = True
#: the deepest tree a NUTS call may ask for (the workspace holds 2 x depth checkpoint vectors per chain)
comptime BAYES_MAX_TREE_DEPTH = 15
#: the extra-field names, in the order of the EF_* then EI_* words
comptime _N_EXTRA = 5


def _extra_name(i: Int) -> String:
    if i == 0:
        return "accept_prob"
    if i == 1:
        return "potential_energy"
    if i == 2:
        return "diverging"
    if i == 3:
        return "num_steps"
    return "tree_depth"


def _site_name(kind: Int, t: Int) -> String:
    if kind == MODEL_MVN:
        return "x"
    if kind == MODEL_HIER:
        if t == 0:
            return "mu"
        if t == 1:
            return "tau"
        if t == 2:
            return "theta"
        return "eta"
    if t == 0:
        return "coef"
    if t == 1:
        return "intercept"
    return "sigma"


def _site_vector(kind: Int, t: Int) -> Bool:
    if kind == MODEL_USER:  # lane nf-usermodels: every site of a user model keeps its vector axis
        return True
    """Whether site t has its own axis (a vector parameter) or is a scalar per draw."""
    if kind == MODEL_MVN:
        return True
    if kind == MODEL_HIER:
        return t >= 2
    return t == 0


# ---------------------------------------------------------------- argument words


def _is_int(v: PythonObject, b: PythonObject) raises -> Bool:
    if py_type(v) is b.bool:
        return False
    return Bool(py=py_call(b.isinstance, v, b.int))


def _int(v: PythonObject, b: PythonObject, who: String, name: String, lo: Int) raises -> Int:
    if not _is_int(v, b):
        raise Error("TypeError: " + who + ": " + name + " must be an integer")
    var x = Int(py=v)
    if x < lo:
        raise Error("ValueError: " + who + ": " + name + " must be at least " + String(lo) + ", got " + String(x))
    return x


def _float(v: PythonObject, b: PythonObject, who: String, name: String) raises -> Float64:
    if py_type(v) is b.bool or py_type(v) is b.str:
        raise Error("TypeError: " + who + ": " + name + " must be a number")
    var x = Float64(py=py_call(b.float, v))
    if not isfinite(x):
        raise Error("ValueError: " + who + ": " + name + " must be finite")
    return x


def _positive(v: PythonObject, b: PythonObject, who: String, name: String) raises -> Float64:
    var x = _float(v, b, who, name)
    if not (x > 0.0):
        raise Error("ValueError: " + who + ": " + name + " must be positive, got " + String(x))
    return x


def _flag(v: PythonObject, b: PythonObject) raises -> Bool:
    return Bool(py=py_call(b.bool, v))


def _text(v: PythonObject, b: PythonObject) raises -> String:
    if py_type(v) is not b.str:
        return String("")
    return String(v)


def _f32(source: PythonObject, who: String, name: String, context: PythonObject) raises -> AdmittedBuf:
    """`source` as C-order float32 words (float32 as it is, any other numeric dtype converted once), refused when
    any word is NaN or infinite."""
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    _ = admitted_view_kind(view, name)
    var buf = admitted_typed_c(view, hold^, "<f4", name, context)
    var count = 1
    for i in range(len(buf.shape)):  # driver-loop: over the array's axes
        count *= buf.shape[i]
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr), count):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return buf^


def _count(buf: AdmittedBuf) -> Int:
    var c = 1
    for i in range(len(buf.shape)):  # driver-loop: over the array's axes
        c *= buf.shape[i]
    return c


def _f32_out(shape: List[Int], context: PythonObject) raises -> PythonObject:
    """A new float32 array of `shape` (uninitialised: the run writes every word)."""
    return admitted_storage_native(shape, "<f4", context)


def _i64_out(shape: List[Int], context: PythonObject) raises -> PythonObject:
    return admitted_storage_native(shape, "<i8", context)


def _addr(array: PythonObject) raises -> Int:
    return Int(py=classical_address(array))


# ---------------------------------------------------------------- the model


struct _Model(Movable):
    """The admitted model: its kind, sizes, prior scales and its two data buffers (kept alive for the call)."""
    var kind: Int
    var n: Int
    var p: Int
    var intercept: Bool
    var s0: Float64
    var s1: Float64
    var s2: Float64
    var a: AdmittedBuf
    var b: AdmittedBuf

    def __init__(out self, kind: Int, n: Int, p: Int, intercept: Bool, s0: Float64, s1: Float64, s2: Float64,
                 var a: AdmittedBuf, var b: AdmittedBuf):
        self.kind = kind
        self.n = n
        self.p = p
        self.intercept = intercept
        self.s0 = s0
        self.s1 = s1
        self.s2 = s2
        self.a = a^
        self.b = b^


def _model(model: PythonObject, b: PythonObject, context: PythonObject) raises -> _Model:
    """The sampler's model (python/mojolearn/bayes.py: `_kind` names the built-in family)."""
    var kind_word = py_call(b.getattr, model, PythonObject("_kind"), PythonObject(None))
    if kind_word is None or not _is_int(kind_word, b):
        raise Error("TypeError: MCMC: the sampler's model must be a mojolearn.bayes model (MultivariateNormalModel, "
                    + "LinearRegressionModel, LogisticRegressionModel, HierarchicalNormalModel, or UserModel over a "
                    + "saved mojolearn.ops program); a Python log-density callable is not run")
    var kind = Int(py=kind_word)
    if kind == MODEL_MVN:
        var who = String("MultivariateNormalModel")
        var loc = _f32(family_raw_get(model, "loc"), who, "loc", context)
        var cov = _f32(family_raw_get(model, "covariance_matrix"), who, "covariance_matrix", context)
        if len(loc.shape) != 1 or loc.shape[0] < 1:
            raise Error("ValueError: MultivariateNormalModel: loc must be one-dimensional with at least one value")
        var k = loc.shape[0]
        if len(cov.shape) != 2 or cov.shape[0] != k or cov.shape[1] != k:
            raise Error("ValueError: MultivariateNormalModel: covariance_matrix must have shape (" + String(k) + ", "
                        + String(k) + ")")
        return _Model(kind, 0, k, False, 1.0, 1.0, 1.0, loc^, cov^)
    if kind == MODEL_LINREG or kind == MODEL_LOGREG:
        var who = String("LinearRegressionModel") if kind == MODEL_LINREG else String("LogisticRegressionModel")
        var x = _f32(family_raw_get(model, "X"), who, "X", context)
        var y = _f32(family_raw_get(model, "y"), who, "y", context)
        if len(x.shape) != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise Error("ValueError: " + who + ": X must be two-dimensional (n_samples, n_features), not empty")
        var n = x.shape[0]
        var p = x.shape[1]
        if _count(y) != n or len(y.shape) > 2 or (len(y.shape) == 2 and y.shape[1] != 1):
            raise Error("ValueError: " + who + ": y must hold one value per row of X (" + String(n) + ")")
        if kind == MODEL_LOGREG:
            var yp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y.addr)
            for i in range(n):  # admission: every label 0 or 1
                if yp[i] != Float32(0.0) and yp[i] != Float32(1.0):
                    raise Error("ValueError: LogisticRegressionModel: y must hold 0 and 1 (or False and True)")
        var intercept = _flag(family_raw_get(model, "fit_intercept"), b)
        var s0 = _positive(family_raw_get(model, "prior_scale"), b, who, "prior_scale")
        var s1 = _positive(family_raw_get(model, "intercept_scale"), b, who, "intercept_scale")
        var s2 = 1.0
        if kind == MODEL_LINREG:
            s2 = _positive(family_raw_get(model, "sigma_scale"), b, who, "sigma_scale")
        return _Model(kind, n, p, intercept, s0, s1, s2, x^, y^)
    if kind == MODEL_HIER:
        var who = String("HierarchicalNormalModel")
        var y = _f32(family_raw_get(model, "y"), who, "y", context)
        var s = _f32(family_raw_get(model, "sigma"), who, "sigma", context)
        if len(y.shape) != 1 or y.shape[0] < 1:
            raise Error("ValueError: HierarchicalNormalModel: y must be one-dimensional with at least one group")
        var nj = y.shape[0]
        if len(s.shape) != 1 or s.shape[0] != nj:
            raise Error("ValueError: HierarchicalNormalModel: sigma must hold one value per group (" + String(nj)
                        + ")")
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=s.addr)
        for j in range(nj):  # admission: every standard error positive
            if not (sp[j] > Float32(0.0)):
                raise Error("ValueError: HierarchicalNormalModel: sigma must be positive")
        var s1 = _positive(family_raw_get(model, "mu_scale"), b, who, "mu_scale")
        var s2 = _positive(family_raw_get(model, "tau_scale"), b, who, "tau_scale")
        return _Model(kind, 0, nj, False, 1.0, s1, s2, y^, s^)
    if kind == MODEL_USER:  # lane nf-usermodels: `a` (and `b`, not read) is the program's plan
        var plan = bayes_usermodel_buf(model, b, context)
        var words = plan.shape[0]
        var dim = bayes_usermodel_dim(plan.addr)
        var plan_b = AdmittedBuf(plan.keep, plan.addr, plan.shape.copy())
        return _Model(kind, words, dim, False, 1.0, 1.0, 1.0, plan^, plan_b^)
    raise Error("ValueError: MCMC: unknown model kind " + String(kind))


# ---------------------------------------------------------------- the column


def bayes_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a call, decided once per call from the admitted device: None for the host column (an
    explicit device="cpu" beside a GPU set, or a CPU-only installation, whose context holds no GPU image), else the
    GPU image `_mojolearn_x_bayes` connected at import. A GPU installation whose image did not load refuses in words;
    the call never runs the host column in its place."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("bayes_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_bayes: " + String(image))
    return image


def bayes_run(image: PythonObject, words: Words) raises:
    """RUN of a request: on the host cores with the GIL released, or the GPU image's typed table
    (`x_bayes_native_api_v1`, operation 0, bayes/native_entry.mojo) with the GIL released, connected once per process
    (a hit is one entry read and one identity compare); its refusal propagates in its own words. Lane typed-core-L8
    wave 5: was the by-name `x_bayes_run` export called with two boxed integers, which returned its error text."""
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
    var provider = neural_descriptor_connect_once(image, "x_bayes_native_api_v1", String(BAYES_NATIVE_ABI),
                                                  BAYES_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, BAYES_OP_DEVICE_RUN, [words.address()], [words.count()],
                                  List[Float64]())
    _ = words.count()  # the words were read in place by the entry above


# ---------------------------------------------------------------- MCMC.run


def bayes_mcmc_run(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MCMC.run: args = (mcmc, rng_key, init_params, extra_fields, model_args, model_kwargs)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("MCMC")
    var mcmc = args[0]
    if Int(py=py_call(b.len, args[4])) != 0 or Int(py=py_call(b.len, args[5])) != 0:
        raise Error("TypeError: MCMC.run: model arguments are not taken: the built-in models hold their data "
                    + "(pass it to the model's constructor)")
    var device = function_device_admit(family_raw_get(mcmc, "device"), "mojolearn.bayes.MCMC", _BAYES_HAS_GPU, True,
                                       context, b)
    var sampler = family_raw_get(mcmc, "sampler")
    var algo_word = py_call(b.getattr, sampler, PythonObject("_algo"), PythonObject(None))
    if algo_word is None or not _is_int(algo_word, b):
        raise Error("TypeError: MCMC: sampler must be mojolearn.bayes.NUTS, HMC or RandomWalkMetropolis")
    var algo = Int(py=algo_word)
    if algo != ALGO_RWM and algo != ALGO_HMC and algo != ALGO_NUTS:
        raise Error("ValueError: MCMC: unknown sampler kind " + String(algo))
    var num_warmup = _int(family_raw_get(mcmc, "num_warmup"), b, who, "num_warmup", 0)
    var num_samples = _int(family_raw_get(mcmc, "num_samples"), b, who, "num_samples", 1)
    var chains = _int(family_raw_get(mcmc, "num_chains"), b, who, "num_chains", 1)
    var thin = _int(family_raw_get(mcmc, "thinning"), b, who, "thinning", 1)
    var kept = num_samples // thin
    if kept < 1:
        raise Error("ValueError: MCMC: num_samples // thinning must be at least 1 (num_samples " + String(num_samples)
                    + ", thinning " + String(thin) + ")")
    var method = _text(family_raw_get(mcmc, "chain_method"), b)
    if method != "parallel" and method != "sequential" and method != "vectorized":
        raise Error("ValueError: MCMC: chain_method must be 'parallel', 'sequential' or 'vectorized'")
    if family_raw_get(mcmc, "postprocess_fn") is not None:
        raise Error("ValueError: MCMC: postprocess_fn must be None: a Python callable is not run during sampling; "
                    + "transform the returned samples afterwards")
    _ = _flag(family_raw_get(mcmc, "progress_bar"), b)
    _ = _flag(family_raw_get(mcmc, "jit_model_args"), b)
    var model = _model(family_raw_get(sampler, "model"), b, context)
    var d = model_dim(model.kind, model.n, model.p, model.intercept)
    # the sampler's parameters (NumPyro's names)
    var eps0 = 1.0
    var adapt_step = False
    var adapt_mass = False
    var target = 0.8
    var depth = 0
    var nsteps = 0
    var traj = 6.283185307179586
    var scale = 1.0
    if algo == ALGO_RWM:
        scale = _positive(family_raw_get(sampler, "scale"), b, "RandomWalkMetropolis", "scale")
    else:
        var sname = String("NUTS") if algo == ALGO_NUTS else String("HMC")
        eps0 = _positive(family_raw_get(sampler, "step_size"), b, sname, "step_size")
        adapt_step = _flag(family_raw_get(sampler, "adapt_step_size"), b)
        adapt_mass = _flag(family_raw_get(sampler, "adapt_mass_matrix"), b)
        if _flag(family_raw_get(sampler, "dense_mass"), b):
            raise Error("ValueError: " + sname + ": dense_mass=True is not available; the mass matrix is diagonal "
                        + "(dense_mass=False)")
        target = _float(family_raw_get(sampler, "target_accept_prob"), b, sname, "target_accept_prob")
        if not (target > 0.0 and target < 1.0):
            raise Error("ValueError: " + sname + ": target_accept_prob must be in (0, 1)")
        if algo == ALGO_NUTS:
            depth = _int(family_raw_get(sampler, "max_tree_depth"), b, sname, "max_tree_depth", 1)
            if depth > BAYES_MAX_TREE_DEPTH:
                raise Error("ValueError: NUTS: max_tree_depth must be at most " + String(BAYES_MAX_TREE_DEPTH))
        else:
            var ns = family_raw_get(sampler, "num_steps")
            if ns is not None:
                nsteps = _int(ns, b, sname, "num_steps", 1)
                if nsteps > BAYES_MAX_HMC_STEPS:
                    raise Error("ValueError: HMC: num_steps must be at most " + String(BAYES_MAX_HMC_STEPS))
            else:
                traj = _positive(family_raw_get(sampler, "trajectory_length"), b, sname, "trajectory_length")
    # the call's arguments
    var key = args[1]
    if not _is_int(key, b):
        raise Error("TypeError: MCMC.run: rng_key must be a non-negative integer seed (a JAX PRNGKey is not "
                    + "accepted)")
    var seed = Int(py=key)
    if seed < 0:
        raise Error("ValueError: MCMC.run: rng_key must be a non-negative integer seed")
    var init_list = List[Float32]()
    var has_init = args[2] is not None
    if has_init:
        var ib = _f32(args[2], who, "init_params", context)
        var ic = _count(ib)
        var ip = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ib.addr)
        if len(ib.shape) == 1 and ic == d:
            init_list = List[Float32](length=chains * d, fill=Float32(0.0))
            for c in range(chains):  # admission: the one point given to every chain
                for i in range(d):
                    init_list[c * d + i] = ip[i]
        elif len(ib.shape) == 2 and ib.shape[0] == chains and ib.shape[1] == d:
            init_list = List[Float32](length=chains * d, fill=Float32(0.0))
            for i in range(chains * d):  # admission: one copy into the call's own words
                init_list[i] = ip[i]
        else:
            raise Error("ValueError: MCMC.run: init_params must have shape (" + String(d) + ",) or ("
                        + String(chains) + ", " + String(d) + ") (the unconstrained parameters)")
    var fields = args[3]
    var n_fields = Int(py=py_call(b.len, fields))
    for i in range(n_fields):  # admission: every requested extra field is known
        var name = _text(fields[i], b)
        var known = False
        for e in range(_N_EXTRA):
            known = known or name == _extra_name(e)
        if not known:
            raise Error("ValueError: MCMC.run: unknown extra field " + String(fields[i]) + "; the fields are "
                        + "accept_prob, potential_energy, diverging, num_steps and tree_depth")
    var image = bayes_image(device, context, "mojolearn.bayes.MCMC", b)
    # the outputs (the run writes every word)
    var sizes = model_sites(model.kind, model.p, model.intercept)
    if model.kind == MODEL_USER:  # lane nf-usermodels: site t is input t of the program
        for t in range(MODEL_MAX_SITES):  # small-loop(the four sites)
            sizes[t] = user_site_size(model.a.addr, t)
    var q = McmcRequest()
    q.plan[PL_ALGO] = Int64(algo)
    q.plan[PL_KIND] = Int64(model.kind)
    q.plan[PL_N] = Int64(model.n)
    q.plan[PL_P] = Int64(model.p)
    q.plan[PL_D] = Int64(d)
    q.plan[PL_INTERCEPT] = Int64(1) if model.intercept else Int64(0)
    q.plan[PL_S0] = word_of(Float32(model.s0))
    q.plan[PL_S1] = word_of(Float32(model.s1))
    q.plan[PL_S2] = word_of(Float32(model.s2))
    q.plan[PL_CHAINS] = Int64(chains)
    q.plan[PL_WARMUP] = Int64(num_warmup)
    q.plan[PL_SAMPLES] = Int64(num_samples)
    q.plan[PL_THIN] = Int64(thin)
    q.plan[PL_KEPT] = Int64(kept)
    q.plan[PL_SEED_LO] = Int64(seed & 0xFFFFFFFF)
    q.plan[PL_SEED_HI] = Int64((seed >> 32) & 0xFFFFFFFF)
    q.plan[PL_EPS0] = word_of(Float32(eps0))
    q.plan[PL_ADAPT_STEP] = Int64(1) if adapt_step else Int64(0)
    q.plan[PL_ADAPT_MASS] = Int64(1) if adapt_mass else Int64(0)
    q.plan[PL_TARGET] = word_of(Float32(target))
    q.plan[PL_DEPTH] = Int64(depth)
    q.plan[PL_NSTEPS] = Int64(nsteps)
    q.plan[PL_TRAJ] = word_of(Float32(traj))
    q.plan[PL_SCALE] = word_of(Float32(scale))
    q.plan[PL_HAS_INIT] = Int64(1) if has_init else Int64(0)
    q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth))
    if model.kind == MODEL_USER:  # lane nf-usermodels: each chain's scratch (2 S words) after the sampler's words
        q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth) + user_scratch_words(model.a.addr))
    q.a = model.a.addr
    q.b = model.b.addr
    q.init = Int(init_list.unsafe_ptr()) if has_init else 0
    var site_arrays = List[PythonObject]()
    for t in range(MODEL_MAX_SITES):  # driver-loop: over the model's named outputs (at most four)
        if sizes[t] == 0:
            site_arrays.append(PythonObject(None))
            continue
        var shape = List[Int]()
        shape.append(chains)
        shape.append(kept)
        if _site_vector(model.kind, t):
            shape.append(sizes[t])
        var arr = _f32_out(shape, context)
        q.site[t] = _addr(arr)
        q.size[t] = sizes[t]
        site_arrays.append(arr)
    var draw_shape = List[Int]()
    draw_shape.append(chains)
    draw_shape.append(kept)
    var extra_arrays = List[PythonObject]()
    for f in range(EF_COUNT):  # driver-loop: over the float extra fields
        var arr = _f32_out(draw_shape, context)
        q.ef[f] = _addr(arr)
        extra_arrays.append(arr)
    for f in range(EI_COUNT):  # driver-loop: over the integer extra fields
        var arr = _i64_out(draw_shape, context)
        q.ei[f] = _addr(arr)
        extra_arrays.append(arr)
    var cd = List[Int]()
    cd.append(chains)
    cd.append(d)
    var c1 = List[Int]()
    c1.append(chains)
    var pos = _f32_out(cd, context)
    var step = _f32_out(c1, context)
    var invm = _f32_out(cd, context)
    q.out_pos = _addr(pos)
    q.out_step = _addr(step)
    q.out_invm = _addr(invm)
    # RUN
    var words = q.write()
    bayes_run(image, words)
    # PACK
    var samples = Python.dict()
    for t in range(MODEL_MAX_SITES):  # driver-loop: over the model's named outputs
        if sizes[t] > 0:
            if model.kind == MODEL_USER:  # lane nf-usermodels: the UserModel's param_names
                py_setitem(samples, bayes_usermodel_site_name(family_raw_get(sampler, "model"), t,
                                                              bayes_usermodel_inputs(model.a.addr), b), site_arrays[t])
            else:
                py_setitem(samples, PythonObject(_site_name(model.kind, t)), site_arrays[t])
    var extra = Python.dict()
    for e in range(_N_EXTRA):  # driver-loop: over the extra fields
        py_setitem(extra, PythonObject(_extra_name(e)), extra_arrays[e])
    var last = Python.dict()
    py_setitem(last, PythonObject("z"), pos)
    py_setitem(last, PythonObject("step_size"), step)
    py_setitem(last, PythonObject("inverse_mass_matrix"), invm)
    py_setattr(mcmc, "_samples", samples)
    py_setattr(mcmc, "_extra", extra)
    py_setattr(mcmc, "_extra_fields", py_call(b.tuple, fields))
    py_setattr(mcmc, "last_state", last)
    # The run is complete: `digest_` (python/mojolearn/bayes.py, the shared `_mode.CheckMixin`) reads this flag as
    # "fitted", since NumPyro's names carry no trailing "_" (lane cov-nf-c, 2026-12-01). Once per run.
    py_setattr(mcmc, "_mojolearn_fitted", PythonObject(True))
    _ = len(init_list)
    _ = model.a.addr
    _ = model.b.addr
    _ = words.count()
    return PythonObject(None)


# ---------------------------------------------------------------- get_samples, get_extra_fields


def _flat_copy(array: PythonObject, item: Int, typestr: String, context: PythonObject, b: PythonObject) raises -> PythonObject:
    """A new array of shape (chains * draws, ...) holding the words of a stored (chains, draws, ...) array (one
    copy)."""
    var shape_obj = py_attr(array, "shape")
    var rank = Int(py=py_call(b.len, shape_obj))
    var shape = List[Int]()
    shape.append(Int(py=shape_obj[0]) * Int(py=shape_obj[1]))
    var count = shape[0]
    for i in range(2, rank):  # driver-loop: over the array's trailing axes
        var s = Int(py=shape_obj[i])
        shape.append(s)
        count *= s
    var res = admitted_storage_native(shape, typestr, context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_addr(res)),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_addr(array)),
                      count=count * item)
    return res


def _stored(mcmc: PythonObject, name: String) raises -> PythonObject:
    var value = py_get(py_attr(mcmc, "__dict__"), PythonObject(name), PythonObject(None))
    if value is None:
        raise Error("RuntimeError: MCMC: no samples yet; call run() first")
    return value


def bayes_get_samples(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MCMC.get_samples: args = (mcmc, group_by_chain)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var stored = _stored(args[0], "_samples")
    var grouped = _flag(args[1], b)
    var res = Python.dict()
    var keys = py_call(b.list, stored)
    var n = Int(py=py_call(b.len, keys))
    for i in range(n):  # driver-loop: over the named outputs
        var key = keys[i]
        var arr = py_get(stored, key)
        py_setitem(res, key, arr if grouped else _flat_copy(arr, 4, "<f4", context, b))
    return res


def bayes_get_extra(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """MCMC.get_extra_fields: args = (mcmc, group_by_chain). The fields given to run, and always `diverging`
    (NumPyro's default)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var stored = _stored(args[0], "_extra")
    var fields = _stored(args[0], "_extra_fields")
    var grouped = _flag(args[1], b)
    var res = Python.dict()
    var n = Int(py=py_call(b.len, fields))
    for e in range(_N_EXTRA):  # driver-loop: over the extra fields, in their fixed order
        var name = _extra_name(e)
        var wanted = name == "diverging"
        for i in range(n):
            wanted = wanted or _text(fields[i], b) == name
        if not wanted:
            continue
        var arr = py_get(stored, PythonObject(name))
        var is_float = e < EF_COUNT
        var typestr = String("<f4") if is_float else String("<i8")
        if grouped:
            py_setitem(res, PythonObject(name), arr)
        else:
            py_setitem(res, PythonObject(name), _flat_copy(arr, 4 if is_float else 8, typestr, context, b))
    return res
