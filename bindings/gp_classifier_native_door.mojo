# SPDX-License-Identifier: Apache-2.0
# GaussianProcessClassifier boundary admission (UNPACK) and the pieces its
# public door and the GPC shard workers share: the estimator's parameter checks
# (`gpc_validate`), its binding and mode check (`_gpc_ext`), the `_BinaryLaplace`
# publication (`_gpc_binary_result`, `_gpc_set_fitted`), and the workers' binary
# fit, latent pass and one-vs-rest combine (bindings/parallel_shard_native_door.mojo).
# Every public operation runs over the Gp member with the view hold
# (providers/python/gpc_member_public_door.mojo; lane typed-core-L2, wave 4f).
# TOMBSTONE (door code, not an experiment): the door's own fit / predict /
# predict_proba / latent_mean_and_variance / score paths and its resident
# record (`gpc_resident_fitted_v1`) were deleted when the class moved onto the
# member; recoverable at the parent of the commit that removed them.
from core.gp_native_api import GPCFitRequest, GPCQueryRequest, GPCCombineRequest
from core.native_label_codes import NativeLabelCodes
from core.gp_native_storage import GPCQueryScratch
from bindings.gp_native_boundary_door import GPConnection, gp_kernel_view, gp_run
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_fields, py_setitem
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address
# thin-unpack-kit (2026-11-11): one C-API read per scalar parameter in place
# of a call of the builtin bool/int (same semantics and exceptions).
from bindings.boundary_read_door import read_bool, read_int_like
from bindings.family_common_unpack import family_repr, family_is_str, family_isinstance
from bindings.family_common_pack import family_call, family_array, family_field
from core.gp_native_fit_summary import GPCFitSummary
from bindings.gp_common_native_pack import gp_extension, gp_f32
from bindings.gp_keys_unpack import gp_keys
from bindings.py_balanced import py_item

comptime _NAME = "mojolearn GaussianProcessClassifier"
comptime _K_PROD = 5


def _gpc_ext(model: PythonObject, binding: PythonObject, context: PythonObject) raises -> PythonObject:
    return gp_extension(model, binding, _NAME, "rebuild it with bash bindings/build_gp.sh", context)


def _gpc_default_kernel(context: PythonObject) raises -> PythonObject:
    """`ConstantKernel(1.0) * RBF(1.0)` with scikit-learn's default bounds."""
    var b = native_loaded_module("builtins")
    var nk = gp_keys()
    var classes = py_item(context, nk[].k_family_gp_classes)
    var pair_bounds = py_item(context, nk[].k_family_gp_default_bounds)
    var const = family_call(b.object.__new__, py_item(classes, nk[].k_const))
    var cf = py_fields(const)
    py_setitem(cf, nk[].k_constant_value, PythonObject(Float64(1.0)))
    py_setitem(cf, nk[].k_constant_value_bounds, Python.list(pair_bounds))
    var rbf = family_call(b.object.__new__, py_item(classes, nk[].k_rbf))
    var rf = py_fields(rbf)
    py_setitem(rf, nk[].k_length_scale, Python.list(PythonObject(Float64(1.0))))
    py_setitem(rf, nk[].k_length_scale_bounds, Python.list(pair_bounds))
    var pair = family_call(b.object.__new__, py_item(classes, nk[].k_combined))
    var pf = py_fields(pair)
    py_setitem(pf, nk[].k_a, const)
    py_setitem(pf, nk[].k_b, rbf)
    py_setitem(pf, nk[].k_op, PythonObject(_K_PROD))
    py_setitem(pf, nk[].k_sym, PythonObject("*"))
    return pair


def _gpc_equal(value: PythonObject, text: String) raises -> Bool:
    """Compare an admitted native string option without importing operator."""
    return family_is_str(value) and String(value) == text


def gpc_validate(model: PythonObject, context: PythonObject) raises:
    """`GaussianProcessClassifier._validate_params`."""
    gpc_validate_fields(py_fields(model), context)


def gpc_validate_fields(fields: PythonObject, context: PythonObject) raises:
    """`gpc_validate` on a field dictionary: reads the public parameters from
    `fields` and writes the private fit settings (`_kernel`,
    `_max_iter_predict`) into the same dictionary. The member admit passes a
    scratch copy so the caller's template estimator is never changed."""
    var bt = builtin_types()
    var kernel = family_field(fields, "kernel")
    var optimizer = family_field(fields, "optimizer")
    var n_restarts = family_field(fields, "n_restarts_optimizer")
    var max_iter = family_field(fields, "max_iter_predict")
    var warm_start = family_field(fields, "warm_start")
    var copy_x = family_field(fields, "copy_X_train")
    var multi_class = family_field(fields, "multi_class")
    var n_jobs = family_field(fields, "n_jobs")
    if kernel is None:
        kernel = _gpc_default_kernel(context)
    var nk = gp_keys()
    if not family_isinstance(kernel, py_item(context, nk[].k_family_gp_kernel_base)):
        raise Error("TypeError: " + String(_NAME) + ": kernel must be a composition of mojolearn's RBF, "
                    + "Matern, ConstantKernel and WhiteKernel (DEVIATION 1761)")
    if not (optimizer is None or (family_is_str(optimizer) and String(family_call(optimizer.lower)) == "none")):
        raise Error("NotImplementedError: " + String(_NAME) + ": optimizer=" + family_repr(optimizer) + " is "
                    + "refused; only None runs "
                    + "(DEVIATION 1761). An optimizer's iteration count is data "
                    + "dependent and its line search, gradient fold and tolerance "
                    + "are not pinned. scikit-learn's default is 'fmin_l_bfgs_b', "
                    + "so this default DIFFERS from theirs and the fitted kernel_ "
                    + "is the kernel you passed")
    if family_isinstance(n_restarts, bt[].t_bool) or read_int_like(n_restarts) != 0:
        raise Error("NotImplementedError: " + String(_NAME) + ": n_restarts_optimizer=" + family_repr(n_restarts)
                    + " is refused; it restarts the optimizer, which is refused "
                    + "(DEVIATION 1761)")
    if family_isinstance(max_iter, bt[].t_bool) or not family_isinstance(max_iter, bt[].t_int):
        raise Error("TypeError: " + String(_NAME) + ": max_iter_predict must be an int, got " + family_repr(max_iter))
    if Bool(py=py_call(py_attr(bt[].t_int, "__lt__"), max_iter, PythonObject(1))):
        raise Error(String(_NAME) + ": max_iter_predict must be at least 1, got " + String(py_call(bt[].t_str, max_iter)))
    if read_bool(warm_start):
        raise Error("NotImplementedError: " + String(_NAME) + ": warm_start=True is refused. It starts the Newton "
                    + "loop from the previous fit's latent values (_gpc.py:454-459), "
                    + "so a second fit would depend on the first; every fit here "
                    + "starts from zero")
    if not read_bool(copy_x):
        raise Error("NotImplementedError: " + String(_NAME) + ": copy_X_train=False is refused; X always crosses to "
                    + "float32 C-order memory, so there is no reference to keep")
    if _gpc_equal(multi_class, "one_vs_one"):
        raise Error("NotImplementedError: " + String(_NAME) + ": multi_class='one_vs_one' is refused BY NAME; it is "
                    + "not implemented (and the reference gives it no "
                    + "predict_proba). 'one_vs_rest' runs (DEVIATION 2833)")
    if not _gpc_equal(multi_class, "one_vs_rest"):
        raise Error(String(_NAME) + ": multi_class must be 'one_vs_rest' or 'one_vs_one', "
                    + "got " + family_repr(multi_class))
    if n_jobs is not None:
        raise Error("NotImplementedError: " + String(_NAME) + ": n_jobs=" + family_repr(n_jobs) + " is refused; the one-vs-rest "
                    + "binary fits run one after another on one device")
    py_setitem(fields, nk[].k__kernel, kernel)
    py_setitem(fields, nk[].k__max_iter_predict, family_call(bt[].t_int, max_iter))


@fieldwise_init
struct GPCBinaryPublication(Movable):
    var member: PythonObject
    var iterations: PythonObject
    var likelihood: Float64


struct GPCFitPublication(Movable):
    # Members and iteration objects are the actual public output pins. The
    # likelihood summary stays native until the final public scalar PACK.
    var members: PythonObject
    var iterations: List[PythonObject]
    var summary: GPCFitSummary

    def __init__(out self, count: Int) raises:
        self.members = Python.list()
        self.iterations = List[PythonObject](capacity=count if count > 1 else 0)
        self.summary = GPCFitSummary(count if count > 1 else 0)

    def append(mut self, value: GPCBinaryPublication) raises:
        _ = py_call(self.members.append, value.member)
        if len(self.summary.values) > 0:
            self.summary.set(len(self.iterations), value.likelihood)
            self.iterations.append(value.iterations)


def _gpc_binary_result(context: PythonObject, y01: PythonObject, l_out: PythonObject, pi: PythonObject,
                wsr: PythonObject, lml: Float64, n_iter: Int, nb: Int) raises -> GPCBinaryPublication:
    """A `_BinaryLaplace(y_train, L, pi, W_sr, lml, n_iter, nb)`, its fields set."""
    var b = native_loaded_module("builtins")
    var nk = gp_keys()
    var fit = family_call(b.object.__new__, py_item(context, nk[].k_family_gp_binary_laplace))
    var f = py_fields(fit)
    py_setitem(f, nk[].k_y_train_, y01)
    py_setitem(f, nk[].k_L_, l_out)
    py_setitem(f, nk[].k_pi_, pi)
    py_setitem(f, nk[].k_W_sr_, wsr)
    py_setitem(f, nk[].k_log_marginal_likelihood_value_, PythonObject(lml))
    var iterations = PythonObject(n_iter)
    py_setitem(f, nk[].k_n_iter_, iterations)
    py_setitem(f, nk[].k_nb_, PythonObject(nb))
    return GPCBinaryPublication(fit, iterations, lml)


@fieldwise_init
struct GPCLatentResult(Movable):
    var scratch: GPCQueryScratch
    var codes: List[Int64]
    var mean: PythonObject
    var variance: PythonObject
    var probability: PythonObject
    var output: PythonObject


@fieldwise_init
struct GPCCombinedResult(Movable):
    var probabilities: PythonObject
    var codes: NativeLabelCodes


@fieldwise_init
struct GPCBinaryArrays(Movable):
    # One binary Laplace fit's output storage and scalars, before PACK.
    var targets: PythonObject
    var factor: PythonObject
    var pi: PythonObject
    var wsr: PythonObject
    var likelihood: Float64
    var iterations: Int
    var nb: Int


def _gpc_fit_binary_run(connection: GPConnection, x: PythonObject, codes: Int, arrays: PythonObject,
                        max_iter: Int, k: Int, context: PythonObject) raises -> GPCBinaryArrays:
    """One binary Laplace fit through the GP table entry `connection`
    resolved (core/gp_entry_table.mojo): the public fit's per-class route and
    the GPC shard worker (`gpc_worker_fit`)."""
    var n_rows = Int(py=x.shape[0])
    var n_cols = Int(py=x.shape[1])
    var y01 = family_array(Python.tuple(n_rows), "<f4", context)
    var factor = family_array(Python.tuple(n_rows, n_rows), "<f4", context)
    var pi = family_array(Python.tuple(n_rows), "<f4", context)
    var wsr = family_array(Python.tuple(n_rows), "<f4", context)
    var scalars = List[Float64](length=3, fill=0.0)
    var kernel = gp_kernel_view(arrays)
    var request = GPCFitRequest(Int(py=classical_address(x)), codes,
        Int(py=classical_address(factor)), Int(py=classical_address(pi)), Int(py=classical_address(wsr)),
        Int(scalars.unsafe_ptr()), n_rows, n_cols, kernel^, max_iter, True, k,
        Int(py=classical_address(y01)))
    var iterations = gp_run(connection, request)
    _ = x
    _ = arrays
    _ = y01
    _ = factor
    _ = pi
    _ = wsr
    var likelihood = scalars[0]
    var nb = Int(scalars[2])
    _ = scalars
    return GPCBinaryArrays(y01, factor, pi, wsr, likelihood, iterations, nb)


def gpc_worker_fit(binding: PythonObject, x: PythonObject, codes: PythonObject, arrays: PythonObject,
                   max_iter: Int, k: Int, context: PythonObject) raises -> PythonObject:
    """The GPC shard worker's binary fit (bindings/parallel_shard_native.mojo
    `gpc_class_fit`): UNPACK the transported X, int32 codes and packed kernel
    arrays, RUN the GP table entry of the connected `binding`, PACK the
    fitted fields the driver joins (`_fit_gpc`) as one plain dict, in the
    order `_gpc_binary_result` sets them. No `_BinaryLaplace` object is
    built in the worker."""
    var connection = GPConnection(binding)
    var fit = _gpc_fit_binary_run(connection, x, Int(py=classical_address(codes)), arrays, max_iter, k, context)
    _ = codes
    var fields = Python.dict()
    var nk = gp_keys()
    py_setitem(fields, nk[].k_y_train_, fit.targets)
    py_setitem(fields, nk[].k_L_, fit.factor)
    py_setitem(fields, nk[].k_pi_, fit.pi)
    py_setitem(fields, nk[].k_W_sr_, fit.wsr)
    py_setitem(fields, nk[].k_log_marginal_likelihood_value_, PythonObject(fit.likelihood))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(fit.iterations))
    py_setitem(fields, nk[].k_nb_, PythonObject(fit.nb))
    return fields


def _gpc_set_fitted(fields: PythonObject, x: PythonObject, classes: PythonObject, fits: GPCFitPublication,
                    context: PythonObject) raises:
    """`_set_fitted`."""
    lifecycle_admit_fields(fields)
    var bt = builtin_types()
    var n_classes = len(classes)
    var nk = gp_keys()
    py_setitem(fields, nk[].k_X_train_, x)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(Int(py=x.shape[1])))
    py_setitem(fields, nk[].k_classes_, py_call(bt[].t_list, classes))
    py_setitem(fields, nk[].k_n_classes_, PythonObject(n_classes))
    py_setitem(fields, nk[].k_estimators_, fits.members)
    py_setitem(fields, nk[].k_kernel_, py_item(fields, nk[].k__kernel))
    if n_classes == 2:
        var only = py_fields(fits.members[0])
        py_setitem(fields, nk[].k_y_train_, py_item(only, nk[].k_y_train_))
        py_setitem(fields, nk[].k_L_, py_item(only, nk[].k_L_))
        py_setitem(fields, nk[].k_pi_, py_item(only, nk[].k_pi_))
        py_setitem(fields, nk[].k_W_sr_, py_item(only, nk[].k_W_sr_))
        py_setitem(fields, nk[].k_n_iter_, py_item(only, nk[].k_n_iter_))
        py_setitem(fields, nk[].k_log_marginal_likelihood_value_, py_item(only, nk[].k_log_marginal_likelihood_value_))
        return
    var iters = Python.list()
    for i in range(len(fits.iterations)):  # driver-loop: public n_iter_ retains each member's exact scalar object
        _ = py_call(iters.append, fits.iterations[i])
    py_setitem(fields, nk[].k_n_iter_, iters)
    py_setitem(fields, nk[].k_log_marginal_likelihood_value_, PythonObject(fits.summary.likelihood()))


def _gpc_latent_run(connection: GPConnection, xt: PythonObject, y01: PythonObject, pi: PythonObject,
                    wsr: PythonObject, lf: PythonObject, q: PythonObject, want_proba: Bool, out_kind: Int,
                    arrays: PythonObject, pack: Int, native_codes: Bool,
                    context: PythonObject) raises -> GPCLatentResult:
    """One binary latent pass through the GP table entry `connection`
    resolved, over admitted float32 training, fit and query arrays: the
    public predict routes and the GPC shard worker (`gpc_worker_latent`)."""
    var n_star = Int(py=q.shape[0])
    var n_train = Int(py=xt.shape[0])
    var n_features = Int(py=xt.shape[1])
    var exposed = pack if out_kind == 0 else 0
    var scratch = GPCQueryScratch(n_star, exposed)
    var mean = family_array(Python.tuple(n_star), "<f4", context) if (exposed & 1) != 0 else PythonObject(None)
    var var_out = family_array(Python.tuple(n_star), "<f4", context) if (exposed & 2) != 0 else PythonObject(None)
    var proba = family_array(Python.tuple(n_star), "<f8", context) if (exposed & 4) != 0 else PythonObject(None)
    var dst = PythonObject(None)
    var codes = List[Int64]()
    if out_kind == 1:
        if native_codes:
            codes = List[Int64](length=n_star, fill=0)
        else:
            dst = family_array(Python.tuple(n_star), "<i8", context)
    elif out_kind == 2:
        dst = family_array(Python.tuple(n_star, 2), "<f8", context)
    var kernel = gp_kernel_view(arrays)
    var output_address = 0
    if out_kind != 0:
        output_address = Int(codes.unsafe_ptr()) if native_codes and out_kind == 1 else Int(py=classical_address(dst))
    var mean_address = Int(py=classical_address(mean)) if (exposed & 1) != 0 else Int(scratch.mean.unsafe_ptr())
    var variance_address = Int(py=classical_address(var_out)) if (exposed & 2) != 0 else Int(scratch.variance.unsafe_ptr())
    var probability_address = Int(py=classical_address(proba)) if (exposed & 4) != 0 else Int(scratch.probability.unsafe_ptr())
    var request = GPCQueryRequest(Int(py=classical_address(xt)), Int(py=classical_address(y01)),
        Int(py=classical_address(pi)), Int(py=classical_address(wsr)), Int(py=classical_address(lf)),
        Int(py=classical_address(q)), mean_address, variance_address,
        probability_address, n_train, n_features, n_star, kernel^, want_proba, out_kind, output_address)
    _ = gp_run(connection, request)
    _ = mean
    _ = var_out
    _ = proba
    _ = dst
    _ = q
    _ = xt
    _ = y01
    _ = pi
    _ = wsr
    _ = lf
    _ = arrays
    return GPCLatentResult(scratch^, codes^, mean, var_out, proba, dst)


def gpc_worker_latent(binding: PythonObject, x_train: PythonObject, fit_fields: PythonObject, q: PythonObject,
                      want_proba: Bool, out_kind: Int, arrays: PythonObject, context: PythonObject) raises -> PythonObject:
    """The GPC shard worker's latent pass (bindings/parallel_shard_native.mojo
    `gpc_class_predict`): UNPACK the transported X_train_, the fit's field
    dict, the query rows and the packed kernel arrays, RUN the GP table entry
    of the connected `binding`, PACK the one column the driver joins: the
    decoded output for two classes (out_kind 1 or 2), else the class
    probability (want_proba) or the latent mean. No `_BinaryLaplace` object
    or holder dict is built in the worker."""
    var connection = GPConnection(binding)
    var xt = admit_family(x_train, 2, "X_train_", context).array
    var nk = gp_keys()
    var y01 = gp_f32(fit_fields, nk[].k_y_train_, "y_train_", -1, context)
    var pi = gp_f32(fit_fields, nk[].k_pi_, "pi_", -1, context)
    var wsr = gp_f32(fit_fields, nk[].k_W_sr_, "W_sr_", -1, context)
    var lf = gp_f32(fit_fields, nk[].k_L_, "L_", -1, context)
    var latent = _gpc_latent_run(connection, xt, y01, pi, wsr, lf, q, want_proba, out_kind, arrays,
                                 4 if want_proba else 1, False, context)
    _ = xt^
    _ = y01^
    _ = pi^
    _ = wsr^
    _ = lf^
    if out_kind != 0:
        return latent.output
    return latent.probability if want_proba else latent.mean


def _gpc_combine_addresses(ext: PythonObject, addresses: List[Int], n_star: Int,
                           context: PythonObject, public_probabilities: Bool = True) raises -> GPCCombinedResult:
    var k = len(addresses)
    var proba = PythonObject(None)
    var private_proba = List[Float64]()
    var probability_address: Int
    if public_probabilities:
        proba = family_array(Python.tuple(n_star, k), "<f8", context)
        probability_address = Int(py=classical_address(proba))
    else:
        private_proba = List[Float64](length=n_star*k, fill=0.0)
        probability_address = Int(private_proba.unsafe_ptr())
    var codes = NativeLabelCodes(n_star)
    var connection = GPConnection(ext)
    var request = GPCCombineRequest(Int(addresses.unsafe_ptr()), probability_address,
        codes.address(), n_star, k)
    _ = gp_run(connection, request)
    _ = addresses
    _ = proba
    _ = codes
    _ = private_proba
    return GPCCombinedResult(proba, codes^)


def _gpc_ovr_combine(ext: PythonObject, cols: List[PythonObject], n_star: Int,
                     context: PythonObject, public_probabilities: Bool = True) raises -> GPCCombinedResult:
    # UNPACK of cross-interpreter Array transport.
    var addresses = List[Int](length=len(cols), fill=0)
    for i in range(len(cols)):  # driver-loop: one address per transported class column
        addresses[i] = Int(py=classical_address(cols[i]))
    var answer = _gpc_combine_addresses(ext, addresses, n_star, context, public_probabilities)
    _ = cols
    return answer^

