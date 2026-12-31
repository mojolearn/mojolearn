# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native GP request execution through the existing numerical entry bodies.

The former Python address/option envelopes are decoded by gp_native_api.
These methods retain the existing copies, narrowing, calls and route switches.
"""
from gaussian_process.gp_native_api import (
    GPNativeKernels, GPKernelView, GPQueryResult, GPRFitRequest, GPRQueryRequest,
    GPRCovarianceRequest, GPRSampleRequest, GPRGradientRequest, GPROptimizeRequest,
    GPCFitRequest, GPCFitAllRequest, GPCQueryRequest, GPCQueryAllRequest,
    GPCCombineRequest, GPThetaRequest, GPCholFactorRequest, GPCholSolveRequest, GP_CAP_FIT,
    GPCholLoadRequest, GP_CHOL_FACTOR, gp_chol_loaded_keep, gp_chol_loaded_at, GPCholLoaded,
    GPRPriorRequest, GPCLikelihoodRequest, GP_PRIOR_STD, GP_PRIOR_COVARIANCE,
    GPKernelRequest, GPCOptimizeRequest, GP_KERNEL_DIAGONAL, GP_KERNEL_HESSIAN,
    GP_CAP_POINTER, GP_CAP_OVR, GP_CAP_RESIDENT,
    GP_ROUTE_LIST, GP_ROUTE_POINTER, GP_ROUTE_RESIDENT,
)
from x_decomp.pca_native_api import pca_vendor_code
from gaussian_process.unnorm import gpc_binary_out
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32, read_i32
from std.memory import unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE
from gaussian_process.gp_native_storage import gp_native_ints, gp_native_f64
from checks.vendor import COMPILED_VENDOR
from gaussian_process.gp_binding_entries import (
    _f32_ptr, _f64_ptr, _i32_ptr, _rebuild_kernel_spec,
    _gpr_fit_run, _gpr_predict_run, _gpr_predict_cov_run, _gpr_sample_y_run,
    _gpr_lml_grad_run, _gpr_optimize_run, _gpc_fit_run, _gpc_predict_run,
    gp_theta_params_values,
)
from gaussian_process.estimator import GPRegressor
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.checks.kernels import gp_kernel_diag_varies
from gaussian_process.gpr_prior import gpr_prior_cov_device, gpr_prior_sample_device, gpr_prior_std_device
from gaussian_process.gpc_likelihood import gpc_likelihood_device
from gaussian_process.gp_kernel_eval import gp_kernel_call_device, gp_kernel_diag_device, gp_kernel_hessian_device
from gaussian_process.gpc_grad_items import gpc_likelihood_out, gpc_optimize_out
from gaussian_process.gpc_optim import gpc_optimize_device
from gaussian_process.gpr_resident import GPR_IDN_PTR, gpr_fit_ptr_device, gpr_predict_ptr_device
from gaussian_process.gpc_ovr import GPC_IDN_OVR, gpc_fit_all_device, gpc_predict_all_device
from gaussian_process.classifier import gpc_ovo_codes_device, gpc_ovr_combine_host
from gaussian_process.gp_resident_state import gp_resident_lease_open, gpr_predict_resident_device
from gaussian_process.gp_resident_store import gp_resident_store
from core.fitted_resident_store import fitted_lease_close
# lane w530-t6: the Cholesky estimator's one device body, shared with linalg.cholesky / cho_factor / cho_solve
from cholesky.estimator import cholesky_factor_run as _cholesky_factor_run, cholesky_solve_run as _cholesky_solve_run
from cholesky.estimator import CHOL_FAST_DEVIO, cholesky_factor_devio, CholeskyFactor, cholesky_profile_jitter
from cholesky.estimator import cholesky_solve_given


def _x_list(address: Int, words: Int) raises -> List[Float32]:
    """The list routes' host X list, or none for THE FOLD X WORD (a negative
    address, core/fold_x_device.mojo; lane vdf-tail-a): the list bodies copy
    a fold store slot on the device (gaussian_process/estimator.mojo
    `_x_device`), so a fold's rows never come to the host."""
    if address < 0:
        return List[Float32]()
    return read_f32(address, words)


def _x_word(address: Int) -> Int:
    """The fold word a list body takes: the negative address, else 0 (the list)."""
    return address if address < 0 else 0


struct GPDeviceKernels(GPNativeKernels):
    @staticmethod
    def mode() raises -> Int:
        return GLOBAL_NUMERIC_MODE

    @staticmethod
    def vendor() raises -> Int:
        return pca_vendor_code(String(COMPILED_VENDOR))

    @staticmethod
    def capabilities() raises -> Int:
        return (GP_CAP_OVR if GPC_IDN_OVR else 0) | (GP_CAP_POINTER if GPR_IDN_PTR else 0) | GP_CAP_RESIDENT | GP_CAP_FIT

    @staticmethod
    def lease_open() raises -> Int:
        return gp_resident_lease_open()

    @staticmethod
    def lease_close(lease: Int) raises:
        fitted_lease_close(gp_resident_store(), lease)

    @staticmethod
    def gpr_fit(r: GPRFitRequest) raises -> Int:
        # several targets (lane w708a) have the pointer body alone, on every route
        if r.pointer_route or r.outputs > 1:
            var n_train = r.rows
            var n_features = r.features
            var n_nodes = r.kernel.nodes
            var n_ls = r.kernel.scale_count
            var alpha = Float32(r.alpha)
            var spec = _rebuild_kernel_spec(
                r.kernel.kinds,
                r.kernel.parameters,
                r.kernel.lengths,
                r.kernel.scales,
                n_nodes,
                n_ls,
                String("gpr_fit_ptr"),
            )
            var x_addr = r.source
            var y_addr = r.targets
            var l_addr = r.factor
            var dual_addr = r.dual
            var scalars_addr = r.scalars
            var info = 0
            info = gpr_fit_ptr_device(
                x_addr, y_addr, n_train, n_features, spec, alpha, l_addr, dual_addr, scalars_addr,
                r.outputs,
            )
            return info
        var xp = _f32_ptr(r.source)
        var yp = _f32_ptr(r.targets)
        var lp = _f32_ptr(r.factor)
        var dp = _f32_ptr(r.dual)
        var sp = _f64_ptr(r.scalars)
        var n_train = r.rows
        var n_features = r.features
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var alpha = Float32(r.alpha)
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds,
            r.kernel.parameters,
            r.kernel.lengths,
            r.kernel.scales,
            n_nodes,
            n_ls,
            String("gpr_fit"),
        )
        var x = _x_list(Int(xp), n_train * n_features)
        var y = read_f32(Int(yp), n_train)
        var info = 0
        info = _gpr_fit_run(
            x, y, spec, n_train, n_features, alpha, lp, dp, sp, _x_word(r.source)
        )
        return info

    @staticmethod
    def gpr_query(r: GPRQueryRequest) raises -> GPQueryResult:
        if r.route == GP_ROUTE_RESIDENT:
            var n_train = r.training_rows
            var n_features = r.features
            var n_star = r.rows
            var n_nodes = r.kernel.nodes
            var n_ls = r.kernel.scale_count
            var return_std = r.want_std
            var info = r.info
            var unnorm = r.normalize
            var y_std = Float32(r.y_std)
            var y_mean = Float32(r.y_mean)
            var lease = r.lease
            var spec = _rebuild_kernel_spec(
                r.kernel.kinds,
                r.kernel.parameters,
                r.kernel.lengths,
                r.kernel.scales,
                n_nodes,
                n_ls,
                String("gpr_predict_resident"),
            )
            var xt_addr = r.training
            var l_addr = r.factor
            var dual_addr = r.dual
            var xs_addr = r.source
            var mean_addr = r.mean
            var var_addr = r.variance
            var std_addr = r.stddev
            var clamped_addr = r.clamped
            var result: Tuple[Int, Int32, Int32]
            result = gpr_predict_resident_device(
                lease, xt_addr, l_addr, dual_addr, xs_addr, n_train, n_features, n_star, spec,
                return_std, info, unnorm, y_std, y_mean,
                mean_addr, var_addr, std_addr, clamped_addr, r.outputs, r.scales,
            )
            return GPQueryResult(result[0], Int(result[1]), Int(result[2]))
        if r.route == GP_ROUTE_POINTER:
            var n_train = r.training_rows
            var n_features = r.features
            var n_star = r.rows
            var n_nodes = r.kernel.nodes
            var n_ls = r.kernel.scale_count
            var return_std = r.want_std
            var info = r.info
            var unnorm = r.normalize
            var y_std = Float32(r.y_std)
            var y_mean = Float32(r.y_mean)
            var spec = _rebuild_kernel_spec(
                r.kernel.kinds,
                r.kernel.parameters,
                r.kernel.lengths,
                r.kernel.scales,
                n_nodes,
                n_ls,
                String("gpr_predict_ptr"),
            )
            var xt_addr = r.training
            var l_addr = r.factor
            var dual_addr = r.dual
            var xs_addr = r.source
            var mean_addr = r.mean
            var var_addr = r.variance
            var std_addr = r.stddev
            var clamped_addr = r.clamped
            var n_clamped = 0
            n_clamped = gpr_predict_ptr_device(
                xt_addr, l_addr, dual_addr, xs_addr, n_train, n_features, n_star, spec,
                return_std, info, unnorm, y_std, y_mean,
                mean_addr, var_addr, std_addr, clamped_addr, r.outputs, r.scales,
            )
            return GPQueryResult(n_clamped, 0, 0)
        if r.route != GP_ROUTE_LIST:
            raise Error("GP native query: unknown route")
        if r.outputs > 1:
            raise Error("GP native query: the list route answers one target")
        var xtp = _f32_ptr(r.training)
        var lp = _f32_ptr(r.factor)
        var dp = _f32_ptr(r.dual)
        var xsp = _f32_ptr(r.source)
        var mean_addr = r.mean
        var var_addr = r.variance
        var std_addr = r.stddev
        var clamped_addr = r.clamped
        var n_train = r.training_rows
        var n_features = r.features
        var n_star = r.rows
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var return_std = r.want_std
        var info = r.info
        var unnorm = r.normalize
        var y_std = Float32(r.y_std)
        var y_mean = Float32(r.y_mean)
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds,
            r.kernel.parameters,
            r.kernel.lengths,
            r.kernel.scales,
            n_nodes,
            n_ls,
            String("gpr_predict"),
        )
        var xt = _x_list(Int(xtp), n_train * n_features)
        var l = read_f32(Int(lp), n_train * n_train)
        var dual = read_f32(Int(dp), n_train)
        var x_star = _x_list(Int(xsp), max(0, n_star * n_features))
        var yzero = List[Float32]()
        var model = GPRegressor(
            xt^,
            yzero^,
            n_train,
            n_features,
            spec^,
            Float32(0.0),
            l^,
            dual^,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            info,
            0,
        )
        var n_clamped = 0
        n_clamped = _gpr_predict_run(
            model,
            x_star,
            n_star,
            return_std,
            mean_addr,
            var_addr,
            std_addr,
            clamped_addr,
            unnorm,
            y_std,
            y_mean,
            _x_word(r.training),
            _x_word(r.source),
        )
        return GPQueryResult(n_clamped, 0, 0)

    @staticmethod
    def gpr_covariance(r: GPRCovarianceRequest) raises -> Int:
        var unnorm = r.normalize
        var y_std = Float32(r.y_std)
        var y_mean = Float32(r.y_mean)
        var n_train = r.training_rows
        var n_features = r.features
        var n_star = r.rows
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var info = r.info
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            n_nodes, n_ls, String("gpr_predict_cov"),
        )
        var xt = _x_list(r.training, max(0, n_train * n_features))
        var l = read_f32(r.factor, max(0, n_train * n_train))
        var dual = read_f32(r.dual, max(0, n_train * r.outputs))
        var x_star = _x_list(r.source, max(0, n_star * n_features))
        var mean_addr = r.mean
        var cov_addr = r.covariance
        var yzero = List[Float32]()
        var model = GPRegressor(
            xt^, yzero^, n_train, n_features, spec^, Float32(0.0), l^, dual^,
            Float32(0.0), Float32(0.0), Float32(0.0), info, 0,
        )
        _gpr_predict_cov_run(model, x_star, n_star, mean_addr, cov_addr, unnorm, y_std, y_mean,
                             _x_word(r.training), _x_word(r.source), r.outputs, r.scales)
        return n_star

    @staticmethod
    def gpr_sample(r: GPRSampleRequest) raises -> Int:
        var unnorm = r.normalize
        var y_std = Float32(r.y_std)
        var y_mean = Float32(r.y_mean)
        var out_addr = r.dst
        var n_train = r.training_rows
        var n_features = r.features
        var n_star = r.rows
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var info = r.info
        var n_samples = r.samples
        var seed = (UInt64(r.seed_high) << 32) | UInt64(r.seed_low)
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds,
            r.kernel.parameters,
            r.kernel.lengths,
            r.kernel.scales,
            n_nodes,
            n_ls,
            String("gpr_sample_y"),
        )
        var xt = _x_list(r.training, max(0, n_train * n_features))
        var l = read_f32(r.factor, max(0, n_train * n_train))
        var dual = read_f32(r.dual, max(0, n_train * r.outputs))
        var x_star = _x_list(r.source, max(0, n_star * n_features))
        var yzero = List[Float32]()
        var model = GPRegressor(
            xt^,
            yzero^,
            n_train,
            n_features,
            spec^,
            Float32(0.0),
            l^,
            dual^,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            info,
            0,
        )
        _gpr_sample_y_run(model, x_star, n_star, n_samples, seed, out_addr, unnorm, y_std, y_mean,
                          _x_word(r.training), _x_word(r.source), r.outputs, r.scales)
        return n_samples

    @staticmethod
    def gpr_gradient(r: GPRGradientRequest) raises -> Int:
        var n_train = r.rows
        var n_features = r.features
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var alpha = Float32(r.alpha)
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            n_nodes, n_ls, String("gpr_lml_grad"),
        )
        var free = read_i32(r.free_flags, max(0, n_nodes))
        var gp = _f64_ptr(r.gradient)
        var sp = _f64_ptr(r.scalars)
        var x = _x_list(r.source, max(0, n_train * n_features))
        var y = _x_list(r.targets, max(0, n_train * r.outputs))  # (below 0 a slot too, copied on the device as X's)
        var info = 0
        info = _gpr_lml_grad_run(x, y, spec, free, n_train, n_features, alpha, gp, sp, _x_word(r.source), r.outputs,
                                 _x_word(r.targets))
        return info

    @staticmethod
    def gpr_optimize(r: GPROptimizeRequest) raises -> Int:
        var n_train = r.rows
        var n_features = r.features
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var alpha = Float32(r.alpha)
        var n_restarts = r.restarts
        var seed_lo = UInt32(r.seed_low & 0xFFFFFFFF)
        var seed_hi = UInt32(r.seed_high & 0xFFFFFFFF)
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            n_nodes, n_ls, String("gpr_optimize"),
        )
        var free = read_i32(r.free_flags, max(0, n_nodes))
        var n_theta = gp_free_count(spec.kinds, spec.ls_len, free)
        var bounds = read_f32(r.bounds, 2 * n_theta)
        var tp = _f64_ptr(r.theta)
        var vp = _f64_ptr(r.values)
        var rp = _f64_ptr(r.runs)
        # THE FOLD X WORD (lane vdf-scope-gp): a fold slot is copied on the device by the
        # optimizer (`gpr_optimize_device`), never read into a host list.
        var x_word = r.source if r.source < 0 else 0
        var x = List[Float32]()
        if x_word == 0:
            x = read_f32(r.source, max(0, n_train * n_features))
        var y = List[Float32]()
        if r.targets >= 0:  # (lane w1132c: below 0 a hand-off slot, copied on the device as X's)
            y = read_f32(r.targets, max(0, n_train * r.outputs))
        var best = 0
        best = _gpr_optimize_run(
            x, y, spec, free, bounds, n_train, n_features, alpha, n_restarts,
            seed_lo, seed_hi, tp, vp, rp, x_word, r.outputs, _x_word(r.targets),
        )
        return best

    @staticmethod
    def gpc_fit(r: GPCFitRequest) raises -> Int:
        var lp = _f32_ptr(r.factor)
        var pp = _f32_ptr(r.pi)
        var wp = _f32_ptr(r.wsr)
        var sp = _f64_ptr(r.scalars)
        var n_train = r.rows
        var n_features = r.features
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var max_iter_predict = r.max_iterations
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds,
            r.kernel.parameters,
            r.kernel.lengths,
            r.kernel.scales,
            n_nodes,
            n_ls,
            String("gpc_fit"),
        )
        if r.coded_targets:
            # one class of the codes: the one-vs-rest body with one member, which makes the targets of the uploaded codes
            # on the device and writes each output straight into the caller's words
            var unread = List[Float32](length=max(n_train, 1) if r.target_output == 0 else 0, fill=Float32(0.0))
            gpc_fit_all_device(r.source, r.targets, n_train, n_features, spec, max_iter_predict, [r.column],
                [r.target_output if r.target_output != 0 else Int(unread.unsafe_ptr())], [r.factor], [r.pi], [r.wsr],
                [r.scalars])
            _ = len(unread)  # written through its address above
            return Int(sp.unsafe_load(1))
        var x = _x_list(r.source, max(0, n_train * n_features))
        var y = read_f32(r.targets, max(0, n_train))
        return _gpc_fit_run(
            x, y, spec, n_train, n_features, max_iter_predict, lp, pp, wp, sp, _x_word(r.source)
        )

    @staticmethod
    def gpc_query(r: GPCQueryRequest) raises -> Int:
        var out_kind = r.output_kind
        var n_train = r.training_rows
        var n_features = r.features
        var n_star = r.rows
        var n_nodes = r.kernel.nodes
        var n_ls = r.kernel.scale_count
        var want_proba = r.want_probability
        var mean_addr = r.mean
        var var_addr = r.variance
        var proba_addr = r.probability
        var spec = _rebuild_kernel_spec(
            r.kernel.kinds,
            r.kernel.parameters,
            r.kernel.lengths,
            r.kernel.scales,
            n_nodes,
            n_ls,
            String("gpc_predict"),
        )
        var xt = _x_list(r.training, max(0, n_train * n_features))
        var y = read_f32(r.targets, max(0, n_train))
        var pi = read_f32(r.pi, max(0, n_train))
        var wsr = read_f32(r.wsr, max(0, n_train))
        var l = read_f32(r.factor, max(0, n_train * n_train))
        var x_star = _x_list(r.source, max(0, n_star * n_features))
        var rc = 0
        rc = _gpc_predict_run(
            xt, y, pi, wsr, l, spec, x_star, n_train, n_features, n_star,
            want_proba, mean_addr, var_addr, proba_addr, _x_word(r.training), _x_word(r.source),
        )
        if out_kind != 0:
            gpc_binary_out(mean_addr, proba_addr, n_star, out_kind, r.dst)
        return rc

    @staticmethod
    def gpc_fit_all(r: GPCFitAllRequest) raises -> Int:
        if r.members < 1:
            raise Error("gpc_fit_all: n_fits must be positive")
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters,
            r.kernel.lengths, r.kernel.scales, r.kernel.nodes, r.kernel.scale_count, "gpc_fit_all")
        var columns = gp_native_ints(r.columns, r.members)
        var targets = gp_native_ints(r.targets, r.members)
        var factors = gp_native_ints(r.factors, r.members)
        var pis = gp_native_ints(r.pis, r.members)
        var wsrs = gp_native_ints(r.wsrs, r.members)
        var scalars = gp_native_ints(r.scalars, r.members)
        gpc_fit_all_device(r.source, r.codes, r.rows, r.features, spec, r.max_iterations,
            columns, targets, factors, pis, wsrs, scalars)
        return 0

    @staticmethod
    def gpc_query_all(r: GPCQueryAllRequest) raises -> GPQueryResult:
        if r.members < 1:
            raise Error("gpc_predict_all: k must be positive")
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters,
            r.kernel.lengths, r.kernel.scales, r.kernel.nodes, r.kernel.scale_count, "gpc_predict_all")
        var targets = gp_native_ints(r.targets, r.members)
        var pis = gp_native_ints(r.pis, r.members)
        var wsrs = gp_native_ints(r.wsrs, r.members)
        var factors = gp_native_ints(r.factors, r.members)
        if r.lease < -1:
            raise Error("gpc_predict_all_resident: the lease must be 0 or a lease, got " + String(r.lease))
        var words = gpc_predict_all_device(r.training, r.training_rows, r.features, spec,
            r.source, r.rows, targets, pis, wsrs, factors, r.output_kind, r.dst, r.lease)
        return GPQueryResult(0, Int(words[0]), Int(words[1]))

    @staticmethod
    def gpc_combine(r: GPCCombineRequest) raises -> Int:
        if r.probabilities == 0:
            gpc_ovo_codes_device(r.columns, r.codes, r.rows, r.members)
            return 0
        var columns = gp_native_ints(r.columns, r.members)
        gpc_ovr_combine_host(columns, r.probabilities, r.codes, r.rows)
        return 0

    @staticmethod
    def theta(r: GPThetaRequest) raises -> Int:
        var values = gp_native_f64(r.source, r.count)
        var result = gp_theta_params_values(values)
        if r.count > 0:
            unsafe_memcpy(dest=f64_ptr(r.dst), src=result.unsafe_ptr(), count=r.count)
        return r.count

    # lane w708: the regressor before a fit (gaussian_process/gpr_prior.mojo) and the classifier's likelihood of a kernel
    # (gaussian_process/gpc_likelihood.mojo).
    @staticmethod
    def gpr_prior(r: GPRPriorRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpr_prior"))
        if r.what == GP_PRIOR_STD:
            var rows = List[Float32]()
            if gp_kernel_diag_varies(spec):
                rows = _x_list(r.source, max(0, r.rows * r.features))
            var std = gpr_prior_std_device(spec, rows, _x_word(r.source), r.rows, r.features, r.targets, to=r.dst)
            if r.dst >= 0:  # (below 0 a hand-off slot, which holds the answer; lane w1180)
                unsafe_memcpy(dest=f32_ptr(r.dst), src=std.unsafe_ptr(), count=len(std))
            _ = len(std)
            return 0
        var x = _x_list(r.source, max(0, r.rows * r.features))
        var word = _x_word(r.source)
        var values: List[Float32]
        if r.what == GP_PRIOR_COVARIANCE:
            values = gpr_prior_cov_device(spec, x, word, r.rows, r.features, r.targets, to=r.dst)
        else:
            var seed = (UInt64(r.seed_high) << 32) | UInt64(r.seed_low)
            values = gpr_prior_sample_device(spec, x, word, r.rows, r.features, r.targets, r.samples, seed, to=r.dst)
        if r.dst >= 0:  # (as above)
            unsafe_memcpy(dest=f32_ptr(r.dst), src=values.unsafe_ptr(), count=len(values))
        _ = len(values)
        return 0

    @staticmethod
    def gpc_likelihood(r: GPCLikelihoodRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpc_likelihood"))
        var free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        var x = _x_list(r.source, max(0, r.rows * r.features))
        var y = read_f32(r.targets, max(0, r.rows * r.members))
        var answer = gpc_likelihood_device(x, _x_word(r.source), r.rows, r.features, y, r.members, spec, free,
            r.max_iterations, r.want_gradient, r.modes, r.resume)
        gpc_likelihood_out(answer, r.likelihoods, r.gradient)
        return 0

    # lane w737: the classifier's optimizer (gaussian_process/gpc_optim.mojo)
    @staticmethod
    def gpc_optimize(r: GPCOptimizeRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpc_optimize"))
        var free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        var bounds = read_f32(r.bounds, 2 * gp_free_count(spec.kinds, spec.ls_len, free))
        var codes = List[Int32]()
        if r.codes >= 0:  # (lane w1132c: below 0 a hand-off slot, copied on the device as X's)
            codes = read_i32(r.codes, max(0, r.rows))
        var values = gpc_optimize_device(
            _x_list(r.source, max(0, r.rows * r.features)), _x_word(r.source), r.rows, r.features,
            codes, gp_native_ints(r.columns, r.members), spec, free, bounds,
            r.max_iterations, r.restarts, UInt32(r.seed_low & 0xFFFFFFFF), UInt32(r.seed_high & 0xFFFFFFFF),
            _x_word(r.codes))
        gpc_optimize_out(values, r.values)
        return 0

    # lane w737: a kernel called as a function (gaussian_process/gp_kernel_eval.mojo)
    @staticmethod
    def kernel_values(r: GPKernelRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("kernel_values"))
        var x = read_f32(r.source, max(0, r.rows * r.features))
        if r.what == GP_KERNEL_DIAGONAL:
            gp_kernel_diag_device(spec, x, r.rows, r.features, f32_ptr(r.dst))
            return 0
        if r.what == GP_KERNEL_HESSIAN:
            gp_kernel_hessian_device(spec, x, r.rows, r.features, read_i32(r.free_flags, max(0, r.kernel.nodes)),
                                     f32_ptr(r.dst))
            return 0
        var y = List[Float32]()
        if r.other != 0:
            y = read_f32(r.other, max(0, r.other_rows * r.features))
        var want = r.gradient != 0
        var free = List[Int32]()
        if want:
            free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        gp_kernel_call_device(spec, x, r.rows, y, r.other_rows if r.other != 0 else r.rows, r.features, free, want,
                              f32_ptr(r.dst), f32_ptr(r.gradient if want else r.dst))
        return 0

    # lane typed-core-L8 wave 4f: the Cholesky door's three entries, the bodies of
    # bindings/_mojolearn_gp.mojo's former `cholesky_factor_binding` / `cholesky_solve_binding` /
    # `cholesky_profile_jitter_binding` (same kernels, same copies, same order). The caller released the GIL.
    @staticmethod
    def chol_factor(r: GPCholFactorRequest) raises -> Int:
        var n = r.rows
        var jitter = Float32(r.jitter)
        comptime if CHOL_FAST_DEVIO:
            # CHOL_FAST_DEVIO (FAST + Apple default, cholesky/estimator.mojo;
            # -D MOJOLEARN_CHOL_FAST_DEVIO_OFF reverts)
            return cholesky_factor_devio(_f32_ptr(r.source), _f32_ptr(r.factor), _f64_ptr(r.scalars), n, jitter)
        if r.source < 0:  # (lane w1132b: the matrix in a hand-off slot, which this route's host scans cannot read)
            return cholesky_factor_devio(_f32_ptr(r.source), _f32_ptr(r.factor), _f64_ptr(r.scalars), n, jitter)
        var a = read_f32(r.source, max(0, n * n))
        var info = _chol_factor_on(a, r)
        _ = a^
        return info

    @staticmethod
    def chol_solve(r: GPCholSolveRequest) raises -> Int:
        var n = r.rows
        if r.source < 0 or r.dst < 0:  # (lane w1132b: B or X in a hand-off slot)
            cholesky_solve_given(r.factor, n, r.info, r.source, r.nrhs, r.dst)
            return 0
        var l = read_f32(r.factor, max(0, n * n))
        var b = read_f32(r.source, max(0, n * r.nrhs))
        return _chol_solve_on(l^, b, r)

    # lane XG-A, wave 7b: the two-phase form (core/gp_native_api.mojo GP_CHOL_LOAD): the one-call bodies' copies
    # made with the caller's GIL held into a handle, then the same kernels over them. Under CHOL_FAST_DEVIO the
    # factor copies nothing (A read in place, released, as the export read it): handle 0, and the caller runs the
    # one-call GP_CHOL_FACTOR.
    @staticmethod
    def chol_load(r: GPCholLoadRequest) raises -> Int:
        var n = r.rows
        if r.target == GP_CHOL_FACTOR:
            comptime if CHOL_FAST_DEVIO:
                return 0
            var a = read_f32(r.first, max(0, n * n))
            return gp_chol_loaded_keep(GPCholLoaded(a^, List[Float32]()))
        var l = read_f32(r.first, max(0, n * n))
        var b = read_f32(r.second, max(0, n * r.nrhs))
        return gp_chol_loaded_keep(GPCholLoaded(l^, b^))

    @staticmethod
    def chol_factor_loaded(handle: Int, r: GPCholFactorRequest) raises -> Int:
        var held = gp_chol_loaded_at(handle)
        return _chol_factor_on(held[].first, r)

    @staticmethod
    def chol_solve_loaded(handle: Int, r: GPCholSolveRequest) raises -> Int:
        # L moves into the factor as the one-call body's copy does (the handle keeps empty Lists for FREE).
        var held = gp_chol_loaded_at(handle)
        var l = List[Float32]()
        var b = List[Float32]()
        swap(l, held[].first)
        swap(b, held[].second)
        return _chol_solve_on(l^, b, r)

    @staticmethod
    def chol_jitter() raises -> Float64:
        return Float64(cholesky_profile_jitter())


def _chol_factor_on(a: List[Float32], r: GPCholFactorRequest) raises -> Int:
    """GP_CHOL_FACTOR's kernel over the copy of A (the one-call body's, or GP_CHOL_LOAD's; lane XG-A, wave 7b)."""
    return _cholesky_factor_run(a, r.rows, Float32(r.jitter), _f32_ptr(r.factor), _f64_ptr(r.scalars))


def _chol_solve_on(var l: List[Float32], b: List[Float32], r: GPCholSolveRequest) raises -> Int:
    """GP_CHOL_SOLVE's kernel over the copies of L (moved into the factor) and B (lane XG-A, wave 7b)."""
    var factor = CholeskyFactor(l^, r.rows, r.info, Float32(r.logdet), r.nb, Float32(r.jitter))
    _cholesky_solve_run(factor, b, r.nrhs, _f32_ptr(r.dst))
    _ = factor^
    return 0
