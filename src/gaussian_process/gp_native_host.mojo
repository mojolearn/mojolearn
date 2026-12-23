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
    GPCCombineRequest, GPThetaRequest, GPCholFactorRequest, GPCholSolveRequest, GP_CAP_FIT, GP_CAP_COVARIANCE,
    GPCholLoadRequest, GP_CHOL_FACTOR, gp_chol_loaded_keep, gp_chol_loaded_at, GPCholLoaded,
    GPRPriorRequest, GPCLikelihoodRequest, GP_PRIOR_STD, GP_PRIOR_COVARIANCE, GP_CAP_PRIOR, GP_CAP_LAPLACE,
    GPKernelRequest, GPCOptimizeRequest, GP_CAP_KERNEL, GP_KERNEL_DIAGONAL,
    GP_CAP_SAMPLE, GP_CAP_GRADIENT, GP_CAP_OPTIMIZE, GP_CAP_THETA,
    GP_CAP_POINTER, GP_CAP_OVR, GP_CAP_RESIDENT,
    GP_ROUTE_LIST, GP_ROUTE_POINTER, GP_ROUTE_RESIDENT,
)
from x_decomp.pca_native_api import pca_vendor_code
from gaussian_process.unnorm import gpc_binary_out, gpc_ovr_targets
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32, read_i32
from std.memory import unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE
from gaussian_process.gp_native_storage import gp_native_ints, gp_native_f64
from gaussian_process.host.gp_host_entries import _rebuild_kernel_spec, _gpr_predict_run, _gpc_predict_run
from gaussian_process.gp_native_host_infer import GPHostInferenceKernels
from gaussian_process.host.gp_host_fit_entries import (
    _gpr_fit_run, _gpc_fit_run, _gpr_lml_grad_run, _gpr_host_optimize,
    _gpr_predict_cov_run, _gpr_sample_y_run, gp_theta_params_list,
)
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gpc_grad_items import gpc_likelihood_out, gpc_optimize_out  # lane w708, lane w737
from gaussian_process.host.gpc_optim_host import gpc_host_optimize  # lane w737
from gaussian_process.host.gpc_grad_oracle import gpc_host_likelihood  # lane w708
from gaussian_process.host.sample_y_oracle import (
    gpr_host_prior_cov, gpr_host_prior_sample, gpr_host_prior_std, gpr_host_prior_std_rows,
)
from gaussian_process.host.gpr_oracle import gpr_host_kernel_diag_varies
from gaussian_process.host.gp_kernel_eval_host import gp_kernel_call_host, gp_kernel_diag_host
from gaussian_process.host.gp_host_fit_entries import _cholesky_factor_run
from cholesky.host.chol_oracle import CholHostFactor, chol_host_jitter_pinned, chol_host_solve


def _host_x(address: Int, what: String) raises:
    """The host column reads X as host words; THE FOLD X WORD (a negative
    address, core/fold_x_device.mojo) is a device slot a GPU member hands
    its device entries only (lane vdf-scope-gp). Refused in words."""
    if address < 0:
        raise Error("TypeError: the Gaussian process host column reads " + what
                    + " as host words, not a device fold slot")


struct GPHostKernels(GPNativeKernels):
    @staticmethod
    def mode() raises -> Int:
        return GLOBAL_NUMERIC_MODE

    @staticmethod
    def vendor() raises -> Int:
        return 1

    @staticmethod
    def capabilities() raises -> Int:
        return GP_CAP_FIT | GP_CAP_COVARIANCE | GP_CAP_SAMPLE | GP_CAP_GRADIENT | GP_CAP_OPTIMIZE | GP_CAP_THETA | GP_CAP_PRIOR | GP_CAP_LAPLACE | GP_CAP_KERNEL

    @staticmethod
    def lease_open() raises -> Int:
        return GPHostInferenceKernels.lease_open()

    @staticmethod
    def lease_close(lease: Int) raises:
        GPHostInferenceKernels.lease_close(lease)

    @staticmethod
    def gpr_fit(r: GPRFitRequest) raises -> Int:
        if r.pointer_route:
            raise Error("GP native host: pointer fit is unavailable")
        var lp = f32_ptr(r.factor)
        var dp = f32_ptr(r.dual)
        var sp = f64_ptr(r.scalars)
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
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, n_train * n_features))
        var y = read_f32(r.targets, max(0, n_train * r.outputs))
        var info = 0
        info = _gpr_fit_run(x, y, spec, n_train, n_features, alpha, lp, dp, sp, r.outputs)
        _ = x^
        _ = y^
        _ = spec^
        return info

    @staticmethod
    def gpr_covariance(r: GPRCovarianceRequest) raises -> Int:
        var unnorm = r.normalize
        var y_std = Float32(r.y_std)
        var y_mean = Float32(r.y_mean)
        var mp = f32_ptr(r.mean)
        var cp = f32_ptr(r.covariance)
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
        _host_x(r.training, "X_train_")
        var xt = read_f32(r.training, max(0, n_train * n_features))
        var l = read_f32(r.factor, max(0, n_train * n_train))
        var dual = read_f32(r.dual, max(0, n_train * r.outputs))
        _host_x(r.source, "X")
        var x_star = read_f32(r.source, max(0, n_star * n_features))
        _gpr_predict_cov_run(
            xt, l, dual, n_train, n_features, spec, info, x_star, n_star,
            mp, cp, unnorm, y_std, y_mean, r.outputs, r.scales,
        )
        _ = xt^
        _ = l^
        _ = dual^
        _ = x_star^
        _ = spec^
        return n_star

    @staticmethod
    def gpr_sample(r: GPRSampleRequest) raises -> Int:
        var unnorm = r.normalize
        var y_std = Float32(r.y_std)
        var y_mean = Float32(r.y_mean)
        var yp = f32_ptr(r.dst)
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
        _host_x(r.training, "X_train_")
        var xt = read_f32(r.training, max(0, n_train * n_features))
        var l = read_f32(r.factor, max(0, n_train * n_train))
        var dual = read_f32(r.dual, max(0, n_train * r.outputs))
        _host_x(r.source, "X")
        var x_star = read_f32(r.source, max(0, n_star * n_features))
        _gpr_sample_y_run(
            xt, l, dual, n_train, n_features, spec, info, x_star, n_star,
            n_samples, seed, yp, unnorm, y_std, y_mean, r.outputs, r.scales,
        )
        _ = xt^
        _ = l^
        _ = dual^
        _ = x_star^
        _ = spec^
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
        var gp = f64_ptr(r.gradient)
        var sp = f64_ptr(r.scalars)
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, n_train * n_features))
        var y = read_f32(r.targets, max(0, n_train * r.outputs))
        var info = 0
        info = _gpr_lml_grad_run(x, n_train, n_features, y, spec, free, alpha, gp, sp, r.outputs)
        _ = x^
        _ = y^
        _ = free^
        _ = spec^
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
        var tp = f64_ptr(r.theta)
        var vp = f64_ptr(r.values)
        var rp = f64_ptr(r.runs)
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, n_train * n_features))
        var y = read_f32(r.targets, max(0, n_train * r.outputs))
        var best = 0
        best = _gpr_host_optimize(
            x, n_train, n_features, y, spec, free, bounds, alpha, n_restarts,
            seed_lo, seed_hi, tp, vp, rp, r.outputs,
        )
        _ = x^
        _ = y^
        _ = free^
        _ = spec^
        _ = bounds^
        return best

    @staticmethod
    def gpc_fit(r: GPCFitRequest) raises -> Int:
        var lp = f32_ptr(r.factor)
        var pp = f32_ptr(r.pi)
        var wp = f32_ptr(r.wsr)
        var sp = f64_ptr(r.scalars)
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
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, n_train * n_features))
        var y: List[Float32]
        if r.coded_targets:
            y = gpc_ovr_targets(read_i32(r.targets, max(0, n_train)), n_train, r.column)
            if r.target_output != 0:
                var yo = f32_ptr(r.target_output)
                unsafe_memcpy(dest=yo, src=y.unsafe_ptr(), count=max(0, n_train))
                _ = len(y)
        else:
            y = read_f32(r.targets, max(0, n_train))
        var n_iter = 0
        n_iter = _gpc_fit_run(
            x, y, spec, n_train, n_features, max_iter_predict, lp, pp, wp, sp
        )
        _ = x^
        _ = y^
        _ = spec^
        return n_iter

    @staticmethod
    def gpr_query(r: GPRQueryRequest) raises -> GPQueryResult:
        return GPHostInferenceKernels.gpr_query(r)

    @staticmethod
    def gpc_query(r: GPCQueryRequest) raises -> Int:
        return GPHostInferenceKernels.gpc_query(r)

    @staticmethod
    def gpc_combine(r: GPCCombineRequest) raises -> Int:
        return GPHostInferenceKernels.gpc_combine(r)

    @staticmethod
    def gpc_fit_all(r: GPCFitAllRequest) raises -> Int:
        return GPHostInferenceKernels.gpc_fit_all(r)

    @staticmethod
    def gpc_query_all(r: GPCQueryAllRequest) raises -> GPQueryResult:
        return GPHostInferenceKernels.gpc_query_all(r)

    @staticmethod
    def theta(r: GPThetaRequest) raises -> Int:
        var values = gp_native_f64(r.source, r.count)
        var result = gp_theta_params_list(values)
        if r.count > 0:
            unsafe_memcpy(dest=f64_ptr(r.dst), src=result.unsafe_ptr(), count=r.count)
        return r.count

    # lane w708: the regressor before a fit and the classifier's likelihood of a kernel, the device provider's words
    @staticmethod
    def gpr_prior(r: GPRPriorRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpr_prior"))
        if r.what == GP_PRIOR_STD and gpr_host_kernel_diag_varies(spec):
            _host_x(r.source, "X")
            var rows = read_f32(r.source, max(0, r.rows * r.features))
            gpr_host_prior_std_rows(spec, rows, r.rows, r.features, r.targets, f32_ptr(r.dst))
            return 0
        if r.what == GP_PRIOR_STD:
            var value = gpr_host_prior_std(spec, r.features)
            var std = f32_ptr(r.dst)
            for i in range(r.rows * r.targets):  # small-loop(one constant: a store per word, no arithmetic)
                std.unsafe_store(i, value)
            return 0
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, r.rows * r.features))
        var values: List[Float32]
        if r.what == GP_PRIOR_COVARIANCE:
            values = gpr_host_prior_cov(spec, x, r.rows, r.features, r.targets)
        else:
            var seed = (UInt64(r.seed_high) << 32) | UInt64(r.seed_low)
            values = gpr_host_prior_sample(spec, x, r.rows, r.features, r.targets, r.samples, seed)
        unsafe_memcpy(dest=f32_ptr(r.dst), src=values.unsafe_ptr(), count=len(values))
        _ = len(values)
        return 0

    @staticmethod
    def gpc_likelihood(r: GPCLikelihoodRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpc_likelihood"))
        var free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        _host_x(r.source, "X")
        var x = read_f32(r.source, max(0, r.rows * r.features))
        var y = read_f32(r.targets, max(0, r.rows * r.members))
        var answer = gpc_host_likelihood(x, r.rows, r.features, y, r.members, spec, free, r.max_iterations,
            r.want_gradient, r.modes, r.resume)
        gpc_likelihood_out(answer, r.likelihoods, r.gradient)
        return 0

    # lane w737: the classifier's optimizer (gaussian_process/host/gpc_optim_host.mojo)
    @staticmethod
    def gpc_optimize(r: GPCOptimizeRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("gpc_optimize"))
        var free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        var bounds = read_f32(r.bounds, 2 * gp_free_count(spec.kinds, spec.ls_len, free))
        _host_x(r.source, "X")
        var values = gpc_host_optimize(
            read_f32(r.source, max(0, r.rows * r.features)), r.rows, r.features, read_i32(r.codes, max(0, r.rows)),
            gp_native_ints(r.columns, r.members), spec, free, bounds, r.max_iterations, r.restarts,
            UInt32(r.seed_low & 0xFFFFFFFF), UInt32(r.seed_high & 0xFFFFFFFF))
        gpc_optimize_out(values, r.values)
        return 0

    # lane w737: a kernel called as a function (gaussian_process/host/gp_kernel_eval_host.mojo)
    @staticmethod
    def kernel_values(r: GPKernelRequest) raises -> Int:
        var spec = _rebuild_kernel_spec(r.kernel.kinds, r.kernel.parameters, r.kernel.lengths, r.kernel.scales,
            r.kernel.nodes, r.kernel.scale_count, String("kernel_values"))
        var x = read_f32(r.source, max(0, r.rows * r.features))
        if r.what == GP_KERNEL_DIAGONAL:
            gp_kernel_diag_host(spec, x, r.rows, r.features, f32_ptr(r.dst))
            return 0
        var y = List[Float32]()
        if r.other != 0:
            y = read_f32(r.other, max(0, r.other_rows * r.features))
        var want = r.gradient != 0
        var free = List[Int32]()
        if want:
            free = read_i32(r.free_flags, max(0, r.kernel.nodes))
        gp_kernel_call_host(spec, x, r.rows, y, r.other_rows if r.other != 0 else r.rows, r.features, free, want,
                            f32_ptr(r.dst), f32_ptr(r.gradient if want else r.dst))
        return 0

    # lane typed-core-L8 wave 4f: the Cholesky door's three entries, the bodies of
    # bindings/_mojolearn_gp_host.mojo's former `cholesky_factor_binding` / `cholesky_solve_binding` /
    # `cholesky_profile_jitter_binding` (same kernels, same copies, same order). The caller released the GIL.
    @staticmethod
    def chol_factor(r: GPCholFactorRequest) raises -> Int:
        var n = r.rows
        var a = read_f32(r.source, max(0, n * n))
        var info = _chol_factor_on(a, r)
        _ = a^
        return info

    @staticmethod
    def chol_solve(r: GPCholSolveRequest) raises -> Int:
        var n = r.rows
        var l = read_f32(r.factor, max(0, n * n))
        var b = read_f32(r.source, max(0, n * r.nrhs))
        return _chol_solve_on(l^, b, r)

    # lane XG-A, wave 7b: the two-phase form (core/gp_native_api.mojo GP_CHOL_LOAD): the one-call bodies' copies
    # made with the caller's GIL held into a handle, then the same kernels over them.
    @staticmethod
    def chol_load(r: GPCholLoadRequest) raises -> Int:
        var n = r.rows
        if r.target == GP_CHOL_FACTOR:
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
        return Float64(chol_host_jitter_pinned())


def _chol_factor_on(a: List[Float32], r: GPCholFactorRequest) raises -> Int:
    """GP_CHOL_FACTOR's kernel over the copy of A (the one-call body's, or GP_CHOL_LOAD's; lane XG-A, wave 7b)."""
    return _cholesky_factor_run(a, r.rows, Float32(r.jitter), f32_ptr(r.factor), f64_ptr(r.scalars))


def _chol_solve_on(var l: List[Float32], b: List[Float32], r: GPCholSolveRequest) raises -> Int:
    """GP_CHOL_SOLVE's kernel over the copies of L (moved into the factor) and B (lane XG-A, wave 7b)."""
    var n = r.rows
    var factor = CholHostFactor(l^, n, r.info, Float32(r.logdet), r.nb, Float32(r.jitter))
    var x = chol_host_solve(factor, b, r.nrhs)
    unsafe_memcpy(dest=f32_ptr(r.dst), src=x.unsafe_ptr(), count=max(0, n * r.nrhs))
    _ = x^
    _ = factor^
    return 0
