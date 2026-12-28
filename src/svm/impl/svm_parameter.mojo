# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`SvmParameter`, `SvmModel`, `KernelParams`: the parameter and model records.

Reference: `cuml/cpp/include/cuml/svm/svm_parameter.h`, `svm_model.h` and
`cuml/cpp/include/cuml/matrix/kernel_params.hpp` (cuML v26.08.00).
Every reference field is here; every field this implementation does not honor RAISES BY NAME
in `check_rung1_scope` (called by `svcFit`), never silently ignored.

What the record carries that the brief's rung 1 does not use, and what
happens to it:

    svmType                all four are honored. NU_SVC and NU_SVR have no arm in
                           cuML: they follow scikit-learn's libsvm
                           (svm/impl/nu_rule.mojo, lane w732)
    nu                     (ours) the nu of NU_SVC / NU_SVR, in (0, 1]; raised
                           if set with the other two
    epsilon                honored only as SVR's parameter: raised if non-zero
                           with C_SVC, exactly because C_SVC ignores it and a
                           silently ignored parameter is the failure mode;
                           under EPSILON_SVR it must be finite and >= 0
    cache_size != 0        raised by name (the LRU cache; README "cache decision")
    verbosity              accepted and ignored: it selects LOG LINES in the reference
                           (`CUML_LOG_DEBUG`), we print none
    kernel POLYNOMIAL,     POLYNOMIAL (DEVIATION 1663) and TANH (identical_tanh)
      TANH, PRECOMPUTED    are implemented on the linear Gram; PRECOMPUTED is
                           raised by name
    degree, coef0          read by POLYNOMIAL (both) and TANH (coef0)
    sample_weight          InitPenalty's weighted arm: the caller's per-row
                           bounds C * w (`check_c_rows`, SmoSolver `c_rows`,
                           smo_oracle_fit `c_rows`); the has_sample_weight
                           flag below is the List entry's old refusal

# =========================================================================
# DEVIATION 636 (IDENTITY_PATHS row 39, FACT 2): NON-FINITE inputs are
# REFUSED BY NAME. Theirs validates none of `C`, `tol`, `gamma`, `X`,
# `labels` (the C++ entry points take what they are given; a NaN surfaces,
# if at all, as the "NaN found during fitting" throw of
# `CheckStoppingCondition`). Ours raises, naming the parameter, on: `C`
# not finite, `tol` not finite (`tol = NaN` passes their `tol > 0` and
# never stops), RBF `gamma` not finite or negative (`gamma = inf` makes
# `-inf * 0 = NaN` on the diagonal of the kernel matrix; a negative gamma
# is an exp that overflows to inf and then to NaN in f; sklearn's own
# constraint is `gamma >= 0`), and any non-finite cell of `X` or `labels`
# (`svc_impl.mojo`, fit and predict). Why: a computed NaN carries a
# VENDOR-SPECIFIC payload (Apple 0x7fc00000, NVIDIA 0x7fffffff, AMD
# 0xffc00000), so a NaN can never sit in a card-hashed stage, and every
# one of these inputs puts one there (`svm.iter000.f` at the latest).
# Refusing is the guard; the stages stay raw bits. Gated by
# `svc_check.mojo::check_refusals` (each named) and `check_nan_never_recorded`.
# =========================================================================
"""

from std.math import isfinite
from core.host_finite_scan import host_all_finite_f32, host_first_nonfinite_f32


comptime C_SVC = 0
comptime NU_SVC = 1
comptime EPSILON_SVR = 2
comptime NU_SVR = 3


@always_inline
def svm_is_svr(svm_type: Int) -> Bool:
    """A regression dual: the solver's domain is both multipliers of every row, 2 * n_rows."""
    return svm_type == EPSILON_SVR or svm_type == NU_SVR


@always_inline
def svm_is_nu(svm_type: Int) -> Bool:
    """A nu dual: a second equality, so every working pair has one sign of y (svm/impl/nu_rule.mojo)."""
    return svm_type == NU_SVC or svm_type == NU_SVR


comptime KERNEL_LINEAR = 0
comptime KERNEL_POLYNOMIAL = 1
comptime KERNEL_RBF = 2
comptime KERNEL_TANH = 3
comptime KERNEL_PRECOMPUTED = 4

#: The POLYNOMIAL degree cap, DEVIATION 1663's: equal to
#: `kernel_methods/impl/distance/kernel_matrices.mojo::KM_MAX_DEGREE`, whose
#: `polynomial_epilogue_kernel` the SVM Gram matrix launches.
comptime SVM_MAX_POLY_DEGREE = 32

#: DEVIATION 637: the one refusal of a fit whose alpha, f or intercept went
#: NaN (finite input, float32 overflow in the kernel matrix or the gradient).
#: Every column raises these exact words: the device solver at its NaN scan,
#: its stopping condition and its intercept, and the host oracle and host fit
#: at theirs. Ours by name; upstream's advice (fp64, gamma='scale') is not
#: offered, because the fit is float32 by contract and the linear kernel has
#: no gamma.
comptime SVM_NAN_FIT_REFUSAL = "svm: NaN found during fitting (floating point overflow in the kernel matrix or the gradient f); scale X so its kernel values are finite in float32"


@fieldwise_init
struct KernelParams(Copyable, Movable):
    """`ML::matrix::KernelParams {kernel, degree, gamma, coef0}`."""

    var kernel: Int
    var degree: Int
    var gamma: Float64
    var coef0: Float64

    @staticmethod
    def linear() -> Self:
        """`KernelParams{LINEAR, 3, 1, 0}`, the `SVC` constructor default
        (`svc.hpp`)."""
        return Self(KERNEL_LINEAR, 3, 1.0, 0.0)

    @staticmethod
    def rbf(gamma: Float64) -> Self:
        return Self(KERNEL_RBF, 3, gamma, 0.0)


@fieldwise_init
struct SvmParameter(Copyable, Movable):
    """`ML::SVM::SvmParameter`. Field order and defaults are the python
    binding's (`svm_base.pyx:364-372`) and the `SVC` constructor's
    (`svc.cu:121-132`): C = 1, cache_size (ours defaults to 0, see the
    module docstring), max_outer_iter = -1, max_iter = -1, nochange_steps =
    1000, tol = 1e-3, verbosity, epsilon = 0, svmType = C_SVC; `nu` (ours,
    0: not a nu problem) is NU_SVC's and NU_SVR's."""

    var C: Float64
    var cache_size: Float64
    var max_outer_iter: Int
    var max_iter: Int
    var nochange_steps: Int
    var tol: Float64
    var verbosity: Int
    var epsilon: Float64
    var svmType: Int
    var nu: Float64

    @staticmethod
    def default() -> Self:
        return Self(1.0, 0.0, -1, -1, 1000, 1.0e-3, 0, 0.0, C_SVC, 0.0)


struct SvmModel(Movable):
    """`ML::SVM::SvmModel<float>` with DENSE support storage only
    (`SupportStorage.data`, `nnz = -1`). Host copies of the device arrays:
    `svmFreeBuffers` is the scope exit."""

    var n_support: Int
    var n_cols: Int
    var b: Float32
    var dual_coefs: List[Float32]
    var support_matrix: List[Float32]
    var support_idx: List[Int32]
    var n_classes: Int
    var unique_labels: List[Float32]
    var n_iter: Int

    def __init__(out self):
        self.n_support = 0
        self.n_cols = 0
        self.b = Float32(0.0)
        self.dual_coefs = List[Float32]()
        self.support_matrix = List[Float32]()
        self.support_idx = List[Int32]()
        self.n_classes = 0
        self.unique_labels = List[Float32]()
        self.n_iter = 0


def kernel_params_checked(
    kernel: Int, gamma: Float64, degree: Int = 3, coef0: Float64 = 0.0
) raises -> KernelParams:
    """`ML::matrix::KernelParams` for the implemented kernels (LINEAR, RBF,
    POLYNOMIAL, TANH), both columns' (once a call). `degree` and `coef0`
    default to their constructor values (3 and 0); POLYNOMIAL reads both,
    TANH reads coef0."""
    if kernel != KERNEL_LINEAR and kernel != KERNEL_RBF and kernel != KERNEL_POLYNOMIAL and kernel != KERNEL_TANH and kernel != KERNEL_PRECOMPUTED:
        raise Error(
            "svm: kernel=" + String(kernel) + " is not a kernel this solver knows; pass LINEAR ("
            + String(KERNEL_LINEAR) + "), POLYNOMIAL (" + String(KERNEL_POLYNOMIAL) + "), RBF ("
            + String(KERNEL_RBF) + "), TANH (" + String(KERNEL_TANH) + ") or PRECOMPUTED ("
            + String(KERNEL_PRECOMPUTED) + ")"
        )
    return KernelParams(kernel, degree, gamma, coef0)


def check_rung1_scope(
    param: SvmParameter, kp: KernelParams, has_sample_weight: Bool
) raises:
    """Every parameter of theirs is honored or refused by NAME. Rung 1."""
    # RUNG 2 ADMITS EPSILON_SVR (2026-08-31). This block used to refuse every
    # svmType but C_SVC and refuse a non-zero `epsilon` outright. Upstream
    # solves BOTH problems with the same SMO -- `smoblocksolve.cuh:99-101`
    # says so, and takes `svmType` as a parameter its body never reads -- so
    # the two differ in the gradient initialization, the domain size and how
    # the coefficients are combined, not in the solver.
    #
    # NU_SVC and NU_SVR (lane w732): `smosolver.cuh`'s Initialize has no arm for
    # them, so they follow scikit-learn's libsvm (svm/impl/nu_rule.mojo).
    if param.svmType != C_SVC and param.svmType != EPSILON_SVR and not svm_is_nu(param.svmType):
        raise Error(
            "svm: svmType=" + String(param.svmType)
            + " is not a problem this solver knows (C_SVC 0, NU_SVC 1, EPSILON_SVR 2, NU_SVR 3)"
        )
    if svm_is_nu(param.svmType):
        # NaN fails both tests, so it is refused too
        if not (param.nu > 0.0 and param.nu <= 1.0):
            raise Error("svm: nu must be in (0, 1], got " + String(param.nu))
        if param.epsilon != 0.0:
            raise Error("svm: epsilon=" + String(param.epsilon) + " is EPSILON_SVR's parameter; the nu problems choose"
                        + " their own tube, so it is refused rather than silently dropped")
    elif param.nu != 0.0:
        raise Error("svm: nu=" + String(param.nu) + " is read only by NU_SVC and NU_SVR; refused rather than silently"
                    + " dropped")
    # `epsilon` IS THE SVR PARAMETER AND ONLY THAT. C_SVC ignores it in the reference,
    # so a non-zero value on a classifier is still refused rather than
    # silently dropped; on a regressor it is required to be finite and
    # non-negative, which is DEVIATION 636's family (NaN fails `< 0.0` and
    # would otherwise pass).
    if param.svmType == C_SVC:
        if param.epsilon != 0.0:
            raise Error(
                "svm: epsilon=" + String(param.epsilon)
                + " is the SVR parameter; C_SVC ignores it upstream, so it is"
                + " refused rather than silently dropped"
            )
    elif param.svmType == EPSILON_SVR:
        if not isfinite(param.epsilon):
            raise Error(
                "svm: epsilon must be finite for EPSILON_SVR, got "
                + String(param.epsilon)
            )
        if param.epsilon < 0.0:
            raise Error(
                "svm: epsilon must be non-negative for EPSILON_SVR, got "
                + String(param.epsilon)
            )
    if param.cache_size != 0.0:
        raise Error(
            "svm: cache_size=" + String(param.cache_size)
            + " MiB: this solver keeps no kernel cache; pass 0, which computes every"
            + " kernel column exactly when it is needed"
        )
    if kp.kernel != KERNEL_LINEAR and kp.kernel != KERNEL_RBF and kp.kernel != KERNEL_POLYNOMIAL and kp.kernel != KERNEL_TANH and kp.kernel != KERNEL_PRECOMPUTED:
        raise Error("svm: unknown kernel " + String(kp.kernel))
    if kp.kernel == KERNEL_TANH:
        # cuVS `TanhKernel`: tanh(gain * K + offset), the kernel_methods
        # lane's tanh_epilogue_kernel (identical_tanh, IDENTITY_PATHS row 12).
        if not isfinite(kp.gamma) or kp.gamma < 0.0:
            raise Error(
                "svm: gamma must be finite and >= 0 for the TANH kernel, got "
                + String(kp.gamma)
            )
        if not isfinite(kp.coef0):
            raise Error(
                "svm: coef0 must be finite for the TANH kernel, got "
                + String(kp.coef0)
            )
    if kp.kernel == KERNEL_POLYNOMIAL:
        # DEVIATION 1663 (kernel_methods): the power is an ascending repeated
        # product, so the degree is a non-negative integer at or below the cap.
        if kp.degree < 0 or kp.degree > SVM_MAX_POLY_DEGREE:
            raise Error(
                "svm: degree must be an integer in [0, " + String(SVM_MAX_POLY_DEGREE)
                + "] for the POLYNOMIAL kernel, got " + String(kp.degree)
                + " (the power is an ascending repeated product)"
            )
        if not isfinite(kp.gamma) or kp.gamma < 0.0:
            raise Error(
                "svm: gamma must be finite and >= 0 for the POLYNOMIAL kernel, got "
                + String(kp.gamma)
            )
        if not isfinite(kp.coef0):
            raise Error(
                "svm: coef0 must be finite for the POLYNOMIAL kernel, got "
                + String(kp.coef0)
            )
    if has_sample_weight:
        raise Error("svm: sample_weight is not implemented on this solver; fit without it, or repeat"
                    + " rows to weight them")
    # DEVIATION 636: NaN fails `<= 0.0` and would pass; ask for finite first.
    if not isfinite(param.C):
        raise Error("svm: C must be finite, got " + String(param.C))
    if param.C <= 0.0:
        raise Error("svm: C must be positive, got " + String(param.C))
    if not isfinite(param.tol):
        raise Error("svm: tol must be finite, got " + String(param.tol))
    if param.tol <= 0.0:
        raise Error("svm: tol must be positive, got " + String(param.tol))
    if kp.kernel == KERNEL_RBF:
        if not isfinite(kp.gamma) or kp.gamma < 0.0:
            raise Error(
                "svm: gamma must be finite and >= 0 for the RBF kernel, got "
                + String(kp.gamma)
            )


def check_kernel_shape(kp: KernelParams, n_rows: Int, n_cols: Int) raises:
    """kernel='precomputed' reads X as the square n x n Gram matrix (the
    kernel cache's `extractColumnsForPrecomputed` gathers columns of it), so
    a non-square X is refused by name before anything reads it. Shared by
    every fit entry (device `svc_fit`, `svc_fit_borrowed`, `svr_fit_borrowed`
    and the host `svc_fit_host`, `svr_fit_host`), so every column refuses it
    alike."""
    if kp.kernel == KERNEL_PRECOMPUTED and n_cols != n_rows:
        raise Error(
            "svm: kernel='precomputed' needs the square n x n kernel matrix"
            " as X, got " + String(n_rows) + " x " + String(n_cols)
        )


def check_finite_list(values: List[Float32], what: String) raises:
    """DEVIATION 636: every cell of `what` (`X`, `labels`, the predict `X`)
    must be finite; raises naming the first offending index."""
    # parallel: the one host finite scan; the index walk runs only on a refusal
    var cells = rebind[MutPointer[Float32, MutUntrackedOrigin]](values.unsafe_ptr())
    var n = len(values)
    if host_all_finite_f32(cells, n):
        return
    raise Error(
        "svm: " + what + " contains a non-finite value at flat index "
        + String(host_first_nonfinite_f32(cells, n)) + "; a NaN or inf input cannot be"
        " fitted: remove or impute it first"
    )


# DEVIATION 2665: the borrowed-buffer spelling of this check lives in
# `svm/host/finite_scan.mojo::check_finite_ptr` (the CPU host binding's
# threaded pass); the GPU binding checks X on the device
# (`svm/checks/device_select.mojo::check_finite_device`).


def check_c_rows(c_rows: List[Float32], n_rows: Int) raises:
    """`InitPenalty`'s weighted arm takes one bound per row, `C *
    sample_weight[i]`, formed by the caller. Empty is the unweighted arm.
    Each bound must be finite and >= 0 (DEVIATION 636's family: NaN fails
    `>= 0` and inf - inf is NaN)."""
    if len(c_rows) == 0:
        return
    if len(c_rows) != n_rows:
        raise Error("svm: " + String(len(c_rows)) + " per-row bounds for " + String(n_rows) + " rows")
    for i in range(n_rows):
        var v = c_rows[i]
        if not (v >= Float32(0) and v - v == Float32(0)):
            raise Error("svm: the per-row bound C * sample_weight at row " + String(i) + " is " + String(v) + "; it must be finite and >= 0")
