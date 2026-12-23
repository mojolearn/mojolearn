# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the Gaussian process classifier's GPU path
(`gaussian_process/classifier.mojo`) and its host column
(`gaussian_process/host/gpc_oracle.mojo`, `gpc_steps.mojo`) share that is
neither a kernel nor host arithmetic: the fit and latent records, DEVIATION
2830's stop rule and its constants, and the input checks at the binding
boundary (the role `gaussian_process/estimator.mojo::gp_validate_data` has
for the regressor). Moved out of `host/gpc_steps.mojo` (cpu-gpu-cleanup
c-gp-kernel, 2026-10-02) so the GPU binding imports no host module. GPU-free.
"""

from std.memory import bitcast

from checks.numerics import ftz

#: DEVIATION 2830: float32(1e-10), the reference's tolerance at this width.
comptime GPC_LML_TOL_BITS: UInt32 = 0x2EDBE6FF
comptime GPC_NEG_INF32_BITS: UInt32 = 0xFF800000


@fieldwise_init
struct GPCBinaryFit(Movable):
    """One binary Laplace fit: sklearn's `L_`, `pi_`, `W_sr_` and
    `log_marginal_likelihood_value_`, plus the iteration count (DEVIATION
    2830) and the Cholesky panel width that ran."""

    var l: List[Float32]
    var pi: List[Float32]
    var wsr: List[Float32]
    var lml: Float32
    var n_iter: Int
    var nb: Int


@fieldwise_init
struct GPCLatent(Movable):
    """`latent_mean_and_variance` at the query rows. `variance` is empty
    when only the mean was asked for (`predict`). `proba` is the class-1
    probability (DEVIATION 2832) when the GPU path computed it with the
    variance (`gpc_proba64.mojo`), and empty from the host oracle, whose
    binding calls `gpc_steps.mojo::gpc_proba`."""

    var mean: List[Float32]
    var variance: List[Float32]
    var proba: List[Float64]


def gpc_lml_tol() -> Float32:
    return bitcast[DType.float32](GPC_LML_TOL_BITS)


def gpc_neg_inf32() -> Float32:
    return bitcast[DType.float32](GPC_NEG_INF32_BITS)


# ===========================================================================
# VALIDATION (host, before any launch)
# ===========================================================================


def gpc_validate_labels(y: List[Float32], n_train: Int) raises:
    """The binary targets: `n_train` values, each exactly 0 or 1, both
    present. The Python surface encodes labels (and one-vs-rest columns)
    before this; a single class is refused by name there with the
    reference's sentence (`_gpc.py:198-203`), and again here."""
    if len(y) != n_train:
        raise Error(
            "gpc_fit_host: y holds "
            + String(len(y))
            + " values for "
            + String(n_train)
            + " training rows"
        )
    var zeros = 0
    var ones = 0
    for i in range(n_train):
        var v = y[i]
        if v == Float32(0.0):
            zeros += 1
        elif v == Float32(1.0):
            ones += 1
        else:
            raise Error(
                "gpc_fit_host: the binary target at index "
                + String(i)
                + " is not 0 or 1; the surface encodes the classes before"
                " the binding is reached, so this boundary disagrees with it"
            )
    _two_classes(zeros, ones)


def _two_classes(zeros: Int, ones: Int) raises:
    if zeros == 0 or ones == 0:
        raise Error(
            "GaussianProcessClassifier: a binary fit requires 2 classes; got 1"
            " class. Pass y with both classes, as scikit-learn requires"
        )


def gpc_validate_codes(codes: List[Int32], n_train: Int, columns: List[Int]) raises:
    """`gpc_validate_labels` of every one-vs-rest target of `columns` (rows of
    class columns[c] against the rest), in one pass over the class codes: an
    optimizer whose targets are made on the device (gpc_optim.mojo)."""
    if len(codes) != n_train:
        raise Error("gpc_optimize: y holds " + String(len(codes)) + " class codes for " + String(n_train)
                    + " training rows")
    var most = 0
    for c in range(len(columns)):  # small-loop(the binary problems)
        if columns[c] < 0:
            raise Error("gpc_optimize: class code " + String(columns[c]) + " is below 0")
        most = max(most, columns[c] + 1)
    var held = List[Int](length=most, fill=0)
    for i in range(n_train):  # native data loop (admission: the rows of each class counted, once per fit)
        var code = Int(codes[i])
        if code >= 0 and code < most:
            held[code] += 1
    for c in range(len(columns)):  # small-loop(the binary problems)
        _two_classes(n_train - held[columns[c]], held[columns[c]])


# THE ITERATION WORD of a binary fit (`max_iter_predict` of every fit entry): m >= 1, the cap of the one Newton search
# from f = 0; -m (lane w706, warm_start=True): scikit-learn 1.9.1's two searches (_gpc.py
# `_BinaryGaussianProcessClassifierLaplace.fit` with optimizer=None): `log_marginal_likelihood(theta)` runs
# `_posterior_mode` from zero and keeps its value, then the fit runs `_posterior_mode` again for pi_, W_sr_ and L_, and
# with warm_start that second search starts from the first's f (`f_cached`), each capped at m. Every fit makes its own
# binary estimator, so nothing is kept from an earlier fit. (Without warm_start the second search repeats the first
# word for word, so one search is run.)


@always_inline
def gpc_newton_cap(max_iter_predict: Int) -> Int:
    """The iteration cap of one Newton search, from the iteration word (above)."""
    return -max_iter_predict if max_iter_predict < 0 else max_iter_predict


@always_inline
def gpc_newton_warm(max_iter_predict: Int) -> Bool:
    """Whether the iteration word asks for the second, warm-started search (above)."""
    return max_iter_predict < 0


def gpc_validate_max_iter(max_iter_predict: Int) raises:
    if max_iter_predict == 0:
        raise Error(
            "gpc_fit_host: max_iter_predict must be at least 1, got "
            + String(max_iter_predict)
            + " (scikit-learn's Interval(Integral, 1, None))"
        )


def gpc_stop(lml: Float32, previous: Float32) -> Bool:
    """DEVIATION 2830's test, `lml - previous < 1e-10` at float32."""
    return ftz(lml - previous) < gpc_lml_tol()
