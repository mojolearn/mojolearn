# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PCA fit RUN (lane typed-core-L7, 2026-12-04; docs/plans/TYPED_CORE.md section 1): the route, the kept-component
rule and the refusals the door (bindings/pca_fit_native_door.mojo `pca_fit_operation`) made inline, on typed words.
Python-free (`*_run.mojo`). The oracle check (checks/native_tests/oracle_decomposition_fit.mojo) builds its request
with these functions instead of copying the door's words.

The door calls them in the order its inline code ran, so a request that two refusals apply to raises the same one:

    pca_fit_route(full, randomized, cols, caps)      dense (svd_solver='full' on 2+ features) and the 'full' arm's
                                                     capability refusal
    pca_check_shape(route, rows, cols, mode)          the 2 x 2 minimum; the R-SVD's tall-matrix rule (not identical)
    pca_keep_mode(kind, randomized)                  0 an integer count, 1 a fraction, 2 'mle' (UNPACK gives the
                                                     n_components kind: PCA_KIND_*)
    pca_keep_plan(keep_mode, rows, cols, fraction, has_count, count)
                                                     the count the solver keeps (min(rows, cols) unless an integer is
                                                     given) and its refusals
    pca_check_solver_count(route, count, rows, cols) the full / randomized count limits
    pca_check_oversamples(oversamples)               a negative n_oversamples refused
    pca_check_solver_caps(randomized, caps)          the randomized / exact entries' capability refusals

Every moved decision, old site -> new site (each the door's expression, so no value changes):

    dense                      `solver == "full" and cols >= 2`                 pca_fit_route
    randomized                 `solver == "randomized"`                         pca_fit_route (the door's bool)
    'full' arm missing         inline NotImplementedError                       pca_fit_route
    too small / tall R-SVD     inline (pca_too_small)                           pca_check_shape
    keep_mode                  the branch order mle, float, else int            pca_keep_mode
    count, fraction refusals   inline per branch                                pca_keep_plan
    full / randomized limits   inline                                           pca_check_solver_count
    n_oversamples < 0          inline                                           pca_check_oversamples
    entry capability refusals  inline (randomized branch / else)                pca_check_solver_caps
"""
from core.pca_exact_run import pca_too_small
from x_decomp.pca_native_api import PCA_CAP_EXACT, PCA_CAP_FULL, PCA_CAP_RANDOMIZED

#: The n_components kinds UNPACK reads (exact type tests, as the door made them).
comptime PCA_KIND_COUNT = 0     # None or anything else: converted as an integer count
comptime PCA_KIND_FRACTION = 1  # a Python float or a NumPy float64
comptime PCA_KIND_MLE = 2       # the str 'mle'

comptime PCA_KEEP_COUNT = 0
comptime PCA_KEEP_FRACTION = 1
comptime PCA_KEEP_MLE = 2


@fieldwise_init
struct PCAFitRoute(ImplicitlyCopyable, Movable):
    var dense: Bool        # svd_solver='full' on 2+ features: the R-SVD arm
    var randomized: Bool   # svd_solver='randomized'


def pca_fit_route(full: Bool, randomized: Bool, cols: Int, caps: Int) raises -> PCAFitRoute:
    var dense = full and cols >= 2
    if dense and (caps & PCA_CAP_FULL) == 0:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs the dense arm and this build of "
                    + "_mojolearn_decomp does not export it; rebuild it with bindings/build_decomp.sh")
    return PCAFitRoute(dense, randomized)


def pca_check_shape(route: PCAFitRoute, rows: Int, cols: Int, mode: Int) raises:
    if rows < 2 or (route.randomized and cols < 2):
        raise Error(pca_too_small(rows, cols))
    if route.dense and rows < cols and mode != 1:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs at least as many samples as "
                    + "features and got " + String(rows) + " x " + String(cols) + ". The dense route is an R-SVD, "
                    + "which needs a tall matrix; svd_solver='covariance_eigh' handles this shape "
                    + "(decomposition/NOT_IMPLEMENTED.tsv, DEVIATION 593)")


@always_inline
def pca_keep_mode(kind: Int, randomized: Bool) -> Int:
    """'mle' and a fraction are read only off the randomized solver; else n_components is an integer count."""
    if not randomized and kind == PCA_KIND_MLE:
        return PCA_KEEP_MLE
    if not randomized and kind == PCA_KIND_FRACTION:
        return PCA_KEEP_FRACTION
    return PCA_KEEP_COUNT


def pca_keep_plan(keep_mode: Int, rows: Int, cols: Int, fraction: Float64, has_count: Bool,
                  count_given: Int) raises -> Int:
    """The count the request carries: min(rows, cols), or the given integer; each kind's refusal."""
    var count = min(rows, cols)
    if keep_mode == PCA_KEEP_MLE:
        if rows < cols:
            raise Error("n_components='mle' is only supported if n_samples >= n_features")
    elif keep_mode == PCA_KEEP_FRACTION:
        if not (fraction > 0 and fraction < 1):
            raise Error("mojolearn PCA: a float n_components must be in (0, 1)")
    else:
        if has_count:
            count = count_given
        if count < 1 or count > cols:
            raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(count))
    return count


def pca_check_solver_count(route: PCAFitRoute, count: Int, rows: Int, cols: Int) raises:
    if route.dense and count > min(rows, cols):
        raise Error("full SVD n_components cannot exceed min(n_samples, n_features)")
    if route.randomized and count >= min(rows, cols):
        raise Error("svd_solver='randomized' needs n_components < min(n_samples, n_features)")


@always_inline
def pca_check_oversamples(oversamples: Int) raises:
    if oversamples < 0:
        raise Error("n_oversamples must be nonnegative")


def pca_check_solver_caps(randomized: Bool, caps: Int) raises:
    if randomized:
        if (caps & PCA_CAP_RANDOMIZED) == 0:
            raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                        + "pca_fit_randomized; rebuild it with bindings/build_decomp.sh")
    elif (caps & PCA_CAP_EXACT) == 0:
        raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                    + "pca_fit_owned; rebuild it with bindings/build_decomp.sh")
