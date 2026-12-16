# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of bindings/tsvd_native.mojo: the minimum-shape refusal text. Typed Mojo only, no Python
import (tools/python_free_dirs.sh); moved unchanged (lane rs-decomposition,
2026-11-12). Lane typed-core-L1 wave 2 (2026-12-04): every route, threshold and value-dependent refusal the door
(bindings/tsvd_native_door.mojo), the member boundary (providers/python/member_decomposition_boundary_door.mojo) and the
member (core/decomposition_member.mojo `_fit_tsvd`) wrote, once, on typed words."""
from x_decomp.tsvd_native_api import TSVD_GRAM, TSVD_FUSED, TSVD_CAP_RESIDENT

#: x_decomp/tsqr_core.mojo TS_MAX_N (`_linalg_impl._TS_MAX_N`): the widest X the TSQR takes (a kernel width limit)
comptime TSVD_TS_MAX_N = 512
#: x_decomp/qfix.mojo TSVD_QFIX's bit in `x_decomp_qfix_flags`
comptime TSVD_QFIX_BIT = 2
#: `tsvd_algorithm_code`: the three admitted algorithm words (-1 any other, incl. a non-str value read as '')
comptime TSVD_ALGO_COVARIANCE_EIGH = 0
comptime TSVD_ALGO_JACOBI = 1
comptime TSVD_ALGO_RANDOMIZED = 2


def _too_small(rows: Int, cols: Int) -> String:
    # scikit-learn's check_array wording for a block below 2 x 2.
    if rows < 2:
        return ("Found array with " + String(rows) + " sample(s) (shape=(" + String(rows) + ", " + String(cols)
                + ")) while a minimum of 2 is required by TruncatedSVD.")
    return ("Found array with " + String(cols) + " feature(s) (shape=(" + String(rows) + ", " + String(cols)
            + ")) while a minimum of 2 is required by TruncatedSVD.")


def tsvd_component_count(given: Bool, requested: Int, rows: Int, cols: Int) raises -> Int:
    """`_component_count` (lane typed-core-L1, 2026-12-04, from the door's UNPACK): n_components (`given` False: None,
    the smaller dimension) in [1, cols]."""
    var value = requested if given else min(rows, cols)
    if value < 1 or value > cols:
        raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(value))
    return value


def tsvd_normalizer_check(name: String) raises:
    """power_iteration_normalizer's admitted words ('' for a non-str value, which no word matches); the randomized
    fit and the CSR fit each wrote this refusal (lane typed-core-L1)."""
    if name != "auto" and name != "QR" and name != "LU" and name != "none":
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")


def tsvd_tol_refuse(tol: Float64) raises:
    """tol is ARPACK's; only 0.0 is admitted (door `tsvd_fit` and the member boundary each wrote this)."""
    if tol != 0.0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: tol is ARPACK's convergence tolerance "
                    + "and algorithm='arpack' is not implemented; leave tol=0.0")


def tsvd_algorithm_code(name: String) -> Int:
    """The algorithm word's code; -1 refuses (the door words the refusal with the value's repr)."""
    if name == "randomized":
        return TSVD_ALGO_RANDOMIZED
    if name == "covariance_eigh":
        return TSVD_ALGO_COVARIANCE_EIGH
    if name == "jacobi":
        return TSVD_ALGO_JACOBI
    return -1


def tsvd_fold_route(fold: Bool, has_fold_entry: Bool, host: Bool, mode: Int, on_cpu: Bool, algorithm: Int) -> Bool:
    """The resident fold route: an identical exact fit of a device-resident fold (not the host class, not a
    `device="cpu"` estimator, not randomized: the TSQR route is `fast` only, the randomized driver uploads X)."""
    return (fold and has_fold_entry and not host and mode == 1 and not on_cpu
            and algorithm != TSVD_ALGO_RANDOMIZED)


def tsvd_csr_fit_route(is_csr: Bool, algorithm: Int, host: Bool) -> Bool:
    """A SciPy CSR X of a randomized fit is tried on the sparse route (the image decides `decomp_csr_capable`)."""
    return is_csr and algorithm == TSVD_ALGO_RANDOMIZED and not host


def tsvd_tsqr_route(asks: Bool, rows: Int, cols: Int, nc: Int) -> Bool:
    """The TSQR fit: the x_decomp image asks for it (`asks`: its qfix word holds TSVD_QFIX_BIT) and X fits the
    kernel (tall, at most TSVD_TS_MAX_N wide, nc in [1, cols])."""
    return asks and cols >= 1 and cols <= TSVD_TS_MAX_N and rows >= cols and nc >= 1 and nc <= cols


def tsvd_tsqr_refuse(exported: Bool) raises:
    """The TSQR route on an image without `x_decomp_tsvd_tsqr`."""
    if not exported:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: this build of _mojolearn_x_decomp does not export "
                    + "x_decomp_tsvd_tsqr; rebuild it with bindings/build_x_decomp.sh")


def tsvd_randomized_refuse(exported: Bool) raises:
    """The randomized route on an image without `x_decomp_tsvd_randomized`."""
    if not exported:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: this build of _mojolearn_x_decomp does not export "
                    + "x_decomp_tsvd_randomized; rebuild it with bindings/build_x_decomp.sh")


def tsvd_exact_route(fused: Bool) -> Int:
    """The estimators image's exact fit: the fused entry when it has one, else the Gram fit (then the explained
    variance stage)."""
    return TSVD_FUSED if fused else TSVD_GRAM


def tsvd_check_features(fitted: Int, cols: Int) raises:
    """transform: X's width against n_features_in_ (dense and CSR projections)."""
    if cols != fitted:
        raise Error("mojolearn TruncatedSVD feature count differs from fit")


def tsvd_check_components(fitted: Int, cols: Int) raises:
    """inverse_transform: Z's width against n_components_."""
    if cols != fitted:
        raise Error("mojolearn TruncatedSVD component count differs from fit")


def tsvd_check_stored_shape(fitted_nc: Int, cols: Int, stored_rows: Int, stored_cols: Int) raises:
    """The CSR projection: components_ must still be n_components_ x n_features_in_."""
    if stored_rows != fitted_nc or stored_cols != cols:
        raise Error("mojolearn TruncatedSVD components_ shape differs from fit")


def tsvd_resident_capable(caps: Int) -> Bool:
    """The transform's resident route: the entry keeps components under a lease (TSVD_CAP_RESIDENT)."""
    return (caps & TSVD_CAP_RESIDENT) != 0
