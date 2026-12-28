# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of `mojolearn.mcrisk` (lane typed-core-L3, 2026-12-04; docs/plans/TYPED_CORE.md): every decision of the
family's door as typed Mojo. Imports no Python.

The door (bindings/mcrisk_native_door.mojo) is UNPACK (each Python argument read into a machine word, a String or an
admitted float32 buffer, refused by type in its own words), the RUN functions here (the broadcast, the flag, method,
kind, barrier and distribution codes, the range and shape refusals, the copula's raw parameter words and output
layout, the result kind PACK wraps), the GIL-released `McDriver` call, then PACK (wrap the words). Each function is
the expression the door held before, moved unchanged (the old -> new table is in the lane's RESULT); the oracle check
(checks/native_tests/oracle_mcrisk.mojo) builds its copula layout with the same functions.
"""
from core.host_finite_scan import host_all_finite_f32
from mcrisk.copula import copula_check_theta

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The result PACK wraps for value_at_risk / expected_shortfall / var_es (`which` 1, 2, 0).
comptime MCRISK_RISK_BOTH = 0
comptime MCRISK_RISK_VAR = 1
comptime MCRISK_RISK_ES = 2

#: The fitted copula parameter PACK wraps: theta (an Archimedean family, float64 word 0), the one correlation of a
#: bivariate elliptical family (word 1), or the (k_dim, k_dim) matrix.
comptime MCRISK_FIT_THETA = 0
comptime MCRISK_FIT_CORR = 1
comptime MCRISK_FIT_MATRIX = 2


# ---------------------------------------------------------------- shapes and the broadcast
def mcrisk_shape_count(shape: List[Int]) -> Int:
    var c = 1
    for i in range(len(shape)):  # small-loop(the shape's dimensions)
        c *= shape[i]
    return c


def mcrisk_same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(the shape's dimensions)
        if a[i] != b[i]:
            return False
    return True


def mcrisk_shape_text(shape: List[Int]) -> String:
    var s = String("(")
    for i in range(len(shape)):  # small-loop(the shape's dimensions)
        if i > 0:
            s += ", "
        s += String(shape[i])
    if len(shape) == 1:
        s += ","
    return s + ")"


struct McBroadcast(Movable):
    """The common shape of a call's per-option inputs: a one-word input is broadcast (stride 0); every other input
    must have the one shape of the first (stride 1)."""
    var n: Int
    var shape: List[Int]
    var any_array: Bool

    def __init__(out self):
        self.n = 1
        self.shape = List[Int]()
        self.any_array = False

    def add(mut self, shape: List[Int], name: String, where: String) raises -> Int:
        """Merge one input's shape; answers its stride."""
        var c = mcrisk_shape_count(shape)
        if len(shape) > 0:
            self.any_array = True
        if c == 1:
            if self.n == 1 and len(self.shape) == 0 and len(shape) > 0:
                self.shape = shape.copy()
            return 0
        if self.n == 1:
            self.n = c
            self.shape = shape.copy()
            return 1
        if c != self.n or not mcrisk_same_shape(shape, self.shape):
            raise Error("ValueError: " + where + ": " + name + " has shape " + mcrisk_shape_text(shape)
                        + ", which does not match " + mcrisk_shape_text(self.shape))
        return 1

    def scalar(self, flags: Int) -> Bool:
        """An all-scalar call (one flag word, no array input): PACK answers a Python float."""
        return not self.any_array and flags == 1

    def out_shape(self) -> List[Int]:
        """The output's shape: the broadcast shape, or (1,) for an all-scalar call."""
        var out_shape = self.shape.copy()
        if len(out_shape) == 0:
            out_shape.append(1)
        return out_shape^


# ---------------------------------------------------------------- flags and range refusals
def mcrisk_flag_word(text: String, where: String) raises -> Float32:
    if text == "c" or text == "call":
        return Float32(1)
    if text == "p" or text == "put":
        return Float32(-1)
    raise Error("ValueError: " + where + ": flag must be 'c' (call) or 'p' (put), got '" + text + "'")


def mcrisk_check_flag_count(count: Int, where: String) raises:
    if count < 1:
        raise Error("ValueError: " + where + ": flag must be 'c', 'p' or a non-empty sequence of them")


def mcrisk_check_finite_pos(v: Float64, name: String, where: String, allow_zero: Bool) raises:
    if not (v - v == 0.0) or v < 0.0 or (v == 0.0 and not allow_zero):
        var want = String("non-negative") if allow_zero else String("positive")
        raise Error("ValueError: " + where + ": " + name + " must be a " + want + " finite number")


def mcrisk_check_finite(v: Float64, name: String, where: String) raises:
    if not (v - v == 0.0):
        raise Error("ValueError: " + where + ": " + name + " must be a finite number")


def mcrisk_check_all_finite(addr: Int, count: Int, name: String, where: String) raises:
    """Refuse a NaN or an infinity by name (a parallel host scan of the admitted words at `addr`)."""
    if not host_all_finite_f32(_F32P(unsafe_from_address=addr), count):
        raise Error("ValueError: " + where + ": " + name + " must be finite (no NaN or infinity)")


def mcrisk_check_paths(n: Int, where: String, even: Bool) raises -> Int:
    if n < 1 or n > 0xFFFFFFFF:
        raise Error("ValueError: " + where + ": n_paths must be between 1 and 2**32 - 1")
    if even and n % 2 != 0:
        raise Error("ValueError: " + where + ": antithetic sampling needs an even n_paths")
    return n


def mcrisk_check_paths_min(n_paths: Int, antithetic: Bool, where: String) raises:
    if n_paths < (4 if antithetic else 2):
        raise Error("ValueError: " + where + ": n_paths must be at least 2 (4 with antithetic sampling)")


def mcrisk_check_steps(n: Int, where: String) raises -> Int:
    if n < 1:
        raise Error("ValueError: " + where + ": n_steps must be at least 1")
    return n


def mcrisk_check_mode(mode: Int) raises:
    """The connected provider's compiled numeric mode: 0 or 1."""
    if mode != 0 and mode != 1:
        raise Error("mcrisk native provider: unsupported compiled numeric mode")


# ---------------------------------------------------------------- black_scholes, implied_volatility
def mcrisk_bs_check_what(what: Int, what_max: Int, where: String) raises:
    if what < 0 or what > what_max:
        raise Error("ValueError: " + where + ": unknown output")


def mcrisk_iv_check_tol(tol: Float64, where: String) raises:
    if not (tol > 0.0) or tol - tol != 0.0:
        raise Error("ValueError: " + where + ": tol must be a positive finite number")


def mcrisk_iv_check_maxiter(maxiter: Int, where: String) raises:
    if maxiter < 1:
        raise Error("ValueError: " + where + ": maxiter must be at least 1")


# ---------------------------------------------------------------- SDE paths
def mcrisk_sde_where(model: Int) -> String:
    return String("simulate_gbm") if model == 0 else (String("simulate_ou") if model == 1 else String("simulate_heston"))


def mcrisk_sde_method(model: Int, method_name: String, where: String) raises -> Int:
    """The scheme code (0 Euler, 1 Milstein, 2 exact; Heston has no exact scheme)."""
    if method_name == "euler":
        return 0
    elif method_name == "milstein":
        return 1
    elif method_name == "exact" and model != 2:
        return 2
    var allowed = String("'euler' or 'milstein'") if model == 2 else String("'euler', 'milstein' or 'exact'")
    raise Error("ValueError: " + where + ": method must be " + allowed + ", got '" + method_name + "'")


def mcrisk_sde_check(model: Int, method: Int, x0: Float64, v0: Float64, mu: Float64, sigma: Float64, kappa: Float64,
                     theta: Float64, xi: Float64, rho: Float64, t: Float64, where: String) raises:
    """The model parameters' range refusals, in the public order."""
    mcrisk_check_finite(x0, "the initial value", where)
    mcrisk_check_finite(mu, "mu", where)
    mcrisk_check_finite_pos(t, "T", where, False)
    if model == 2:
        mcrisk_check_finite_pos(v0, "v0", where, True)
        mcrisk_check_finite_pos(kappa, "kappa", where, True)
        mcrisk_check_finite_pos(theta, "theta", where, True)
        mcrisk_check_finite_pos(xi, "xi", where, True)
        if not (rho >= -1.0 and rho <= 1.0):
            raise Error("ValueError: " + where + ": rho must be in [-1, 1]")
    else:
        mcrisk_check_finite_pos(sigma, "sigma", where, True)
    if model == 1:
        mcrisk_check_finite_pos(kappa, "kappa", where, method != 2)
        mcrisk_check_finite(theta, "theta", where)


def mcrisk_sde_shape(model: Int, n_paths: Int, n_steps: Int) -> List[Int]:
    """(n_paths, n_steps + 1), with a last axis of 2 for Heston's (S, v)."""
    var dims = 2 if model == 2 else 1
    var shape = List[Int]()
    shape.append(n_paths)
    shape.append(n_steps + 1)
    if dims == 2:
        shape.append(2)
    return shape^


# ---------------------------------------------------------------- Monte Carlo prices
def mcrisk_check_option(s: Float64, k: Float64, t: Float64, r: Float64, sigma: Float64, q: Float64,
                        where: String) raises:
    mcrisk_check_finite_pos(s, "S", where, False)
    mcrisk_check_finite_pos(k, "K", where, False)
    mcrisk_check_finite_pos(t, "T", where, False)
    mcrisk_check_finite(r, "r", where)
    mcrisk_check_finite_pos(sigma, "sigma", where, True)
    mcrisk_check_finite(q, "q", where)


def mcrisk_price_where(kind: Int) -> String:
    var where = String("mc_european")
    if kind == 1 or kind == 2:
        where = String("mc_asian")
    elif kind == 3:
        where = String("mc_barrier")
    return where


def mcrisk_price_kind(kind: Int, average: String, where: String) raises -> Int:
    """The pricing kind (mcrisk/pricing.mojo PR_*): mc_asian's `average` turns kind 1 into 2 for 'geometric'.
    `average` is read only for kind 1."""
    if kind == 1:
        if average == "geometric":
            return 2
        elif average != "arithmetic":
            raise Error("ValueError: " + where + ": average must be 'arithmetic' or 'geometric', got '" + average + "'")
    elif kind != 0 and kind != 3:
        raise Error("RuntimeError: " + where + ": unknown price kind " + String(kind))
    return kind


def mcrisk_barrier_kind(bt: String, where: String) raises -> Int:
    if bt == "up-and-out":
        return 0
    elif bt == "up-and-in":
        return 1
    elif bt == "down-and-out":
        return 2
    elif bt == "down-and-in":
        return 3
    raise Error("ValueError: " + where + ": barrier_type must be 'up-and-out', 'up-and-in', 'down-and-out' "
                + "or 'down-and-in', got '" + bt + "'")


def mcrisk_american_check_steps(n_steps: Int, where: String) raises:
    if n_steps < 2:
        raise Error("ValueError: " + where + ": n_steps must be at least 2 (one exercise date before expiry)")


# ---------------------------------------------------------------- value at risk, expected shortfall, stress
def mcrisk_var_where(which: Int) -> String:
    return String("value_at_risk") if which == 1 else (String("expected_shortfall") if which == 2 else String("var_es"))


def mcrisk_var_check_rank(rank: Int, where: String) raises:
    if rank != 1 and rank != 2:
        raise Error("ValueError: " + where + ": pnl must be 1-D (scenarios) or 2-D (scenarios, portfolios)")


def mcrisk_var_columns(shape: List[Int], where: String) raises -> Int:
    """The portfolio count m of a 1-D or 2-D pnl (refused when 0)."""
    var m = 1 if len(shape) == 1 else shape[1]
    if m < 1:
        raise Error("ValueError: " + where + ": pnl has no portfolio column")
    return m


def mcrisk_risk_result(which: Int) -> Int:
    """MCRISK_RISK_VAR, MCRISK_RISK_ES or MCRISK_RISK_BOTH (a namespace of both and k)."""
    if which == 1:
        return MCRISK_RISK_VAR
    if which == 2:
        return MCRISK_RISK_ES
    return MCRISK_RISK_BOTH


def mcrisk_mcvar_check_weights(shape: List[Int], where: String) raises -> Int:
    if len(shape) != 1:
        raise Error("ValueError: " + where + ": weights must be 1-D (risk factors)")
    return shape[0]


def mcrisk_mcvar_check_mean(shape: List[Int], m: Int, where: String) raises:
    if len(shape) != 1 or shape[0] != m:
        raise Error("ValueError: " + where + ": mean must have the shape of weights")


def mcrisk_mcvar_check_cov(shape: List[Int], m: Int, where: String) raises:
    if len(shape) != 2 or shape[0] != m or shape[1] != m:
        raise Error("ValueError: " + where + ": cov must be (m, m) for m weights")


def mcrisk_mcvar_check_scenarios(n: Int, where: String) raises:
    if n < 1 or n > 0xFFFFFFFF:
        raise Error("ValueError: " + where + ": n_scenarios must be between 1 and 2**32 - 1")


def mcrisk_mcvar_dist(dname: String, where: String) raises -> Int:
    """0 normal, 1 Student t."""
    if dname == "t":
        return 1
    elif dname != "normal":
        raise Error("ValueError: " + where + ": distribution must be 'normal' or 't', got '" + dname + "'")
    return 0


def mcrisk_check_positive_definite(failed: Int, name: String, where: String) raises:
    """The driver's status 1: the matrix `name` is not positive definite."""
    if failed == 1:
        raise Error("ValueError: " + where + ": " + name + " is not positive definite")


def mcrisk_stress_check_positions(shape: List[Int], where: String) raises -> Int:
    if len(shape) != 1:
        raise Error("ValueError: " + where + ": positions must be 1-D (risk factors)")
    return shape[0]


def mcrisk_stress_check_scenarios(shape: List[Int], m: Int, where: String) raises -> Int:
    if len(shape) != 2 or shape[1] != m:
        raise Error("ValueError: " + where + ": scenarios must be (n_scenarios, m) for m positions")
    return shape[0]


# ---------------------------------------------------------------- copulas
def mcrisk_copula_name(family: Int) -> String:
    if family == 0:
        return String("GaussianCopula")
    if family == 1:
        return String("StudentTCopula")
    if family == 2:
        return String("ClaytonCopula")
    if family == 3:
        return String("GumbelCopula")
    return String("FrankCopula")


def mcrisk_copula_elliptical(family: Int) -> Bool:
    """Gaussian and Student t (COP_GAUSS, COP_T) take a correlation matrix; the Archimedean families a theta."""
    return family <= 1


def mcrisk_copula_where(family: Int, task: Int) raises -> String:
    """`<Family>.<task>`, after refusing an unknown family or task."""
    if family < 0 or family > 4 or task < 0 or task > 4:
        raise Error("RuntimeError: unknown copula family or task")
    var names: List[String] = ["rvs", "logpdf", "pdf", "cdf", "fit_corr_param"]
    return mcrisk_copula_name(family) + "." + names[task]


def mcrisk_copula_check_dims(family: Int, task: Int, d: Int, where: String) raises:
    var elliptical = mcrisk_copula_elliptical(family)
    if d < 2:
        raise Error("ValueError: " + where + ": k_dim must be at least 2")
    if task == 3 and elliptical:
        raise Error("ValueError: " + where + ": the distribution function is available for the Archimedean copulas")
    if (family == 3 or family == 4) and d != 2 and task != 0:
        raise Error("ValueError: " + where + ": the Gumbel and Frank density, distribution function and fit are "
                    + "bivariate (k_dim=2)")
    if not elliptical and task == 4 and d != 2:
        raise Error("ValueError: " + where + ": an Archimedean fit is bivariate (k_dim=2)")


def mcrisk_copula_identity(mut raw: List[Float32], d: Int):
    """The d x d identity correlation words (corr=None)."""
    for i in range(d * d):  # small-loop(the identity: d x d words)
        raw.append(Float32(1) if i % (d + 1) == 0 else Float32(0))


def mcrisk_copula_check_scalar_corr(d: Int, where: String) raises:
    if d != 2:
        raise Error("ValueError: " + where + ": a scalar corr needs k_dim=2")


def mcrisk_copula_scalar_corr(mut raw: List[Float32], r: Float64, where: String) raises:
    """The 2 x 2 correlation words of a scalar corr in (-1, 1)."""
    if not (r > -1.0 and r < 1.0):
        raise Error("ValueError: " + where + ": corr must be in (-1, 1)")
    raw.append(Float32(1))
    raw.append(Float32(r))
    raw.append(Float32(r))
    raw.append(Float32(1))


def mcrisk_copula_check_corr_shape(shape: List[Int], d: Int, where: String) raises:
    if len(shape) != 2 or shape[0] != d or shape[1] != d:
        raise Error("ValueError: " + where + ": corr must be (k_dim, k_dim)")


def mcrisk_copula_corr_words(mut raw: List[Float32], addr: Int, d: Int):
    """The admitted d x d correlation matrix at `addr`, appended word by word."""
    for i in range(d * d):  # small-loop(the correlation words: UNPACK of d x d)
        raw.append(_F32P(unsafe_from_address=addr)[unsafe_offset=i])


def mcrisk_copula_df_word(mut raw: List[Float32], df: Float64, where: String) raises:
    mcrisk_check_finite_pos(df, "df", where, False)
    raw.append(Float32(df))


def mcrisk_copula_theta_word(mut raw: List[Float32], family: Int, task: Int, theta: Float64, where: String) raises:
    mcrisk_check_finite(theta, "theta", where)
    copula_check_theta(family, task, theta, where)
    raw.append(Float32(theta))


def mcrisk_copula_check_nobs(n: Int, where: String) raises:
    if n < 1 or n > 0xFFFFFFFF:
        raise Error("ValueError: " + where + ": nobs must be between 1 and 2**32 - 1")


@fieldwise_init
struct McCopulaRows(ImplicitlyCopyable, Movable):
    """The observation count of a density, distribution or fit call, and whether one (k_dim,) row was passed."""
    var n: Int
    var single: Bool


def mcrisk_copula_rows(shape: List[Int], d: Int, task: Int, where: String) raises -> McCopulaRows:
    var n = 0
    var single = False
    if len(shape) == 1 and shape[0] == d and task != 4:
        n = 1
        single = True
    elif len(shape) == 2 and shape[1] == d:
        n = shape[0]
    else:
        raise Error("ValueError: " + where + ": the observations must be (n, k_dim)")
    if task == 4 and n < 2:
        raise Error("ValueError: " + where + ": the fit needs at least 2 observations")
    return McCopulaRows(n, single)


@fieldwise_init
struct McCopulaOut(ImplicitlyCopyable, Movable):
    """The output array: `rows` x `cols` words (`cols` 0: one axis), float64 for a fit, else float32."""
    var rows: Int
    var cols: Int
    var f64: Bool


def mcrisk_copula_out(task: Int, elliptical: Bool, n: Int, d: Int) -> McCopulaOut:
    if task == 0:
        return McCopulaOut(n, d, False)
    elif task == 4:
        if elliptical:
            return McCopulaOut(d, d, True)
        return McCopulaOut(1, 0, True)
    return McCopulaOut(n, 0, False)


def mcrisk_copula_fit_result(elliptical: Bool, d: Int) -> Int:
    """MCRISK_FIT_THETA, MCRISK_FIT_CORR (a bivariate elliptical fit answers its one correlation) or
    MCRISK_FIT_MATRIX."""
    if not elliptical:
        return MCRISK_FIT_THETA
    if d == 2:
        return MCRISK_FIT_CORR
    return MCRISK_FIT_MATRIX
