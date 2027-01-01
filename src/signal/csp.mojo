# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMMON SPATIAL PATTERNS AND SOURCE POWER COMODULATION (lane new-csp, 2026-12-06): mne.decoding.CSP and
mne.decoding.SPoC (MNE 1.8), their names, defaults and arithmetic, over float32 words like the rest of the signal
family, written ONCE here and run by the host column (signal/host/csp_host.mojo `CspHost`) and every device
(signal/device/csp_device.mojo `CspDevice`) through the trait `CspColumn` and the generic drivers below.

THE FIT (MNE `CSP.fit`: `_compute_covariance_matrices`, `_decompose_covs`, `_order_components`), for X of N epochs
x C channels x T times and class codes 0 .. K-1 (the core encodes the labels; SPoC: a float target):
  covariances   every epoch's Gram G_e = X_e X_e' in ONE batched launch (one unit per (epoch, i, j), times
                ascending); 'concat' sums each class's Grams (epochs ascending) and divides by its sample count
                N_k T, 'epoch' takes each epoch's G_e / T. scikit-learn's estimators with assume_centered=True
                (MNE's `_regularized_covariance`): reg None / 'empirical' the empirical covariance; a float the
                shrunk covariance (1 - reg) S + reg mu I (mu = trace / d); 'ledoit_wolf' and 'oas' their lambda
                (covariance/body.mojo `lw_lambda` / `oas_lambda`, THE shrinkage arithmetic shared with the
                covariance family and the discriminant analysis unit); 'shrunk' the lambda of the logspace(-4, 0, 30)
                grid with the best mean held-out log-likelihood over CSP_SHRUNK_FOLDS contiguous folds (MNE's
                GridSearchCV over `_ShrunkCovariance`); 'epoch' averages the per-epoch estimates of each class.
                Every estimate is then multiplied by n / (n - 1) (n its sample count: MNE's "undo bias" in
                `_compute_covariance_auto`). norm_trace divides each class covariance by its trace.
  rank          rank None estimates the data rank in float64 words (a pivoted Cholesky of the float64 Gram
                against trace C eps32^2: "the data rank" below; SPoC estimates each epoch's, as MNE does);
                'full' / 'info' (no projectors) is the channel count; an int (or MNE's dict, its values summed)
                is taken as given. With r < C every estimate (the empirical one too) is computed in its own top-r
                eigenspace (MNE `_compute_covariance_auto`: B' G B, scikit-learn's estimator there with
                n_features r, B S B' back) and the decomposition runs in the top-r eigenspace of the classes' mean
                covariance (MNE `_smart_eigh`), giving r filters.
  decomposition two classes: the generalized symmetric eigenproblem C_0 v = lambda (C_0 + C_1) v (scipy's
                eigh(a, b)) through the EXISTING solvers: the Cholesky factor B = L L' (cholesky/: host
                cholesky/host/chol_oracle.mojo:347 `chol_host_factor_lower`, device cholesky/checks/potrf.mojo:1974
                `potrf_lower`), S = L^-1 A L^-T by two lower solves (chol_oracle.mojo:488 / trsm.mojo:770), the
                dense symmetric eigensolver on S (x_decomp/eigh_ops_host.mojo:58 `eigh_op_dense_host`,
                x_decomp/eigh_ops.mojo:207 `eigh_op_dense`: the round-robin Jacobi, ascending, sign-flipped) and v =
                L^-T y by the upper solve (chol_oracle.mojo:505 / trsm.mojo:882): v' B v = 1, scipy's normalization.
                When B's float32 Cholesky refuses (its smallest eigenvalue below float32's resolution of its words;
                two classes, reg None, no projection) the decomposition and the patterns run in float64 words
                from the float64 Grams (`csp_ged64_serial`, lane w50-core), as MNE's float64 fit completes it.
                More classes: MNE's approximate joint diagonalization (`_ajd_pham`, Pham 2001: eps 1e-6, 15 sweeps),
                each filter scaled to unit variance under the classes' weighted mean covariance
                (`_normalize_eigenvectors`). SPoC: eigh(Cz, C) the same way, Cz the target-weighted mean of the
                per-epoch covariances (target z-scored, population std).
  order         two classes 'mutual_info': |lambda - 0.5| descending; 'alternate': the largest, the smallest,
                the second largest, ...; more classes 'mutual_info': MNE's `_compute_mutual_info` (class
                probabilities from the sample weights: 'concat' weighs every class by the channel count, MNE's
                rule; 'epoch' by its epoch count), descending; SPoC |lambda| descending. The order is decided on
                the host from the r eigenvalues (or r scores) of the fit: a decision on the model's structure, the
                same download a door's plan makes.
  filters_      the ordered eigenvectors as rows (r x C); patterns_ = pinv(V) (r x C) as (V'' ' W V'')^-1 V'' ' W P
                (W the covariance V'' is normalized under, P the rank projector or I): the Gram is the identity up
                to rounding, so its Cholesky solve is well conditioned (numpy's pinv by SVD is the same matrix).
  mean_, std_   of the training epochs' mean band power of the first n_components filters (population std).
TRANSFORM: 'average_power' the mean over times of the squared filtered signals, log (log None or True) or
standardized by mean_ / std_ (log False); 'csp_space' the filtered signals (N x n_components x T, flattened).
INVERSE_TRANSFORM (MNE): features (N x n_components) times patterns_[:n_components]' -> N x C x n_components.

EVERY OPERATION IN ONE ORDER: every product and sum through the x_prep primitives (x_prep/prims.mojo: flushed, the
product rounded before the add), sums over times, channels, epochs and entries ascending. The same bodies on the
host column and every device: the same words in `identical`. `fast` runs the same kernels (nothing faster is
obvious: the cost is the Gram pass, one multiply-add a word per channel pair). Float32 words: MNE computes in
float64; the fixtures' tolerance says so.
"""
from std.memory import bitcast
from core.d64_words import dfrom_int, D64, D64_ZERO, dw, dv, dpow, dadd, dsub, dmul, ddiv, dgt, dfrom_f32
from checks.numerics import ftz, identical_mul64
from cholesky.trsm_cell import trsm_pivot, trsm_term
# lane w50-core: the float64 two-class decomposition (`csp_ged64_serial`)
from core.d64_words import D64_ONE, D64_HALF, dabs, dlt, dneg
from core.cast_in import f64_to_f32_bits
from cholesky.chol_cell import chol_factor_d64, chol_forward_d64, chol_backward_d64  # lane w886
from core.sym_jacobi64 import dsym_rotation
from core.tails_d64 import d_gammainc, d_gammaincinv  # Huber's two constants, once a fit
from core.host_parallel import host_parallelize
from model_selection.kfold_rows import kf_end, kf_start
from core.abi.abi_core import MemberMatrix
from core.member_families import MEMBER_FAMILY_XDECOMP
from core.member_notice_code_mcd_rose import MEMBER_NOTICE_MCD_ROSE  # a leaf
from core.member_notices import MEMBER_NOTICE_WORDS
from core.nested_covariance import NestedCovarianceFit, nested_covariances  # 'mcd'
from x_prep.common import FP
from x_prep.prims import add, sub, mul, div, sqrtf, logf
from signal.design_words import DW
# THE ONE SHRINKAGE BODY (covariance/body.mojo, lane new-finance as audited by audit-new-finance: merged into this
# branch; the signatures are the audited ones: lw_lambda(tr, mu, delta_, beta_, n, d), oas_lambda(mu, delta_, n, d),
# shrunk_value(c, diagonal, keep, shift))
from covariance.body import lw_lambda, oas_lambda, shrunk_value

# ---------------------------------------------------------------- the parameter words (MEMBER_OP_NEW)

comptime CSP_KIND_CSP = 0
comptime CSP_KIND_SPOC = 1
#: pyriemann.spatialfilters.Xdawn (audit-new-csp: Rivet et al. 2009's xDAWN; MNE's array form `_XdawnTransformer` is
#: private, pyriemann's is the public array estimator): `xdawn_fit_on`
comptime CSP_KIND_XDAWN = 2
comptime CSP_KINDS = 3

#: NEW words: [0] kind, [1] n_components, [2] reg code, [3] reg value, [4] log (-1 None, 0 False, 1 True),
#: [5] cov_est, [6] transform_into, [7] norm_trace, [8] rank (CSP_RANK_*, or the rank >= 1), [9] component_order
comptime CSP_PARAM_WORDS = 10
comptime CSP_W_KIND = 0
comptime CSP_W_NCOMP = 1
comptime CSP_W_REG = 2
comptime CSP_W_REG_VALUE = 3
comptime CSP_W_LOG = 4
comptime CSP_W_COV_EST = 5
comptime CSP_W_TRANSFORM = 6
comptime CSP_W_NORM_TRACE = 7
comptime CSP_W_RANK = 8
comptime CSP_W_ORDER = 9
#: CSP's optional eleventh word, restr_type: 0 'restricting' and 1 'whitening' (one answer: signal/csp_member.mojo _new),
#: 2 None: no restriction, the covariances decomposed in the whole channel space as SPoC's are
comptime CSP_W_RESTR = 10
comptime CSP_RESTR_NONE = 2

#: reg (MNE `_regularized_covariance`)
comptime CSP_REG_EMPIRICAL = 0   # None, 'empirical'
comptime CSP_REG_FIXED = 1       # a float in [0, 1]
comptime CSP_REG_LEDOIT_WOLF = 2
comptime CSP_REG_OAS = 3
comptime CSP_REG_SHRUNK = 4      # cross-validated shrinkage
comptime CSP_REGS = 5

comptime CSP_COV_CONCAT = 0
comptime CSP_COV_EPOCH = 1
comptime CSP_INTO_POWER = 0
comptime CSP_INTO_SPACE = 1
comptime CSP_ORDER_MI = 0
comptime CSP_ORDER_ALTERNATE = 1
comptime CSP_LOG_NONE = -1

#: rank words: None estimates it; 'full' / 'info' (no projectors in an array call) is the channel count
comptime CSP_RANK_ESTIMATE = -1
comptime CSP_RANK_FULL = -2

#: MNE `_ajd_pham(X, eps=1e-6, max_iter=15)`
comptime CSP_PHAM_EPS = 1e-6
comptime CSP_PHAM_SWEEPS = 15
#: 'shrunk': scikit-learn's GridSearchCV default folds (cv=None: KFold(5), contiguous, no shuffle) over MNE's
#: shrinkage grid np.logspace(-4, 0, 30) (mne/cov.py `_DEFAULT_METHOD_PARAMS`)
comptime CSP_SHRUNK_FOLDS = 5
comptime CSP_SHRUNK_GRID = 30
#: the log of 2 pi (scikit-learn's log_likelihood)
comptime CSP_LOG_2PI = Float32(1.8378770664093453)

#: EXPORT blocks (core/csp_member.mojo): MEMBER_BLOCK_SCALARS = [n_channels, rank, n_classes, n_components used]
comptime CSP_SCALARS = 4


# ---------------------------------------------------------------- the bodies (one per operation)


@always_inline
def csp_gram_cell(x: FP, e: Int, i: Int, j: Int, c: Int, t: Int) -> Float32:
    """G_e[i, j] = sum_s x[e, i, s] x[e, j, s], s ascending from +0 (G_e[j, i] is the same products in the same
    order: the Gram is symmetric word for word)."""
    var a = (e * c + i) * t
    var b = (e * c + j) * t
    var s = Float32(0)
    for k in range(t):  # the times, ascending
        s = add(s, mul(x.unsafe_load(a + k), x.unsafe_load(b + k)))
    return s


@always_inline
def csp_fourth_cell(x: FP, e: Int, s: Int, c: Int, t: Int) -> Float32:
    """Ledoit-Wolf's row term of sample s of epoch e: (sum_a x[e, a, s]^2)^2, channels ascending: covariance/body.mojo
    `cov_row_fourth` with a zero mean (z = x - 0 = x word for word), read with the epoch layout's channel stride t
    (the sample's channels are not contiguous here, which is the only reason this is not that call)."""
    var r2 = Float32(0)
    for a in range(c):  # the channels, ascending
        var z = x.unsafe_load((e * c + a) * t + s)
        r2 = add(r2, mul(z, z))
    return mul(r2, r2)


@always_inline
def csp_dot(a: FP, ai: Int, a_step: Int, b: FP, bi: Int, b_step: Int, k: Int) -> Float32:
    """sum_l a[ai + l a_step] b[bi + l b_step], l ascending from +0 (every small product of the fit)."""
    var s = Float32(0)
    for l in range(k):  # the inner index, ascending
        s = add(s, mul(a.unsafe_load(ai + l * a_step), b.unsafe_load(bi + l * b_step)))
    return s


@always_inline
def csp_trace(f: FP, m: Int, d: Int) -> Float32:
    """trace of the d x d matrix at m, the diagonal ascending."""
    var tr = Float32(0)
    for a in range(d):  # the diagonal, ascending
        tr = add(tr, f.unsafe_load(m + a * d + a))
    return tr


@always_inline
def csp_sumsq(f: FP, m: Int, d: Int) -> Float32:
    """delta_ = sum_ab C_ab^2: each column's sum of squares (rows ascending), the columns ascending."""
    var total = Float32(0)
    for b in range(d):  # the columns, ascending
        var col = Float32(0)
        for a in range(d):  # the rows, ascending
            var v = f.unsafe_load(m + a * d + b)
            col = add(col, mul(v, v))
        total = add(total, col)
    return total


@always_inline
def csp_shrink_info(f: FP, m: Int, d: Int, rank: Int, reg: Int, lam_given: Float32, beta_: Float32, n: Float32,
                    info: Int):
    """The shrinkage of the d x d empirical covariance at m, an estimate in its rank-r subspace (MNE
    `_compute_covariance_auto`: scikit-learn's estimator on the data projected onto the top-r eigenvectors; the
    d - r padding rows and columns are zero, so the trace and the sum of squares are the subspace's): mu = trace / r,
    the estimator's n_features r; info = [lambda, mu, 1 - lambda, lambda mu]. reg CSP_REG_FIXED / _SHRUNK: lambda
    given; _LEDOIT_WOLF: scikit-learn's ledoit_wolf_shrinkage (beta_ the sum of the samples' |x|^4, n the sample
    count); _OAS: scikit-learn's _oas; _EMPIRICAL: 0 (covariance/body.mojo, the one shrinkage arithmetic)."""
    var tr = csp_trace(f, m, d)
    var mu = div(tr, Float32(rank))
    var lam = Float32(0)
    if reg == CSP_REG_FIXED or reg == CSP_REG_SHRUNK:
        lam = lam_given
    elif reg == CSP_REG_LEDOIT_WOLF:
        lam = lw_lambda(tr, mu, csp_sumsq(f, m, d), beta_, n, rank)
    elif reg == CSP_REG_OAS:
        lam = oas_lambda(mu, csp_sumsq(f, m, d), n, rank)
    f.unsafe_store(info, lam)
    f.unsafe_store(info + 1, mu)
    f.unsafe_store(info + 2, sub(Float32(1), lam))
    f.unsafe_store(info + 3, mul(lam, mu))


@always_inline
def csp_shrunk_entry(c: Float32, a: Int, b: Int, keep: Float32, shift: Float32, off: Int) -> Float32:
    """One entry of the shrunk estimate: covariance/body.mojo `shrunk_value` ((1 - lambda) C + lambda mu I), the
    identity on the subspace's r dimensions only (indices off .. d - 1; the first off = d - r are the zero padding
    of an estimate whose rank is below the widest one's). AUDIT FIX (audit-new-csp): was (1 - lambda) C + lambda mu Pi
    on the FULL C (a projector beside the untruncated estimate): MNE truncates every estimate to its rank-r subspace
    first (`cov = eigvec.T @ est.covariance_ @ eigvec`), for every reg including the empirical one."""
    return shrunk_value(c, a == b and a >= off, keep, shift)


@always_inline
def csp_kfold_bounds(n: Int, folds: Int, fold: Int) -> Tuple[Int, Int]:
    """Fold `fold`'s test samples [lo, hi) (model_selection/kfold_rows.mojo)."""
    return (kf_start(n, folds, fold), kf_end(n, folds, fold))


def csp_shrunk_grid(g: Int) -> Float32:
    """np.logspace(-4, 0, 30)[g] = 10^(-4 + g (4 / 29)) (numpy's linspace: start + i step), the power in float64
    WORDS (core/d64_words.mojo `dpow`: the same bits on every host CPU, unlike the platform's libm), rounded to
    float32 once. The driver puts the 30 words into the arena; every column reads the same words."""
    # w95-census-c (2026-12-14): the product pinned, numpy's two roundings (census site csp_fit_on 1/0, every library)
    var y = -4.0 + identical_mul64(Float64(g), 4.0 / Float64(CSP_SHRUNK_GRID - 1))
    return Float32(dv(dpow(dw(10.0), dw(y))))


@always_inline
def csp_cv_best(f: FP, e: Int, dt: Int, d: Int, folds: Int, grid: Int, u: Int, rk: Int) -> Float32:
    """reg='shrunk' for estimate u: the lambda of the grid (30 words at `grid`, ascending) whose mean held-out
    score over the folds is the largest, the first one on ties (GridSearchCV: argmax of the mean test scores).
    Fold f of u reads its train eigenvalues at e + (u folds + f) d and its dt at dt + (u folds + f) d; the estimate's
    rank r_u is the word at rk + u (its top r_u eigenvalues are the subspace's; the d - r_u below are the padding's
    zeros)."""
    var off = d - Int(f.unsafe_load(rk + u))
    var best = Float32(0)
    var best_score = Float32(0)
    for gi in range(CSP_SHRUNK_GRID):  # the grid, ascending
        var lam = f.unsafe_load(grid + gi)
        var total = Float32(0)
        for fo in range(folds):  # the folds, ascending
            var at = (u * folds + fo) * d
            total = add(total, csp_cv_score(f, e + at, dt + at, d, lam, off))
        var mean = div(total, Float32(folds))
        if gi == 0 or mean > best_score:
            best = lam
            best_score = mean
    return best


@always_inline
def csp_cv_score(f: FP, e: Int, dt: Int, d: Int, lam: Float32, off: Int) -> Float32:
    """scikit-learn's EmpiricalCovariance.score of a held-out fold under the shrunk train covariance (assume_centered),
    in the train covariance's eigenbasis: with e_i its eigenvalues (at e; the subspace's r = d - off, i >= off),
    dt_i = u_i' S_test u_i (at dt), mu = mean e_i, s_i = (1 - lam) e_i + lam mu:
        log_likelihood = ( - sum_i dt_i / s_i - sum_i log s_i - r log(2 pi) ) / 2
    (fast_logdet(precision) = - sum log s_i; -inf when an s_i is not positive). Indices ascending."""
    var r = d - off
    var tr = Float32(0)
    for i in range(off, d):  # the eigenvalues, ascending
        tr = add(tr, f.unsafe_load(e + i))
    var mu = div(tr, Float32(r))
    var keep = sub(Float32(1), lam)
    var shift = mul(lam, mu)
    var term = Float32(0)
    var logdet = Float32(0)
    var bad = False
    for i in range(off, d):  # the eigenvalues, ascending
        var s = add(mul(keep, f.unsafe_load(e + i)), shift)
        if not (s > Float32(0)):
            bad = True
        else:
            term = add(term, div(f.unsafe_load(dt + i), s))
            logdet = add(logdet, logf(s))
    if bad:
        return Float32(-3.4028234663852886e38)
    return mul(Float32(0.5), sub(sub(Float32(0), add(term, logdet)), mul(Float32(r), CSP_LOG_2PI)))


@always_inline
def csp_pham_pair(f: FP, covs: Int, kk: Int, n: Int, ii: Int, jj: Int, coef: Int):
    """MNE `_ajd_pham`'s pair (ii, jj) over the kk n x n matrices at covs (real arithmetic: the imaginary parts of
    MNE's complex steps are zero for real input): g12 = mean_k C_k[ii, jj] / C_k[ii, ii], g21 = mean_k
    C_k[ii, jj] / C_k[jj, jj], omega21 = mean_k C_k[ii, ii] / C_k[jj, jj], omega12 = mean_k C_k[jj, jj] / C_k[ii, ii],
    omega = sqrt(omega12 omega21), tmp = sqrt(omega21 / omega12), tmp1 = (tmp g12 + g21) / (omega + 1),
    tmp2 = (tmp g12 - g21) / max(omega - 1, 1e-9), h12 = tmp1 + tmp2, h21 = (tmp1 - tmp2) / tmp, the decrease
    kk (g12 h12 + g21 h21) / 2, den = 1 + sqrt(1 - h12 h21) (real part: 1 when negative). coef = [-h12 / den,
    -h21 / den, decrease]."""
    var nn = n * n
    var s12 = Float32(0)
    var s21 = Float32(0)
    var w21 = Float32(0)
    var w12 = Float32(0)
    for k in range(kk):  # the matrices, ascending
        var m = covs + k * nn
        var c1 = f.unsafe_load(m + ii * n + ii)
        var c2 = f.unsafe_load(m + jj * n + jj)
        # MNE reads A[ii, Ij] = C_k[jj, ii] (A = concatenate(X).T); after a rotation the two triangles differ by
        # rounding, so the word is MNE's own (AUDIT FIX, audit-new-csp: was C_k[ii, jj])
        var a = f.unsafe_load(m + jj * n + ii)
        s12 = add(s12, div(a, c1))
        s21 = add(s21, div(a, c2))
        w21 = add(w21, div(c1, c2))
        w12 = add(w12, div(c2, c1))
    var fk = Float32(kk)
    var g12 = div(s12, fk)
    var g21 = div(s21, fk)
    var omega21 = div(w21, fk)
    var omega12 = div(w12, fk)
    var omega = sqrtf(mul(omega12, omega21))
    var tmp = sqrtf(div(omega21, omega12))
    var tmp1 = div(add(mul(tmp, g12), g21), add(omega, Float32(1)))
    var lo = sub(omega, Float32(1))
    if lo < Float32(1e-9):
        lo = Float32(1e-9)
    var tmp2 = div(sub(mul(tmp, g12), g21), lo)
    var h12 = add(tmp1, tmp2)
    var h21 = div(sub(tmp1, tmp2), tmp)
    var decrease = div(mul(fk, add(mul(g12, h12), mul(g21, h21))), Float32(2))
    var disc = sub(Float32(1), mul(h12, h21))
    var den = Float32(1)
    if disc >= Float32(0):
        den = add(Float32(1), sqrtf(disc))
    f.unsafe_store(coef, sub(Float32(0), div(h12, den)))
    f.unsafe_store(coef + 1, sub(Float32(0), div(h21, den)))
    f.unsafe_store(coef + 2, decrease)


@always_inline
def csp_pham_col(f: FP, covs: Int, n: Int, ii: Int, jj: Int, coef: Int, unit: Int):
    """Unit (k, s) of the column step (MNE's update of A's rows ii, jj: the columns ii, jj of C_k):
    C[s, ii] <- C[s, ii] + t12 C[s, jj], C[s, jj] <- t21 C[s, ii] + C[s, jj] (t the coefficients)."""
    var k = unit // n
    var s = unit - k * n
    var m = covs + k * n * n + s * n
    var ci = f.unsafe_load(m + ii)
    var cj = f.unsafe_load(m + jj)
    f.unsafe_store(m + ii, add(ci, mul(f.unsafe_load(coef), cj)))
    f.unsafe_store(m + jj, add(mul(f.unsafe_load(coef + 1), ci), cj))


@always_inline
def csp_pham_row(f: FP, covs: Int, n: Int, ii: Int, jj: Int, coef: Int, unit: Int):
    """Unit (k, s) of the row step (after the column step: MNE's update of A's columns): the rows ii, jj of C_k."""
    var k = unit // n
    var s = unit - k * n
    var m = covs + k * n * n
    var ci = f.unsafe_load(m + ii * n + s)
    var cj = f.unsafe_load(m + jj * n + s)
    f.unsafe_store(m + ii * n + s, add(ci, mul(f.unsafe_load(coef), cj)))
    f.unsafe_store(m + jj * n + s, add(mul(f.unsafe_load(coef + 1), ci), cj))


@always_inline
def csp_pham_v(f: FP, v: Int, n: Int, ii: Int, jj: Int, coef: Int, s: Int):
    """Column s of the diagonalizer's rows ii, jj: V[[ii, jj], :] = tau V[[ii, jj], :]."""
    var vi = f.unsafe_load(v + ii * n + s)
    var vj = f.unsafe_load(v + jj * n + s)
    f.unsafe_store(v + ii * n + s, add(vi, mul(f.unsafe_load(coef), vj)))
    f.unsafe_store(v + jj * n + s, add(mul(f.unsafe_load(coef + 1), vi), vj))


@always_inline
def csp_mutual_info(f: FP, tmp: Int, probs: Int, kk: Int, r: Int, j: Int) -> Float32:
    """MNE `_compute_mutual_info` of filter j: with t_k = v_j' C_k v_j (at tmp + k r + j) and p_k the class
    probabilities, aa = sum_k p_k log(sqrt(t_k)), bb = sum_k p_k (t_k^2 - 1), mi = -(aa + (3 / 16) bb^2)."""
    var aa = Float32(0)
    var bb = Float32(0)
    for k in range(kk):  # the classes, ascending
        var t = f.unsafe_load(tmp + k * r + j)
        var p = f.unsafe_load(probs + k)
        aa = add(aa, mul(p, logf(sqrtf(t))))
        bb = add(bb, mul(p, sub(mul(t, t), Float32(1))))
    return sub(Float32(0), add(aa, mul(div(Float32(3), Float32(16)), mul(bb, bb))))


@always_inline
def csp_power_cell(x: FP, filt: Int, f: FP, e: Int, j: Int, c: Int, t: Int) -> Float32:
    """Mean band power of filter j on epoch e: (1 / T) sum_s (sum_a F[j, a] x[e, a, s])^2, channels then times
    ascending (MNE: np.dot(filters, epoch), then (X ** 2).mean(axis=2))."""
    var acc = Float32(0)
    for s in range(t):  # the times, ascending
        var y = Float32(0)
        for a in range(c):  # the channels, ascending
            y = add(y, mul(f.unsafe_load(filt + j * c + a), x.unsafe_load((e * c + a) * t + s)))
        acc = add(acc, mul(y, y))
    return div(acc, Float32(t))


@always_inline
def csp_project_cell(x: FP, filt: Int, f: FP, e: Int, j: Int, s: Int, c: Int, t: Int) -> Float32:
    """The filtered signal of filter j on epoch e at time s (transform_into='csp_space')."""
    var y = Float32(0)
    for a in range(c):  # the channels, ascending
        y = add(y, mul(f.unsafe_load(filt + j * c + a), x.unsafe_load((e * c + a) * t + s)))
    return y


@always_inline
def csp_col_mean_std(f: FP, src: Int, rows: Int, cols: Int, j: Int, mean_at: Int, std_at: Int):
    """numpy mean and std (ddof 0, two passes) of column j of the rows x cols matrix at src, rows ascending."""
    var s = Float32(0)
    for i in range(rows):  # the rows, ascending
        s = add(s, f.unsafe_load(src + i * cols + j))
    var m = div(s, Float32(rows))
    var v = Float32(0)
    for i in range(rows):  # the rows, ascending
        var z = sub(f.unsafe_load(src + i * cols + j), m)
        v = add(v, mul(z, z))
    f.unsafe_store(mean_at + j, m)
    f.unsafe_store(std_at + j, sqrtf(div(v, Float32(rows))))


@always_inline
def csp_feature(v: Float32, log: Bool, m: Float32, sd: Float32) -> Float32:
    """A transform feature: log(power), or (power - mean_) / std_."""
    if log:
        return logf(v)
    return div(sub(v, m), sd)


# ---------------------------------------------------------------- the unit bodies of the generic operations
# (one per operation: the host column's tasks and the device kernels call these same functions)

comptime CspCodes = MutPointer[Int32, MutAnyOrigin]


@always_inline
def csp_pham_decr(decr: Float32, term: Float32) -> Float32:
    """The sweep's decrease, the pairs in MNE's order."""
    return add(decr, term)


@always_inline
def csp_range_cell(x: FP, f: FP, codes: CspCodes, w: Int, folds: Int, c: Int, t: Int, by_class: Bool, counts: Int
                   ) -> Float32:
    """Word w = ((u folds + fo) c + i) c + j of the held-out Grams: sum over the samples of fold fo's test range
    of estimate u (a class: its epochs ascending, T samples each, numbered after the class's earlier epochs; an
    epoch: its T samples) of x_i x_j, samples ascending. A class's unit scans the codes once (a compare an epoch)
    and reads only its own samples in range."""
    var cc = c * c
    var uf = w // cc
    var ij = w - uf * cc
    var i = ij // c
    var j = ij - i * c
    var u = uf // folds
    var fo = uf - u * folds
    var s = Float32(0)
    if not by_class:
        var b = csp_kfold_bounds(t, folds, fo)
        for k in range(b[0], b[1]):  # the fold's samples, ascending
            s = add(s, mul(x.unsafe_load((u * c + i) * t + k), x.unsafe_load((u * c + j) * t + k)))
        return s
    var nu = Int(f.unsafe_load(counts + u)) * t
    var b = csp_kfold_bounds(nu, folds, fo)
    var seen = 0
    var e = 0
    while seen < b[1]:  # the class's epochs, ascending, until the range ends
        if Int(codes.unsafe_load(e)) == u:
            var lo = max(b[0] - seen, 0)
            var hi = min(b[1] - seen, t)
            for k in range(lo, hi):  # this epoch's samples in range, ascending
                s = add(s, mul(x.unsafe_load((e * c + i) * t + k), x.unsafe_load((e * c + j) * t + k)))
            seen += t
        e += 1
    return s


@always_inline
def csp_fold_cell(f: FP, codes: CspCodes, w: Int, src: Int, per: Int, count: Int, by_code: Bool, weights: Int,
                  div_at: Int, div_mul: Float32) -> Float32:
    """Word w = g per + q of `fold`: (sum_{u < count, group(u) = g} weight_u src[u per + q]) / (div[g] div_mul),
    u ascending (no division when the divisor is one)."""
    var g = w // per
    var q = w - g * per
    var s = Float32(0)
    for u in range(count):  # the units, ascending
        if by_code and Int(codes.unsafe_load(u)) != g:
            continue
        var v = f.unsafe_load(src + u * per + q)
        if weights >= 0:
            v = mul(f.unsafe_load(weights + u), v)
        s = add(s, v)
    var d = div_mul
    if div_at >= 0:
        d = mul(f.unsafe_load(div_at + g), div_mul)
    if d != Float32(1):
        s = div(s, d)
    return s


@always_inline
def csp_matmul_cell(f: FP, w: Int, m: Int, n: Int, k: Int, a: Int, a_bs: Int, a_rs: Int, a_cs: Int, b: Int, b_bs: Int,
                    b_rs: Int, b_cs: Int, dst: Int, d_bs: Int):
    """Word w = (bt m + i) n + j of `matmul` (`csp_dot`), written at dst + bt d_bs + i n + j."""
    var bt = w // (m * n)
    var ij = w - bt * m * n
    var i = ij // n
    var j = ij - i * n
    f.unsafe_store(dst + bt * d_bs + ij, csp_dot(f, a + bt * a_bs + i * a_rs, a_cs, f, b + bt * b_bs + j * b_cs, b_rs,
                                                 k))


@always_inline
def csp_combine_cell(f: FP, w: Int, a: Int, alpha: Float32, b: Int, beta: Float32) -> Float32:
    """alpha A[w] + beta B[w] (b < 0: alpha A[w])."""
    var v = mul(alpha, f.unsafe_load(a + w))
    if b >= 0:
        v = add(v, mul(beta, f.unsafe_load(b + w)))
    return v


@always_inline
def csp_least_cell(f: FP, w: Int, a: Int, low: Float32) -> Float32:
    """Word w of `at_least`: A[w], or `low` where it is below; a NaN stays."""
    var v = f.unsafe_load(a + w)
    return low if v < low else v


@always_inline
def csp_copy_cell(f: FP, w: Int, rows: Int, cols: Int, src: Int, s_bs: Int, s_rs: Int, s_cs: Int) -> Float32:
    """Word w = (bt rows + i) cols + j of `copy2d`: src[bt s_bs + i s_rs + j s_cs]."""
    var bt = w // (rows * cols)
    var ij = w - bt * rows * cols
    var i = ij // cols
    return f.unsafe_load(src + bt * s_bs + i * s_rs + (ij - i * cols) * s_cs)


@always_inline
def csp_scale_cell(f: FP, w: Int, per: Int, src: Int, div_at: Int, period: Int, div_mul: Float32) -> Float32:
    """Word w of `scale_rows`."""
    var u = w // per
    var d = div_mul
    if div_at >= 0:
        var at = u % period if period > 0 else u
        d = mul(f.unsafe_load(div_at + at), div_mul)
    return div(f.unsafe_load(src + w), d)


@always_inline
def csp_shrink_apply_cell(f: FP, w: Int, d: Int, m: Int, rk: Int, info: Int):
    """Word w = (u d + a) d + b of the shrunk estimates (`csp_shrunk_entry` with estimate u's info words and its
    rank word at rk + u)."""
    var dd = d * d
    var u = w // dd
    var e = w - u * dd
    var a = e // d
    var at = info + 4 * u
    f.unsafe_store(m + w, csp_shrunk_entry(f.unsafe_load(m + w), a, e - a * d, f.unsafe_load(at + 2),
                                           f.unsafe_load(at + 3), d - Int(f.unsafe_load(rk + u))))


@always_inline
def csp_basis_cell(f: FP, w: Int, c: Int, d: Int, v: Int, rk: Int) -> Float32:
    """Word w = (u c + a) d + q of the estimates' subspace bases B_u (c x d): the top r_u eigenvectors of estimate u
    (its eigenvectors ascending at v + u c c, column l in column l) in the last r_u columns, zero columns first
    (MNE `_smart_eigh`'s eigvec[mask], projected through `np.dot(data, eigvec.T)`)."""
    var cd = c * d
    var u = w // cd
    var aq = w - u * cd
    var a = aq // d
    var q = aq - a * d
    if q < d - Int(f.unsafe_load(rk + u)):
        return Float32(0)
    return f.unsafe_load(v + u * c * c + a * c + (c - d + q))


@always_inline
def csp_basis_project_cell(x: FP, codes: CspCodes, f: FP, w: Int, c: Int, t: Int, d: Int, bas: Int, by_code: Bool
                           ) -> Float32:
    """Word w = (e d + q) t + s of the data in its estimate's subspace: y = B_u' x_{e, :, s}, channels ascending
    (u the epoch's class code, or the epoch itself). The estimators of MNE `_compute_covariance_auto` run on
    these samples (Ledoit-Wolf's |y|^4, the 'shrunk' folds)."""
    var dt = d * t
    var e = w // dt
    var qs = w - e * dt
    var q = qs // t
    var s = qs - q * t
    var u = Int(codes.unsafe_load(e)) if by_code else e
    var base = bas + u * c * d
    var y = Float32(0)
    for a in range(c):  # the channels, ascending
        y = add(y, mul(f.unsafe_load(base + a * d + q), x.unsafe_load((e * c + a) * t + s)))
    return y


@always_inline
def csp_class_mean_cell(x: FP, codes: CspCodes, f: FP, w: Int, n: Int, c: Int, t: Int, counts: Int) -> Float32:
    """Word w = (k c + a) t + s of the class means: sum over class k's epochs (ascending) of x[e, a, s], divided by
    the class's epoch count (np.mean(X[y == k], axis=0): the sum then the division)."""
    var ct = c * t
    var k = w // ct
    var r = w - k * ct
    var s = Float32(0)
    for e in range(n):  # the epochs, ascending
        if Int(codes.unsafe_load(e)) == k:
            s = add(s, x.unsafe_load(e * ct + r))
    return div(s, f.unsafe_load(counts + k))


# ---------------------------------------------------------------- the data rank (float64 words)

#: rank None: the data's rank is the number of pivots of the float64 Gram G = sum_s x_s x_s' (every sample's float32
#: words widened, the products exact in binary64) whose remaining diagonal exceeds trace(G) C eps32^2. Why that
#: bound: the data are float32 words, so a linear dependency between channels (average reference, a removed ICA
#: component) holds only to the rounding of each word, |delta_a| <= eps32 / 2 |x_a|; the energy that rounding puts
#: in a null direction is at most (eps32 / 2)^2 ||X||_F^2 = (eps32 / 2)^2 trace(G), and a pivoted Cholesky's
#: largest remaining diagonal is within a factor C of its Schur complement's largest eigenvalue. A genuine direction
#: of the data has an eigenvalue far above it (the bound is 1e-14 C of the trace). MNE 1.13.2's tolerance is
#: C eps64 s_max on the singular values of the (channel-scaled) data (mne/rank.py:100-113, `tol="auto"`: no factor 2,
#: the count of singular values min(C, N T) = C; the fixture log prints "2.2e-16 eps * 6 dim * s_max"). It has no
#: float32 counterpart: on float32 words it counts the rounding as rank (an average reference of float32 words is
#: rank C to MNE, rank C - 1 here). Mojolearn reads float32 words only, so this bound answers what MNE answers on
#: the float64 data the words were rounded from, the data an MNE user holds (csp-fix, 2026-12-06: the tolerance was
#: quoted as "2 eps64 max(C, N T) s_max"). Scale-relative (trace), float64 words on every column (core/d64_words.mojo: soft binary64 in an Apple
#: kernel), the same pivots everywhere. (AUDIT FIX, audit-new-csp: was the float32 eigenvalues of the float32
#: covariance against e_max C eps32, which cannot tell an EEG eigenvalue 1e-6 of the largest from rounding.)
comptime CSP_RANK64_TOL = Float64(1.1920928955078125e-07) * Float64(1.1920928955078125e-07)
comptime CSP_RANK64_TOL_BITS = bitcast[DType.uint64](CSP_RANK64_TOL)


@always_inline
def csp_gram64_cell(x: FP, e: Int, i: Int, j: Int, c: Int, t: Int) -> D64:
    """G_e[i, j] in float64 words: sum_s x[e, i, s] x[e, j, s] (each product exact), s ascending from +0."""
    var a = (e * c + i) * t
    var b = (e * c + j) * t
    var s = D64_ZERO
    for k in range(t):  # the times, ascending
        s = dadd(s, dmul(dfrom_f32(x.unsafe_load(a + k)), dfrom_f32(x.unsafe_load(b + k))))
    return s


@always_inline
def csp_fold64_cell(g: DW, w: Int, n: Int, cc: Int) -> D64:
    """Word w of the epochs' float64 Grams summed, epochs ascending."""
    var s = D64_ZERO
    for e in range(n):  # the epochs, ascending
        s = dadd(s, g.unsafe_load(e * cc + w))
    return s


@always_inline
def csp_piv_tol(a: DW, c: Int) -> D64:
    """The pivots' bound for the c x c Gram at a: trace C eps32^2 (module note)."""
    var tr = D64_ZERO
    for i in range(c):  # the diagonal, ascending
        tr = dadd(tr, a.unsafe_load(i * c + i))
    # One spelling on every column (8ac5cdbb6f had kept a host / CUDA `Float64(c) * tol` beside the Apple words):
    # c x tol is one correctly rounded product either way, so the words are the same; once per factorization.
    return dmul(tr, dmul(dfrom_int(c), CSP_RANK64_TOL_BITS))


@always_inline
def csp_piv_pick(a: DW, used: CspCodes, c: Int) -> Int:
    """The next pivot: the unused index with the largest remaining diagonal (the first of ties, indices ascending)."""
    var best = -1
    for i in range(c):  # the indices, ascending
        if Int(used.unsafe_load(i)) != 0:
            continue
        if best < 0 or dgt(a.unsafe_load(i * c + i), a.unsafe_load(best * c + best)):
            best = i
    return best


@always_inline
def csp_piv_update(a: DW, used: CspCodes, c: Int, p: Int, w: Int):
    """Word w = i c + j of the Schur complement after pivot p (both indices unused): A_ij - A_ip A_pj / A_pp."""
    var i = w // c
    var j = w - i * c
    if Int(used.unsafe_load(i)) != 0 or Int(used.unsafe_load(j)) != 0:
        return
    var upd = ddiv(dmul(a.unsafe_load(i * c + p), a.unsafe_load(p * c + j)), a.unsafe_load(p * c + p))
    a.unsafe_store(w, dsub(a.unsafe_load(w), upd))


def csp_rank64_serial(a: DW, used: CspCodes, c: Int) -> Int:
    """The pivoted Cholesky count of one c x c float64 Gram at a (consumed; `used` c zeroed int32 words). SERIAL BY
    NATURE: each pivot reads the last update; the host runs one such unit per task (the units across the cores), the
    device one block per unit whose threads share each step's updates (the same words: `csp_piv_update`)."""
    var tol = csp_piv_tol(a, c)
    for k in range(c):  # serial by nature: the pivots
        var p = csp_piv_pick(a, used, c)
        if p < 0 or not dgt(a.unsafe_load(p * c + p), tol):
            return k
        used.unsafe_store(p, Int32(1))
        for w in range(c * c):  # the trailing words
            csp_piv_update(a, used, c, p, w)
    return c


# ---------------------------------------------------------------- THE FLOAT64 TWO-CLASS DECOMPOSITION (lane w50-core)
# (module note "decomposition"; w49-native's open doubt: CSP on data whose B = C_0 + C_1 has a smallest eigenvalue
# below float32's resolution of its words, ~1e-8 of the largest in the rank64 case, refused "The leading minor ... of B
# is not positive definite" where MNE, in float64, returns filters.) Taken ONLY when the float32 Cholesky of B refuses
# (the same float32 words, so the same decision, on every column), for two classes, reg None / 'empirical' and no rank
# projection: from the float64 Grams (`csp_gram64_cell`, each product exact) the two class covariances, B, its
# Cholesky, S = L^-1 A L^-T, the cyclic Jacobi eigenvectors of S (ascending, `host_sign_flip`'s sign: the largest
# |entry| of a column, the first of ties, positive), V = L^-T Y (scipy's v' B v = 1) and the patterns
# (V' B V)^-1 V' B, all in the float64 words of core/d64_words.mojo (the same word on every column), each output rounded
# once to float32 (IEEE round-to-nearest-even). SERIAL BY NATURE over a c x c problem (each factorization step and
# each rotation reads the last); the epochs' Grams before it are one parallel launch. Once per such fit.

#: the D64 workspace of `csp_ged64_serial`: six c x c blocks (A, B, L, S, V, T) and c eigenvalues
comptime CSP_GED64_BLOCKS = 6
#: the cyclic Jacobi's sweep cap (each sweep rotates every off-diagonal pair once)
comptime CSP_GED64_SWEEPS = 60
#: `csp_ged64_serial`'s answer when the Jacobi did not converge, and when V' B V could not be factored
comptime CSP_GED64_NO_EIG = -1
comptime CSP_GED64_NO_GRAM = -2
#: eps64^2 = 2^-104 as its float64 word (a bit pattern: the Apple GPU has no float64 literal), the Jacobi's bound
comptime CSP_GED64_EPS_SQ = UInt64(0x3970000000000000)


def csp_ged64_words(c: Int) -> Int:
    """The D64 workspace words `csp_ged64_serial` takes for c channels."""
    return CSP_GED64_BLOCKS * c * c + c


@always_inline
def _g64(w: DW, at: Int) -> D64:
    return w.unsafe_load(at)


@always_inline
def _lower_solve64(w: DW, l: Int, src: Int, s_rs: Int, s_cs: Int, dst: Int, c: Int):
    """dst (c x c) = L^-1 B, B read at src with row / column strides (a transpose is a stride): forward substitution
    per column (cholesky/chol_cell.mojo `chol_forward_d64`)."""
    for col in range(c):  # the right-hand sides
        chol_forward_d64(w, l, c, w, src + col * s_cs, s_rs, dst + col, c)


@always_inline
def _upper_solve64(w: DW, l: Int, b: Int, c: Int):
    """b (c x c, in place) = L^-T b: backward substitution per column (cholesky/chol_cell.mojo `chol_backward_d64`)."""
    for col in range(c):  # the right-hand sides
        chol_backward_d64(w, l, c, w, b + col, c, b + col, c)


@always_inline
def _jacobi64(w: DW, s: Int, v: Int, c: Int) -> Bool:
    """The cyclic-by-row Jacobi eigenvectors of the symmetric c x c D64 matrix at s (DESTROYED: its diagonal ends as
    the eigenvalues) into v (eigenvector i in column i, starting at I). Rotations: theta = (s_qq - s_pp) / (2 s_pq),
    t = sign(theta) / (|theta| + sqrt(theta^2 + 1)), c = 1 / sqrt(t^2 + 1), s = t c (Golub and Van Loan 8.5).
    False when CSP_GED64_SWEEPS sweeps leave an off-diagonal word above eps64^2 times the diagonal's squares."""
    for i in range(c):  # V = I
        for j in range(c):  # the row
            w.unsafe_store(v + i * c + j, D64_ONE if i == j else D64_ZERO)
    var tiny = CSP_GED64_EPS_SQ
    for _ in range(CSP_GED64_SWEEPS):  # serial by nature: the sweeps
        var off = False
        for p in range(c - 1):  # the pairs, by row
            for q in range(p + 1, c):  # the pairs, by column
                var apq = _g64(w, s + p * c + q)
                var app = _g64(w, s + p * c + p)
                var aqq = _g64(w, s + q * c + q)
                if not dgt(dmul(apq, apq), dmul(tiny, dabs(dmul(app, aqq)))):
                    continue
                off = True
                var turn = dsym_rotation(app, aqq, apq)
                var cs = turn[0]
                var sn = turn[1]
                for k in range(c):  # the columns p and q of S rotated
                    var skp = _g64(w, s + k * c + p)
                    var skq = _g64(w, s + k * c + q)
                    w.unsafe_store(s + k * c + p, dsub(dmul(cs, skp), dmul(sn, skq)))
                    w.unsafe_store(s + k * c + q, dadd(dmul(sn, skp), dmul(cs, skq)))
                for k in range(c):  # then the rows p and q
                    var spk = _g64(w, s + p * c + k)
                    var sqk = _g64(w, s + q * c + k)
                    w.unsafe_store(s + p * c + k, dsub(dmul(cs, spk), dmul(sn, sqk)))
                    w.unsafe_store(s + q * c + k, dadd(dmul(sn, spk), dmul(cs, sqk)))
                for k in range(c):  # V's columns p and q
                    var vkp = _g64(w, v + k * c + p)
                    var vkq = _g64(w, v + k * c + q)
                    w.unsafe_store(v + k * c + p, dsub(dmul(cs, vkp), dmul(sn, vkq)))
                    w.unsafe_store(v + k * c + q, dadd(dmul(sn, vkp), dmul(cs, vkq)))
        if not off:
            return True
    return False


def csp_ged64_serial(g: DW, codes: CspCodes, w: DW, f: FP, n: Int, c: Int, t: Int, epoch_mode: Bool,
                     norm_trace: Bool, ew: Int, vpp: Int, pat: Int) -> Int:
    """THE FLOAT64 TWO-CLASS DECOMPOSITION (section note) from the epochs' float64 Grams at g (n x c x c): the class
    covariances as the float32 fit forms them ('concat': each class's Grams summed, epochs ascending, / (N_k T), times
    N_k T / (N_k T - 1); 'epoch': each epoch's G_e / T times T / (T - 1), averaged over its class; norm_trace: each
    divided by its trace), A = C_0, B = C_0 + C_1, then the decomposition and the patterns in the workspace w
    (`csp_ged64_words(c)` D64 words). Writes, rounded once to float32, the ascending eigenvalues at f[ew] (c), the
    filters as columns at f[vpp] (c x c) and the patterns, unordered, at f[pat] (c x c). Answers 0, the order of B's
    first pivot that is not > 0, CSP_GED64_NO_EIG or CSP_GED64_NO_GRAM. Never raises (a kernel body)."""
    var cc = c * c
    var a = 0
    var b = cc
    var l = 2 * cc
    var s = 3 * cc
    var v = 4 * cc
    var tm = 5 * cc
    var ev = 6 * cc
    for k in range(2):  # the two classes
        var dst = a if k == 0 else tm
        var nk = 0
        for e in range(n):  # the class's epochs
            if Int(codes.unsafe_load(e)) == k:
                nk += 1
        var ns = dfrom_int(nk * t)
        var tt = dfrom_int(t)
        for q in range(cc):  # the class covariance's words
            var acc = D64_ZERO
            for e in range(n):  # the epochs, ascending
                if Int(codes.unsafe_load(e)) != k:
                    continue
                var ge = _g64(g, e * cc + q)
                if epoch_mode:
                    ge = dmul(ddiv(ge, tt), ddiv(tt, dfrom_int(t - 1)))
                acc = dadd(acc, ge)
            if epoch_mode:
                acc = ddiv(acc, dfrom_int(nk))
            else:
                acc = dmul(ddiv(acc, ns), ddiv(ns, dfrom_int(nk * t - 1)))
            w.unsafe_store(dst + q, acc)
        if norm_trace:
            var tr = D64_ZERO
            for i in range(c):  # the diagonal, ascending
                tr = dadd(tr, _g64(w, dst + i * c + i))
            for q in range(cc):  # the words
                w.unsafe_store(dst + q, ddiv(_g64(w, dst + q), tr))
    for q in range(cc):  # B = C_0 + C_1
        w.unsafe_store(b + q, dadd(_g64(w, a + q), _g64(w, tm + q)))
    var info = chol_factor_d64(w, b, l, c)
    if info != 0:
        return info
    # S = L^-1 A L^-T: X = L^-1 A into T, S = L^-1 X' (A symmetric), then symmetrized
    _lower_solve64(w, l, a, c, 1, tm, c)
    _lower_solve64(w, l, tm, 1, c, s, c)
    for i in range(c):  # the upper triangle
        for j in range(i + 1, c):  # with its mirror
            var m = dmul(D64_HALF, dadd(_g64(w, s + i * c + j), _g64(w, s + j * c + i)))
            w.unsafe_store(s + i * c + j, m)
            w.unsafe_store(s + j * c + i, m)
    if not _jacobi64(w, s, v, c):
        return CSP_GED64_NO_EIG
    # ascending eigenvalues (the first index of equal values first), V's columns with them
    for i in range(c):  # the diagonal
        w.unsafe_store(ev + i, _g64(w, s + i * c + i))
    for i in range(c):  # selection: position i
        var best = i
        for j in range(i + 1, c):  # the rest
            if dlt(_g64(w, ev + j), _g64(w, ev + best)):
                best = j
        if best != i:
            var e0 = _g64(w, ev + i)
            w.unsafe_store(ev + i, _g64(w, ev + best))
            w.unsafe_store(ev + best, e0)
            for k in range(c):  # the columns swapped
                var x0 = _g64(w, v + k * c + i)
                w.unsafe_store(v + k * c + i, _g64(w, v + k * c + best))
                w.unsafe_store(v + k * c + best, x0)
    # the sign of each column: its largest |entry| (the first of ties) positive (`host_sign_flip`)
    for j in range(c):  # the columns
        var at = 0
        for i in range(1, c):  # the rows
            if dgt(dabs(_g64(w, v + i * c + j)), dabs(_g64(w, v + at * c + j))):
                at = i
        if dlt(_g64(w, v + at * c + j), D64_ZERO):
            for i in range(c):  # negated
                w.unsafe_store(v + i * c + j, dneg(_g64(w, v + i * c + j)))
    _upper_solve64(w, l, v, c)  # V = L^-T Y
    # the patterns (no rank projection: P = I): (V' B V)^-1 V' B. T = B V; S = V' T (symmetrized); its Cholesky into L;
    # A = L^-T L^-1 Q with Q = V' B = T' (B symmetric)
    for i in range(c):  # T = B V
        for j in range(c):  # the columns
            var acc = D64_ZERO
            for k in range(c):  # ascending
                acc = dadd(acc, dmul(_g64(w, b + i * c + k), _g64(w, v + k * c + j)))
            w.unsafe_store(tm + i * c + j, acc)
    for i in range(c):  # S = V' T
        for j in range(c):  # the columns
            var acc = D64_ZERO
            for k in range(c):  # ascending
                acc = dadd(acc, dmul(_g64(w, v + k * c + i), _g64(w, tm + k * c + j)))
            w.unsafe_store(s + i * c + j, acc)
    for i in range(c):  # symmetrized
        for j in range(i + 1, c):  # with its mirror
            var m = dmul(D64_HALF, dadd(_g64(w, s + i * c + j), _g64(w, s + j * c + i)))
            w.unsafe_store(s + i * c + j, m)
            w.unsafe_store(s + j * c + i, m)
    if chol_factor_d64(w, s, l, c) != 0:
        return CSP_GED64_NO_GRAM
    _lower_solve64(w, l, tm, 1, c, a, c)  # L^-1 T'
    _upper_solve64(w, l, a, c)            # L^-T (L^-1 T')
    for i in range(c):  # the outputs, rounded once to float32
        f.unsafe_store(ew + i, bitcast[DType.float32](f64_to_f32_bits(_g64(w, ev + i))))
    for q in range(cc):  # the filters (columns) and the patterns (rows)
        f.unsafe_store(vpp + q, bitcast[DType.float32](f64_to_f32_bits(_g64(w, v + q))))
        f.unsafe_store(pat + q, bitcast[DType.float32](f64_to_f32_bits(_g64(w, a + q))))
    return 0


@always_inline
def csp_cv_train_cell(f: FP, w: Int, folds: Int, per: Int, total: Int, held: Int) -> Float32:
    """Word w = (u folds + fo) per + q of `cv_train`: total[u, q] - held[(u, fo), q]."""
    var uf = w // per
    return sub(f.unsafe_load(total + (uf // folds) * per + (w - uf * per)), f.unsafe_load(held + w))


@always_inline
def csp_trace_norm_matrix(f: FP, at: Int, d: Int):
    """norm_trace: the d x d matrix at `at` divided by its trace (one unit per matrix)."""
    var tr = csp_trace(f, at, d)
    for w in range(d * d):  # the matrix's words
        f.unsafe_store(at + w, div(f.unsafe_load(at + w), tr))


@always_inline
def csp_col_dot_cell(f: FP, w: Int, rows: Int, cols: Int, a: Int, a_bs: Int, b: Int, b_bs: Int) -> Float32:
    """Word w = bt cols + j of `col_dot`."""
    var bt = w // cols
    var j = w - bt * cols
    return csp_dot(f, a + bt * a_bs + j, cols, f, b + bt * b_bs + j, cols, rows)


@always_inline
def csp_col_rscale_cell(f: FP, w: Int, rows: Int, cols: Int, src: Int, sq: Int) -> Float32:
    """Word w = (bt rows + i) cols + j of `col_rscale`: src[w] / sqrt(sq[bt cols + j]) (one body for both columns;
    care-signal: batched, Xdawn's classes in one launch)."""
    var bt = w // (rows * cols)
    return div(f.unsafe_load(src + w), sqrtf(f.unsafe_load(sq + bt * cols + w % cols)))


# THE COVARIANCES' CHOLESKY FACTORS of `mahalanobis`, many and small, where the blocked factorization would be a launch
# series and a wait each: the lower factor of the c x c matrix at a into l (its upper triangle untouched), by the triangular
# solve's one arithmetic (cholesky/trsm_cell.mojo). Column j is its pivot (`csp_factor_pivot`), then every row below it on
# its own (`csp_factor_below`: the rows read columns 0 .. j - 1 and the pivot alone), so the rows of a column are split over
# the threads of one block a matrix on the device (signal/device/csp_device.mojo `csp_factor_kernel`), and the matrices, or
# the rows of a wide one, over the cores on the host, with the same words whatever the split


@always_inline
def _factor_rest(f: FP, a: Int, l: Int, c: Int, i: Int, j: Int) -> Float32:
    """a[i, j] less the products of the columns before j, ascending."""
    var v = ftz(f[unsafe_offset=a + i * c + j])
    for k in range(j):  # the columns before, ascending
        v = trsm_term(f[unsafe_offset=l + i * c + k], f[unsafe_offset=l + j * c + k], v)
    return v


@always_inline
def csp_factor_pivot(f: FP, a: Int, l: Int, c: Int, j: Int) -> Bool:
    """The factor's word [j, j]; False, and nothing written, at a pivot that is not above 0."""
    var v = _factor_rest(f, a, l, c, j, j)
    if not (v > Float32(0)):
        return False
    f[unsafe_offset=l + j * c + j] = sqrtf(v)
    return True


@always_inline
def csp_factor_below(f: FP, a: Int, l: Int, c: Int, i: Int, j: Int):
    """The factor's word [i, j], i > j, once column j's pivot stands."""
    f[unsafe_offset=l + i * c + j] = trsm_pivot(_factor_rest(f, a, l, c, i, j), f[unsafe_offset=l + j * c + j])


@always_inline
def csp_mahalanobis_cell(f: FP, w: Int, c: Int, samples: Int, l: Int, x: Int, y: Int) -> Float32:
    """Word w = u samples + s of `mahalanobis`: |L_u^-1 x_s|^2, the sample's c words `samples` apart at x, the solution's
    likewise at y."""
    var u = w // samples
    var at = u * c * samples + (w - u * samples)
    var lower = l + u * c * c
    var total = Float32(0)
    for i in range(c):  # the substitution's rows, ascending
        var v = ftz(f[unsafe_offset=x + at + i * samples])
        for k in range(i):  # the solved rows, ascending
            v = trsm_term(f[unsafe_offset=lower + i * c + k], f[unsafe_offset=y + at + k * samples], v)
        v = trsm_pivot(v, f[unsafe_offset=lower + i * c + i])
        f[unsafe_offset=y + at + i * samples] = v
        total = add(total, mul(v, v))
    return total


@always_inline
def csp_damp_cell(f: FP, w: Int, d: Int, m: Int, keep: Int, whole: Float32) -> Float32:
    """Word w = (u d + a) d + b of `damp`: C_ab times `whole` on the diagonal, times keep[u] off it."""
    var u = w // (d * d)
    var e = w - u * d * d
    var a = e // d
    return mul(f[unsafe_offset=m + w], whole if a == e - a * d else f[unsafe_offset=keep + u])


@always_inline
def csp_row_mean(x: FP, row: Int, t: Int) -> Float32:
    """The mean of one (epoch, channel) row of X over its t times (ascending), numpy's x.mean(axis=-1)."""
    var s = Float32(0)
    for k in range(t):  # the times, ascending
        s = add(s, x.unsafe_load(row * t + k))
    return div(s, Float32(t))


@always_inline
def csp_pooled_mean(means: FP, ch: Int, n: Int, c: Int) -> Float32:
    """Channel ch's mean over every epoch and time from the row means (`csp_row_mean`, every row t times): the mean
    over the epochs (ascending) of row (e, ch)'s mean, pyriemann's scm of the epochs concatenated in time."""
    var s = Float32(0)
    for e in range(n):  # the epochs, ascending
        s = add(s, means.unsafe_load(e * c + ch))
    return div(s, Float32(n))


@always_inline
def csp_corr_entry(f: FP, stage: FP, w: Int, d: Int, m: Int) -> Float32:
    """Word w = (u d + a) d + b of `corr`: C_ab / sqrt(C_aa C_bb) (np.corrcoef: the covariance's divisor cancels),
    read from the stage copy `stage` (the matrices before the call)."""
    var dd = d * d
    var u = w // dd
    var e = w - u * dd
    var a = e // d
    var b = e - a * d
    var base = u * dd
    return div(stage.unsafe_load(base + e), sqrtf(mul(stage.unsafe_load(base + a * d + a),
                                                       stage.unsafe_load(base + b * d + b))))


@always_inline
def csp_gather_cell(f: FP, w: Int, cols: Int, src: Int, perm: Int) -> Float32:
    """Word w = i cols + j of `gather_rows`: src[perm[i], j]."""
    var i = w // cols
    return f.unsafe_load(src + Int(f.unsafe_load(perm + i)) * cols + (w - i * cols))


# ---------------------------------------------------------------- one column's operations


trait CspColumn(Movable):
    """The operations of a CSP fit or transform on one column (signal/host/csp_host.mojo, signal/device/csp_device.mojo).
    Every buffer is an offset into the column's float32 arena (`alloc` grows it before `begin`); X is the column's
    own input (`x_words` words, epochs x channels x times), the class codes its int32 input. Every operation is a
    launch of independent units over the arena (the device) or the same units across the host cores, calling the
    bodies above, except the dense solvers, which are the existing ones (module note)."""

    def begin(mut self, words: Int) raises:
        """Allocate the arena (`words` float32 words, zeroed) and take X (and the codes) in."""
        ...

    def put(mut self, dst: Int, values: List[Float32]) raises:
        """Write a few host words (a plan's constants: a permutation, a grid) into the arena."""
        ...

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        """A few arena words back (a decision on the model's structure: eigenvalues for the order, the rank)."""
        ...

    def keep_x(mut self, words: Int, dst: Int) raises:
        """The column's X (its centred copy after `center`), `words` words, copied into the arena at dst."""
        ...

    def rows_view(mut self, at: Int, rows: Int, cols: Int) raises -> MemberMatrix:
        """The arena's rows x cols words at `at` as a view another member's fit reads where they stand: host words, or
        (MEMBER_HOME_DEVICE) a device address, every launch that writes them done. Valid until the next operation."""
        ...

    def gram(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        """dst[e, i, j] = G_e[i, j], one unit per (epoch, i, j) (`csp_gram_cell`); the epochs are X (src < 0) or
        the arena's n x c x t words at src (Xdawn's class means)."""
        ...

    def class_mean(mut self, n: Int, c: Int, t: Int, kk: Int, counts: Int, dst: Int) raises:
        """dst[k, a, s] = the mean over class k's epochs of x[e, a, s] (epochs ascending, then / counts[k]), one unit
        per (class, channel, time) (`csp_class_mean_cell`; Xdawn's prototype responses)."""
        ...

    def fourth(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        """dst[e, s] = (sum_a x[e, a, s]^2)^2, one unit per (epoch, time) (`csp_fourth_cell`); x is X (src < 0) or
        the arena's n x c x t words at src (the data in its subspaces)."""
        ...

    def range_gram(mut self, units: Int, folds: Int, c: Int, t: Int, by_class: Bool, kk: Int, counts: Int,
                   src: Int, dst: Int) raises:
        """The held-out folds' Grams of reg='shrunk': dst[(u, f), i, j] = sum over unit u's samples in fold f's
        test range of x_i x_j. by_class: unit u is class u (its epochs ascending, each T samples, `counts` its
        epoch counts); else unit u is epoch u (T samples). One unit per (u, f, i, j), samples ascending. x is X
        (src < 0) or the arena's n x c x t words at src."""
        ...

    def rank64(mut self, n: Int, c: Int, t: Int, one_group: Bool) raises -> List[Int]:
        """The data rank (module note "the data rank"): the float64 Grams of every epoch in one launch (one unit per
        (epoch, i, j)), summed over the epochs (one_group: CSP's one rank of all the data) or each epoch its own
        (SPoC: `_regularized_covariance` of each epoch estimates its own), then one pivoted Cholesky count per
        group (host: groups across the cores; device: one block a group). Returns the ranks (1 or n)."""
        ...

    def ged64(mut self, n: Int, c: Int, t: Int, epoch_mode: Bool, norm_trace: Bool, ew: Int, vpp: Int, pat: Int
              ) raises -> Int:
        """THE FLOAT64 TWO-CLASS DECOMPOSITION (lane w50-core, `csp_ged64_serial`): every epoch's float64 Gram in one
        launch (one unit per (epoch, i, j), as `rank64`), then the serial decomposition (host: one task; device: one
        thread), which writes the float32 eigenvalues at ew, the filters at vpp and the patterns at pat into the
        arena. Returns its answer (0, B's failed pivot order, CSP_GED64_NO_EIG or CSP_GED64_NO_GRAM)."""
        ...

    def basis(mut self, units: Int, c: Int, d: Int, v: Int, rk: Int, dst: Int) raises:
        """dst[u] = B_u (c x d, `csp_basis_cell`), one unit per word."""
        ...

    def project_basis(mut self, n: Int, c: Int, t: Int, d: Int, bas: Int, by_code: Bool, dst: Int) raises:
        """dst[e, q, s] = (B_u' x_{e, :, s})_q (`csp_basis_project_cell`), one unit per word."""
        ...

    def fold(mut self, src: Int, per: Int, count: Int, groups: Int, by_code: Bool, weights: Int, div_at: Int,
             div_mul: Float32, dst: Int) raises:
        """dst[g, w] = (sum_{u < count, group(u) = g} weight_u src[u, w]) / (div[g] div_mul), u ascending;
        group(u) the code of epoch u (by_code) or 0; weight 1 when `weights` < 0; div 1 when `div_at` < 0."""
        ...

    def matmul(mut self, batch: Int, m: Int, n: Int, k: Int, a: Int, a_bs: Int, a_rs: Int, a_cs: Int, b: Int,
               b_bs: Int, b_rs: Int, b_cs: Int, dst: Int, d_bs: Int) raises:
        """dst[bt, i, j] = sum_l A[bt, i, l] B[bt, l, j] with strided operands (a transpose is a stride), one unit
        per output word (`csp_dot`)."""
        ...

    def combine(mut self, words: Int, a: Int, alpha: Float32, b: Int, beta: Float32, dst: Int) raises:
        """dst = alpha A + beta B word by word (b < 0: alpha A)."""
        ...

    def multiply(mut self, words: Int, a: Int, b: Int, dst: Int) raises:
        """dst = A B word by word (dst may be A or B)."""
        ...

    def at_least(mut self, words: Int, a: Int, low: Float32, dst: Int) raises:
        """dst = max(A, low) word by word (`csp_least_cell`; dst may be A)."""
        ...

    def copy2d(mut self, batch: Int, rows: Int, cols: Int, src: Int, s_bs: Int, s_rs: Int, s_cs: Int, dst: Int
               ) raises:
        """dst[bt, i, j] (dense) = src[bt s_bs + i s_rs + j s_cs]: transposes, column ranges, gathers."""
        ...

    def gather_rows(mut self, rows: Int, cols: Int, src: Int, perm: Int, dst: Int) raises:
        """dst[i, :] = src[perm[i], :] (perm float words, exact integers)."""
        ...

    def scale_rows(mut self, count: Int, per: Int, src: Int, div_at: Int, period: Int, div_mul: Float32, dst: Int
                   ) raises:
        """dst[u, w] = src[u, w] / (div[u'] div_mul), u' = u % period (period > 0: a repeating divisor list) or u
        (div_at < 0: div_mul alone)."""
        ...

    def cv_train(mut self, units: Int, folds: Int, per: Int, total: Int, held: Int, dst: Int) raises:
        """dst[(u, f), w] = total[u, w] - held[(u, f), w]: every fold's train sums, one launch."""
        ...

    def load(mut self, dst: Int, addr: Int, count: Int) raises:
        """`count` float32 words of the caller's at the address word addr into the arena (SPoC's target)."""
        ...

    def trace_norm(mut self, count: Int, d: Int, m: Int) raises:
        """Each d x d matrix divided by its trace (norm_trace), one unit per matrix."""
        ...

    def shrink(mut self, count: Int, d: Int, rk: Int, reg: Int, m: Int, lam: Int, beta: Int, nsamp: Int, info: Int
               ) raises:
        """Each d x d estimate at m replaced by its shrunk form (`csp_shrink_info`, `csp_shrunk_entry`): rk[u] its
        rank (the identity on its last rk[u] dimensions), lam[u] the given lambda (FIXED, SHRUNK), beta[u] /
        nsamp[u] Ledoit-Wolf's sums."""
        ...

    def cv_scores(mut self, units: Int, folds: Int, d: Int, e: Int, dt: Int, grid: Int, rk: Int, lam: Int) raises:
        """reg='shrunk': lam[u] = `csp_cv_best` (the grid's lambda with the best mean fold score), one unit per u."""
        ...

    def col_dot(mut self, batch: Int, rows: Int, cols: Int, a: Int, a_bs: Int, b: Int, b_bs: Int, dst: Int) raises:
        """dst[bt, j] = sum_i A[bt, i, j] B[bt, i, j] (rows ascending)."""
        ...

    def col_rscale(mut self, batch: Int, rows: Int, cols: Int, src: Int, sq: Int, dst: Int) raises:
        """dst[b, i, j] = src[b, i, j] / sqrt(sq[b, j]) (MNE `_normalize_eigenvectors`), `batch` rows x cols matrices
        contiguous, `sq` batch x cols."""
        ...

    def mutual_info(mut self, kk: Int, r: Int, tmp: Int, probs: Int, dst: Int) raises:
        """dst[j] = `csp_mutual_info` of filter j."""
        ...

    def pham(mut self, kk: Int, n: Int, covs: Int, v: Int, coef: Int) raises:
        """MNE `_ajd_pham` over the kk n x n matrices at covs (CONSUMED), V (n x n, starting at I) the
        diagonalizer, coef 4 scratch words. SERIAL BY NATURE over the pairs and sweeps (each rotation reads the
        last one's matrices); each rotation's kk n words run as parallel units."""
        ...

    def eigh(mut self, batch: Int, n: Int, a: Int, w: Int, v: Int) raises -> Int:
        """The existing dense symmetric eigensolver on `batch` n x n matrices at a (READ ONLY here): w ascending,
        v eigenvector c in column c. Returns the count of unconverged problems."""
        ...

    def chol(mut self, n: Int, a: Int, l: Int) raises -> Int:
        """The existing Cholesky factor of the n x n matrix at a into l (lower, upper zero); LAPACK's info."""
        ...

    def trsm(mut self, n: Int, nrhs: Int, l: Int, b: Int, upper: Bool) raises:
        """The existing triangular solve in place over b (n x nrhs): L X = B, or L' X = B when `upper`."""
        ...

    def mahalanobis(mut self, units: Int, c: Int, samples: Int, a: Int, l: Int, x: Int, y: Int, dst: Int, failed: Int
                    ) raises:
        """dst[u, s] = x' C_u^-1 x of sample s of unit u: C_u the c x c matrix at a, its Cholesky factor left at l
        (`csp_factor_pivot`, `csp_factor_below`; failed[u] 1 at a pivot that is not above 0, else 0), then one unit per
        sample (`csp_mahalanobis_cell`), the samples side by side at x (c x samples a unit), as much scratch at y."""
        ...

    def damp(mut self, count: Int, d: Int, m: Int, keep: Int, whole: Float32) raises:
        """Each d x d matrix at m times `whole` on its diagonal and times keep[u] off it, one unit per word
        (`csp_damp_cell`)."""
        ...

    def power(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        """dst[e, j] = `csp_power_cell`, one unit per (epoch, filter)."""
        ...

    def project(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        """dst[e, j, s] = `csp_project_cell`, one unit per (epoch, filter, time)."""
        ...

    def col_stats(mut self, rows: Int, cols: Int, src: Int, mean_at: Int, std_at: Int) raises:
        """`csp_col_mean_std` of every column, one unit per column."""
        ...

    def features(mut self, rows: Int, cols: Int, src: Int, log: Bool, mean_at: Int, std_at: Int, dst: Int) raises:
        """`csp_feature` of every word."""
        ...

    def finish(mut self, src: Int, count: Int, dst_addr: Int) raises:
        """`count` arena words into the caller's float32 words at the address word dst_addr (the end of a run)."""
        ...

    def center(mut self, n: Int, c: Int, t: Int, pooled: Bool) raises:
        """X replaced by its centred copy: every (epoch, channel) row minus its mean over times (`csp_row_mean`), one
        unit per row for the means and one per word for the copy (the caller's X is never written). pooled: every
        row minus its CHANNEL's mean over every epoch and time instead (`csp_pooled_mean`, one unit per channel:
        Xdawn's Cx, the scm of the epochs concatenated in time)."""
        ...

    def corr(mut self, count: Int, d: Int, m: Int) raises:
        """Each d x d covariance at m turned into its correlation matrix (`csp_corr_entry`), one unit per word, the
        diagonal read before any word is written (a stage)."""
        ...


# ---------------------------------------------------------------- the request and the fitted state


struct CspRequest(Copyable, Movable):
    """One fit: the NEW words decoded and the data's shape. `x`, `y` (SPoC's target, float32 words) and `codes` (the
    classes' int32 codes) are host addresses the column reads at `begin`, or, on a device, the address words of slots
    (core/fold_x_word.mojo: negative), read where they lie."""
    var kind: Int
    var n_components: Int
    var reg: Int
    var reg_value: Float64
    var log: Int
    var cov_est: Int
    var transform_into: Int
    var norm_trace: Bool
    var rank: Int
    var order: Int
    var n: Int
    var c: Int
    var t: Int
    var classes: Int
    var x: Int
    var codes: Int
    var y: Int
    var fit_output: Int
    #: Xdawn: `reg` is its estimator (COVS_*, XD_*); the baseline_cov given, row-major (empty: none), and its rows
    var baseline: List[Float32]
    var baseline_rows: Int
    #: CSP(restr_type=None): decomposed in the whole channel space whatever the rank
    var whole: Bool

    def __init__(out self):
        self.whole = False
        self.baseline = List[Float32]()
        self.baseline_rows = 0
        self.kind = CSP_KIND_CSP
        self.n_components = 4
        self.reg = CSP_REG_EMPIRICAL
        self.reg_value = 0.0
        self.log = CSP_LOG_NONE
        self.cov_est = CSP_COV_CONCAT
        self.transform_into = CSP_INTO_POWER
        self.norm_trace = False
        self.rank = CSP_RANK_ESTIMATE
        self.order = CSP_ORDER_MI
        self.n = 0
        self.c = 0
        self.t = 0
        self.classes = 0
        self.x = 0
        self.codes = 0
        self.y = 0
        self.fit_output = 0


struct CspFitted(Copyable, Movable):
    """A fit's results, owned (float32): filters_ and patterns_ (r x C, the ordered filters as rows), mean_ and
    std_ (k = min(n_components, r)), the ordered eigenvalues (r; 0 words for more classes, whose order comes from
    the mutual information) and the scalars [n_channels, rank, n_classes, k]."""
    var filters: List[Float32]
    var patterns: List[Float32]
    var mean: List[Float32]
    var std: List[Float32]
    var eigenvalues: List[Float32]
    #: Xdawn's evokeds_ (K nfilter x T: each class's prototype response through its filters); empty otherwise
    var evokeds: List[Float32]
    var channels: Int
    var rank: Int
    var classes: Int
    var k: Int
    #: Xdawn: what its estimator says of the fit
    var told: CspTold

    def __init__(out self):
        self.told = CspTold(0, 0)
        self.filters = List[Float32]()
        self.patterns = List[Float32]()
        self.mean = List[Float32]()
        self.std = List[Float32]()
        self.eigenvalues = List[Float32]()
        self.evokeds = List[Float32]()
        self.channels = 0
        self.rank = 0
        self.classes = 0
        self.k = 0


struct _Arena(Movable):
    """The bump allocator of a run's arena offsets (the driver's plan; no words)."""
    var top: Int

    def __init__(out self):
        self.top = 0

    def take(mut self, words: Int) -> Int:
        var at = self.top
        self.top += max(words, 1)
        return at


def csp_estimator_name(kind: Int) -> String:
    if kind == CSP_KIND_XDAWN:
        return String("Xdawn")
    return String("SPoC") if kind == CSP_KIND_SPOC else String("CSP")


def csp_rank_of(c: Int, asked: Int) raises -> Int:
    """The rank asked for: >= 1 as given (refused above the channel count: MNE's `_compute_rank` refuses a rank
    above the channels too), 'full' / 'info' the channel count. None is estimated from the data (`rank64`)."""
    if asked >= 1:
        if asked > c:
            raise Error("ValueError: rank (" + String(asked) + ") cannot exceed the number of channels (" + String(c)
                        + ")")
        return asked
    return c


def _argsort_desc(keys: List[Float32]) -> List[Int]:
    """np.argsort(keys)[::-1] for a key list without ties broken differently: a stable ascending sort (equal keys
    keep their index order, numpy's insertion sort for the short arrays CSP orders), reversed. Serial by nature: an
    ordering of r model words, once per fit."""
    var n = len(keys)
    var idx = List[Int](capacity=n)
    for i in range(n):  # small-loop(the filters)
        idx.append(i)
    for i in range(1, n):  # small-loop(the filters: insertion sort)
        var cur = idx[i]
        var j = i - 1
        while j >= 0 and keys[idx[j]] > keys[cur]:  # small-loop(the filters)
            idx[j + 1] = idx[j]
            j -= 1
        idx[j + 1] = cur
    var out = List[Int](capacity=n)
    for i in range(n):  # small-loop(the filters)
        out.append(idx[n - 1 - i])
    return out^


def csp_order(req: CspRequest, evals: List[Float32], mi: List[Float32]) -> List[Int]:
    """MNE `_order_components` (SPoC: np.argsort(np.abs(evals))[::-1])."""
    var r = len(evals) if len(evals) > 0 else len(mi)
    if req.kind == CSP_KIND_SPOC:
        var keys = List[Float32](capacity=r)
        for i in range(r):  # small-loop(the filters)
            keys.append(abs(evals[i]))
        return _argsort_desc(keys)
    if req.classes > 2:
        return _argsort_desc(mi)
    if req.order == CSP_ORDER_MI:
        var keys = List[Float32](capacity=r)
        for i in range(r):  # small-loop(the filters)
            keys.append(abs(evals[i] - Float32(0.5)))
        return _argsort_desc(keys)
    # 'alternate': i = argsort(evals); ix[1::2] = i[: r // 2]; ix[0::2] = i[r // 2 :][::-1]
    var asc = _argsort_desc(evals)
    var up = List[Int](capacity=r)
    for i in range(r):  # small-loop(the filters)
        up.append(asc[r - 1 - i])
    var ix = List[Int](length=r, fill=0)
    var half = r // 2
    var o = 1
    for i in range(half):  # small-loop(the filters)
        ix[o] = up[i]
        o += 2
    o = 0
    for i in range(r - half):  # small-loop(the filters)
        ix[o] = up[r - 1 - i]
        o += 2
    return ix^


def csp_check_fit(req: CspRequest) raises:
    """MNE CSP.fit's / SPoC.fit's refusals on the shapes and the classes, in their order and words."""
    var est = csp_estimator_name(req.kind)
    if req.n < 1:
        raise Error("ValueError: X and y must have the same length.")
    if req.c < 1 or req.t < 1:
        raise Error("ValueError: " + est + ": X must be epochs x channels x times with at least one channel and one "
                    + "time sample")
    if req.kind == CSP_KIND_CSP:
        if req.classes < 2:
            # MNE 1.13.2 CSP._validate_params (mne/decoding/csp.py:230-236): classes_ = np.unique(y), the text
            # ends with y's repr, which the core does not hold (its class codes are 0 .. K-1): "from y" stands for it
            # (csp-fix, 2026-12-06: was "n_classes must be >= 2.", MNE 1.8's text typed from memory)
            raise Error("ValueError: y should be a 1d array with more than two classes, but got "
                        + String(req.classes) + " class from y")
        if req.classes > 2 and req.order == CSP_ORDER_ALTERNATE:
            raise Error("ValueError: component_order='alternate' requires two classes, but data contains "
                        + String(req.classes) + " classes; use component_order='mutual_info' instead.")


# ---------------------------------------------------------------- the drivers (one per operation, every column)


# ---- the covariance estimators of Xdawn (all of them) and of signal.covariances (COVS_* and XD_MCD_FIT), one body
# (`_estimate`): pyriemann.utils.covariance's names, here those past COVS_*
comptime XD_SCH = 5    # covariance_sch: Schaefer and Strimmer's shrinkage of the correlations
comptime XD_HUB = 6    # covariance_mest, Huber's weights: q 0.9
comptime XD_STU = 7    # covariance_mest, Student's t of 5 degrees of freedom
comptime XD_TYL = 8    # covariance_mest, Tyler's
comptime XD_MCD_FIT = 9  # covariance_mcd: fast_mcd's raw covariance, MinCovDet's own fit (core/nested_covariance.mojo)
comptime XD_ESTIMATORS = 10
#: MinCovDet's kind. Its NEW words in `_estimate` are those core/schema/xdecomp.json makes of no argument
#: (support_fraction -1: None; random_state None: the seed 0), but contamination -1: the raw estimate alone
comptime XD_MCD_KIND = 14
#: covariance_mest's defaults: the fixed point's steps, the change that ends it (its square), Huber's q, the t's degrees
comptime XD_STEPS = 50
comptime XD_NEAR_SQ = Float64(1e-4)
comptime XD_HUB_Q = Float64(0.9)
comptime XD_STU_NU = Float64(5)


struct _EstimateWork(Movable):
    """The arena places of `_estimate`: what the estimator asked for needs, of `units` matrices or of one over `epochs`
    epochs (`pooled`), a sample's place for each of the `epochs` epochs read at once (an estimator that needs none has one
    word there)."""
    var ones: Int     # at least max(epochs, t, c) ones; XD_STU: one a sample
    var g: Int        # every pooled epoch's Gram
    var four: Int     # LWF: |x|^4 a sample
    var part: Int     # partial sums, an epoch's or an epoch and channel's
    var beta: Int
    var nsamp: Int
    var lam: Int
    var info: Int
    var rk: Int
    var own: Int      # X's centred epochs in the arena
    var wide: Int     # every unit's samples, as the estimator reads them
    var turned: Int
    var back: Int
    var dist: Int     # one word a sample
    var next: Int
    var change: Int
    var factor: Int
    var kept: Int     # an M-estimator's matrices: the steps' last, then each unit's answer
    var perm: Int     # one word a unit
    var norms: Int    # c words a unit
    var sums: Int     # three words a unit, read by the host

    def __init__(out self, mut A: _Arena, estimator: Int, ones: Int, units: Int, epochs: Int, c: Int, t: Int, pooled: Bool):
        var cc = c * c
        var wide = max(units, epochs)
        var shrunk = estimator == COVS_LWF or estimator == COVS_OAS
        var steps = estimator >= XD_SCH
        var whole = wide * t * c if steps else 1
        self.ones = ones
        self.g = A.take(epochs * cc if pooled else 1)
        self.four = A.take(wide * t if estimator == COVS_LWF else 1)
        self.part = A.take(wide * c if pooled or steps else 1)
        self.beta = A.take(units)
        self.nsamp = A.take(units)
        self.lam = A.take(units)
        self.info = A.take(4 * units if shrunk else 1)
        self.rk = A.take(units)
        self.own = A.take(whole)
        # 'mcd' takes every unit's samples in one request and none of the steps' other places
        var search = estimator == XD_MCD_FIT
        var own = units if steps and not search else 0  # (the matrices the other steps keep: one of each a unit)
        # an M-estimator reads an epoch where it stands, and turns pooled epochs side by side and back
        self.wide = A.take(whole if pooled or search or estimator == XD_SCH else 1)
        self.turned = A.take(1 if search else whole)
        self.back = A.take(whole if pooled and not search else 1)
        self.dist = A.take(wide * t if steps and not search else 1)
        self.next = A.take(own * cc)
        self.change = A.take(own * cc)
        self.factor = A.take(own * cc)
        self.kept = A.take(2 * own * cc)
        self.perm = A.take(own)
        self.norms = A.take(own * c)
        self.sums = A.take(3 * own)


def _scatter[B: CspColumn](mut col: B, w: _EstimateWork, units: Int, per: Int, c: Int, t: Int, src: Int, divisor: Float32,
                           dst: Int) raises:
    """dst[u] = sum x x' / divisor over the t samples of epoch u at src (-1: X), or (units 1) over those of `per` epochs."""
    if per == 1:
        col.gram(units, c, t, src, dst)
        col.scale_rows(units, c * c, dst, -1, 0, divisor, dst)
    else:
        col.gram(per, c, t, src, w.g)
        col.fold(w.g, c * c, per, 1, False, -1, -1, divisor, dst)


@fieldwise_init
struct CspTold(Copyable, Movable):
    """What the estimators of one call have to say of it: `cut`, the matrices whose M-estimator's steps ran out before
    its fixed point (pyriemann's "Convergence not reached"); `rose`, the minimum covariance determinant searches whose
    determinant went up (scikit-learn's warning, core/robust_covariance_words.mojo)."""
    var cut: Int
    var rose: Int


def _estimate[B: CspColumn](mut col: B, estimator: Int, w: _EstimateWork, units: Int, per: Int, c: Int, t: Int, src: Int,
                            dst: Int, mut told: CspTold) raises:
    """pyriemann's estimator of each of `units` c x t matrices at src (-1: X), or (units 1) of `per` of them side by side in
    time, whose rows have the mean 0: the c x c matrices at dst. Every estimator's units take each launch together."""
    var cc = c * c
    var samples = per * t
    if estimator != XD_MCD_FIT:
        _scatter(col, w, units, per, c, t, src, Float32(samples - 1) if estimator == COVS_COV else Float32(samples), dst)
    if estimator == COVS_SCM or estimator == COVS_COV:
        return
    if estimator == COVS_CORR:
        col.corr(units, c, dst)
        return
    if estimator == COVS_LWF or estimator == COVS_OAS:
        col.put(w.nsamp, List[Float32](length=units, fill=Float32(samples)))
        col.put(w.rk, List[Float32](length=units, fill=Float32(c)))
        var reg = CSP_REG_OAS
        if estimator == COVS_LWF:
            reg = CSP_REG_LEDOIT_WOLF
            var epochs = units * per
            col.fourth(epochs, c, t, src, w.four)
            col.matmul(epochs, 1, 1, t, w.four, t, t, 1, w.ones, 0, 1, 0, w.beta if per == 1 else w.part, 1)
            if per != 1:
                col.fold(w.part, 1, per, 1, False, -1, -1, Float32(1), w.beta)
        col.shrink(units, c, w.rk, reg, dst, w.lam, w.beta, w.nsamp, w.info)
        return
    var data = src
    if src < 0:
        col.keep_x(units * per * c * t, w.own)  # X itself, centred, among the arena's words
        data = w.own
    if estimator == XD_MCD_FIT:
        # the samples of every unit, a sample a row, read by MinCovDet's fit where they stand; word 4 -1: its raw estimate
        col.copy2d(units * per, t, c, data, c * t, 1, t, w.wide)
        var words: List[Float64] = [Float64(XD_MCD_KIND), -1.0, 0.0, 0.0, -1.0, 0.0]
        var ask = NestedCovarianceFit(MEMBER_FAMILY_XDECOMP, XD_MCD_KIND, words^, col.rows_view(w.wide, units * samples, c))
        ask.blocks = units
        nested_covariances(ask)
        col.put(dst, ask.covariances)
        for k in range(len(ask.notices) // MEMBER_NOTICE_WORDS):  # small-loop(the fits' notices: a few triples)
            if Int(ask.notices[MEMBER_NOTICE_WORDS * k]) == MEMBER_NOTICE_MCD_ROSE:
                told.rose += Int(ask.notices[MEMBER_NOTICE_WORDS * k + 1])
        return
    if estimator == XD_SCH:
        _shrink_correlations(col, w, units, per, c, t, data, dst)
        return
    told.cut += _fixed_point(col, estimator, w, units, per, c, t, data, dst)
    if estimator == XD_TYL:
        # Tyler's estimate has no size of its own: pyriemann gives it the trace c
        col.trace_norm(units, c, dst)
        col.combine(units * cc, dst, Float32(c), -1, Float32(0), dst)


def _unit_sums[B: CspColumn](mut col: B, w: _EstimateWork, units: Int, per: Int, each: Int, dst: Int) raises:
    """dst[u] = the sum of unit u's per x each words of w.part (units 1, or per 1 and each at most c)."""
    if units == 1:
        col.fold(w.part, 1, per * each, 1, False, -1, -1, Float32(1), dst)
    else:
        col.matmul(units, 1, 1, each, w.part, each, each, 1, w.ones, 0, 1, 0, dst, 1)


def _shrink_correlations[B: CspColumn](mut col: B, w: _EstimateWork, units: Int, per: Int, c: Int, t: Int, src: Int,
                                       at: Int) raises:
    """covariance_sch, over the empirical covariances C at `at`: T / (T - 1) times (1 - gamma) C + gamma diag(C). With z the
    samples over their standard deviations and r the correlations, gamma = (sum z_i^2 z_j^2 - T sum r_ij^2) /
    (T (T - 1) sum r_ij^2) over i != j, within [0, 1]; the first sum is that of (sum_i z_i^2)^2 - sum_i z_i^4 over the
    samples. Every unit in the same launches, one read of three words a unit."""
    var cc = c * c
    var samples = per * t
    var epochs = units * per
    col.copy2d(epochs, t, c, src, c * t, 1, t, w.wide)                                  # a sample a row
    col.copy2d(units, 1, c, at, cc, 0, c + 1, w.norms)                                  # the variances
    col.col_rscale(units, samples, c, w.wide, w.norms, w.turned)
    col.multiply(epochs * t * c, w.turned, w.turned, w.turned)                          # z^2
    col.matmul(units, samples, 1, c, w.turned, samples * c, c, 1, w.ones, 0, 1, 0, w.dist, samples)
    col.col_dot(epochs, t, 1, w.dist, t, w.dist, t, w.part)
    _unit_sums(col, w, units, per, 1, w.sums)
    col.col_dot(epochs, t, c, w.turned, t * c, w.turned, t * c, w.part)
    _unit_sums(col, w, units, per, c, w.sums + units)
    col.combine(units * cc, at, Float32(1), -1, Float32(0), w.next)
    col.corr(units, c, w.next)
    col.col_dot(units, c, c, w.next, cc, w.next, cc, w.part)
    _unit_sums(col, w, units, 1, c, w.sums + 2 * units)
    var sums = col.fetch(w.sums, 3 * units)
    var count = Float64(samples)
    var whole = count / (count - 1.0)
    var keep = List[Float32](capacity=units)
    for u in range(units):  # driver-loop: over the matrices (each one's shrinkage)
        var r2 = Float64(sums[2 * units + u]) - Float64(c)
        var gamma = Float64(0)
        if r2 > 0.0:
            var spread = (Float64(sums[u]) - Float64(sums[units + u])) - identical_mul64(count, r2)
            gamma = min(max(spread / identical_mul64(identical_mul64(count, count - 1.0), r2), Float64(0)), Float64(1))
        keep.append(Float32(identical_mul64(whole, 1.0 - gamma)))
    col.put(w.perm, keep)
    col.damp(units, c, at, w.perm, Float32(whole))


def _fixed_point[B: CspColumn](mut col: B, estimator: Int, w: _EstimateWork, units: Int, per: Int, c: Int, t: Int, src: Int,
                               at: Int) raises -> Int:
    """covariance_mest from the empirical covariances at `at`: C <- sum phi(d) x x' / T, d = x' C^-1 x, until C moves by a
    hundredth of its size or for XD_STEPS steps; how many of them those ended. phi: Huber's min(1, k / d) / b with k half
    the q quantile of a chi-square of c degrees of freedom and b = F_(c + 1)(2 k) + k (1 - q) / c; Student's
    (2 c + nu) / (nu + 2 d); Tyler's c / d. A sample is divided by the root of 1 / phi.

    Every unit takes each step in the same launches, and one read a step tells which have arrived: a unit's answer is kept
    at the step it arrives, and what the later steps make of it is not read. So a unit's words are those of its own steps,
    whatever stands beside it."""
    var cc = c * c
    var samples = per * t
    var cells = units * cc
    var total = units * samples
    var slope = 1.0 / Float64(c)
    var base = Float64(0)
    if estimator == XD_STU:
        slope = 2.0 / (2.0 * Float64(c) + XD_STU_NU)
        base = XD_STU_NU / (2.0 * Float64(c) + XD_STU_NU)
    elif estimator == XD_HUB:
        var knee = dv(d_gammaincinv(dw(0.5 * Float64(c)), dw(XD_HUB_Q)))
        base = dv(d_gammainc(dw(0.5 * Float64(c + 1)), dw(knee))) + identical_mul64(knee, 1.0 - XD_HUB_Q) / Float64(c)
        slope = base / knee
    var rows = src  # a channel a row, a unit's epochs side by side: one epoch lies so already
    if per != 1:
        col.copy2d(c, per, t, src, t, c * t, 1, w.wide)
        rows = w.wide
    var state = w.kept
    var answer = w.kept + cells
    col.combine(cells, at, Float32(1), -1, Float32(0), state)
    var arrived = List[Bool](length=units, fill=False)
    var left = units
    for step in range(XD_STEPS):  # driver-loop: over the fixed point's steps
        col.mahalanobis(units, c, samples, state, w.factor, rows, w.turned, w.dist, w.sums + 2 * units)
        if estimator == XD_STU:
            col.combine(total, w.dist, Float32(slope), w.ones, Float32(base), w.dist)
        else:
            col.combine(total, w.dist, Float32(slope), -1, Float32(0), w.dist)
        if estimator == XD_HUB:
            col.at_least(total, w.dist, Float32(base), w.dist)
        col.col_rscale(units, c, samples, rows, w.dist, w.turned)
        var weighed = w.turned
        if per != 1:
            col.copy2d(per, c, t, w.turned, t, samples, 1, w.back)
            weighed = w.back
        _scatter(col, w, units, per, c, t, weighed, Float32(samples), w.next)
        col.combine(cells, w.next, Float32(1), state, Float32(-1), w.change)
        col.col_dot(units, cc, 1, w.change, cc, w.change, cc, w.sums)
        col.col_dot(units, cc, 1, state, cc, state, cc, w.sums + units)
        col.combine(cells, w.next, Float32(1), -1, Float32(0), state)
        var sizes = col.fetch(w.sums, 3 * units)
        var pick = List[Float32](capacity=units)
        var before = left
        for u in range(units):  # driver-loop: over the matrices (has this one arrived)
            var here = False
            if not arrived[u]:
                if sizes[2 * units + u] != Float32(0):
                    raise Error("numpy.linalg.LinAlgError: Singular matrix")
                if Float64(sizes[u]) <= identical_mul64(XD_NEAR_SQ, Float64(sizes[units + u])):
                    arrived[u] = True
                    left -= 1
                    here = True
                elif step == XD_STEPS - 1:
                    here = True  # the last step's matrix, as it stands
            # the word of a matrix in [state, answer]: this step's, or the answer kept so far
            pick.append(Float32(u if here else units + u))
        if left != before or step == XD_STEPS - 1:
            col.put(w.perm, pick)
            col.gather_rows(units, cc, state, w.perm, answer)
        if left == 0:
            break
    col.combine(cells, answer, Float32(1), -1, Float32(0), at)
    return left


def xdawn_fit_on[B: CspColumn](mut col: B, req: CspRequest) raises -> CspFitted:
    """pyriemann.spatialfilters.Xdawn(nfilter, classes, estimator, baseline_cov).fit(X, y) on column `col` (audit-new-csp;
    the estimators, the given classes and the given baseline: lane w992), the same generalized eigen-decomposition as CSP's
    two-class case. An epoch of no class asked for has the code -1: it counts in Cx alone, as pyriemann's.
      Cx    = the baseline given, or the estimator of the epochs concatenated in time; for 'scm' sum_e Z_e Z_e' / (N T), Z = X
              less each channel's mean over every epoch and time (pyriemann 0.12's scm centres; every epoch's Gram, one launch)
      P_k   = np.mean(X[y == k], axis=0)                                     (the class means, one launch)
      C_k   = the estimator of P_k; 'scm': Q_k Q_k' / T, Q_k = P_k less each row's mean over the times
      eigh(C_k, Cx) (Cholesky of Cx once, then per class L^-1 C_k L^-T, Jacobi, L^-T back), the eigenvectors in
            DEScending eigenvalue order, each column divided by its 2-norm (V_k)
      A_k   = pinv(V_k') = Cx V_k diag(1 / (v_j' Cx v_j)) (V_k' Cx V_k is diagonal: the B-orthogonality of the
            generalized eigenvectors, so its inverse is the pseudo-inverse of the square V_k')
      filters_ = [V_k[:, :nfilter]' for k], patterns_ = [A_k[:, :nfilter]' for k], evokeds_ = [V_k[:, :nf]' P_k]
    transform is filters_ @ X (the 'csp_space' projection with the K nfilter rows). Every stage is ONE launch over
    every class (the triangular solves take the classes side by side as one right-hand side)."""
    var n = req.n
    var c = req.c
    var t = req.t
    var kk = req.classes
    var cc = c * c
    if n < 1:
        raise Error("ValueError: Xdawn: X and y must have the same length.")
    if kk < 1:
        raise Error("ValueError: Xdawn: y holds no class")
    var nfl = min(req.n_components, c)
    var kc = kk * c
    var kcc = kk * cc
    var given = len(req.baseline) > 0
    if given and (req.baseline_rows != c or len(req.baseline) != cc):
        raise Error("ValueError: Xdawn: baseline_cov must be a " + String(c) + " x " + String(c) + " matrix (channels x "
                    + "channels), got " + String(req.baseline_rows) + " x " + String(len(req.baseline) // max(req.baseline_rows, 1)))
    var est = req.reg
    # the epochs the baseline is estimated over: none when it is given
    var epochs = 1 if given else n
    var one_count = max(max(n, t), c)
    if est == XD_STU:
        one_count = max(one_count, max(epochs, kk) * t)
    var A = _Arena()
    var ones = A.take(one_count)
    var counts = A.take(kk)
    var work = _EstimateWork(A, est, ones, kk, epochs, c, t, True)
    var cx = A.take(cc)
    var pm = A.take(kk * c * t)
    var prow = A.take(kc)         # each prototype row's mean over the times
    var pbc = A.take(kk * c * t)  # those means broadcast over the times, then P_k centred
    var cp = A.take(kcc)
    var lf = A.take(cc)
    # every class's generalized eigenproblem in the same launches (care-signal: was a driver loop over the classes,
    # 20 launches, 6 waits and 7 stage buffers a class): the triangular solves take the classes side by side as one
    # c x K c right-hand side ("wide"), every other stage is batched K x c x c ("stacked")
    var s1 = A.take(kcc)          # wide: [C_k], then L^-1 C_k
    var s2 = A.take(kcc)          # wide: [(L^-1 C_k)'], then S_k = L^-1 C_k L^-T
    var sa = A.take(kcc)          # stacked: S_k; later the descending rows
    var sb = A.take(kcc)          # stacked: S_k', then (S_k + S_k') / 2
    var ew = A.take(kc)
    var ev = A.take(kcc)          # stacked: Y_k
    var ub = A.take(kcc)          # wide: [Y_k], then U_k = L^-T Y_k
    var vs = A.take(kcc)
    var perm = A.take(kc)
    var nq = A.take(kc)
    var vn = A.take(kcc)
    var w = A.take(kcc)
    var q = A.take(kc)
    var at = A.take(kcc)
    var filt = A.take(kk * nfl * c)
    var pat = A.take(kk * nfl * c)
    var evo = A.take(kk * nfl * t)
    col.begin(A.top)
    col.put(ones, List[Float32](length=one_count, fill=Float32(1)))
    col.fold(ones, 1, n, kk, True, -1, -1, Float32(1), counts)
    var held = col.fetch(counts, kk)
    for k in range(kk):  # driver-loop: over the classes
        if held[k] == Float32(0):
            raise Error("ValueError: Xdawn: class " + String(k) + " of `classes` (counted from 0) is the label of no epoch")
    # the prototype responses, from the caller's X before it is centred (evokeds_ = V' P_k reads them as they are)
    col.class_mean(n, c, t, kk, counts, pm)
    # Cx: pyriemann 0.12's scm CENTRES (covariance_scm, assume_centered=False): the epochs concatenated in time,
    # each channel less its mean over every epoch and time (native-fix2: was the uncentred X X' / (N T), Xdawn's
    # filters 1-15% off the oracle); then every epoch's Gram, summed (epochs ascending), over N T
    var told = CspTold(0, 0)
    if given:
        col.put(cx, req.baseline)
    else:
        col.center(n, c, t, True)
        _estimate(col, est, work, 1, n, c, t, -1, cx, told)
    # C_k from P_k: each prototype row less its mean over the times (row sums, over T, broadcast, subtracted)
    col.matmul(1, kc, 1, t, pm, 0, t, 1, ones, 0, 1, 0, prow, 0)
    col.scale_rows(kc, 1, prow, -1, 0, Float32(t), prow)
    col.matmul(1, kc, t, 1, prow, 0, 1, 0, ones, 0, 0, 1, pbc, 0)
    col.combine(kk * c * t, pm, Float32(1), pbc, Float32(-1), pbc)
    _estimate(col, est, work, kk, 1, c, t, pbc, cp, told)
    var info = col.chol(c, cx, lf)
    if info != 0:
        raise Error("numpy.linalg.LinAlgError: The leading minor of order " + String(info) + " of B is not positive "
                    + "definite. The factorization of B could not be completed and no eigenvalues or eigenvectors "
                    + "were computed.")
    # the descending order of the eigh's ascending columns, per class (a plan list: row k c + i reads k c + c-1-i)
    var desc = List[Float32](capacity=kc)
    for k in range(kk):  # driver-loop: over the classes (the permutation's words)
        for i in range(c):  # driver-loop: the permutation's words
            desc.append(Float32(k * c + c - 1 - i))
    col.put(perm, desc)
    # wide [C_k]: word (i, k c + j) = C_k[i, j]
    col.copy2d(c, kk, c, cp, c, cc, 1, s1)
    col.trsm(c, kc, lf, s1, False)                                     # L^-1 C_k
    col.copy2d(c, kk, c, s1, 1, c, kc, s2)                             # wide [(L^-1 C_k)']
    col.trsm(c, kc, lf, s2, False)                                     # S_k = L^-1 C_k L^-T
    col.copy2d(kk, c, c, s2, c, kc, 1, sa)                             # stacked S_k
    col.copy2d(kk, c, c, s2, c, 1, kc, sb)                             # stacked S_k'
    col.combine(kcc, sa, Float32(0.5), sb, Float32(0.5), sb)           # (S + S') / 2, the old order of the terms
    if col.eigh(kk, c, sb, ew, ev) != 0:
        raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
    col.copy2d(c, kk, c, ev, c, cc, 1, ub)                             # wide [Y_k]
    col.trsm(c, kc, lf, ub, True)                                      # U = L^-T Y (columns, ascending)
    col.copy2d(kk, c, c, ub, c, 1, kc, vs)                             # U' (rows = eigenvectors, ascending)
    col.gather_rows(kc, c, vs, perm, sa)                               # descending: rows = V' before the norms
    col.copy2d(kk, c, c, sa, cc, 1, c, vs)                             # back to columns (c x c, column j = v_j)
    col.col_dot(kk, c, c, vs, cc, vs, cc, nq)                          # ||v_j||^2
    col.col_rscale(kk, c, c, vs, nq, vn)                               # V: unit columns
    col.matmul(kk, c, c, c, cx, 0, c, 1, vn, cc, c, 1, w, cc)          # Cx V
    col.col_dot(kk, c, c, vn, cc, w, cc, q)                            # q_j = v_j' Cx v_j
    col.copy2d(kk, c, c, w, cc, 1, c, at)                              # (Cx V)' : row j = A's column j times q_j
    col.scale_rows(kc, c, at, q, 0, Float32(1), at)                    # A' = rows divided by q_j
    col.copy2d(kk, nfl, c, vn, cc, 1, c, filt)                         # V[:, :nfilter]'
    col.copy2d(kk, nfl, c, at, cc, c, 1, pat)                          # A[:, :nfilter]'
    col.matmul(kk, nfl, t, c, filt, nfl * c, c, 1, pm, c * t, t, 1, evo, nfl * t)
    var fit = CspFitted()
    fit.told = told^
    fit.channels = c
    fit.rank = nfl
    fit.classes = kk
    fit.k = kk * nfl
    fit.filters = col.fetch(filt, kk * nfl * c)
    fit.patterns = col.fetch(pat, kk * nfl * c)
    fit.evokeds = col.fetch(evo, kk * nfl * t)
    return fit^


def csp_fit_on[B: CspColumn](mut col: B, req: CspRequest) raises -> CspFitted:
    """The fit (module note) on column `col`. Every stage is a launch of `col`; the driver's own loops are over the
    model's structure (classes, folds, filters), never over rows."""
    if req.kind == CSP_KIND_XDAWN:
        return xdawn_fit_on(col, req)
    csp_check_fit(req)
    var n = req.n
    var c = req.c
    var t = req.t
    var cc = c * c
    var spoc = req.kind == CSP_KIND_SPOC
    var kk = 1 if spoc else req.classes
    var epoch_mode = spoc or req.cov_est == CSP_COV_EPOCH
    var units = n if epoch_mode else kk
    # ---- the arena plan (every size bounded by the channel count: the rank is known after the first eigh)
    var A = _Arena()
    var n_ones = max(n, t)
    var ones = A.take(n_ones)
    var target = A.take(n)
    var epoch_beta = A.take(n)
    var cv_div = A.take(2 * units * CSP_SHRUNK_FOLDS)
    var grid = A.take(CSP_SHRUNK_GRID)
    var counts = A.take(kk)
    var nsamp = A.take(units)
    var g = A.take(n * cc)
    var est = g if epoch_mode else A.take(units * cc)
    var beta = A.take(units)
    var four = A.take(n * t) if req.reg == CSP_REG_LEDOIT_WOLF else -1
    var lam = A.take(units)
    var info = A.take(4 * units)
    var folds = CSP_SHRUNK_FOLDS
    var shr = req.reg == CSP_REG_SHRUNK
    # the estimates' subspaces (MNE `_compute_covariance_auto`: every estimate in its top-r eigenspace) exist only
    # when the rank may be below the channel count (the rank is known after the arena is laid out: sized for c)
    var may_reduce = req.rank != CSP_RANK_FULL and (req.rank < 0 or req.rank < c)
    var rk = A.take(units)
    var unb = A.take(units)
    var empc = A.take(units * cc) if may_reduce else -1
    var bw = A.take(units * c) if may_reduce else -1
    var bv = A.take(units * cc) if may_reduce else -1
    var bas = A.take(units * cc) if may_reduce else -1
    var bt = A.take(units * cc) if may_reduce else -1
    var sub_sums = A.take(units * cc) if may_reduce else -1
    var ydata = A.take(n * c * t) if may_reduce and (shr or req.reg == CSP_REG_LEDOIT_WOLF) else -1
    var cv_te = A.take(units * folds * cc) if shr else -1
    var cv_tr = A.take(units * folds * cc) if shr else -1
    var cv_e = A.take(units * folds * c) if shr else -1
    var cv_v = A.take(units * folds * cc) if shr else -1
    var cv_rot = A.take(units * folds * cc) if shr else -1
    var cv_dt = A.take(units * folds * c) if shr else -1
    var classes_cov = A.take(2 * cc if spoc else kk * cc)
    var mean_cov = A.take(cc)
    var mw = A.take(c)
    var mv = A.take(cc)
    var p = A.take(cc)            # the rank projector's rows (r x C)
    var pc = A.take(kk * cc)      # P C_k (r x C) scratch
    var red = A.take(kk * cc)     # the projected covariances (r x r)
    var bm = A.take(cc)
    var lf = A.take(cc)
    var s1 = A.take(cc)
    var s2 = A.take(cc)
    var ew = A.take(c)
    var ev = A.take(cc)
    var vpp = A.take(cc)          # V'' (r x r, filters as columns)
    var coef = A.take(4)
    var wmean = A.take(cc)
    var probs = A.take(kk)
    var tmp = A.take(kk * cc)
    var quad = A.take(kk * c)
    var mi = A.take(c)
    var vfull = A.take(cc)        # V = P' V'' (C x r)
    var vt = A.take(cc)           # V' (r x C)
    var perm = A.take(c)
    var filters = A.take(cc)
    var wp = A.take(cc)           # W'' P (r x C)
    var q = A.take(cc)            # V'' ' W'' P (r x C)
    var wv = A.take(cc)           # W'' V'' (r x r)
    var gm = A.take(cc)           # V'' ' W'' V'' (r x r)
    var lg = A.take(cc)
    var pat0 = A.take(cc)
    var patterns = A.take(cc)
    var nk = min(req.n_components, c)
    var feats = A.take(n * nk)
    var fmean = A.take(nk)
    var fstd = A.take(nk)
    col.begin(A.top)
    # ---- the plan's constant words: ones (the class sizes' fold, the row sums) and, for SPoC, the target
    col.put(ones, List[Float32](length=n_ones, fill=Float32(1)))
    if spoc:
        col.load(target, req.y, n)
        # MNE 1.13.2 SPoC.fit runs CSP._validate_params (mne/decoding/csp.py:862 -> :230-236): classes_ =
        # np.unique(y) and ONE distinct target value is refused, before any covariance (csp-fix, 2026-12-06: was the
        # population std of y tested after the estimates, in other words, and a constant y whose float32 mean rounds
        # away from its value has std > 0 and was accepted). y - y[0] (1 y_i + (-y0) 1: both products exact, the
        # difference of equal words exactly 0) is all zeros exactly when y holds one value: its mean and std both 0.
        # Once per fit: one n-word launch, one n-word stats launch, two small downloads.
        var y0 = col.fetch(target, 1)
        col.combine(n, target, Float32(1), ones, Float32(0) - y0[0], epoch_beta)   # epoch_beta: unused by SPoC
        col.col_stats(n, 1, epoch_beta, coef + 2, coef + 3)
        var spread = col.fetch(coef + 2, 2)
        if spread[0] == Float32(0) and spread[1] == Float32(0):
            raise Error("ValueError: y should be a 1d array with more than two classes, but got 1 class from y")
    if shr:
        var gw = List[Float32](capacity=CSP_SHRUNK_GRID)
        for gi in range(CSP_SHRUNK_GRID):  # driver-loop: the method's shrinkage grid (30 constants)
            gw.append(csp_shrunk_grid(gi))
        col.put(grid, gw)
    # ---- 1. every epoch's Gram, one launch
    col.gram(n, c, t, -1, g)
    # ---- the class sizes (CSP) and the sample counts of the estimates
    if not spoc:
        col.fold(ones, 1, n, kk, True, -1, -1, Float32(1), counts)
    var cnt = col.fetch(counts, kk) if not spoc else List[Float32](length=1, fill=Float32(n))
    for k in range(kk):  # driver-loop: over the classes (an empty class is no class: the codes are 0 .. K-1)
        if cnt[k] < Float32(1):
            raise Error("ValueError: n_classes must be >= 2.")
    # the sample count of every estimate: an epoch's T (the same word for every epoch), a class's N_k T
    var ns_words = List[Float32](length=units, fill=Float32(t))
    if not epoch_mode:
        for u in range(units):  # driver-loop: over the classes (a plan list)
            ns_words[u] = Float32(Int(cnt[u]) * t)
    col.put(nsamp, ns_words)
    # ---- 2. the empirical estimates (assume_centered): concat sums each class's Grams; epoch takes G_e itself
    if not epoch_mode:
        col.fold(g, cc, n, kk, True, -1, -1, Float32(1), est)
    # ---- the rank (AUDIT FIX, audit-new-csp: float64 words, module note "the data rank"). CSP: MNE
    # `_compute_rank_raw_array` of all the data, one rank for every estimate; SPoC: each epoch's own (its
    # `_regularized_covariance` gets rank=self.rank and no info, so the rank is estimated per epoch)
    var ranks = List[Int](length=1, fill=c)
    if req.rank == CSP_RANK_ESTIMATE:
        ranks = col.rank64(n, c, t, not spoc)
    elif req.rank != CSP_RANK_FULL:
        ranks[0] = csp_rank_of(c, req.rank)
    var rk_words = List[Float32](capacity=units)
    var unb_words = List[Float32](capacity=units)
    var d = 1
    for u in range(units):  # driver-loop: over the estimates (a plan list)
        var ru = max(ranks[u] if len(ranks) > 1 else ranks[0], 1)
        rk_words.append(Float32(ru))
        d = max(d, ru)
        # MNE `_compute_covariance_auto`: `cov *= data.shape[0] / (data.shape[0] - 1)` for every method (AUDIT FIX,
        # audit-new-csp: missing): the estimate divided by (n - 1) / n, the factor rounded once from float64
        var ns = Float64(Int(ns_words[u]))
        unb_words.append(Float32((ns - 1.0) / ns))
    col.put(rk, rk_words)
    col.put(unb, unb_words)
    var reduced = False
    for u in range(units):  # driver-loop: over the estimates' rank words (a plan list)
        if Int(rk_words[u]) < c:
            reduced = True
    if reduced and not may_reduce:
        raise Error("RuntimeError: CSP: the plan laid out no subspace for rank " + String(d) + " < " + String(c))
    # SPoC on rank-deficient data (an average reference): every epoch's estimate lies in its own rank-r subspace, so
    # C, their mean, is singular up to rounding. MNE 1.13.2 does not refuse it and does not project it: SPoC's
    # restr_type defaults to None (mne/decoding/csp.py:777), so `_handle_restr_mat` returns None
    # (mne/decoding/_ged.py:17-18) and `_smart_ged` calls scipy.linalg.eigh(Cz, C) on the channels
    # (_ged.py:43-45); C passes `_validate_covariances`' positive SEMI-definite test (mne/decoding/base.py:381-388),
    # and LAPACK's Cholesky of C refuses only on a pivot that is not > 0, which a rounding-level pivot may or may not
    # be. Mojolearn does the same: the Cholesky below decides, in scipy's words (csp-fix, 2026-12-06: removed the
    # refusal audit-new-csp added here on reasoning, "scipy's eigh refuses B", which MNE 1.13.2 does not do: its fit
    # on the average-referenced fixture data returned filters). The component along the null direction is then
    # rounding-determined on both sides (tools/oracle/gen_signal_csp.py, case avg_ref_oas, NULLDIR).
    # the decomposition's rank: CSP's one data rank (SPoC, and CSP with restr_type None, decompose in the channels)
    var whole = spoc or req.whole
    var r = c if whole else d
    # ---- 3. the regularized estimates, each in its rank-r_u subspace (MNE `_compute_covariance_auto`): with a
    # rank below the channels, B_u = the top r_u eigenvectors of the estimate's own empirical covariance, the sums
    # B_u' G B_u, the estimator there, and B_u S B_u' back; the empirical estimate is truncated the same way
    var est_d = est               # the estimates' sums, d x d
    var src = -1                  # the data the estimators read (X, or its projection into the subspaces)
    if reduced:
        col.scale_rows(units, cc, est, nsamp, 0, Float32(1), empc)
        if col.eigh(units, c, empc, bw, bv) != 0:
            raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
        col.basis(units, c, d, bv, rk, bas)
        var cd = c * d
        col.matmul(units, c, d, c, est, cc, c, 1, bas, cd, d, 1, bt, cd)            # G_u B_u      (c x d)
        col.matmul(units, d, d, c, bas, cd, 1, d, bt, cd, d, 1, sub_sums, d * d)    # B_u' G_u B_u (d x d)
        est_d = sub_sums
        if ydata >= 0:
            col.project_basis(n, c, t, d, bas, not epoch_mode, ydata)
            src = ydata
    var dd = d * d
    if shr:
        # the held-out folds' Grams, train = total - held out, each over its sample count
        col.range_gram(units, folds, d, t, not epoch_mode, kk, counts, src, cv_te)
        # train = the estimate's sums - the fold's held-out sums (one launch over every (unit, fold) word)
        col.cv_train(units, folds, dd, est_d, cv_te, cv_tr)
        # the divisors: per (unit, fold) the train and test sample counts. An epoch's counts are the same for
        # every epoch (T samples), so they are one period of `folds` words; a class's are listed per class.
        var period = folds if epoch_mode else 0
        var listed = folds if epoch_mode else units * folds
        var divs = List[Float32](capacity=2 * listed)
        for half in range(2):  # driver-loop: the train counts, then the test counts
            for i in range(listed):  # driver-loop: over the classes' folds (or one epoch's): a plan list
                var nu = t if epoch_mode else Int(ns_words[i // folds])
                var b = csp_kfold_bounds(nu, folds, i % folds)
                var held = b[1] - b[0]
                divs.append(Float32(nu - held) if half == 0 else Float32(held))
        col.put(cv_div, divs)
        col.scale_rows(units * folds, dd, cv_tr, cv_div, period, Float32(1), cv_tr)
        col.scale_rows(units * folds, dd, cv_te, cv_div + listed, period, Float32(1), cv_te)
        if col.eigh(units * folds, d, cv_tr, cv_e, cv_v) != 0:
            raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
        # dt_i = u_i' S_test u_i: (S_test U) then the column dots with U
        col.matmul(units * folds, d, d, d, cv_te, dd, d, 1, cv_v, dd, d, 1, cv_rot, dd)
        col.col_dot(units * folds, d, d, cv_v, dd, cv_rot, dd, cv_dt)
        col.cv_scores(units, folds, d, cv_e, cv_dt, grid, rk, lam)
    elif req.reg == CSP_REG_FIXED:
        col.put(lam, List[Float32](length=units, fill=Float32(req.reg_value)))
    if req.reg == CSP_REG_LEDOIT_WOLF:
        col.fourth(n, d, t, src, four)
        # beta_ of each estimate: the sum of its samples' terms (an epoch: its T times, ascending; a class: its
        # epochs' sums, epochs ascending). The row sums are a product with the ones vector (t <= len(ones)).
        if epoch_mode:
            col.matmul(n, 1, 1, t, four, t, t, 1, ones, 0, 1, 0, beta, 1)
        else:
            col.matmul(n, 1, 1, t, four, t, t, 1, ones, 0, 1, 0, epoch_beta, 1)
            col.fold(epoch_beta, 1, n, kk, True, -1, -1, Float32(1), beta)
    # the empirical covariance of each estimate (in its subspace): its sums over its sample count
    col.scale_rows(units, dd, est_d, nsamp, 0, Float32(1), est_d)
    if req.reg != CSP_REG_EMPIRICAL:
        col.shrink(units, d, rk, req.reg, est_d, lam, beta, nsamp, info)
    var emp = est
    if reduced:
        # back to the channels: B_u S_u B_u' (MNE `np.dot(eigvec.T, np.dot(cov, eigvec))`)
        var cd = c * d
        col.matmul(units, c, d, d, bas, cd, d, 1, est_d, dd, d, 1, bt, cd)          # B_u S_u   (c x d)
        col.matmul(units, c, c, d, bt, cd, d, 1, bas, cd, 1, d, emp, cc)            # (B_u S_u) B_u'
    # MNE's unbiasing, n / (n - 1)
    col.scale_rows(units, cc, emp, unb, 0, Float32(1), emp)
    # ---- the class (or SPoC) covariances
    var covs = classes_cov
    if spoc:
        # z = (y - mean) / std (population): the target words, then C = mean_e R_e, Cz = mean_e z_e R_e
        col.col_stats(n, 1, target, coef, coef + 1)
        var ms = col.fetch(coef, 2)
        if not (ms[1] > Float32(0)):
            # not MNE's (its one-value refusal is above, before any work): reached only when y holds two or more
            # values whose float32 variance underflows, where z = (y - mean) / std would divide by zero
            raise Error("ValueError: SPoC: the target's float32 variance underflows to zero; z-scoring y would "
                        + "divide by zero")
        col.combine(n, target, Float32(1) / ms[1], ones, Float32(0) - ms[0] / ms[1], target)
        col.fold(emp, cc, n, 1, False, -1, -1, Float32(n), covs + cc)            # C
        col.fold(emp, cc, n, 1, False, target, -1, Float32(n), covs)             # Cz
    elif epoch_mode:
        col.fold(emp, cc, n, kk, True, -1, counts, Float32(1), covs)
    else:
        covs = emp
    if req.norm_trace and not spoc:
        col.trace_norm(kk, c, covs)
    var nmat = 2 if spoc else kk
    # ---- 4. the rank projection (MNE `_smart_eigh` of the classes' mean covariance; SPoC does not project)
    var work = covs
    var r2 = c
    if reduced and not whole:
        r2 = r
        col.fold(covs, cc, kk, 1, False, -1, -1, Float32(kk), mean_cov)
        if col.eigh(1, c, mean_cov, mw, mv) != 0:
            raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
        # P (r x C): the top-r eigenvectors as rows, ascending (sub_vec[mask])
        col.copy2d(1, r, c, mv + (c - r), 0, 1, c, p)
        # red_k = P C_k P'
        col.matmul(kk, r, c, c, p, 0, c, 1, covs, cc, c, 1, pc, r * c)
        col.matmul(kk, r, r, c, pc, r * c, c, 1, p, 0, 1, c, red, r * r)
        work = red
    var rr = r2 * r2
    # ---- 5. the decomposition into V'' (r2 x r2, filters as columns) and its metric W''
    var evals = List[Float32]()
    var mis = List[Float32]()
    var metric = bm
    var wide = False  # lane w50-core: the float64 decomposition ran (it wrote the patterns too)
    if nmat == 2:
        # A = C_0 (SPoC: Cz), B = C_0 + C_1 (SPoC: C)
        var a_m = work
        if spoc:
            col.copy2d(1, r2, r2, work + rr, 0, r2, 1, bm)
        else:
            col.combine(rr, work, Float32(1), work + rr, Float32(1), bm)
        var info_b = col.chol(r2, bm, lf)
        if info_b != 0 and not spoc and not reduced and req.reg == CSP_REG_EMPIRICAL:
            # lane w50-core (THE FLOAT64 TWO-CLASS DECOMPOSITION, section note above `csp_ged64_serial`): B's float32
            # words cannot carry its smallest eigenvalue (the rank64 case: ~1e-8 of the largest), where MNE's float64
            # fit returns filters; the same float32 words refuse on every column, so every column takes this path.
            # The regularized and projected forms keep the refusal below (their estimates are not formed here)
            info_b = col.ged64(n, c, t, epoch_mode, req.norm_trace, ew, vpp, pat0)
            if info_b == CSP_GED64_NO_EIG:
                raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
            if info_b == CSP_GED64_NO_GRAM:
                raise Error("numpy.linalg.LinAlgError: SVD did not converge")
            wide = info_b == 0
        if info_b != 0:
            raise Error("numpy.linalg.LinAlgError: The leading minor of order " + String(info_b) + " of B is not "
                        + "positive definite. The factorization of B could not be completed and no eigenvalues or "
                        + "eigenvectors were computed.")
        if not wide:
            # S = L^-1 A L^-T: L^-1 A, transposed, L^-1 again, then symmetrized
            col.copy2d(1, r2, r2, a_m, 0, r2, 1, s1)
            col.trsm(r2, r2, lf, s1, False)
            col.copy2d(1, r2, r2, s1, 0, 1, r2, s2)
            col.trsm(r2, r2, lf, s2, False)
            col.copy2d(1, r2, r2, s2, 0, 1, r2, s1)
            col.combine(rr, s2, Float32(0.5), s1, Float32(0.5), s1)
            if col.eigh(1, r2, s1, ew, ev) != 0:
                raise Error("numpy.linalg.LinAlgError: Eigenvalues did not converge")
            col.trsm(r2, r2, lf, ev, True)
            col.copy2d(1, r2, r2, ev, 0, r2, 1, vpp)
        evals = col.fetch(ew, r2)
    else:
        # MNE `_ajd_pham`, then `_normalize_eigenvectors` under the weighted mean covariance
        var wts = List[Float32](capacity=kk)
        var wsum = Float32(0)
        for k in range(kk):  # driver-loop: over the classes
            var wk = Float32(c) if not epoch_mode else cnt[k]
            wts.append(wk)
            wsum += wk
        var pr = List[Float32](capacity=kk)
        for k in range(kk):  # driver-loop: over the classes
            pr.append(wts[k] / wsum)
        col.put(probs, pr)
        col.fold(work, rr, kk, 1, False, probs, -1, Float32(1), wmean)
        metric = wmean
        var eye = List[Float32](length=rr, fill=Float32(0))
        for i in range(r2):  # driver-loop: the identity's diagonal (a plan list)
            eye[i * r2 + i] = Float32(1)
        col.put(s2, eye)
        col.copy2d(kk, r2, r2, work, rr, r2, 1, tmp)     # pham consumes its matrices: a copy
        col.pham(kk, r2, tmp, s2, coef)
        col.copy2d(1, r2, r2, s2, 0, 1, r2, s1)          # V'' = V' (filters as columns)
        col.matmul(1, r2, r2, r2, metric, 0, r2, 1, s1, 0, r2, 1, wv, 0)
        col.col_dot(1, r2, r2, s1, 0, wv, 0, quad)
        col.col_rscale(1, r2, r2, s1, quad, vpp)
        # the mutual information: t_kj = v_j' C_k v_j
        col.matmul(kk, r2, r2, r2, work, rr, r2, 1, vpp, 0, r2, 1, tmp, rr)
        col.col_dot(kk, r2, r2, vpp, 0, tmp, rr, quad)
        col.mutual_info(kk, r2, quad, probs, mi)
        mis = col.fetch(mi, r2)
    var ix = csp_order(req, evals, mis)
    var perm_words = List[Float32](capacity=r2)
    for i in range(r2):  # driver-loop: over the filters (the order, a plan list)
        perm_words.append(Float32(ix[i]))
    col.put(perm, perm_words)
    # ---- 6. filters_ = (P' V'')[:, ix]' ; patterns_ = ((V'' ' W'' V'')^-1 V'' ' W'' P)[ix, :]
    if reduced and not whole:
        col.matmul(1, c, r2, r2, p, 0, 1, c, vpp, 0, r2, 1, vfull, 0)   # V = P' V'' (C x r)
        col.copy2d(1, r2, c, vfull, 0, 1, r2, vt)                       # V' (r x C)
        col.matmul(1, r2, c, r2, metric, 0, r2, 1, p, 0, c, 1, wp, 0)   # W'' P (r x C)
    else:
        col.copy2d(1, r2, c, vpp, 0, 1, r2, vt)
        col.copy2d(1, r2, c, metric, 0, c, 1, wp)
    col.gather_rows(r2, c, vt, perm, filters)
    if not wide:
        # (lane w50-core: the float64 decomposition wrote pat0 itself, in float64 words: V'' is normalized under the
        # float64 B, which float32's W'' could not carry)
        col.matmul(1, r2, c, r2, vpp, 0, 1, r2, wp, 0, c, 1, q, 0)         # V'' ' (W'' P)
        col.matmul(1, r2, r2, r2, metric, 0, r2, 1, vpp, 0, r2, 1, wv, 0)
        col.matmul(1, r2, r2, r2, vpp, 0, 1, r2, wv, 0, r2, 1, gm, 0)       # V'' ' W'' V''
        col.copy2d(1, r2, r2, gm, 0, 1, r2, s2)
        col.combine(rr, gm, Float32(0.5), s2, Float32(0.5), gm)             # symmetrized
        var info_g = col.chol(r2, gm, lg)
        if info_g != 0:
            raise Error("numpy.linalg.LinAlgError: SVD did not converge")
        col.copy2d(1, r2, c, q, 0, c, 1, pat0)
        col.trsm(r2, c, lg, pat0, False)
        col.trsm(r2, c, lg, pat0, True)
    col.gather_rows(r2, c, pat0, perm, patterns)
    # ---- 7. the training features: mean band power of the first k filters, then mean_ and std_
    var k_used = min(req.n_components, r2)
    col.power(n, c, t, k_used, filters, feats)
    col.col_stats(n, k_used, feats, fmean, fstd)
    var fit = CspFitted()
    fit.channels = c
    fit.rank = r2
    fit.classes = kk if not spoc else 0
    fit.k = k_used
    fit.filters = col.fetch(filters, r2 * c)
    fit.patterns = col.fetch(patterns, r2 * c)
    fit.mean = col.fetch(fmean, k_used)
    fit.std = col.fetch(fstd, k_used)
    if len(evals) > 0:
        var ordered = List[Float32](capacity=r2)
        for i in range(r2):  # driver-loop: over the filters
            ordered.append(evals[ix[i]])
        fit.eigenvalues = ordered^
    return fit^


struct CspTransform(Copyable, Movable):
    """One transform (or fit_transform's output) of a fitted state: the state's words and the call's views."""
    var n: Int
    var c: Int
    var t: Int
    var k: Int
    var into: Int
    var log: Bool
    var filters: Int
    var mean: Int
    var std: Int
    var dst: Int

    def __init__(out self):
        self.n = 0
        self.c = 0
        self.t = 0
        self.k = 0
        self.into = CSP_INTO_POWER
        self.log = True
        self.filters = 0
        self.mean = 0
        self.std = 0
        self.dst = 0


def csp_transform_on[B: CspColumn](mut col: B, req: CspTransform, filters: List[Float32], mean: List[Float32],
                                   std: List[Float32]) raises:
    """MNE CSP.transform on column `col` into the caller's float32 words at req.dst: average_power (N x k: log, or
    standardized) or csp_space (N x k x T)."""
    var A = _Arena()
    var f = A.take(req.k * req.c)
    var m = A.take(req.k)
    var s = A.take(req.k)
    var words = req.n * req.k if req.into == CSP_INTO_POWER else req.n * req.k * req.t
    var raw = A.take(words)
    var out = A.take(words)
    col.begin(A.top)
    var fk = List[Float32](capacity=req.k * req.c)
    for i in range(req.k * req.c):  # driver-loop: the first k filters' words (model words, once per call)
        fk.append(filters[i])
    col.put(f, fk)
    if req.into == CSP_INTO_SPACE:
        col.project(req.n, req.c, req.t, req.k, f, raw)
        col.finish(raw, words, req.dst)
        return
    col.power(req.n, req.c, req.t, req.k, f, raw)
    if not req.log:
        col.put(m, mean)
        col.put(s, std)
    col.features(req.n, req.k, raw, req.log, m, s, out)
    col.finish(out, words, req.dst)


def csp_inverse_host(x: Int, n: Int, k: Int, c: Int, patterns: List[Float32], dst: Int) raises:
    """MNE CSP.inverse_transform on the host column: dst[e, a, j] = X[e, j] patterns_[j, a] (N x C x k, row-major; one
    product a word), across the cores by epoch. A GPU's: signal/device/csp_device.mojo `csp_inverse_device`."""
    var xp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=x)
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst)
    var pp = patterns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def task(e: Int) {imm xp, imm dp, imm pp, imm k, imm c}:
        for a in range(c):  # the channels
            for j in range(k):  # the components
                dp[unsafe_offset=(e * c + a) * k + j] = mul(xp[unsafe_offset=e * k + j], pp[unsafe_offset=j * c + a])

    host_parallelize(task, n, 4 * n * c * k)
    _ = len(patterns)


# ---------------------------------------------------------------- the epochs' covariances as a function

#: pyriemann.utils.covariance.covariances' estimators (`estimator=`): these and Xdawn's, XD_SCH .. XD_MCD_FIT
comptime COVS_SCM = 0    # centred X X' / T (pyriemann 0.12 covariance_scm, assume_centered=False)
comptime COVS_COV = 1    # np.cov: centred, divisor T - 1 (the default)
comptime COVS_LWF = 2    # sklearn ledoit_wolf(X.T): centred, divisor T, Ledoit-Wolf shrinkage
comptime COVS_OAS = 3    # sklearn oas(X.T)
comptime COVS_CORR = 4   # np.corrcoef


def csp_covariances_check(estimator: Int) raises:
    """Whether the code is an estimator's (the schema's enum refused every other name)."""
    if estimator < 0 or estimator >= XD_ESTIMATORS:
        raise Error("RuntimeError: covariances: unknown estimator code " + String(estimator))


def csp_covariances_on[B: CspColumn](mut col: B, n: Int, c: Int, t: Int, estimator: Int, dst_addr: Int
                                       ) raises -> CspTold:
    """pyriemann.utils.covariance.covariances(X, estimator) of N epochs x C channels x T times into the caller's
    float32 N x C x C words: every epoch centred first, for every estimator (`center`; pyriemann 0.12's covariance_scm
    centres too: assume_centered=False, the weights 1 / T: native-fix2, was no centring for 'scm', 80 words off the
    oracle), then Xdawn's one estimator body (`_estimate`), each epoch a matrix of its own. The same operations on every
    column."""
    csp_covariances_check(estimator)
    var cc = c * c
    var A = _Arena()
    var g = A.take(n * cc)
    # the ones an estimator folds with: a time each, a channel each, a sample of every epoch each
    var one_count = 0
    if estimator == COVS_LWF:
        one_count = t
    elif estimator == XD_SCH:
        one_count = c
    elif estimator == XD_STU:
        one_count = n * t
    var ones = A.take(one_count)
    var work = _EstimateWork(A, estimator, ones, n, n, c, t, False)
    col.begin(A.top)
    if one_count > 0:
        col.put(ones, List[Float32](length=one_count, fill=Float32(1)))
    col.center(n, c, t, False)
    var told = CspTold(0, 0)
    _estimate(col, estimator, work, n, 1, c, t, -1, g, told)
    col.finish(g, n * cc, dst_addr)
    return told^
