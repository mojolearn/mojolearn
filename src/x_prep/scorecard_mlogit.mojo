# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INFERENCE OF A CLASS-WEIGHTED OR MULTINOMIAL LOGISTIC FIT (lane w1047, 2026-12-28): the units of SC_OP_MLOGIT, which both
columns run (x_prep/host/scorecard_host.mojo, x_prep/scorecard_device.mojo). The unweighted two-class fit keeps SC_OP_LOGIT.

THE MODEL. K classes, k regressors z (the intercept first), and J = K - 1 rows of parameters t_1 .. t_J, each the contrast of a
class with the first: eta_0 = 0, eta_j = z . t_j, p = softmax(eta). These are statsmodels' MNLogit parameters. scikit-learn's
multinomial fit has a row per class, b_0 .. b_J, and t_j = b_j - b_0 (survival/scorecard_fn_entry.mojo forms them); for two
classes its one row is t_1 itself. m = J k parameters, row after row.

THE INFORMATION. Entry ((j, a), (l, b)) is the sum over the records of w p_j (1{j = l} - p_l) z_a z_b, w the weight of the
record's class. THE PENALTY of an L2 fit: over b it is lam / 2 times the sum of the squares, and at the fit the b sum to 0 in
every feature, so over t it is lam / 2 (sum_j |t_j|^2 - |sum_j t_j|^2 / K), whose second derivative is lam (1{j = l} - 1 / K) on
each feature: `lam_same` and `lam_cross`. For two classes scikit-learn penalizes t_1 itself: lam and nothing. Its 'liblinear'
solver penalizes the intercept as well, as the coefficient of a column that holds intercept_scaling: the second derivative there is
lam / intercept_scaling^2, `lam_first` (0 for every other solver; lane w1091).

THE MEAT of the robust covariances is the sum of the squares of the records' scores w (1{y = j} - p_j) z_a, as statsmodels'
`cov_white_simple` forms it from `score_obs`; HC1 multiplies by n / (n - m); HC2, HC3: `sc_mlogit_leverage_unit`.

WEIGHTS follow statsmodels' GLM with `var_weights`: the log-likelihood terms are multiplied by them, the constant-only model is
the weighted class shares', and the count of records stays n."""
from checks.numerics import ftz
from core.step_words import StepInt32s, StepWords  # a word by its place: the raw pointer is touched there alone
from x_prep.prims import add, sub, mul, div, logf, expf
from x_prep.scorecard import (
    ScF, ScI, SC_COV_HC2, SC_LOGIT_CHUNK, _entry_ab, _z, sc_logit_chunks, sc_logit_cov, sc_logit_entries,
    sc_logit_factor_unit, sc_logit_leveraged, sc_logit_scalars, sc_logit_statistics,
)

comptime _Words = StepWords[DType.float32]
comptime ScInts = MutPointer[Int, MutUntrackedOrigin]
comptime ScReals = MutPointer[Float64, MutUntrackedOrigin]


@always_inline
def _int(words: ScInts, k: Int) -> Int:
    return words[unsafe_offset=k]


@fieldwise_init
struct MlogitCall(ImplicitlyCopyable, Movable):
    """SC_OP_MLOGIT's words, read once a call by both columns: the sizes, the penalty's two parts, the level, the constant-only
    log-likelihood, the intercept's penalty, and the addresses of the four inputs and the four answers."""
    var n: Int
    var pf: Int
    var icpt: Int
    var cov_type: Int
    var rows_of: Int
    var lam_same: Float32
    var lam_cross: Float32
    var alpha: Float32
    var llnull: Float32
    var lam_first: Float32
    var x: Int
    var y: Int
    var beta: Int
    var weights: Int
    var vec: Int
    var cov: Int
    var scalars: Int
    var status: Int


def sc_mlogit_call(a: ScInts, p: ScInts, f: ScReals) -> MlogitCall:
    var reals = StepWords[DType.float64](f)
    return MlogitCall(
        _int(p, 0), _int(p, 1), _int(p, 2), _int(p, 3), _int(p, 4), Float32(reals.load(0)), Float32(reals.load(1)),
        Float32(reals.load(2)), Float32(reals.load(3)), Float32(reals.load(4)), _int(a, 0), _int(a, 1), _int(a, 2), _int(a, 3), _int(a, 4), _int(a, 5),
        _int(a, 6), _int(a, 7),
    )


@always_inline
def sc_mlogit_stride(J: Int) -> Int:
    """The words of a record: its weight, its weighted log-likelihood, J probabilities, J weighted residuals."""
    return 2 * J + 2


@always_inline
def sc_mlogit_units(m: Int, n: Int, robust: Bool) -> Int:
    """The entries a chunk is summed for: the information, the meat (robust) and the log-likelihood."""
    return sc_logit_entries(m) * (2 if robust else 1) + 1


def sc_mlogit_row_unit(i: Int, x: ScF, y: ScI, beta: ScF, weights: ScF, pf: Int, icpt: Int, J: Int, wrow: ScF):
    """Record i's words. The largest eta is taken out before the exponentials, so none overflows."""
    var k = pf + icpt
    var row = _Words(wrow)
    var at = sc_mlogit_stride(J) * i
    var yi = Int(StepInt32s(y).load(i))
    var top = Float32(0)  # (the first class's eta)
    for j in range(J):
        var eta = Float32(0)
        for a in range(k):
            eta = add(eta, mul(_z(x, i, pf, icpt, a), _Words(beta).load(j * k + a)))
        row.store(at + 2 + j, eta)
        if eta > top:
            top = eta
    var own = row.load(at + 1 + yi) if yi > 0 else Float32(0)
    var total = expf(sub(Float32(0), top))
    for j in range(J):
        var share = expf(sub(row.load(at + 2 + j), top))
        row.store(at + 2 + j, share)  # (in eta's place: its probability is over the total below)
        total = add(total, share)
    var w = ftz(_Words(weights).load(yi))
    row.store(at, w)
    row.store(at + 1, mul(w, sub(sub(own, top), logf(total))))
    for j in range(J):
        var p = div(row.load(at + 2 + j), total)
        row.store(at + 2 + j, p)
        row.store(at + 2 + J + j, mul(w, sub(Float32(1) if yi == j + 1 else Float32(0), p)))


def sc_mlogit_part_unit(t: Int, x: ScF, pf: Int, icpt: Int, n: Int, J: Int, robust: Bool, wrow: ScF, part: ScF):
    """t = ent * chunks + c: chunk c's partial of entry ent, in `sc_logit_fold_unit`'s order: the information, the meat, the
    log-likelihood."""
    var k = pf + icpt
    var m = J * k
    var ne = sc_logit_entries(m)
    var nch = sc_logit_chunks(n)
    var stride = sc_mlogit_stride(J)
    var ent = t // nch
    var c = t - ent * nch
    var lo = c * SC_LOGIT_CHUNK
    var hi = min(lo + SC_LOGIT_CHUNK, n)
    var row = _Words(wrow)
    var acc = Float32(0)
    if ent == sc_mlogit_units(m, n, robust) - 1:
        for i in range(lo, hi):
            acc = add(acc, row.load(stride * i + 1))
        _Words(part).store(t, acc)
        return
    var is_meat = ent >= ne
    var ab = _entry_ab(ent - ne if is_meat else ent, m)
    var j = ab[0] // k
    var l = ab[1] // k
    var za = ab[0] - j * k
    var zb = ab[1] - l * k
    var same = Float32(1) if j == l else Float32(0)  # (which sum this is, and whether of one class: once a chunk, not a record)
    if is_meat:
        for i in range(lo, hi):
            var at = stride * i
            var term = mul(row.load(at + 2 + J + j), row.load(at + 2 + J + l))
            acc = add(acc, mul(term, mul(_z(x, i, pf, icpt, za), _z(x, i, pf, icpt, zb))))
    else:
        for i in range(lo, hi):
            var at = stride * i
            var term = mul(mul(row.load(at), row.load(at + 2 + j)), sub(same, row.load(at + 2 + l)))
            acc = add(acc, mul(term, mul(_z(x, i, pf, icpt, za), _z(x, i, pf, icpt, zb))))
    _Words(part).store(t, acc)


def sc_mlogit_factor_unit(pf: Int, icpt: Int, J: Int, lam_same: Float32, lam_cross: Float32, lam_first: Float32, hmat: ScF,
                          work: ScF, status: ScI):
    """The penalty on the information, and `sc_logit_factor_unit`'s factor of the sum.
    One unit, once a call: the penalty stays in hmat.
    """
    var k = pf + icpt
    var m = J * k
    for j in range(J):
        for l in range(J):
            var lam = lam_same if j == l else lam_cross
            for a in range(icpt, k):
                var e = (j * k + a) * m + l * k + a
                _Words(hmat).store(e, add(_Words(hmat).load(e), lam))
        if icpt != 0:
            var own = j * k * (m + 1)  # (the intercept's own entry)
            _Words(hmat).store(own, add(_Words(hmat).load(own), lam_first))
    sc_logit_factor_unit(m, 0, Float32(0), hmat, work, status)  # (the penalty is in hmat; adding 0 moves no word of a diagonal)


def sc_mlogit_leverage_unit(i: Int, x: ScF, pf: Int, icpt: Int, cov_type: Int, work: ScF, wrow: ScF):
    """Record i's weighted residual as the meat of HC2 or HC3 takes it (`sc_logit_leveraged`), for two classes: the record's
    weight in the regression the fit ends on is w p (1 - p)."""
    var row = _Words(wrow)
    var at = sc_mlogit_stride(1) * i
    var p = row.load(at + 2)
    var weight = mul(mul(row.load(at), p), sub(Float32(1), p))
    row.store(at + 3, sc_logit_leveraged(i, x, pf, icpt, cov_type, work, weight, row.load(at + 3)))


def sc_mlogit_solve_unit(pf: Int, icpt: Int, n: Int, J: Int, cov_type: Int, lam_same: Float32, lam_cross: Float32,
                         lam_first: Float32, alpha: Float32, llnull: Float32, beta: ScF, hmat: ScF, mmat: ScF, work: ScF, out_vec: ScF,
                         out_cov: ScF, sc: ScF, status: ScI, freedom: ScI):
    """The factor (`sc_mlogit_factor_unit`; HC2 and HC3 have run it already, for the leverages), then `sc_logit_solve_unit`'s
    covariance and statistics over the m parameters. sc[0] holds the log-likelihood; the p-values are finished by the stage
    behind, as that unit's."""
    var k = pf + icpt
    var m = J * k
    if cov_type < SC_COV_HC2:
        sc_mlogit_factor_unit(pf, icpt, J, lam_same, lam_cross, lam_first, hmat, work, status)
    if StepInt32s(status).load(0) != Int32(0):
        return
    sc_logit_cov(m, n, cov_type, mmat, work, out_cov)
    sc_logit_statistics(m, alpha, beta, out_cov, out_vec)
    sc_logit_scalars(m, n, J * (k - 1), _Words(sc).load(0), llnull, sc, freedom)
    StepInt32s(status).store(0, Int32(0))
