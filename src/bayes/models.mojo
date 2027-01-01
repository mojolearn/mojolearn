# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The built-in target densities of the Bayesian sampling family (lane nf-mcmc, 2026-12-01): ONE body per model for
the log density and its gradient, called by every sampler on the host column and in every device kernel.

Every model is written on its UNCONSTRAINED parameters theta (a scale parameter is its logarithm, with the
log-Jacobian added), as NumPyro and Stan sample. The log densities are exact up to an additive constant (the
normalizing constants that do not depend on theta are left out). The data of a model is two float32 buffers `a`
and `b` (read in place on the host column; uploaded once per call on the device column):

    MODEL_MVN     theta = x (k)                                   a = loc (k), b = precision (k x k)
                  log p = -1/2 (x - loc)' P (x - loc)             grad = -P (x - loc)
                  P = covariance^-1, formed ONCE per call on the host in float64 (bayes/run.mojo) and rounded
    MODEL_LINREG  theta = [coef (p), intercept (if fitted), log sigma]                 a = X (n x p), b = y (n)
                  y_i ~ Normal(x_i . coef + intercept, sigma), coef_j ~ Normal(0, s0), intercept ~ Normal(0, s1),
                  sigma ~ HalfNormal(s2)
    MODEL_LOGREG  theta = [coef (p), intercept (if fitted)]                            a = X (n x p), b = y (n)
                  y_i ~ Bernoulli(sigmoid(x_i . coef + intercept)), coef_j ~ Normal(0, s0), intercept ~ Normal(0, s1)
    MODEL_HIER    theta = [mu, log tau, eta (J)] (non-centred eight schools)           a = y (J), b = sigma (J)
                  theta_j = mu + tau eta_j, y_j ~ Normal(theta_j, sigma_j), mu ~ Normal(0, s1),
                  tau ~ HalfCauchy(s2), eta_j ~ Normal(0, 1)

THE FOLD ORDERS. A dot product over parameters is `dot4` (bayes/common.mojo). A sum over rows i (the residual sum
of squares, the Bernoulli log likelihood, the intercept gradient) folds row i into partial (i mod 4), ascending,
combined (p0 + p1) + (p2 + p3); the gradient of coefficient j accumulates r_i x_ij over the rows in ascending i (one
running value per coefficient in the chain's own gradient words). The parallel axis of the family is the chain: one
chain per device thread or host task runs this body whole, so these orders are the same on every column.

A non-finite log density is returned as it is: the samplers treat it as a rejection (bayes/samplers.mojo).
Module state: none.
"""
from bayes.common import (
    F32P, add, sub, mul, div, ex, lg, l1p, sigm, sofp, dot4, fold4, zerov, copyv,
)
# lane nf-usermodels (2026-12-01): MODEL_USER, a log density stated as a program (bayes/usermodel_body.mojo)
from bayes.usermodel_body import MODEL_USER, user_logp_grad, user_constrain
from bayes.stream import bayes_block, bayes_row, BAYES_P_BATCH

comptime MODEL_MVN = 1
comptime MODEL_LINREG = 2
comptime MODEL_LOGREG = 3
comptime MODEL_HIER = 4
#: (5 is bayes/usermodel_body.mojo MODEL_USER) MODEL_LINREG read from its sufficient statistics: a view a Gibbs sweep makes
#: of the block behind its constants (`gram_view`, bayes/gram.mojo), never a plan's kind
comptime MODEL_GRAM = 6

#: at most four named outputs (sites) per model
comptime MODEL_MAX_SITES = 4

#: A data pointer held in a view (MutUntrackedOrigin: a struct field cannot expose AnyOrigin, AGENTS.md part 6).
comptime ModelPtr = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct ModelView(ImplicitlyCopyable, Movable):
    """One model's sizes, options and POINTERS to its two data buffers. Pointers, not integer addresses (lane
    tfix3-a, 2026-12-06; x_linear/team.mojo `Team` has the same rule): in a kernel, a pointer rebuilt from an Int
    (`unsafe_from_address`) is an inttoptr into the generic address space, which Metal's AIR does not have, so on the
    Apple GPU every model read the wrong words (the MVN target came out flat and the step-size search ran to 1e7;
    the regressions found no finite start). A kernel's pointer argument keeps its device address space through `+`
    and through this field."""
    var kind: Int
    var a: ModelPtr
    var b: ModelPtr
    var n: Int
    var p: Int
    var d: Int
    var intercept: Bool
    var s0: Float32
    var s1: Float32
    var s2: Float32


def model_dim(kind: Int, n_rows: Int, p: Int, intercept: Bool) -> Int:
    """The number of unconstrained parameters (for MODEL_MVN and MODEL_HIER `p` is k and J)."""
    var b = 1 if intercept else 0
    if kind == MODEL_USER:  # lane nf-usermodels: p is the unknowns' word count
        return p
    if kind == MODEL_MVN:
        return p
    if kind == MODEL_LINREG:
        return p + b + 1
    if kind == MODEL_LOGREG:
        return p + b
    return 2 + p


def model_data_words(kind: Int, n_rows: Int, p: Int, second: Bool) -> Int:
    """The float32 words of data buffer `a` (second False) or `b` (second True)."""
    if kind == MODEL_USER:  # lane nf-usermodels: `a` is the plan (n_rows its words), `b` is not read
        return 0 if second else n_rows
    if kind == MODEL_MVN:
        return p * p if second else p
    if kind == MODEL_HIER:
        return p
    return n_rows if second else n_rows * p


def model_sites(kind: Int, p: Int, intercept: Bool) -> List[Int]:
    """The size of each named output, in the order the door names them (0: absent):
    MVN [x: k]; LINREG [coef: p, intercept: 1 or 0, sigma: 1]; LOGREG [coef: p, intercept: 1 or 0];
    HIER [mu: 1, tau: 1, theta: J, eta: J]."""
    var s = List[Int](length=MODEL_MAX_SITES, fill=0)
    var b = 1 if intercept else 0
    if kind == MODEL_USER:  # lane nf-usermodels: the door reads the sites from the plan
        return s^
    if kind == MODEL_MVN:
        s[0] = p
    elif kind == MODEL_LINREG:
        s[0] = p
        s[1] = b
        s[2] = 1
    elif kind == MODEL_LOGREG:
        s[0] = p
        s[1] = b
    else:
        s[0] = 1
        s[1] = 1
        s[2] = p
        s[3] = p
    return s^


@always_inline
def _half() -> Float32:
    return Float32(0.5)


@always_inline
def _row_from(row: F32P, th: F32P, loc: F32P, k: Int) -> Float32:
    """sum_j row_j (th_j - loc_j) over k words in the stated order (partial j mod 4): one row of a matrix times the
    distance from a point, the difference formed word by word, so no scratch words are needed."""
    var q0 = Float32(0.0)
    var q1 = Float32(0.0)
    var q2 = Float32(0.0)
    var q3 = Float32(0.0)
    for j in range(k):
        var t = mul(row[unsafe_offset=j], sub(th[unsafe_offset=j], loc[unsafe_offset=j]))
        var lane = j - (j // 4) * 4
        if lane == 0:
            q0 = add(q0, t)
        elif lane == 1:
            q1 = add(q1, t)
        elif lane == 2:
            q2 = add(q2, t)
        else:
            q3 = add(q3, t)
    return fold4(q0, q1, q2, q3)


@always_inline
def _mvn(m: ModelView, th: F32P, g: F32P) -> Float32:
    """MODEL_MVN: g_i = -(P r)_i row by row with r = x - loc (`_row_from`), log p = -1/2 sum_i r_i (P r)_i."""
    var k = m.d
    var loc = _ptr(m.a)
    var prec = _ptr(m.b)
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    for i in range(k):
        var pr = _row_from(prec.unsafe_offset(i * k), th, loc, k)
        g[unsafe_offset=i] = -pr
        var term = mul(sub(th[unsafe_offset=i], loc[unsafe_offset=i]), pr)
        var lane_i = i - (i // 4) * 4
        if lane_i == 0:
            p0 = add(p0, term)
        elif lane_i == 1:
            p1 = add(p1, term)
        elif lane_i == 2:
            p2 = add(p2, term)
        else:
            p3 = add(p3, term)
    return -mul(_half(), fold4(p0, p1, p2, p3))


@always_inline
def _ptr(p: ModelPtr) -> F32P:
    """A view's data pointer as the bodies' F32P (an origin cast only: the address space is the field's own)."""
    return p.unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def model_ptr(p: F32P) -> ModelPtr:
    """A data pointer (a kernel argument or a host buffer's pointer, plus an offset) as a view field."""
    return p.unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def _prior(th: F32P, g: F32P, j0: Int, count: Int, inv_var: Float32) -> Float32:
    """Normal(0, s) priors on theta[j0 .. j0 + count): returns -1/2 sum theta_j^2 / s^2 (stated fold order over j)
    and adds -theta_j / s^2 to each gradient word."""
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    for t in range(count):
        var v = th[unsafe_offset=j0 + t]
        var w = mul(v, inv_var)
        g[unsafe_offset=j0 + t] = sub(g[unsafe_offset=j0 + t], w)
        var term = mul(v, w)
        var lane = t - (t // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
        elif lane == 1:
            p1 = add(p1, term)
        elif lane == 2:
            p2 = add(p2, term)
        else:
            p3 = add(p3, term)
    return -mul(_half(), fold4(p0, p1, p2, p3))


@fieldwise_init
struct Minibatch(ImplicitlyCopyable, Movable):
    """The rows one stochastic gradient reads: `size` rows drawn with replacement, row t from word t % 4 of block
    `block` + t // 4 of the chain's BAYES_P_BATCH stream in iteration `it` (bayes/stream.mojo `bayes_row`)."""
    var size: Int
    var seed_lo: UInt32
    var seed_hi: UInt32
    var chain: Int
    var it: Int
    var block: Int


@always_inline
def every_row() -> Minibatch:
    """The value a whole pass over the rows is called with: it is not read."""
    return Minibatch(0, UInt32(0), UInt32(0), 0, 0, 0)


@always_inline
def _regression[BATCH: Bool = False](m: ModelView, th: F32P, g: F32P, logistic: Bool, batch: Minibatch) -> Float32:
    """MODEL_LINREG and MODEL_LOGREG (module docstring). One pass over the rows in ascending order: the linear
    predictor eta_i = dot4(x_i, coef) + intercept, the residual r_i (y_i - eta_i, or y_i - sigmoid(eta_i)), the
    row's likelihood term into partial (i mod 4), and r_i x_ij into gradient word j. BATCH: the pass is over the rows
    of `batch`, in the order they are drawn, and every sum over them is multiplied by n / size, so its mean over the
    draws is the sum over all n rows; the priors are added whole."""
    var n = m.n
    var rows = n
    var drawn = SIMD[DType.uint32, 4](0)
    comptime if BATCH:
        rows = batch.size
    var p = m.p
    var x = _ptr(m.a)
    var y = _ptr(m.b)
    zerov(g, m.d)
    var b0 = th[unsafe_offset=p] if m.intercept else Float32(0.0)
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var r0 = Float32(0.0)
    var r1 = Float32(0.0)
    var r2 = Float32(0.0)
    var r3 = Float32(0.0)
    for i in range(rows):
        var at = i
        comptime if BATCH:
            var q = i - (i // 4) * 4
            if q == 0:
                drawn = bayes_block(batch.seed_lo, batch.seed_hi, batch.chain, batch.it, BAYES_P_BATCH, batch.block + i // 4)
            at = bayes_row(drawn, q, n)
        var row = x.unsafe_offset(at * p)
        var eta = add(dot4(row, th, p), b0)
        var yi = y[unsafe_offset=at]
        var r: Float32
        var term: Float32
        if logistic:
            # log p(y | eta) = y eta - softplus(eta); d/d eta = y - sigmoid(eta)
            r = sub(yi, sigm(eta))
            term = sub(mul(yi, eta), sofp(eta))
        else:
            r = sub(yi, eta)
            term = mul(r, r)
        for j in range(p):
            g[unsafe_offset=j] = add(g[unsafe_offset=j], mul(r, row[unsafe_offset=j]))
        var lane = i - (i // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
            r0 = add(r0, r)
        elif lane == 1:
            p1 = add(p1, term)
            r1 = add(r1, r)
        elif lane == 2:
            p2 = add(p2, term)
            r2 = add(r2, r)
        else:
            p3 = add(p3, term)
            r3 = add(r3, r)
    var like = fold4(p0, p1, p2, p3)
    var rsum = fold4(r0, r1, r2, r3)
    comptime if BATCH:
        var weight = div(Float32(n), Float32(rows))
        like = mul(like, weight)
        rsum = mul(rsum, weight)
        for j in range(p):
            g[unsafe_offset=j] = mul(g[unsafe_offset=j], weight)
    if logistic:
        if m.intercept:
            g[unsafe_offset=p] = rsum
        var lp = like
        lp = add(lp, _prior(th, g, 0, p, div(Float32(1.0), mul(m.s0, m.s0))))
        if m.intercept:
            lp = add(lp, _prior(th, g, p, 1, div(Float32(1.0), mul(m.s1, m.s1))))
        return lp
    return _noise_and_priors(m, th, g, like, rsum)


@always_inline
def _noise_and_priors(m: ModelView, th: F32P, g: F32P, like: Float32, rsum: Float32) -> Float32:
    """MODEL_LINREG's log density from its residual sums: `like` the residual sum of squares, `rsum` the residuals' sum
    (the intercept's word), g[0 .. p) each column's sum of r_i x_ij, which leave as the gradient. sigma = exp(ls),
    1 / sigma^2 = exp(-2 ls). The rows' pass and the sufficient statistics (`_gram_logp_grad`) both end here."""
    var n = m.n
    var p = m.p
    var b = 1 if m.intercept else 0
    var ls = th[unsafe_offset=p + b]
    var inv_s2 = ex(mul(Float32(-2.0), ls))
    var sigma = ex(ls)
    var nf = Float32(n)
    for j in range(p):
        g[unsafe_offset=j] = mul(g[unsafe_offset=j], inv_s2)
    if m.intercept:
        g[unsafe_offset=p] = mul(rsum, inv_s2)
    var quad = mul(like, inv_s2)
    # HalfNormal(s2) on sigma: -1/2 sigma^2 / s2^2; the Jacobian of sigma = exp(ls) adds ls
    var sig2 = mul(sigma, sigma)
    var hn = div(sig2, mul(m.s2, m.s2))
    var lp = sub(sub(mul(-nf, ls), mul(_half(), quad)), mul(_half(), hn))
    lp = add(lp, ls)
    g[unsafe_offset=p + b] = add(sub(sub(quad, nf), hn), Float32(1.0))
    lp = add(lp, _prior(th, g, 0, p, div(Float32(1.0), mul(m.s0, m.s0))))
    if m.intercept:
        lp = add(lp, _prior(th, g, p, 1, div(Float32(1.0), mul(m.s1, m.s1))))
    return lp


def gram_words(p: Int, intercept: Bool) -> Int:
    """The float32 words of MODEL_GRAM's block for c = p (+ 1) coefficients: G (c x c, both triangles, row-major), the
    reference point (c), the pull (c), the residual sum of squares at the reference (1), then the factor its making
    solves with (c x c; bayes/gram.mojo), which no density reads."""
    var c = p + (1 if intercept else 0)
    return 2 * c * c + 2 * c + 1


@always_inline
def gram_view(m: ModelView, block: F32P) -> ModelView:
    """MODEL_LINREG's view as MODEL_GRAM over its block: the scales and sizes are the regression's own. Made whole: a pointer field
    changed in a copy reads zeros on an Apple GPU (tools/ops/check_metal_pointers.py)."""
    return ModelView(MODEL_GRAM, model_ptr(block), m.b, m.n, m.p, m.d, m.intercept, m.s0, m.s1, m.s2)


@always_inline
def _gram_logp_grad(m: ModelView, th: F32P, g: F32P) -> Float32:
    """MODEL_GRAM: MODEL_LINREG's density from its sufficient statistics about a reference point t (`gram_words`). With
    A the columns and the intercept's ones, e = y - A t the residuals there, G = A'A, u = A'e (the pull) and w = theta - t,
    the residual sums are u - G w and the sum of squares e'e + sum_i w_i ((G w)_i - 2 u_i): c^2 operations, no row is
    read. About a reference near the least-squares point u is near 0 and nothing large cancels."""
    var c = m.p + (1 if m.intercept else 0)
    var block = _ptr(m.a)
    var ref_at = block.unsafe_offset(c * c)
    var pull = ref_at.unsafe_offset(c)
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var last = Float32(0.0)
    for i in range(c):
        var gw = _row_from(block.unsafe_offset(i * c), th, ref_at, c)
        var u = pull[unsafe_offset=i]
        last = sub(u, gw)
        if i < m.p:
            g[unsafe_offset=i] = last
        var term = mul(sub(th[unsafe_offset=i], ref_at[unsafe_offset=i]), sub(gw, mul(Float32(2.0), u)))
        var lane = i - (i // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
        elif lane == 1:
            p1 = add(p1, term)
        elif lane == 2:
            p2 = add(p2, term)
        else:
            p3 = add(p3, term)
    var rss = add(pull[unsafe_offset=c], fold4(p0, p1, p2, p3))
    if rss < Float32(0.0):  # (a perfect fit, rounded: a sum of squares is none)
        rss = Float32(0.0)
    return _noise_and_priors(m, th, g, rss, last)


@always_inline
def _group_residual(y: Float32, s: Float32, mu: Float32, tau: Float32, e: Float32, mut dev: Float32) -> Float32:
    """A group of MODEL_HIER: its residual `dev` = y - (mu + tau eta), and dev / sigma^2."""
    dev = sub(y, add(mu, mul(tau, e)))
    return div(dev, mul(s, s))


@always_inline
def _hier(m: ModelView, th: F32P, g: F32P) -> Float32:
    """MODEL_HIER (module docstring): one pass over the J groups in ascending order (partials by j mod 4)."""
    var nj = m.p
    var yv = _ptr(m.a)
    var sv = _ptr(m.b)
    var mu = th[unsafe_offset=0]
    var lt = th[unsafe_offset=1]
    var tau = ex(lt)
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var a0 = Float32(0.0)
    var a1 = Float32(0.0)
    var a2 = Float32(0.0)
    var a3 = Float32(0.0)
    var b0 = Float32(0.0)
    var b1 = Float32(0.0)
    var b2 = Float32(0.0)
    var b3 = Float32(0.0)
    for j in range(nj):
        var e = th[unsafe_offset=2 + j]
        var dev = Float32(0.0)
        var r = _group_residual(yv[unsafe_offset=j], sv[unsafe_offset=j], mu, tau, e, dev)
        # the group's term: -1/2 dev r - 1/2 eta^2
        var term = add(mul(dev, r), mul(e, e))
        g[unsafe_offset=2 + j] = sub(mul(tau, r), e)
        var re = mul(r, e)
        var lane = j - (j // 4) * 4
        if lane == 0:
            p0 = add(p0, term)
            a0 = add(a0, r)
            b0 = add(b0, re)
        elif lane == 1:
            p1 = add(p1, term)
            a1 = add(a1, r)
            b1 = add(b1, re)
        elif lane == 2:
            p2 = add(p2, term)
            a2 = add(a2, r)
            b2 = add(b2, re)
        else:
            p3 = add(p3, term)
            a3 = add(a3, r)
            b3 = add(b3, re)
    var lp = -mul(_half(), fold4(p0, p1, p2, p3))
    var inv_m = div(Float32(1.0), mul(m.s1, m.s1))
    g[unsafe_offset=0] = sub(fold4(a0, a1, a2, a3), mul(mu, inv_m))
    lp = sub(lp, mul(_half(), mul(mul(mu, mu), inv_m)))
    # HalfCauchy(s2) on tau: -log(1 + (tau / s2)^2); Jacobian + lt
    var u = div(tau, m.s2)
    var u2 = mul(u, u)
    var one_u2 = add(Float32(1.0), u2)
    lp = add(sub(lp, l1p(u2)), lt)
    g[unsafe_offset=1] = add(sub(mul(tau, fold4(b0, b1, b2, b3)), div(mul(Float32(2.0), u2), one_u2)), Float32(1.0))
    return lp


@always_inline
def model_logp_grad[GRAM: Bool = False](m: ModelView, th: F32P, g: F32P) -> Float32:
    """THE ONE BODY of every model: the log density at `th` (d words), its gradient written to `g` (d words). GRAM: a Gibbs
    sweep, whose view may be MODEL_GRAM; no other kernel holds that density or asks for it."""
    comptime if GRAM:
        if m.kind == MODEL_GRAM:
            return _gram_logp_grad(m, th, g)
    if m.kind == MODEL_USER:  # lane nf-usermodels: `a` the plan, `b` this chain's scratch
        return user_logp_grad(_ptr(m.a), _ptr(m.b), th, g)
    if m.kind == MODEL_MVN:
        return _mvn(m, th, g)
    if m.kind == MODEL_HIER:
        return _hier(m, th, g)
    return _regression[False](m, th, g, m.kind == MODEL_LOGREG, every_row())


@always_inline
def model_batch_grad(m: ModelView, th: F32P, g: F32P, batch: Minibatch) -> Float32:
    """An unbiased estimate of `model_logp_grad`'s two answers from a minibatch of the rows: MODEL_LINREG and
    MODEL_LOGREG, the models that hold rows (`model_has_rows`; the caller admits no other)."""
    return _regression[True](m, th, g, m.kind == MODEL_LOGREG, batch)


def model_has_rows(kind: Int) -> Bool:
    """Whether a model's likelihood is a sum over the rows of a data matrix, which a minibatch may estimate."""
    return kind == MODEL_LINREG or kind == MODEL_LOGREG


def model_blocks(kind: Int, p: Int, intercept: Bool) -> List[Int]:
    """The words of each block of unconstrained coordinates, in their order in theta (0: absent): MVN [x]; LINREG
    [coef, intercept, log sigma]; LOGREG [coef, intercept]; HIER [mu, log tau, eta]. A user model's blocks are its
    program's inputs, which its plan states (bayes/usermodel_body.mojo `user_site_size`)."""
    var s = List[Int](length=MODEL_MAX_SITES, fill=0)
    var b = 1 if intercept else 0
    if kind == MODEL_MVN:
        s[0] = p
    elif kind == MODEL_LINREG:
        s[0] = p
        s[1] = b
        s[2] = 1
    elif kind == MODEL_LOGREG:
        s[0] = p
        s[1] = b
    elif kind == MODEL_HIER:
        s[0] = 1
        s[1] = 1
        s[2] = p
    return s^


def model_block_conjugate(kind: Int, t: Int) -> Bool:
    """Whether each coordinate of block t (`model_blocks`) has a normal full conditional, which `model_conditional` then
    states: the normal target; a linear regression's coefficients and intercept; the hierarchical model's mu and eta. The
    scales' logarithms, a logistic regression and a user's density have none."""
    if kind == MODEL_MVN:
        return t == 0
    if kind == MODEL_LINREG:
        return t == 0 or t == 1
    return kind == MODEL_HIER and (t == 0 or t == 2)


@always_inline
def model_conditional(m: ModelView, th: F32P, j: Int, mut slope: Float32) -> Float32:
    """The normal full conditional of coordinate j (`model_block_conjugate`) at th: `slope` = d log p / d theta_j, and
    answered its precision h = -d^2 log p / d theta_j^2, which does not depend on theta_j; the mean is theta_j + slope / h.
    One coordinate's work, never a whole density's: MVN row j of P (d); MODEL_GRAM row j of G (p; h = G_jj / sigma^2 +
    1 / s^2, s the coefficient's or the intercept's prior scale); HIER eta its own group, h = tau^2 / sigma_j^2 + 1, and mu
    the J groups, h = sum_j 1 / sigma_j^2 + 1 / s1^2. MODEL_LINREG is asked as MODEL_GRAM. Sums fold term i into partial
    i mod 4."""
    if m.kind == MODEL_MVN:
        var row = _ptr(m.b).unsafe_offset(j * m.d)
        slope = -_row_from(row, th, _ptr(m.a), m.d)
        return row[unsafe_offset=j]
    if m.kind == MODEL_HIER:
        var yv = _ptr(m.a)
        var sv = _ptr(m.b)
        var mu = th[unsafe_offset=0]
        var tau = ex(th[unsafe_offset=1])
        var dev = Float32(0.0)
        if j > 0:
            var s = sv[unsafe_offset=j - 2]
            var e = th[unsafe_offset=j]
            slope = sub(mul(tau, _group_residual(yv[unsafe_offset=j - 2], s, mu, tau, e, dev)), e)
            return add(div(mul(tau, tau), mul(s, s)), Float32(1.0))
        var p0 = Float32(0.0)
        var p1 = Float32(0.0)
        var p2 = Float32(0.0)
        var p3 = Float32(0.0)
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        var a2 = Float32(0.0)
        var a3 = Float32(0.0)
        for i in range(m.p):
            var s = sv[unsafe_offset=i]
            var term = div(Float32(1.0), mul(s, s))
            var r = _group_residual(yv[unsafe_offset=i], s, mu, tau, th[unsafe_offset=2 + i], dev)
            var lane = i - (i // 4) * 4
            if lane == 0:
                p0 = add(p0, term)
                a0 = add(a0, r)
            elif lane == 1:
                p1 = add(p1, term)
                a1 = add(a1, r)
            elif lane == 2:
                p2 = add(p2, term)
                a2 = add(a2, r)
            else:
                p3 = add(p3, term)
                a3 = add(a3, r)
        var inv_m = div(Float32(1.0), mul(m.s1, m.s1))
        slope = sub(fold4(a0, a1, a2, a3), mul(mu, inv_m))
        return add(fold4(p0, p1, p2, p3), inv_m)
    var c = m.p + (1 if m.intercept else 0)
    var block = _ptr(m.a)
    var row = block.unsafe_offset(j * c)
    var ref_at = block.unsafe_offset(c * c)
    var s = m.s1 if j == m.p else m.s0
    var inv_prior = div(Float32(1.0), mul(s, s))
    var inv_s2 = ex(mul(Float32(-2.0), th[unsafe_offset=c]))
    var left = sub(ref_at[unsafe_offset=c + j], _row_from(row, th, ref_at, c))
    slope = sub(mul(left, inv_s2), mul(th[unsafe_offset=j], inv_prior))
    return add(mul(row[unsafe_offset=j], inv_s2), inv_prior)


@always_inline
def constrain_body(m: ModelView, u: F32P, draw: Int, n_draws: Int, s0: F32P, s1: F32P, s2: F32P, s3: F32P):
    """One draw's unconstrained words `u` (d) into the named outputs: site t's word j of draw `draw` goes to
    s_t[draw * size_t + j] (each site array is (draws, size_t), C order). Scale parameters leave as exp(.)."""
    if m.kind == MODEL_USER:  # lane nf-usermodels: input t of the program is site t
        user_constrain(_ptr(m.a), u, draw, s0, s1, s2, s3)
        return
    if m.kind == MODEL_MVN:
        copyv(s0.unsafe_offset(draw * m.d), u, m.d)
        return
    if m.kind == MODEL_LINREG or m.kind == MODEL_LOGREG:
        var p = m.p
        copyv(s0.unsafe_offset(draw * p), u, p)
        var b = 0
        if m.intercept:
            s1[unsafe_offset=draw] = u[unsafe_offset=p]
            b = 1
        if m.kind == MODEL_LINREG:
            s2[unsafe_offset=draw] = ex(u[unsafe_offset=p + b])
        return
    var nj = m.p
    var mu = u[unsafe_offset=0]
    var tau = ex(u[unsafe_offset=1])
    s0[unsafe_offset=draw] = mu
    s1[unsafe_offset=draw] = tau
    for j in range(nj):
        var e = u[unsafe_offset=2 + j]
        s2[unsafe_offset=draw * nj + j] = add(mu, mul(tau, e))
        s3[unsafe_offset=draw * nj + j] = e
