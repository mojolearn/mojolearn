# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the Bayesian samplers (lane nf-mcmc, 2026-12-01). Suite bodies only (`run_checks*`); the
TestSuite entry is bayes/checks/bayes_check.mojo. No external oracle: closed forms and invariants derived here.

    the stream      a draw is a pure function of (seed, chain, iteration, purpose, index); units in [0, 1)
    the models      each log density and gradient at a hand-worked point (the values in the comments); each normal full
                    conditional; a linear regression's density from its sufficient statistics
    the schedule    Stan's windows for 1000 and 100 warmup iterations (ends 99, 149, 249, 449, 949; and 89)
    the samplers    NUTS, HMC and random-walk Metropolis on a correlated 2-D Gaussian (mean (1, -1), variances 1
                    and 2, covariance 0.5): the draws' moments within Monte Carlo bounds (HMC's on a fixed step
                    whose leapfrog angles are known; the adapted HMC run on its acceptance); every chain's status 0
    the columns     on a GPU build, every output word of the device column equals the host column's (draws, extra
                    fields, last state), for every sampler and every model
"""
from std.math import log, sqrt
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from bayes.common import F32P, fp, i64p
from bayes.stream import bayes_block, bayes_unit, bayes_normal, BAYES_P_MOMENTUM, BAYES_P_TRANSITION
from bayes.gram import gram_pull, gram_reference, gram_sum_items, gram_sums
from bayes.models import (
    ModelView, gram_view, gram_words, model_conditional, model_logp_grad, model_dim, model_sites, model_ptr, MODEL_MVN, MODEL_LINREG, MODEL_LOGREG, MODEL_HIER,
    MODEL_MAX_SITES,
)
from bayes.schedule import window_ends
from bayes.samplers import (
    ALGO_RWM, ALGO_HMC, ALGO_NUTS, PL_ALGO, PL_KIND, PL_N, PL_P, PL_D, PL_INTERCEPT, PL_S0, PL_S1, PL_S2, PL_CHAINS,
    PL_WARMUP, PL_SAMPLES, PL_THIN, PL_KEPT, PL_SEED_LO, PL_SEED_HI, PL_EPS0, PL_ADAPT_STEP, PL_ADAPT_MASS,
    PL_TARGET, PL_DEPTH, PL_NSTEPS, PL_TRAJ, PL_SCALE, PL_HAS_INIT, PL_STRIDE, PL_DENSE, EF_COUNT, EI_COUNT,
    PL_COUNT, workspace_stride, word_of, plan_read, kinetic, leapfrog, persists, draw_momentum,
)
from bayes.run import McmcRequest, run_host
from bayes.device import run_device


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def check_stream() raises:
    var a = bayes_unit(UInt32(7), UInt32(0), 3, 11, BAYES_P_TRANSITION, 5)
    var b = bayes_unit(UInt32(7), UInt32(0), 3, 11, BAYES_P_TRANSITION, 5)
    require(a == b, "stream: the same coordinates give the same word")
    require(a != bayes_unit(UInt32(7), UInt32(0), 4, 11, BAYES_P_TRANSITION, 5), "stream: another chain differs")
    # chain 0's first transition at seed 0 reads Random123's published answer to the zero counter and key
    var w = bayes_block(UInt32(0), UInt32(0), 0, 0, BAYES_P_TRANSITION, 0)
    require(w[0] == UInt32(0x6627E8D5) and w[1] == UInt32(0xE169C58D) and w[2] == UInt32(0xBC57AC4C)
            and w[3] == UInt32(0x9B00DBD8), "stream: the published block")
    var lo = Float32(1.0)
    var hi = Float32(0.0)
    var s = 0.0
    for i in range(4000):
        var u = bayes_unit(UInt32(1), UInt32(2), 0, 0, BAYES_P_TRANSITION, i)
        lo = min(lo, u)
        hi = max(hi, u)
        s += Float64(bayes_normal(UInt32(1), UInt32(2), 0, 0, BAYES_P_MOMENTUM, i))
    require(lo >= Float32(0.0) and hi < Float32(1.0), "stream: units in [0, 1)")
    require(abs(s / 4000.0) < 0.06, "stream: the normals' mean is near 0, got " + String(s / 4000.0))


def _model(kind: Int, a: List[Float32], b: List[Float32], n: Int, p: Int, intercept: Bool, s0: Float32,
           s1: Float32, s2: Float32) -> ModelView:
    # host buffers (the caller keeps both lists alive past every read of the view)
    return ModelView(kind, model_ptr(fp(Int(a.unsafe_ptr()))), model_ptr(fp(Int(b.unsafe_ptr()))), n, p,
                     model_dim(kind, n, p, intercept), intercept, s0, s1, s2)


def check_models() raises:
    # MVN, P = I, loc 0: log p = -|x|^2 / 2 = -(1 + 4) / 2, grad = -x
    var loc: List[Float32] = [0.0, 0.0]
    var eye: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var th: List[Float32] = [1.0, -2.0]
    var g = List[Float32](length=2, fill=Float32(0.0))
    var mv = _model(MODEL_MVN, loc, eye, 0, 2, False, 1.0, 1.0, 1.0)
    var lp = model_logp_grad(mv, fp(Int(th.unsafe_ptr())), fp(Int(g.unsafe_ptr())))
    _ = th^
    require(lp == Float32(-2.5) and g[0] == Float32(-1.0) and g[1] == Float32(2.0), "mvn: log p and gradient")
    # linear regression, X = [1, 2, 3], y = [1, 2, 2], no intercept, coef 0.5, log sigma 0, scales 10:
    # residuals 0.5, 1, 0.5; log p = -1.5 / 2 - 0.25 / 200 - 1 / 200 = -0.75625; d coef = 4 - 0.005 = 3.995;
    # d log sigma = -3 + 1.5 - 0.01 + 1 = -0.51
    var x: List[Float32] = [1.0, 2.0, 3.0]
    var y: List[Float32] = [1.0, 2.0, 2.0]
    var th2: List[Float32] = [0.5, 0.0]
    var g2 = List[Float32](length=2, fill=Float32(0.0))
    var lr = _model(MODEL_LINREG, x, y, 3, 1, False, 10.0, 10.0, 10.0)
    lp = model_logp_grad(lr, fp(Int(th2.unsafe_ptr())), fp(Int(g2.unsafe_ptr())))
    _ = th2^
    require(_near(Float64(lp), -0.75625, 1e-6), "linreg: log p " + String(lp))
    require(_near(Float64(g2[0]), 3.995, 1e-6) and _near(Float64(g2[1]), -0.51, 1e-6), "linreg: gradient")
    # logistic, X = [1, -1], y = [1, 0], coef 0: log p = -2 log 2; d coef = 0.5 + 0.5 = 1
    var xl: List[Float32] = [1.0, -1.0]
    var yl: List[Float32] = [1.0, 0.0]
    var th3: List[Float32] = [0.0]
    var g3 = List[Float32](length=1, fill=Float32(0.0))
    var lo = _model(MODEL_LOGREG, xl, yl, 2, 1, False, 2.5, 10.0, 1.0)
    lp = model_logp_grad(lo, fp(Int(th3.unsafe_ptr())), fp(Int(g3.unsafe_ptr())))
    _ = th3^
    require(_near(Float64(lp), -2.0 * log(2.0), 1e-6) and _near(Float64(g3[0]), 1.0, 1e-6), "logreg")
    # hierarchical, y = [1, -1], sigma = [1, 2], mu 0, log tau 0, eta 0, scales 5: log p = -1.25 / 2 - log(1.04);
    # d mu = 0.75; d log tau = 1 - 0.08 / 1.04; d eta = [1, -0.25]
    var yh: List[Float32] = [1.0, -1.0]
    var sh: List[Float32] = [1.0, 2.0]
    var th4: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var g4 = List[Float32](length=4, fill=Float32(0.0))
    var hm = _model(MODEL_HIER, yh, sh, 0, 2, False, 1.0, 5.0, 5.0)
    lp = model_logp_grad(hm, fp(Int(th4.unsafe_ptr())), fp(Int(g4.unsafe_ptr())))
    _ = th4^
    require(_near(Float64(lp), -0.625 - log(1.04), 1e-6), "hier: log p " + String(lp))
    require(_near(Float64(g4[0]), 0.75, 1e-6) and _near(Float64(g4[1]), 1.0 - 0.08 / 1.04, 1e-6), "hier: mu, tau")
    require(g4[2] == Float32(1.0) and g4[3] == Float32(-0.25), "hier: eta")


def _conditional(m: ModelView, th: F32P, j: Int, slope: Float64, precision: Float64, what: String) raises:
    var got = Float32(0.0)
    var h = model_conditional(m, th, j, got)
    require(_near(Float64(h), precision, 1e-6) and _near(Float64(got), slope, 2e-6),
            what + ": coordinate " + String(j) + " (" + String(got) + ", " + String(h) + ")")


def check_conditionals() raises:
    """The slope and the precision of each normal full conditional, by hand, and a linear regression's density from its
    sufficient statistics beside the one from its rows. MVN, P = [[3, 1], [1, 7]] at (1/2, 1/2): -(3 + 1) / 2 and
    -(1 + 7) / 2. Linear regression, X = [[1, 2], [3, 4]], y = (1, 2), at (1/2, 1/2, 1/2) and sigma = 1, prior scales 2 and
    5: the residuals are -1 and -2, so the slopes are -7 - 1/8, -10 - 1/8 and -3 - 1/50; the precisions 10 + 1/4, 20 + 1/4
    and 2 + 1/25. The hierarchical model, y = (1, 2), sigma = (1, 2), mu = 0, tau = 2, eta = 0, mu_scale 2: the residuals
    over sigma^2 are 1 and 1/2, so mu has 3/2 and 1 + 1/4 + 1/4, the etas 2 and 1, and 4/1 + 1 and 4/4 + 1."""
    var loc: List[Float32] = [0.0, 0.0]
    var precision: List[Float32] = [3.0, 1.0, 1.0, 7.0]
    var at: List[Float32] = [0.5, 0.5, 0.5, 0.0]
    var mv = _model(MODEL_MVN, loc, precision, 0, 2, False, 1.0, 1.0, 1.0)
    var p = fp(Int(at.unsafe_ptr()))
    _conditional(mv, p, 0, -2.0, 3.0, "conditional: mvn")
    _conditional(mv, p, 1, -4.0, 7.0, "conditional: mvn")
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var y: List[Float32] = [1.0, 2.0]
    var lr = _model(MODEL_LINREG, x, y, 2, 2, True, 2.0, 5.0, 1.0)
    var room = List[Float32](length=gram_words(2, True), fill=Float32(0.0))
    var block = fp(Int(room.unsafe_ptr()))
    for item in range(gram_sum_items(3)):
        gram_sums(lr, block, item)
    gram_reference(lr, block)
    for item in range(4):
        gram_pull(lr, block, item)
    var gm = gram_view(lr, block)
    _conditional(gm, p, 0, -7.125, 10.25, "conditional: linreg")
    _conditional(gm, p, 1, -10.125, 20.25, "conditional: linreg")
    _conditional(gm, p, 2, -3.02, 2.04, "conditional: linreg")
    var by_rows = List[Float32](length=4, fill=Float32(0.0))
    var by_sums = List[Float32](length=4, fill=Float32(0.0))
    var lp_rows = model_logp_grad(lr, p, fp(Int(by_rows.unsafe_ptr())))
    var lp_sums = model_logp_grad[True](gm, p, fp(Int(by_sums.unsafe_ptr())))
    require(_near(Float64(lp_sums), Float64(lp_rows), 2e-6), "linreg: log p " + String(lp_sums) + " from the sums, "
            + String(lp_rows) + " from the rows")
    for i in range(4):
        require(_near(Float64(by_sums[i]), Float64(by_rows[i]), 4e-6), "linreg: gradient word " + String(i) + " from the sums")
    var s: List[Float32] = [1.0, 2.0]
    var scale: List[Float32] = [0.0, 0.6931471805599453, 0.0, 0.0]
    var q = fp(Int(scale.unsafe_ptr()))
    var hm = _model(MODEL_HIER, y, s, 0, 2, False, 1.0, 2.0, 1.0)
    _conditional(hm, q, 0, 1.5, 1.5, "conditional: hier")
    _conditional(hm, q, 2, 2.0, 5.0, "conditional: hier")
    _conditional(hm, q, 3, 1.0, 2.0, "conditional: hier")
    # read through their addresses above
    _ = len(loc)
    _ = len(precision)
    _ = len(at)
    _ = len(x)
    _ = len(y)
    _ = len(room)
    _ = len(s)
    _ = len(scale)


def check_schedule() raises:
    var lo = 0
    var hi = 0
    var ends = window_ends(1000, True, lo, hi)
    require(len(ends) == 5 and ends[0] == 99 and ends[1] == 149 and ends[2] == 249 and ends[3] == 449
            and ends[4] == 949, "schedule: Stan's windows for 1000 warmup iterations")
    require(lo == 75 and hi == 950, "schedule: the slow region for 1000")
    ends = window_ends(100, True, lo, hi)
    require(len(ends) == 1 and ends[0] == 89 and lo == 15 and hi == 90, "schedule: 100 warmup iterations")
    ends = window_ends(10, True, lo, hi)
    require(len(ends) == 0, "schedule: no window below 20 warmup iterations")


struct Outputs(Movable):
    """Every output of one run (the door's arrays, here plain lists)."""
    var sites: List[List[Float32]]
    var ef: List[List[Float32]]
    var ei: List[List[Int64]]
    var pos: List[Float32]
    var step: List[Float32]
    var invm: List[Float32]

    def __init__(out self):
        self.sites = List[List[Float32]]()
        self.ef = List[List[Float32]]()
        self.ei = List[List[Int64]]()
        self.pos = List[Float32]()
        self.step = List[Float32]()
        self.invm = List[Float32]()


def run_case(algo: Int, kind: Int, a: List[Float32], b: List[Float32], n: Int, p: Int, intercept: Bool,
             chains: Int, warmup: Int, samples: Int, seed: Int, device: Bool, eps0: Float32 = 1.0,
             adapt: Bool = True, dense: Bool = False) raises -> Outputs:
    """One request as the door writes it (bindings/bayes_mcmc_door.mojo), run on the host or device column. `eps0`
    is step_size; `adapt` False turns off both the step-size and the mass-matrix adaptation; `dense` is dense_mass."""
    var d = model_dim(kind, n, p, intercept)
    var depth = 8 if algo == ALGO_NUTS else 0
    var q = McmcRequest()
    q.plan[PL_ALGO] = Int64(algo)
    q.plan[PL_KIND] = Int64(kind)
    q.plan[PL_N] = Int64(n)
    q.plan[PL_P] = Int64(p)
    q.plan[PL_D] = Int64(d)
    q.plan[PL_INTERCEPT] = Int64(1) if intercept else Int64(0)
    q.plan[PL_S0] = word_of(Float32(2.5))
    q.plan[PL_S1] = word_of(Float32(5.0))
    q.plan[PL_S2] = word_of(Float32(5.0))
    q.plan[PL_CHAINS] = Int64(chains)
    q.plan[PL_WARMUP] = Int64(warmup)
    q.plan[PL_SAMPLES] = Int64(samples)
    q.plan[PL_THIN] = Int64(1)
    q.plan[PL_KEPT] = Int64(samples)
    q.plan[PL_SEED_LO] = Int64(seed & 0xFFFFFFFF)
    q.plan[PL_SEED_HI] = Int64(0)
    q.plan[PL_EPS0] = word_of(eps0)
    q.plan[PL_ADAPT_STEP] = Int64(0) if algo == ALGO_RWM or not adapt else Int64(1)
    q.plan[PL_ADAPT_MASS] = Int64(0) if algo == ALGO_RWM or not adapt else Int64(1)
    q.plan[PL_TARGET] = word_of(Float32(0.8))
    q.plan[PL_DEPTH] = Int64(depth)
    q.plan[PL_NSTEPS] = Int64(10) if algo == ALGO_HMC else Int64(0)
    q.plan[PL_TRAJ] = word_of(Float32(6.283185307179586))
    q.plan[PL_SCALE] = word_of(Float32(0.8))
    q.plan[PL_HAS_INIT] = Int64(0)
    q.plan[PL_DENSE] = Int64(1) if dense else Int64(0)
    q.plan[PL_STRIDE] = Int64(workspace_stride(d, depth, dense))
    q.a = Int(a.unsafe_ptr())
    q.b = Int(b.unsafe_ptr())
    var res = Outputs()
    var sizes = model_sites(kind, p, intercept)
    var draws = chains * samples
    for t in range(MODEL_MAX_SITES):
        res.sites.append(List[Float32](length=max(draws * sizes[t], 1), fill=Float32(0.0)))
        q.site[t] = Int(res.sites[t].unsafe_ptr()) if sizes[t] > 0 else 0
        q.size[t] = sizes[t]
    for f in range(EF_COUNT):
        res.ef.append(List[Float32](length=draws, fill=Float32(0.0)))
        q.ef[f] = Int(res.ef[f].unsafe_ptr())
    for f in range(EI_COUNT):
        res.ei.append(List[Int64](length=draws, fill=Int64(0)))
        q.ei[f] = Int(res.ei[f].unsafe_ptr())
    res.pos = List[Float32](length=chains * d, fill=Float32(0.0))
    res.step = List[Float32](length=chains, fill=Float32(0.0))
    res.invm = List[Float32](length=chains * d * (d if dense else 1), fill=Float32(0.0))
    q.out_pos = Int(res.pos.unsafe_ptr())
    q.out_step = Int(res.step.unsafe_ptr())
    q.out_invm = Int(res.invm.unsafe_ptr())
    var words = q.write()
    if device:
        # A runtime `if` still instantiates run_device's kernels; the host build has no GPU target
        # ("target 'unknown' is not supported"), so the device call exists only off the host column.
        comptime if CPU_COLUMN_BUILD:
            raise Error("bayes check: the device column is not built on the host column")
        else:
            run_device(words.address(), words.count())
    else:
        run_host(words.address(), words.count())
    _ = words^
    _ = len(a)
    _ = len(b)
    return res^


def same_outputs(dev: Outputs, host: Outputs, what: String) raises:
    """Every word equal, bit for bit (the floats compared as their bits)."""
    for t in range(len(host.sites)):
        for i in range(len(host.sites[t])):
            require(dev.sites[t][i] == host.sites[t][i] or (dev.sites[t][i] != dev.sites[t][i]
                    and host.sites[t][i] != host.sites[t][i]), what + ": site " + String(t) + " word " + String(i))
    for f in range(len(host.ef)):
        for i in range(len(host.ef[f])):
            require(dev.ef[f][i] == host.ef[f][i], what + ": float extra field " + String(f) + " word " + String(i))
    for f in range(len(host.ei)):
        for i in range(len(host.ei[f])):
            require(dev.ei[f][i] == host.ei[f][i], what + ": integer extra field " + String(f) + " word " + String(i))
    for i in range(len(host.pos)):
        require(dev.pos[i] == host.pos[i], what + ": last position word " + String(i))
    for i in range(len(host.invm)):
        require(dev.invm[i] == host.invm[i], what + ": inverse mass word " + String(i))
    for c in range(len(host.step)):
        require(dev.step[c] == host.step[c], what + ": step size of chain " + String(c))


def _gauss_moments(res: Outputs, what: String, tol_mean: Float64, tol_var: Float64) raises:
    """x ~ N((1, -1), [[1, 0.5], [0.5, 2]]): mean, variances and covariance of the pooled draws."""
    var x = res.sites[0].copy()
    var draws = len(x) // 2
    var m0 = 0.0
    var m1 = 0.0
    for i in range(draws):
        m0 += Float64(x[2 * i])
        m1 += Float64(x[2 * i + 1])
    m0 /= Float64(draws)
    m1 /= Float64(draws)
    var v0 = 0.0
    var v1 = 0.0
    var c01 = 0.0
    for i in range(draws):
        var a = Float64(x[2 * i]) - m0
        var b = Float64(x[2 * i + 1]) - m1
        v0 += a * a
        v1 += b * b
        c01 += a * b
    v0 /= Float64(draws - 1)
    v1 /= Float64(draws - 1)
    c01 /= Float64(draws - 1)
    require(abs(m0 - 1.0) < tol_mean and abs(m1 + 1.0) < tol_mean, what + ": mean (" + String(m0) + ", "
            + String(m1) + ")")
    require(abs(v0 - 1.0) < tol_var and abs(v1 - 2.0) < 2.0 * tol_var and abs(c01 - 0.5) < tol_var,
            what + ": covariance (" + String(v0) + ", " + String(v1) + ", " + String(c01) + ")")


def check_samplers() raises:
    var loc: List[Float32] = [1.0, -1.0]
    var cov: List[Float32] = [1.0, 0.5, 0.5, 2.0]
    var nuts = run_case(ALGO_NUTS, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 11, False)
    _gauss_moments(nuts, "nuts", 0.15, 0.2)
    # a dense mass matrix leaves the target's moments as they are and holds each chain's window covariance: symmetric,
    # with the target's off-diagonal sign (0.5) in the mean over the chains
    var dense = run_case(ALGO_NUTS, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 14, False, 1.0, True, True)
    _gauss_moments(dense, "nuts (dense mass)", 0.15, 0.2)
    var off = 0.0
    for c in range(8):
        require(dense.invm[4 * c + 1] == dense.invm[4 * c + 2], "nuts (dense mass): the inverse mass is symmetric")
        off += Float64(dense.invm[4 * c + 1]) / 8.0
    require(off > 0.25 and off < 0.75, "nuts (dense mass): mean covariance of the windows " + String(off) + " for 0.5")
    # HMC with a fixed leapfrog count is not ergodic when the count turns an eigen-direction of the (whitened)
    # target by a multiple of pi: x' = +-x whatever the momentum (fix-native-rest, 2026-12-04). NumPyro's HMC, the
    # reference, draws no jitter, so neither does the product. The adapted run below reached such a step (its
    # draws were (0.84, 1.61, 0.27) on every run): the moments are checked on a step whose per-iteration angles
    # are known, and the adapted run on what adaptation guarantees. Unit mass, eps 0.15, 10 steps: the covariance's
    # eigenvalues are (3 +- sqrt(2)) / 2, omega = 0.673 and 1.123, the leapfrog angle 2 asin(omega eps / 2) per
    # step, 1.01 and 1.69 rad per iteration (sin 0.85 and 0.99: far from 0 and pi).
    var hmc_fixed = run_case(ALGO_HMC, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 12, False, 0.15, False)
    _gauss_moments(hmc_fixed, "hmc (eps 0.15, unit mass)", 0.15, 0.2)
    var hmc = run_case(ALGO_HMC, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 12, False)
    var acc = 0.0
    for i in range(len(hmc.ef[0])):
        acc += Float64(hmc.ef[0][i])
    acc /= Float64(len(hmc.ef[0]))
    var steps = String("")
    for c in range(len(hmc.step)):
        require(hmc.step[c] > Float32(0.0) and hmc.step[c] < Float32(10.0), "hmc: adapted step " + String(hmc.step[c]))
        steps += String(hmc.step[c]) + " "
    print("hmc adapted: steps " + steps + "inverse mass (" + String(hmc.invm[0]) + ", " + String(hmc.invm[1])
          + ") mean acceptance " + String(acc))
    # dual averaging aims the warmup's acceptance at 0.8; the sampling step exp(x_bar) lands near it
    require(acc > 0.6 and acc < 0.97, "hmc: mean acceptance " + String(acc) + " after adaptation to 0.8")
    var rwm = run_case(ALGO_RWM, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 2000, 13, False)
    _gauss_moments(rwm, "rwm", 0.25, 0.35)
    # the NUTS tree depth stays within its bound; HMC takes its fixed 10 steps
    for i in range(len(nuts.ei[2])):
        require(nuts.ei[2][i] >= 1 and nuts.ei[2][i] <= 8, "nuts: tree depth within [1, 8]")
    for i in range(len(hmc.ei[1])):
        require(hmc.ei[1][i] == 10, "hmc: 10 leapfrog steps")
    comptime if not CPU_COLUMN_BUILD:
        same_outputs(run_case(ALGO_NUTS, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 11, True), nuts,
                     "nuts mvn: device vs host")
        same_outputs(run_case(ALGO_NUTS, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 14, True, 1.0, True, True),
                     dense, "nuts mvn (dense mass): device vs host")
        same_outputs(run_case(ALGO_HMC, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 500, 12, True), hmc,
                     "hmc mvn: device vs host")
        same_outputs(run_case(ALGO_RWM, MODEL_MVN, loc, cov, 0, 2, False, 8, 300, 2000, 13, True), rwm,
                     "rwm mvn: device vs host")


def check_models_run() raises:
    """The three data models through NUTS (small: 4 chains, 150 warmup, 100 draws): every chain starts, and on a
    GPU build the device column equals the host column word for word."""
    var x = List[Float32](length=40 * 2, fill=Float32(0.0))
    var yr = List[Float32](length=40, fill=Float32(0.0))
    var yb = List[Float32](length=40, fill=Float32(0.0))
    for i in range(40):
        var a = Float32(i % 7) * Float32(0.25) - Float32(0.75)
        var b = Float32(i % 5) * Float32(0.5) - Float32(1.0)
        x[2 * i] = a
        x[2 * i + 1] = b
        yr[i] = Float32(0.5) + Float32(1.5) * a - b + Float32((i % 3) - 1) * Float32(0.25)
        yb[i] = Float32(1.0) if (a - b + Float32((i % 4) - 2) * Float32(0.3)) > Float32(0.0) else Float32(0.0)
    var ys: List[Float32] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]
    var ss: List[Float32] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
    var lin = run_case(ALGO_NUTS, MODEL_LINREG, x, yr, 40, 2, True, 4, 150, 100, 21, False)
    var lgr = run_case(ALGO_NUTS, MODEL_LOGREG, x, yb, 40, 2, True, 4, 150, 100, 22, False)
    var hier = run_case(ALGO_NUTS, MODEL_HIER, ys, ss, 0, 8, False, 4, 150, 100, 23, False)
    for i in range(len(hier.sites[1])):
        require(hier.sites[1][i] > Float32(0.0), "hier: tau draws are positive")
    for i in range(len(lin.sites[2])):
        require(lin.sites[2][i] > Float32(0.0), "linreg: sigma draws are positive")
    comptime if not CPU_COLUMN_BUILD:
        same_outputs(run_case(ALGO_NUTS, MODEL_LINREG, x, yr, 40, 2, True, 4, 150, 100, 21, True), lin,
                     "nuts linreg: device vs host")
        same_outputs(run_case(ALGO_NUTS, MODEL_LOGREG, x, yb, 40, 2, True, 4, 150, 100, 22, True), lgr,
                     "nuts logreg: device vs host")
        same_outputs(run_case(ALGO_NUTS, MODEL_HIER, ys, ss, 0, 8, False, 4, 150, 100, 23, True), hier,
                     "nuts hier: device vs host")


def check_dense_step() raises:
    """One leapfrog step, the energies, the U-turn test and the momentum draw under a mass matrix with off-diagonal
    elements, by hand. The target is N(0, S) with S = [[1, 0.6], [0.6, 1]] and M^-1 = S, so P S = I and the step is one
    rotation in every direction: from the mode with the momentum r, one step of size e = sqrt 3 takes the position to
    e S r and the momentum to (1 - e^2 / 2) r = -r / 2. With r = (1, -2): S r = (-0.2, -1.4) and r . S r = 2.6, so the
    log density falls by 3/2 x 2.6 = 3.9, the kinetic energy goes from 1.3 to 2.6 / 8 = 0.325, and with rho = r / 2 the
    start's end gives 1.3 > 0 and the new end -0.65 < 0: a U-turn, whichever end is the left one. The factor of S is
    L = [[1, 0], [0.6, 0.8]], and a draw r = L^-T z is z_1 / 0.8 and z_0 - 0.6 r_1."""
    var loc: List[Float32] = [0.0, 0.0]
    var precision: List[Float32] = [1.5625, -0.9375, -0.9375, 1.5625]
    var m = _model(MODEL_MVN, loc, precision, 0, 2, False, 1.0, 1.0, 1.0)
    var invm: List[Float32] = [1.0, 0.6, 0.6, 1.0]
    var im = fp(Int(invm.unsafe_ptr()))
    var start: List[Float32] = [1.0, -2.0]
    var r: List[Float32] = [1.0, -2.0]
    var th: List[Float32] = [0.0, 0.0]
    var g: List[Float32] = [0.0, 0.0]
    var rho: List[Float32] = [0.5, -1.0]
    var sp = fp(Int(start.unsafe_ptr()))
    var rp = fp(Int(r.unsafe_ptr()))
    var hp = fp(Int(rho.unsafe_ptr()))
    require(_near(Float64(kinetic[True](rp, im, 2)), 1.3, 1e-6), "dense: the kinetic energy at the start")
    var lp = leapfrog[True](m, fp(Int(th.unsafe_ptr())), rp, fp(Int(g.unsafe_ptr())), im, Float32(1.7320508075688772))
    require(_near(Float64(th[0]), -0.34641016151, 1e-6) and _near(Float64(th[1]), -2.42487113060, 1e-6),
            "dense: the position after a step (" + String(th[0]) + ", " + String(th[1]) + ")")
    require(_near(Float64(r[0]), -0.5, 1e-6) and _near(Float64(r[1]), 1.0, 1e-6),
            "dense: the momentum after a step (" + String(r[0]) + ", " + String(r[1]) + ")")
    require(_near(Float64(lp), -3.9, 1e-6), "dense: the log density after a step " + String(lp))
    require(_near(Float64(kinetic[True](rp, im, 2)), 0.325, 1e-6), "dense: the kinetic energy after a step")
    require(not persists[True](sp, rp, hp, im, 2), "dense: the new end on the right has turned")
    require(not persists[True](rp, sp, hp, im, 2), "dense: the new end on the left has turned")
    require(persists[True](sp, sp, hp, im, 2), "dense: the start's end has not")
    var words = List[Int64](length=PL_COUNT, fill=Int64(0))
    words[PL_D] = Int64(2)
    words[PL_SEED_LO] = Int64(5)
    var root: List[Float32] = [1.0, 0.0, 0.6, 0.8]
    draw_momentum[True](plan_read(i64p(Int(words.unsafe_ptr()))), 3, 11, BAYES_P_MOMENTUM, 0, rp, fp(Int(root.unsafe_ptr())))
    var z0 = Float64(bayes_normal(UInt32(5), UInt32(0), 3, 11, BAYES_P_MOMENTUM, 0))
    var z1 = Float64(bayes_normal(UInt32(5), UInt32(0), 3, 11, BAYES_P_MOMENTUM, 1))
    require(_near(Float64(r[1]), z1 / 0.8, 1e-6) and _near(Float64(r[0]), z0 - 0.6 * (z1 / 0.8), 2e-6),
            "dense: a momentum (" + String(r[0]) + ", " + String(r[1]) + ")")
    # read through their addresses above
    _ = len(loc)
    _ = len(precision)
    _ = len(invm)
    _ = len(start)
    _ = len(r)
    _ = len(th)
    _ = len(g)
    _ = len(rho)
    _ = len(words)
    _ = len(root)


def run_checks() raises:
    check_stream()
    check_models()
    check_conditionals()
    check_dense_step()
    check_schedule()
    check_samplers()
    check_models_run()
    print("bayes samplers: all checks passed")
