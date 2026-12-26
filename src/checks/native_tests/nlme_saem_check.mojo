# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SAEM on the host column (lane saem-1, 2026-11-29; nlme/saem*.mojo, the same bodies the device kernels run one
thread per unit).

    constants: the Student t normaliser (t_1: -log pi; t_4: log 3/8, the density 0.375 at 0) and the step-size
        schedule (gamma 1 in the exploratory phase, 1/j in the smoothing phase, 1/j^0.7 under smoothing_alpha 0.7)
    the parameter classes of a model with every kind of effect: which THETAs have closed forms
    the complete-data derivatives (exponential and proportional random effects, power and linear covariate
        effects, a full OMEGA, combined error): the exact gradient against central differences of L and the exact
        Hessian (recovered from the Louis term H/2 - g g'/4) against central differences of the gradient (the
        test's oracle; no runtime path differences)
    determinism: the same seed gives the same bits; another seed, other bits; two chains run
    recovery: 40 subjects simulated by the family at known THETA, OMEGA, SIGMA; SAEM from nlme_check's perturbed
        start recovers them within FOCEI's tolerances (nlme_check.mojo), agrees with FOCEI from the same start
        within the stated band, gives finite standard errors by both methods and an importance-sampling OFV within
        the stated band of the FOCEI OFV
    the numerical M-step: a model whose V has no random effect and whose error is combined (V, both SIGMAs by the
        family's BFGS on the complete-data objective) recovers its simulated truth
"""
from std.math import log, exp
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.nlme_cases import Population, one_cmt_settings, f64s
from checks.native_tests.nlme_saem_cases import saem_population, saem_population_at, saem_start, saem_light
from nlme.layout import (
    MK, MQ, MODEL_ONE_CMT, METHOD_FOCEI, METHOD_SAEM, ERROR_PROPORTIONAL, ERROR_COMBINED, ETA_PROPORTIONAL, COV_POWER,
    COV_LINEAR, OUT_STRIDE,
)
from nlme.records import NlmeRecords
from nlme.settings import NlmeSettings, nlme_request
from nlme.spec import spec_read
from nlme.host_backend import _fp, _ip
from nlme.pk import HdLayout
from nlme.passes_columns import pas_host_arena
from nlme.host_column import NlmeHostColumn
from nlme.saem import saem_spec_read, saem_subject_derivs, saem_block, SPAR_WORDS
from nlme.saem_types import SaemSettings, saem_classes, saem_words
from nlme.saem_driver import saem_t_const, saem_gamma
from nlme.saem_host import SaemHost


def _close(a: Float64, b: Float64, rel: Float64) -> Bool:
    return abs(a - b) <= rel * max(abs(b), Float64(1e-30))


def test_t_constant_and_step_sizes() raises:
    require(_close(saem_t_const(1), -log(Float64(3.141592653589793)), 1e-12), "t_1 constant")
    require(_close(saem_t_const(4), log(Float64(0.375)), 1e-12), "t_4 constant (density 3/8 at 0)")
    require(saem_gamma(1, 10, 0.0, 1.0) == 1.0 and saem_gamma(10, 10, 0.0, 1.0) == 1.0, "exploratory step 1")
    require(saem_gamma(11, 10, 0.0, 1.0) == 1.0 and saem_gamma(14, 10, 0.0, 1.0) == 0.25, "smoothing step 1/j")
    require(_close(saem_gamma(14, 10, 0.0, 0.7), exp(-0.7 * log(Float64(4.0))), 1e-12), "smoothing step 1/j^0.7")


def test_block_kernel_draws() raises:
    for it in range(1, 40):
        var b = saem_block(5, it, UInt64(99), it % 3)  # lane final-pmx: one draw per pass (saemix main_estep.R:67)
        require(b.m == it % 4 + 2, "block size")
        require(Int(b.vk[0]) == 0, "the block holds component 0")
        for i in range(b.m):
            for j in range(i):
                require(b.vk[i] != b.vk[j], "the block's components are distinct")
        require(b.rot == (5 if b.m < 5 else 1), "rotations")


def _rich() -> NlmeSettings:
    """Exponential eta on CL (its chain holds log CL), proportional eta on V, a full OMEGA, a power effect on CL,
    linear effects on V and on CL, combined error."""
    var st = NlmeSettings(MODEL_ONE_CMT, METHOD_SAEM, ERROR_COMBINED)
    st.theta = f64s(2.0, 20.0)
    st.eta_of[0] = 0
    st.eta_of[1] = 1
    st.eta_kind[1] = ETA_PROPORTIONAL
    st.q = 2
    st.omega_full = True
    st.omega = f64s(0.09, 0.02, 0.02, 0.04)
    st.sigma = f64s(0.04, 0.01)
    st.c = 3
    st.cov_param[0] = 0
    st.cov_col[0] = 0
    st.cov_kind[0] = COV_POWER
    st.cov_ref[0] = 70.0
    st.cov_init[0] = 0.75
    st.cov_param[1] = 1
    st.cov_col[1] = 0
    st.cov_kind[1] = COV_LINEAR
    st.cov_ref[1] = 60.0
    st.cov_init[1] = 0.01
    st.cov_param[2] = 0
    st.cov_col[2] = 0
    st.cov_kind[2] = COV_LINEAR
    st.cov_ref[2] = 60.0
    st.cov_init[2] = -0.005
    return st^


def test_parameter_classes() raises:
    var req = nlme_request(_rich())
    var cls = saem_classes(req.spec, req.sh)
    require(cls.psi[0] == 1 and cls.psi[1] == 0, "the CL chain holds log CL, the V chain holds eta")
    require(cls.cova[0] == 1 and cls.cova[1] == 0 and cls.cova[2] == 0, "only the power effect on CL is mu-referenced")
    # phi: log CL, log V, 3 covariate THETAs, 3 OMEGA, 2 SIGMA
    var want: List[Float32] = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    for i in range(req.sh.p):
        require(cls.bmask[i] == want[i], "bmask[" + String(i) + "]")
    require(len(cls.u_eta) == 2 and cls.u_cov[0] == -1 and cls.u_cov[1] == 0 and cls.u_phi[1] == 2,
            "the regression: log CL and the power effect")


def _derivs(mut sb: SaemHost, phi: List[Float64], u: Int, want_h: Bool, mut hess: List[Float32]) -> List[Float32]:
    var p = len(phi)
    var spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
    for i in range(p):
        spar[i] = Float32(phi[i])
    var row = List[Float32](length=OUT_STRIDE, fill=Float32(0.0))
    var sidx = u % sb.n_sub
    var s = spec_read(_ip(sb.spec), _fp(sb.fs))
    var w = saem_spec_read(_ip(sb.sw))
    var offp = _ip(sb.off)
    var r0 = Int(offp[sidx])
    var r1 = Int(offp[sidx + 1])
    var cov = _fp(sb.cov) + sidx * sb.ncov
    # lane nlme-gpu-frame-1: the unit's workspace, the host column's layout
    var aw = List[Float32](length=HdLayout.WORDS, fill=Float32(0.0))
    var ar = pas_host_arena(_fp(aw))
    if want_h:
        saem_subject_derivs[True, False](s, w, _fp(spar), _fp(sb.rf), _ip(sb.ri), r0, r1, cov, _fp(sb.z) + u * MQ, _fp(row),
                                  _fp(hess), p, ar)
    else:
        saem_subject_derivs[False, False](s, w, _fp(spar), _fp(sb.rf), _ip(sb.ri), r0, r1, cov, _fp(sb.z) + u * MQ,
                                   _fp(row), _fp(row), p, ar)
    _ = spar^  # _fp carries an address: spar stays alive past the call that reads it
    _ = aw^    # ar's words
    return row^


def test_complete_data_derivatives() raises:
    var st = _rich()
    var req = nlme_request(st)
    var pop = saem_population_at(st, 4, UInt64(13))
    var cls = saem_classes(req.spec, req.sh)
    var rec = pop.records(MODEL_ONE_CMT, True)
    var sb = SaemHost(req.spec.copy(), req.fs.copy(), saem_words(cls, saem_light(), rec.n_sub), rec, req.sh.p,
                      cls.bmask.copy(), 1, UInt64(1), UInt64(2))
    var p = req.sh.p
    var spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
    for i in range(p):
        spar[i] = Float32(req.phi[i])
    sb.init_chains(spar)
    for u in range(sb.n_units):
        sb.z[u * MQ] = sb.z[u * MQ] + Float32(0.1)
        sb.z[u * MQ + 1] = Float32(-0.05) + Float32(0.02) * Float32(u)
    var phi = req.phi.copy()
    for i in range(p):
        phi[i] = phi[i] + Float64(0.05) * Float64((i % 3) - 1)
    var step = Float64(1e-2)
    for u in range(sb.n_units):
        var hess = List[Float32](length=p * p, fill=Float32(0.0))
        var base = _derivs(sb, phi, u, True, hess)
        require((base[0] - base[0]) == Float32(0.0), "the complete-data objective is not finite")
        var dummy = List[Float32](length=1, fill=Float32(0.0))
        for i in range(p):
            # fix-native-rest, 2026-12-04: Richardson's extrapolation of the central differences at step and step / 2
            # (error O(step^4)). One step's O(step^2) error was 5 percent on the linear covariate THETA phi[3]:
            # V (1 + theta (WT - 60)) has derivatives of order (WT - 60)^k in theta, so a step of 0.01 (the
            # value itself) moved V by up to 40 percent (unit 1, d2L/dphi[3]dphi[8]: 17.95 exact, 18.91 differences)
            var up = phi.copy()
            var dn = phi.copy()
            var up2 = phi.copy()
            var dn2 = phi.copy()
            up[i] = up[i] + step
            dn[i] = dn[i] - step
            up2[i] = up2[i] + Float64(0.5) * step
            dn2[i] = dn2[i] - Float64(0.5) * step
            var ru = _derivs(sb, up, u, False, dummy)
            var rd = _derivs(sb, dn, u, False, dummy)
            var ru2 = _derivs(sb, up2, u, False, dummy)
            var rd2 = _derivs(sb, dn2, u, False, dummy)
            # the steps as float32 words carry them (phi is handed over in float32)
            var hs = Float64(Float32(up[i])) - Float64(Float32(dn[i]))
            var hs2 = Float64(Float32(up2[i])) - Float64(Float32(dn2[i]))
            var g = Float64(base[1 + i])
            var fd = (Float64(4.0) * (Float64(ru2[0]) - Float64(rd2[0])) / hs2
                      - (Float64(ru[0]) - Float64(rd[0])) / hs) / Float64(3.0)
            require(abs(fd - g) <= 5e-2 * max(Float64(1.0), abs(g)),
                    "unit " + String(u) + ": dL/dphi[" + String(i) + "] exact " + String(g) + ", differences " + String(fd))
            for j in range(p):
                var h = Float64(2.0) * (Float64(hess[i * p + j]) + Float64(0.25) * g * Float64(base[1 + j]))
                var fdh = (Float64(4.0) * (Float64(ru2[1 + j]) - Float64(rd2[1 + j])) / hs2
                           - (Float64(ru[1 + j]) - Float64(rd[1 + j])) / hs) / Float64(3.0)
                require(abs(fdh - h) <= 5e-2 * max(Float64(1.0), abs(h)),
                        "unit " + String(u) + ": d2L/dphi[" + String(i) + "]dphi[" + String(j) + "] exact " + String(h)
                        + ", differences " + String(fdh))


def _saem_req(st: NlmeSettings) raises -> NlmeSettings:
    var s = st.copy()
    s.method = METHOD_SAEM
    return s^


def test_seed_determinism_and_chains() raises:
    var pop = saem_population(8, UInt64(21))
    var req = nlme_request(_saem_req(saem_start(METHOD_SAEM)))
    var a = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, saem_light())
    var b = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, saem_light())
    var other = saem_light()
    other.seed = UInt64(23457)
    var c = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, other)
    var same = True
    var differ = False
    for i in range(req.sh.p):
        same = same and a.base.phi[i] == b.base.phi[i]
        differ = differ or a.base.phi[i] != c.base.phi[i]
    require(same and a.base.ofv == b.base.ofv, "the same seed must give the same estimates and OFV")
    require(differ, "another seed must give other estimates")
    var two = saem_light()
    two.n_chains = 2
    var d = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, two)
    require((d.base.ofv - d.base.ofv) == 0.0, "two chains: the OFV is finite")


def test_saem_recovers_known_parameters_and_agrees_with_focei() raises:
    var pop = saem_population(40, UInt64(7))
    var st = SaemSettings()
    st.n_exploratory = 150
    st.n_smoothing = 100
    st.n_annealing = 75
    st.n_fim_iter = 60
    st.n_is_samples = 1000
    var req = nlme_request(_saem_req(saem_start(METHOD_SAEM)))
    var res = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), req, st)
    # rep: CL, V, weight exponent, OMEGA_CL, OMEGA_V, SIGMA_prop (nlme_check's tolerances)
    var r = res.base.rep.copy()
    require(abs(r[0] / 2.0 - 1.0) < 0.15, "CL " + String(r[0]))
    require(abs(r[1] / 20.0 - 1.0) < 0.15, "V " + String(r[1]))
    require(abs(r[2] - 0.75) < 0.6, "weight exponent " + String(r[2]))
    require(r[3] > 0.04 and r[3] < 0.2, "OMEGA_CL " + String(r[3]))
    require(r[4] > 0.015 and r[4] < 0.1, "OMEGA_V " + String(r[4]))
    require(r[5] > 0.005 and r[5] < 0.018, "SIGMA " + String(r[5]))
    require(res.base.cov_ok and res.cov_lin_ok, "a covariance failed (SA " + String(res.base.cov_ok) + ", lin "
            + String(res.cov_lin_ok) + ")")
    for i in range(len(res.base.se)):
        var a = res.base.se[i]
        var b = res.se_lin[i]
        require(a > 0.0 and (a - a) == 0.0 and b > 0.0 and (b - b) == 0.0, "standard error " + String(i))
        # the two estimators of the information agree within a factor 3 on this fixture
        require(a / b < 3.0 and b / a < 3.0, "standard errors SA " + String(a) + " vs linearisation " + String(b))
    # FOCEI from the same start: estimates within 10 % (THETA) / a factor 1.5 (variances); OFVs within the band
    var fo = NlmeHostColumn.fit(pop.records(MODEL_ONE_CMT, True), nlme_request(saem_start(METHOD_FOCEI)))
    require(fo.status <= 1, "FOCEI did not converge")
    for i in range(2):
        require(abs(r[i] / fo.rep[i] - 1.0) < 0.1, "THETA " + String(i) + " SAEM " + String(r[i]) + " FOCEI "
                + String(fo.rep[i]))
    for i in range(3, 6):
        require(r[i] / fo.rep[i] < 1.5 and fo.rep[i] / r[i] < 1.5, "variance " + String(i) + " SAEM " + String(r[i])
                + " FOCEI " + String(fo.rep[i]))
    var band = 5.0 + 0.02 * abs(fo.ofv)
    require(abs(res.base.ofv - fo.ofv) < band, "IS OFV " + String(res.base.ofv) + " vs FOCEI OFV " + String(fo.ofv))
    require(abs(res.ofv_lin - fo.ofv) < band, "linearised OFV " + String(res.ofv_lin) + " vs FOCEI " + String(fo.ofv))
    require(len(res.history) == (st.n_burn + st.n_exploratory + st.n_smoothing) * req.sh.p, "one history row per iteration")
    # the conditional variances are positive and below OMEGA's (the data inform every subject)
    for s in range(40):
        for a in range(2):
            var v = Float64(res.cond_var[s * MQ + a])
            require(v > 0.0 and v < r[3 + a] * 1.5, "conditional variance of subject " + String(s))


def test_numerical_m_step() raises:
    # truth: an eta on CL only (V has none: its THETA has no closed form), combined error (no closed form)
    var truth = one_cmt_settings(METHOD_FOCEI, ERROR_COMBINED)
    truth.eta_of[1] = -1
    truth.q = 1
    truth.omega = f64s(0.09)
    truth.sigma = f64s(0.01, 0.01)
    var pop = saem_population_at(truth, 40, UInt64(17))
    var start = truth.copy()
    start.method = METHOD_SAEM
    start.theta = f64s(3.0, 14.0)
    start.omega = f64s(0.2)
    start.sigma = f64s(0.04, 0.04)
    start.cov_init[0] = 0.3
    var st = SaemSettings()
    # lane w942 (2026-12-26): 50 + 30 iterations (were 120 + 80, 5.3 s of the check's 7.8): each runs the family's BFGS
    # over the three parameters without a closed form, which is this test's whole cost. The subjects, the start and
    # the bands are the ones it had; the longer schedule and the comparison with FOCEI are the recovery test's above.
    # Lane w942a: the annealing (a floor on OMEGA alone here: 0.2 x 0.97^25 = 0.093, about the truth) ends at iteration
    # 25, so 25 whole steps follow it before the 30 averaged ones. The proportional SIGMA (the second; most of the
    # variance at these concentrations) has its band under its start (0.03 against 0.04; it was 0.1): an M-step that
    # leaves SIGMA where it began fails. The additive one keeps 0.1: these data hold it loosely.
    st.n_exploratory = 50
    st.n_smoothing = 30
    st.n_annealing = 25
    st.n_fim_iter = 10
    st.n_is_samples = 200
    var res = NlmeHostColumn.fit_saem(pop.records(MODEL_ONE_CMT, True), nlme_request(start), st)
    var r = res.base.rep.copy()
    require(abs(r[0] / 2.0 - 1.0) < 0.15, "CL " + String(r[0]))
    require(abs(r[1] / 20.0 - 1.0) < 0.15, "V (numerical M-step) " + String(r[1]))
    require(r[3] > 0.03 and r[3] < 0.25, "OMEGA_CL " + String(r[3]))
    require(r[4] > 0.0 and r[5] > 0.0 and r[4] < 0.1 and r[5] < 0.03, "SIGMA " + String(r[4]) + ", " + String(r[5]))
    require(res.base.n_eval > 1, "the numerical M-step evaluated the complete-data objective")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
