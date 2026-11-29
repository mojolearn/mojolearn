# SPDX-License-Identifier: Apache-2.0
"""Fits of ``mojolearn.pharmacometrics.NonlinearMixedEffects`` on published datasets, compared with the published
NONMEM / nlmixr2 / saemix / nlme results (test tooling, lane pmx-e2e-1, 2026-11-29; not product code).

    python3 tools/e2e/pharmacometrics/run_compare.py --out <dir> [--devices auto|cpu|cpu,gpu] [--seeds 5]

needs an installed mojolearn wheel (core, plus the GPU wheel for the GPU column) and numpy. It writes
``<dir>/e2e_pharmacometrics_report.md`` and ``<dir>/e2e_pharmacometrics_report.json``, one log per fit under
``<dir>/logs/``, and prints one ``PMXE2E`` line per step. Exit 0 when every fit ran and every compared row is inside
its tolerance, 2 when every fit ran but a row is OUTSIDE, 1 when a fit failed or crashed (its row says why).

WHAT IS COMPARED. Only published fits our estimator expresses exactly: the same structural model (closed form
where the source integrated an ODE of the same linear system), the same parameterisation, random-effect forms,
residual error, data encoding and initial estimates as the source states (``CASES``, each with its source). Fits it
cannot express are listed with the missing feature (``published.NOT_EXPRESSIBLE``): that list is the estimator's gap
list. Published numbers are the strings of published.py, copied as printed; nothing is adjusted.

CONVENTIONS, handled here and written into the report (``CONVENTIONS``):
- THETA: ours are typical values on the natural scale (``theta_``); nlmixr2 prints log-scale ``tka``, ``tcl``,
  ``tv`` (log of the typical value), nlme log ke / ka / Cl: compared as log(theta_).
- OMEGA: ours and NONMEM's and nlmixr2's ``~`` values are variances (``omega_``); nlmixr2's printed ``BSV(CV%)`` is
  100 sqrt(exp(omega) - 1) for an exponential eta; nlme prints standard deviations and correlations.
- SIGMA: ours (``sigma_``) and NONMEM's SIGMA are variances; nlmixr2 ``add.sd`` / ``add.err`` and saemix ``a`` are
  standard deviations: compared as sqrt(sigma_).
- OFV: our ``ofv_`` is -2 log L without the n log(2 pi) constant, NONMEM's convention ("REPORTED OBJECTIVE FUNCTION
  DOES NOT CONTAIN CONSTANT"), and nlmixr2's ``OBJF`` ("matches NONMEM's objective function"): compared directly.
  A printed log-likelihood is -(ofv_ + N log 2 pi) / 2 with N the observations; AIC = -2 LL + 2 p, BIC = -2 LL +
  p log N (nlmixr2, nlme), saemix's BIC p log(number of subjects) (its printed BIC - AIC fixes that). p is the
  number of estimated parameters (the side of ``covariance_``).
- SAEM: nlmixr2's SAEM ``OBJF`` is "by FOCEi approximation": our ``ofv_lin_`` (FOCEI at the SAEM estimates). saemix's
  importance-sampling -2LL is compared with -2 ``loglik_is_`` (with its constants; whether saemix's includes them is
  NOT FOUND stated, so the row is INFO); saemix's linearisation is not our FOCEI linearisation (INFO).
- Standard errors: ours are of the natural-scale values; a log-scale SE is se / theta (exact for the delta method at
  the estimate, which is how both sides map their internal scale), an SD's SE is se(var) / (2 sd).
- Shrinkage: ours are fractions, 1 - sd(eta-hat) / sqrt(omega) (sd over subjects, divisor n) and 1 - sd(IWRES);
  NONMEM's SD form and nlmixr2's Shrink(SD)% are percents of the same ratio; NONMEM's VR form is 1 - (1 - SD)^2.
- Dosing: a dose record at TIME 0 placed before the observation at TIME 0 (records at equal times keep their
  order): that observation is the pre-absorption concentration 0, as in every source model.
- PHENO's CL = THETA(1) * WGT, V = THETA(2) * WGT is fitted EXACTLY by dividing each dose by WGT (loaders.pheno:
  the same likelihood for every parameter value), and (lane pmx-gaps-2) also as written: power effects of WGT with
  the exponent fixed at 1 (covariate_fixed) and $THETA's bounds held (pheno-focei-nonmem-form).

TOLERANCES (stated per method from estimation theory, ``TOL``): two exact implementations of one objective at one
optimum differ by their convergence only. FO / FOCE / FOCEI / Laplace against the same method: fixed effects within
2 % (log scale 0.02), variances 5 %, SDs 3 %, CV 3 %, shrinkage 2 points, correlations 0.02, standard errors 10 %, OFV
0.1, each widened to 0.15 SE where an SE is known (an OFV tolerance d leaves a parameter free over SE sqrt(2 d):
0.15 SE at d = 0.01) and never tighter than half a unit of the printed value's last digit. SAEM against SAEM: the
estimates are random; our Monte Carlo error is MEASURED over ``--seeds`` runs and a row passes within
max(floor, 3 sqrt(2) sd) (the published run carries an error of the same size), floors: fixed effects 3 % (log 0.03),
variances 15 %, SDs 5 %, CV 8 %, shrinkage 3 points, correlations 0.03, SEs 25 %, objectives 1.0. A different method
(nlme's Lindstrom-Bates beside our FOCE) or an unverified convention is INFO: shown, never counted as a pass.

PARALLEL PLAN (AGENTS.md hard rules): every fit is an independent unit (case x device x seed), run in its own
process; CPU units run ``--workers`` at a time (default the allocation's cores: MOJOLEARN_ALLOC_CORES, else the
affinity), GPU units ``--gpu-workers`` at a time (default 4) beside them. Each CPU fit also spreads its subjects over
the cores (the estimator's host column), so the pool is the cores, not more. The job prints busy cores of total.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import published  # noqa: E402  (this directory's module)

LOG2PI = math.log(2.0 * math.pi)
REPORT = "e2e_pharmacometrics_report"
SAEM_SEEDS = (23456, 1, 2, 3, 4, 5, 6, 7, 8, 9)

E = math.exp

# ---------------------------------------------------------------- the fits we run (each with its source settings)
_THEO_INIT = dict(theta=[E(0.45), E(1.0), E(3.45)], omega=[0.6, 0.3, 0.1], sigma=[0.7 ** 2], error="additive")
_DET = dict(max_iter=1000)


def _case(cid, dataset, model, kwargs, klass, extractor, compares, note):
    return dict(id=cid, dataset=dataset, model=model, kwargs=kwargs, klass=klass, extractor=extractor,
                compares=compares, note=note)


CASES = [
    _case("theo-focei", "theoph_mg", "one_compartment_oral", dict(_THEO_INIT, method="focei", **_DET), "DET",
          "nlmixr2_theo",
          [("nlmixr2-theo-focei-saemarticle", None), ("nlmixr2-theo-focei-imp", None),
           ("nlmixr2-theo-focei-babel", None), ("nlmixr2-theo-focei-ladder", None)],
          "nlmixr2 reference model (PUBLISHED_ESTIMATES.md 1a): ini tka 0.45, tcl 1, tv 3.45, eta.ka ~ 0.6, eta.cl ~ "
          "0.3, eta.v ~ 0.1, add.sd 0.7; the ODE of the sources is this closed form"),
    _case("theo-focei-lincmt", "theoph_mg", "one_compartment_oral",
          dict(_THEO_INIT, theta=[E(0.45), 2.7, E(3.45)], theta_bounds=[None, (0.0, 100.0), None], method="focei",
               **_DET), "DET", "nlmixr2_theo",
          [("nlmixr2-theo-focei-lincmt", None)],
          "running_nlmixr's linCmt() model: tcl <- log(c(0, 2.7, 100)) (initial CL 2.7 with its bounds 0 and 100 held: "
          "lane pmx-gaps-2), the rest as theo-focei"),
    _case("theo-foce", "theoph_mg", "one_compartment_oral", dict(_THEO_INIT, method="foce", **_DET), "DET",
          "nlmixr2_theo", [("nlmixr2-theo-foce-ladder", None), ("nlmixr2-theo-nlme-running", "NEAREST")],
          "ladder article est='foce'; nlmixr2's 'nlme' fit beside it as the nearest method (INFO)"),
    _case("theo-fo", "theoph_mg", "one_compartment_oral", dict(_THEO_INIT, method="fo", **_DET), "DET",
          "nlmixr2_theo", [("nlmixr2-theo-fo-ladder", None), ("nlmixr2-theo-foi-ladder", None)],
          "ladder article est='fo'; its 'foi' row is the same fit under additive error (the interaction only "
          "changes a residual variance that does not depend on the prediction)"),
    _case("theo-laplace", "theoph_mg", "one_compartment_oral", dict(_THEO_INIT, method="laplace", **_DET), "DET",
          "nlmixr2_theo", [("nlmixr2-theo-laplace-ladder", None), ("nlmer-babel-theo", None)],
          "ladder article est='laplace'; lme4::nlmer's Laplace (nAGQ=1) through babelmixr2 is the same approximation "
          "by another implementation"),
    _case("theo-saem-nlmixr2", "theoph_mg", "one_compartment_oral",
          dict(_THEO_INIT, method="saem", n_exploratory=200, n_smoothing=300, n_chains=3, n_kernel_iter=(2, 2, 2)),
          "SAEM", "nlmixr2_theo",
          [("nlmixr2-theo-saem-running", None), ("nlmixr2-theo-saem-home", None), ("nlmixr2-theo-saem-imp", None)],
          "saemControl defaults (nlmixr2est refman): nBurn = 200 -> n_exploratory, nEm = 300 -> n_smoothing, nmc = 3 "
          "-> n_chains, nu = c(2, 2, 2) -> n_kernel_iter; the rest ours (saemix's defaults)"),
    _case("theo-saem-nlmixr2-250", "theoph_mg", "one_compartment_oral",
          dict(_THEO_INIT, method="saem", n_exploratory=250, n_smoothing=350, n_chains=3, n_kernel_iter=(2, 2, 2)),
          "SAEM", "nlmixr2_theo", [("nlmixr2-theo-saem-saemarticle", None)],
          "saem article: saemControl(nBurn = 250L, nEm = 350L), nmc = 3 (default)"),
    _case("theo-saem-saemix-200-100", "theoph_mg", "one_compartment_oral",
          dict(_THEO_INIT, method="saem", n_exploratory=200, n_smoothing=100, n_chains=1), "SAEM", "nlmixr2_theo",
          [("saemix-babel-theo", None)],
          "saemix through babelmixr2: saemixControl(nbiter.saemix = c(200L, 100L)), saemix's default one chain"),
    _case("saemix-jss", "theo_saemix", "one_compartment_oral",
          dict(method="saem", theta=[1.0, 0.5, 20.0], omega=[1.0, 1.0, 1.0], sigma=[1.0], error="additive",
               covariates=[("CL", 0, "exponential", 0.0, -0.01)]),
          "SAEM", "saemix_jss", [("saemix-jss-theo", None)],
          "Comets et al. 2017 section 4.2: psi0 ka 1, V 20, CL 0.5 (ours in KA, CL, V order), ln(CL) = mu3 + "
          "beta BW (exponential effect, reference 0, initial -0.01 from psi0's second row), omega.init the saemix "
          "default diag(1) (paper, section 3), error.init a = 1 (saemix's default; not printed in the paper), "
          "saemixControl defaults (n_burn 5, K1 300, K2 100, one chain: ours are saemix's)"),
    _case("nlme-fm1-foce", "theoph_mgkg", "one_compartment_oral",
          dict(method="foce", theta=[E(0.45), E(-3.2), E(-3.2) / E(-2.45)],
               omega=[[0.4, 0.0, 0.0], [0.0, 0.07, 0.0], [0.0, 0.0, 0.02]], sigma=[0.5], error="additive", **_DET),
          "DET", "nlme_fm1", [("nlme-fm1Theo", "NEAREST")],
          "nlme fm1Theo.nlme: SSfol(Dose, Time, lKe, lKa, lCl), dose mg/kg, general positive-definite random "
          "effects. A full OMEGA on (log KA, log CL, log V) is the same family (log V = lCl - lKe is linear), so the "
          "fit is the same model; nlme starts from nlsList fits (not printed): our initials are ours. The method "
          "differs (Lindstrom-Bates vs FOCE): INFO"),
    _case("nlme-fm1-laplace", "theoph_mgkg", "one_compartment_oral",
          dict(method="laplace", theta=[E(0.45), E(-3.2), E(-3.2) / E(-2.45)],
               omega=[[0.4, 0.0, 0.0], [0.0, 0.07, 0.0], [0.0, 0.0, 0.02]], sigma=[0.5], error="additive", **_DET),
          "DET", "nlme_fm1", [("nlme-fm1Theo", "NEAREST")], "as nlme-fm1-foce with the Laplace method"),
    # lane pmx-gaps-2: the (KE, KA, CL) parameterisation (rate_clearance: KA, K, CL with V = CL / K)
    _case("nlme-fm2-foce", "theoph_mgkg", "one_compartment_oral",
          dict(method="foce", parameterization="rate_clearance", theta=[E(0.45), E(-2.45), E(-3.2)],
               omega=[0.4, 0.01, 0.03], sigma=[0.5], error="additive", **_DET),
          "DET", "nlme_fm2", [("nlme-fm2Theo", "NEAREST")],
          "nlme fm2Theo.nlme: SSfol(Dose, Time, lKe, lKa, lCl) with pdDiag(lKe + lKa + lCl): exponential (log-normal) "
          "random effects on KE, KA and CL, diagonal; ours parameterization='rate_clearance' (KA, K, CL; V = CL / K). "
          "nlme fits an SD of lKe at its boundary (1.93e-05); the method differs (Lindstrom-Bates vs FOCE): INFO"),
    _case("nlme-fm2-laplace", "theoph_mgkg", "one_compartment_oral",
          dict(method="laplace", parameterization="rate_clearance", theta=[E(0.45), E(-2.45), E(-3.2)],
               omega=[0.4, 0.01, 0.03], sigma=[0.5], error="additive", **_DET),
          "DET", "nlme_fm2", [("nlme-fm2Theo", "NEAREST")], "as nlme-fm2-foce with the Laplace method"),
    # lane pmx-gaps-2: NONMEM 7.3.0's theophylline $PRED model, now expressible
    _case("nonmem-theo-fo", "theoph_mg", "one_compartment_oral",
          dict(method="fo", parameterization="rate_clearance", theta=[3.0, 0.08, 0.04],
               theta_bounds=[(0.1, 10.0), (0.008, 0.8), (0.004, 0.9)],
               eta_model="additive", omega=[[2.0, 0.005, 0.1], [0.005, 0.0001, 0.006], [0.1, 0.006, 0.4]],
               sigma=[0.4], error="additive", covariates=[("CL", 0, "power", 1.0, 1.0)], covariate_fixed=[True],
               covariance_matrix="sandwich", max_iter=9999),
          "DET", "nonmem_theo", [("nonmem-theo-fo", None)],
          "ctl/theo_nonmem730_pharmpy_lst_echo.ctl: KA = THETA(1) + ETA(1), KE = THETA(2) + ETA(2), CL = THETA(3) * W "
          "+ ETA(3) (a power effect of WT, reference 1, exponent FIXED at 1, then an additive eta), F = DS KE KA / "
          "(CL (KA - KE)) (D(t)) = the one-compartment oral closed form with V = CL / KE (rate_clearance), DS = DOSE * "
          "WT (AMT = Dose x Wt), Y = F + EPS(1), $THETA (0.1,3,10) (0.008,0.08,0.8) (0.004,0.04,0.9) held, OMEGA "
          "BLOCK(3), FO (MAXEVAL=9999). DATA ASSUMED: NONMEM's theo.csv is not on disk; R's Theoph is the same 12 "
          "subjects"),
    _case("pheno-focei", "pheno_per_kg", "one_compartment",
          dict(method="focei", theta=[0.00469307, 1.00916], omega=[0.0309626, 0.031128], sigma=[0.0130865],
               error="proportional", covariates=[("V", 1, "linear", 0.0, 0.1)], covariance_matrix="sandwich", **_DET),
          "DET", "nonmem_pheno", [("nonmem-pheno", None)],
          "ctl/pheno_pharmpy_example.ctl: ADVAN1 TRANS2, TVCL = THETA(1) * WGT, TVV = THETA(2) * WGT, IF(APGR.LT.5) "
          "TVV = TVV * (1 + THETA(3)) (our 'linear' effect on the APGR<5 indicator, reference 0), exponential etas, "
          "Y = F + F * EPS(1) (proportional), METHOD=1 INTERACTION, $COV (the sandwich); doses per kg (exact)"),
    _case("pheno-focei-at-published", "pheno_per_kg", "one_compartment",
          dict(method="focei", theta=[4.69555e-03, 9.84258e-01], omega=[2.93508e-02, 2.79060e-02],
               sigma=[1.32410e-02], error="proportional", covariates=[("V", 1, "linear", 0.0, 1.58920e-01)],
               covariance_matrix="sandwich", **_DET),
          "DET", "nonmem_pheno", [("nonmem-pheno", None)],
          "the same model started AT NONMEM's final estimates: the objective there and how far the estimates move"),
    # lane pmx-gaps-2: the stream as written, with THETA bounds and fixed covariate exponents (no per-kg data identity)
    _case("pheno-focei-nonmem-form", "pheno", "one_compartment",
          dict(method="focei", theta=[0.00469307, 1.00916], omega=[0.0309626, 0.031128], sigma=[0.0130865],
               error="proportional",
               covariates=[("V", 1, "linear", 0.0, 0.1), ("CL", 0, "power", 1.0, 1.0), ("V", 0, "power", 1.0, 1.0)],
               covariate_fixed=[False, True, True], covariate_bounds=[(-0.99, None), None, None],
               theta_bounds=[(0.0, None), (0.0, None)], covariance_matrix="sandwich", **_DET),
          "DET", "nonmem_pheno", [("nonmem-pheno", None)],
          "ctl/pheno_pharmpy_example.ctl as written: TVCL = THETA(1) * WGT and TVV = THETA(2) * WGT as power effects "
          "of WGT (reference 1) with the exponent FIXED at 1, IF(APGR.LT.5) TVV = TVV * (1 + THETA(3)) with THETA(3)'s "
          "$THETA (-.99, .1) lower bound held, THETA (0, ...) bounds (a typical value's own), raw doses"),
    _case("bauer402-focei", "bauer402", "two_compartment",
          dict(method="focei", theta=[3.7, 9.8, 31.0, 8.6], eta=["V1", "CL", "V2", "Q"], omega=[0.02] * 4,
               sigma=[0.02], error="proportional", covariance_matrix="sandwich", **_DET),
          "DET", "nonmem_bauer402", [("nonmem-bauer402", None)],
          "ctl/bauer2019_402_iv2cpt.ctl: ADVAN3 TRANS4 (ours CL, V1, Q, V2), THETA (0,9.8) V1 (0,3.7) CL (0,8.6) V2 "
          "(0,31) Q, exponential etas in NONMEM's ETA order (eta = V1, CL, V2, Q), Y = F * (1 + EPS(1)), METHOD=1 "
          "INTER, $COV"),
    _case("bauer402-at-published", "bauer402", "two_compartment",
          dict(method="focei", theta=[3.876825, 9.760346, 8.773851, 30.81783], eta=["V1", "CL", "V2", "Q"],
               omega=[1.486943e-02, 1.997162e-02, 2.918796e-02, 2.318324e-02], sigma=[8.841256e-03],
               error="proportional", covariance_matrix="sandwich", **_DET),
          "DET", "nonmem_bauer402", [("nonmem-bauer402", None)],
          "the same model started AT NONMEM's final estimates"),
    _case("pheno-saem-nlmixr2", "pheno", "one_compartment",
          dict(method="saem", theta=[0.008, 0.6], omega=[[1.0, 0.01], [0.01, 1.0]], sigma=[0.1 ** 2],
               error="additive", n_exploratory=200, n_smoothing=300, n_chains=3, n_kernel_iter=(2, 2, 2)),
          "SAEM", "nlmixr2_pheno", [("nlmixr2-pheno-saem", None)],
          "addingCovariances article: tcl log(0.008), tv log(0.6), eta.cl + eta.v ~ c(1, 0.01, 1), add.err 0.1, "
          "saemControl defaults. DATA ASSUMED: nlmixr2data pheno_sd is not on disk as CSV; the NONMEM PHENO file "
          "is used as the same 59 subjects / 155 observations (the published LL and OBJF give N = 155)"),
]


# ---------------------------------------------------------------- what our fit reports, on the published scales
def _a(r, name):
    """A fitted attribute as a nested list of floats (None when absent)."""
    v = r.get(name)
    if v is None:
        return None
    return v["value"]


def _diag(m, i):
    if m is None:
        return float("nan")
    return m[i][i] if isinstance(m[0], list) else m[i]


def _f(r, name):
    v = r.get(name)
    return float("nan") if v is None or v["value"] is None else float(v["value"])


def _safe_log(x):
    return math.log(x) if x is not None and x > 0.0 else float("nan")


def _p(r, default):
    cov = _a(r, "covariance_")
    return len(cov) if isinstance(cov, list) and cov else default


def _crit(q, ofv, n, p, nlog=None):
    """LL, AIC, BIC from a NONMEM-convention OFV (n observations, p estimated parameters)."""
    m2ll = ofv + n * LOG2PI
    q["LL"] = -0.5 * m2ll
    q["AIC"] = m2ll + 2.0 * p
    q["BIC"] = m2ll + p * math.log(nlog if nlog is not None else n)


def ex_nlmixr2_theo(r):
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    se, sse = _a(r, "theta_se_"), _a(r, "sigma_se_")
    q = {}
    for i, (lg, nat) in enumerate((("tka", "ka"), ("tcl", "CL"), ("tv", "V"))):
        q[lg] = _safe_log(th[i])
        q[nat] = th[i]
        if se is not None:
            q["se:" + lg] = se[i] / th[i]
    sd = math.sqrt(sg[0])
    q["add.sd"] = sd
    if sse is not None:
        q["se:add.sd"] = sse[0] / (2.0 * sd)
    sh = _a(r, "eta_shrinkage_")
    for i, nm in enumerate(("ka", "cl", "v")):
        w = _diag(om, i)
        q["omega." + nm] = w
        q["cv." + nm] = 100.0 * math.sqrt(math.exp(w) - 1.0)
        if sh is not None:
            q["shrink." + nm] = 100.0 * sh[i]
    saem = r.get("method") == "saem"
    ofv = _f(r, "ofv_lin_") if saem else _f(r, "ofv_")
    q["OBJF"] = ofv
    _crit(q, ofv, _f(r, "n_observations_"), _p(r, 7))
    return q


def ex_saemix_jss(r):
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    beta = _a(r, "covariate_theta_")
    sel = _a(r, "se_lin_")
    q = {"ka": th[0], "CL": th[1], "V": th[2], "beta.wt.cl": beta[0], "a": math.sqrt(sg[0]),
         "omega2.ka": _diag(om, 0), "omega2.CL": _diag(om, 1), "omega2.V": _diag(om, 2)}
    if sel is not None and len(sel) >= 8:
        # se_lin_ in covariance_'s order: THETA (KA, CL, V), the covariate THETA, OMEGA (KA, CL, V), SIGMA
        q["se:ka"], q["se:CL"], q["se:V"], q["se:beta.wt.cl"] = sel[0], sel[1], sel[2], sel[3]
        q["se:a"] = sel[7] / (2.0 * q["a"])
    p, nsub = _p(r, 8), _f(r, "n_subjects_")
    for tag, ll in (("lin", _f(r, "loglik_lin_")), ("is", _f(r, "loglik_is_"))):
        q["-2LL." + tag] = -2.0 * ll
        q["AIC." + tag] = -2.0 * ll + 2.0 * p
        q["BIC." + tag] = -2.0 * ll + p * math.log(nsub)
    q["logLik.is"] = _f(r, "loglik_is_")
    return q


def ex_nlme_fm1(r):
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    lka, lcl, lv = (_safe_log(x) for x in th)
    q = {"lKe": lcl - lv, "lKa": lka, "lCl": lcl, "sd.resid": math.sqrt(sg[0])}
    # (lKe, lKa, lCl) = A (lKa, lCl, lV): the random effects map by the same A, so OMEGA' = A OMEGA A'
    a = ((0.0, 1.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    o = [[om[i][j] for j in range(3)] for i in range(3)]
    op = [[sum(a[i][k] * o[k][m] * a[j][m] for k in range(3) for m in range(3)) for j in range(3)] for i in range(3)]
    names = ("lKe", "lKa", "lCl")
    for i in range(3):
        q["sd." + names[i]] = math.sqrt(op[i][i])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        q[f"cor.{names[i]}.{names[j]}"] = op[i][j] / math.sqrt(op[i][i] * op[j][j])
    _crit(q, _f(r, "ofv_"), _f(r, "n_observations_"), _p(r, 10))
    return q


def ex_nlme_fm2(r):
    """fm2Theo: ours (KA, K, CL) with a diagonal OMEGA in that order; nlme's (lKe, lKa, lCl) SDs."""
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    q = {"lKa": _safe_log(th[0]), "lKe": _safe_log(th[1]), "lCl": _safe_log(th[2]), "sd.resid": math.sqrt(sg[0])}
    q["sd.lKa"], q["sd.lKe"], q["sd.lCl"] = (math.sqrt(_diag(om, i)) for i in range(3))
    _crit(q, _f(r, "ofv_"), _f(r, "n_observations_"), _p(r, 7))
    return q


def ex_nonmem_theo(r):
    """NONMEM theo FO: THETA(1) KA, THETA(2) KE, THETA(3) CL per kg (ours KA, K, CL in that order), OMEGA's lower
    triangle in the same order, SIGMA."""
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    q = {"OFV": _f(r, "ofv_"), "TH1.KA": th[0], "TH2.KE": th[1], "TH3.CL": th[2], "SIGMA11": sg[0]}
    for i in range(3):
        for j in range(i + 1):
            q[f"OMEGA{i + 1}{j + 1}"] = om[i][j]
    return q


def ex_nonmem_pheno(r):
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    ct, se, cse = _a(r, "covariate_theta_"), _a(r, "theta_se_"), _a(r, "covariate_theta_se_")
    ose, sse = _a(r, "omega_se_"), _a(r, "sigma_se_")
    n = _f(r, "n_observations_")
    ofv = _f(r, "ofv_")
    q = {"THETA1": th[0], "THETA2": th[1], "THETA3": ct[0], "OMEGA11": _diag(om, 0), "OMEGA22": _diag(om, 1),
         "SIGMA11": sg[0], "OFV": ofv, "const": n * LOG2PI, "OFV+const": ofv + n * LOG2PI}
    if se is not None:
        q["se:THETA1"], q["se:THETA2"] = se[0], se[1]
    if cse is not None:
        q["se:THETA3"] = cse[0]
    if ose is not None:
        q["se:OMEGA11"], q["se:OMEGA22"] = _diag(ose, 0), _diag(ose, 1)
    if sse is not None:
        q["se:SIGMA11"] = sse[0]
    sh = _a(r, "eta_shrinkage_")
    shv = _a(r, "eta_shrinkage_vr_")   # lane pmx-gaps-2: the estimator's own VR and EBV forms
    ebv = _a(r, "ebv_shrinkage_")
    if sh is not None:
        for i in range(2):
            q[f"ETASHRINKSD{i + 1}"] = 100.0 * sh[i]
            q[f"ETASHRINKVR{i + 1}"] = 100.0 * (shv[i] if shv is not None else 1.0 - (1.0 - sh[i]) ** 2)
            if ebv is not None:
                q[f"EBVSHRINKSD{i + 1}"] = 100.0 * ebv[i]
    eps = _f(r, "eps_shrinkage_")
    epsv = r.get("eps_shrinkage_vr_")
    q["EPSSHRINKSD"] = 100.0 * eps
    q["EPSSHRINKVR"] = 100.0 * (_f(r, "eps_shrinkage_vr_") if epsv is not None else 1.0 - (1.0 - eps) ** 2)
    return q


def ex_nonmem_bauer402(r):
    th, om, sg = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_")
    se, sse = _a(r, "theta_se_"), _a(r, "sigma_se_")
    # ours (CL, V1, Q, V2) -> NONMEM THETA(1) V1, THETA(2) CL, THETA(3) V2, THETA(4) Q
    order = (("THETA1.V1", 1), ("THETA2.CL", 0), ("THETA3.V2", 3), ("THETA4.Q", 2))
    q = {"OBJ": _f(r, "ofv_"), "SIGMA11": sg[0]}
    for nm, i in order:
        q[nm] = th[i]
        if se is not None:
            q["se:" + nm] = se[i]
    if sse is not None:
        q["se:SIGMA11"] = sse[0]
    for i in range(4):  # eta = V1, CL, V2, Q: OMEGA in NONMEM's ETA order
        q[f"OMEGA{i + 1}{i + 1}"] = _diag(om, i)
    return q


def ex_nlmixr2_pheno(r):
    th, om, sg, se = _a(r, "theta_"), _a(r, "omega_"), _a(r, "sigma_"), _a(r, "theta_se_")
    q = {"tcl": _safe_log(th[0]), "tv": _safe_log(th[1]), "add.err": math.sqrt(sg[0])}
    if se is not None:
        q["se:tcl"], q["se:tv"] = se[0] / th[0], se[1] / th[1]
    q["cv.cl"] = 100.0 * math.sqrt(math.exp(om[0][0]) - 1.0)
    q["cv.v"] = 100.0 * math.sqrt(math.exp(om[1][1]) - 1.0)
    q["cor.v.cl"] = om[1][0] / math.sqrt(om[0][0] * om[1][1])
    ofv = _f(r, "ofv_lin_")
    q["OBJF"] = ofv
    _crit(q, ofv, _f(r, "n_observations_"), _p(r, 6))
    return q


EXTRACTORS = {"nlmixr2_theo": ex_nlmixr2_theo, "saemix_jss": ex_saemix_jss, "nlme_fm1": ex_nlme_fm1,
              "nonmem_pheno": ex_nonmem_pheno, "nonmem_bauer402": ex_nonmem_bauer402,
              "nlmixr2_pheno": ex_nlmixr2_pheno, "nlme_fm2": ex_nlme_fm2, "nonmem_theo": ex_nonmem_theo}

# ---------------------------------------------------------------- tolerances
#: kind -> (mode, DET value, SAEM floor); mode 'abs' or 'rel'
TOL = {
    "fixed_log": ("abs", 0.02, 0.03),
    "fixed": ("rel", 0.02, 0.03),
    "var": ("rel", 0.05, 0.15),
    "sd": ("rel", 0.03, 0.05),
    "cv": ("rel", 0.03, 0.08),
    "shrink": ("abs", 2.0, 3.0),
    "corr": ("abs", 0.02, 0.03),
    "se": ("rel", 0.10, 0.25),
    "objective": ("abs", 0.1, 1.0),
}
K_SE = 0.15     # DET: a parameter is free over SE sqrt(2 d) at an OFV tolerance d; 0.15 SE at d = 0.01
K_MC = 3.0 * math.sqrt(2.0)   # SAEM: three standard deviations of a difference of two runs of the same error


def _kind(key, scale):
    if key.startswith("se:"):
        return "se"
    if scale in ("log",):
        return "fixed_log"
    if scale in ("natural", "fractional change", "log-scale coefficient"):
        return "fixed"
    if scale == "var":
        return "var"
    if scale == "SD":
        return "sd"
    if scale == "CV%":
        return "cv"
    if scale == "%":
        return "shrink"
    if scale == "corr":
        return "corr"
    return "objective"


def half_ulp(text):
    """Half a unit of the last printed digit of a published number."""
    t = text.strip().lower()
    mant, _, exp = t.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-dec) * 10.0 ** (int(exp) if exp else 0)


#: quantities whose comparison is INFO whatever the method class (a convention or method that differs)
INFO_KEYS = {"-2LL.lin", "AIC.lin", "BIC.lin", "-2LL.is", "AIC.is", "BIC.is", "logLik.is"}


def compare(key, pub_text, scale, ours, klass, mc_sd, se_known):
    """(difference, relative difference, tolerance, status) of one row."""
    pub = float(pub_text)
    if ours is None or not math.isfinite(ours):
        return None, None, None, "NO VALUE"
    kind = _kind(key, scale)
    mode, det, floor = TOL[kind]
    base = det if klass == "DET" else floor
    if klass == "NEAREST":
        base = 2.0 * floor
    tol = base if mode == "abs" else base * abs(pub)
    if klass == "DET" and se_known is not None and kind in ("fixed", "fixed_log", "var", "sd"):
        # se_known is on the quantity's own scale (a log-scale SE for a log-scale value): an absolute width
        tol = max(tol, K_SE * se_known)
    if klass == "SAEM" and mc_sd is not None and math.isfinite(mc_sd):
        tol = max(tol, K_MC * mc_sd)
    tol = max(tol, half_ulp(pub_text))
    diff = ours - pub
    rel = diff / abs(pub) if pub != 0.0 else None
    inside = abs(diff) <= tol
    if klass == "NEAREST" or key in INFO_KEYS:
        return diff, rel, tol, "INFO " + ("inside" if inside else "outside")
    return diff, rel, tol, "PASS" if inside else "OUTSIDE"


# ---------------------------------------------------------------- one unit (a child process)
_ATTRS = ("theta_", "covariate_theta_", "sigma_", "omega_", "theta_se_", "covariate_theta_se_", "omega_se_",
          "sigma_se_", "covariance_", "ofv_", "converged_", "n_iter_", "n_evaluations_", "eta_shrinkage_",
          "eps_shrinkage_", "covariance_ok_", "covariance_message_", "n_observations_", "n_subjects_", "eta_",
          "loglik_is_", "loglik_lin_", "ofv_lin_", "se_lin_", "covariance_lin_ok_", "loglik_", "aic_", "bic_",
          # lane pmx-gaps-2: NONMEM's other shrinkage forms
          "eta_shrinkage_vr_", "ebv_shrinkage_", "ebv_shrinkage_vr_", "eps_shrinkage_vr_")
#: the attributes whose bytes the CPU and GPU columns must share
BIT_ATTRS = ("theta_", "covariate_theta_", "omega_", "sigma_", "eta_", "ofv_", "ofv_lin_", "loglik_is_")


def _pack(value):
    import numpy as np
    if isinstance(value, (bool, str)) or value is None:
        return {"value": value, "hex": None}
    if isinstance(value, (int, float)):
        return {"value": float(value), "hex": struct.pack("<d", float(value)).hex()}
    a = np.asarray(value)
    return {"value": a.astype(np.float64).tolist(), "hex": a.tobytes().hex(), "dtype": str(a.dtype)}


def run_unit(spec):
    import loaders
    import mojolearn
    from mojolearn import pharmacometrics as pmx
    rec = loaders.LOADERS[spec["dataset"]]()
    kwargs = dict(spec["kwargs"])
    if spec.get("seed") is not None:
        kwargs["seed"] = spec["seed"]
    if kwargs.get("n_kernel_iter") is not None:
        kwargs["n_kernel_iter"] = tuple(kwargs["n_kernel_iter"])
    if kwargs.get("covariates") is not None:
        kwargs["covariates"] = [tuple(c) for c in kwargs["covariates"]]
    model = pmx.NonlinearMixedEffects(spec["model"], device=spec["device"], **kwargs)
    args, kw = rec.fit_args()
    t0 = time.time()
    model.fit(*args, **kw)
    seconds = time.time() - t0
    out = {"seconds": seconds, "method": kwargs.get("method"), "data": rec.summary(),
           "mojolearn": getattr(mojolearn, "__version__", "?")}
    for name in _ATTRS:
        if hasattr(model, name):
            out[name] = _pack(getattr(model, name))
    return out


def run_nmtran(path):
    from mojolearn import pharmacometrics as pmx
    reader = getattr(pmx, "read_nmtran", None)
    if reader is None:
        return {"status": "reader not present", "detail": "mojolearn.pharmacometrics has no read_nmtran"}
    with open(path) as handle:
        text = handle.read()
    try:
        spec = reader(text)
    except Exception as error:  # the refusal is the result: its record and line are in the message
        return {"status": "refused", "detail": f"{type(error).__name__}: {error}"[:600]}
    detail = f"{type(spec).__name__}: {repr(spec)[:500]}"
    has_from = hasattr(pmx.NonlinearMixedEffects, "from_nmtran")
    return {"status": "parsed", "detail": detail, "from_nmtran": has_from}


def _child(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit")
    ap.add_argument("--nmtran")
    ap.add_argument("--unit-out", required=True)
    a = ap.parse_args(argv)
    if a.unit:
        with open(a.unit) as handle:
            result = run_unit(json.load(handle))
    else:
        result = run_nmtran(a.nmtran)
    with open(a.unit_out, "w") as handle:
        json.dump(result, handle)
    return 0


# ---------------------------------------------------------------- the driver
def _cores():
    env = os.environ.get("MOJOLEARN_ALLOC_CORES", "")
    if env.isdigit() and int(env) > 0:
        return int(env)
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _launch(job, out_dir, timeout):
    """Run one unit in its own process; its result dict, or the failure."""
    uid = job["uid"]
    spec_path = os.path.join(out_dir, "units", uid + ".json")
    res_path = os.path.join(out_dir, "units", uid + ".out.json")
    log_path = os.path.join(out_dir, "logs", uid + ".log")
    with open(spec_path, "w") as handle:
        json.dump(job["spec"], handle)
    flag = "--nmtran" if job["kind"] == "nmtran" else "--unit"
    arg = job["spec"]["path"] if job["kind"] == "nmtran" else spec_path
    cmd = [sys.executable, os.path.abspath(__file__), flag, arg, "--unit-out", res_path]
    t0 = time.time()
    try:
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=HERE)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    wall = time.time() - t0
    if rc == 0 and os.path.exists(res_path):
        with open(res_path) as handle:
            result = json.load(handle)
        result["ok"] = True
    else:
        tail = ""
        try:
            with open(log_path) as log:
                tail = "".join(log.readlines()[-6:])[-800:]
        except OSError:
            pass
        result = {"ok": False, "error": f"rc={rc}; log tail: {tail.strip()}"}
    result["wall"] = wall
    print(f"PMXE2E unit {uid} {'ok' if result['ok'] else 'FAILED'} {wall:.1f}s", flush=True)
    return uid, result


def _gpu_present():
    try:
        import mojolearn
        return mojolearn.vendor() in ("cuda", "hip", "metal"), mojolearn.vendor()
    except Exception as error:  # reported, never hidden: the GPU column is then absent
        return False, f"vendor() failed: {type(error).__name__}: {error}"


def _fmt(x, digits=6):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if not math.isfinite(x):
        return "nan"
    return f"{x:.{digits}g}"


def build_jobs(devices, n_seeds):
    jobs = []
    for case in CASES:
        seeds = SAEM_SEEDS[:n_seeds] if case["klass"] == "SAEM" else (None,)
        for dev in devices:
            for s in seeds:
                uid = f"{case['id']}.{dev}" + (f".s{s}" if s is not None else "")
                spec = dict(dataset=case["dataset"], model=case["model"], kwargs=case["kwargs"], device=dev, seed=s)
                jobs.append(dict(uid=uid, kind="fit", case=case["id"], device=dev, seed=s, spec=spec))
    import loaders  # the external directory of the published control streams (loaders.CTL)
    for name in (sorted(os.listdir(loaders.CTL)) if os.path.isdir(loaders.CTL) else []):
        if name.endswith(".ctl"):
            jobs.append(dict(uid="nmtran." + name[:-4], kind="nmtran", device="cpu",
                             spec=dict(path=os.path.join(loaders.CTL, name))))
    return jobs


def _ours_by_case(results, jobs):
    """case -> device -> list of (seed, result) in seed order."""
    by = {}
    for job in jobs:
        if job["kind"] != "fit":
            continue
        by.setdefault(job["case"], {}).setdefault(job["device"], []).append((job["seed"], results[job["uid"]]))
    return by


def _extract(case, result):
    if not result.get("ok"):
        return None, result.get("error")
    try:
        return EXTRACTORS[case["extractor"]](result), None
    except Exception as error:  # an attribute missing or NaN: the row says so
        return None, f"extract failed: {type(error).__name__}: {error}"


def _bits(a, b):
    """The BIT_ATTRS that differ between two results (cpu, gpu)."""
    diff = []
    for name in BIT_ATTRS:
        x, y = a.get(name), b.get(name)
        if x is None and y is None:
            continue
        if x is None or y is None or x.get("hex") != y.get("hex"):
            diff.append(name)
    return diff


def analyse(jobs, results, devices, n_seeds):
    by = _ours_by_case(results, jobs)
    rows, cases_out, failures = [], [], 0
    for case in CASES:
        runs = by.get(case["id"], {})
        cpu = runs.get("cpu") or runs.get(devices[0]) or []
        extracted = []
        for seed, res in cpu:
            q, err = _extract(case, res)
            extracted.append((seed, res, q, err))
            if err:
                failures += 1
        info = dict(id=case["id"], note=case["note"], dataset=case["dataset"], model=case["model"],
                    klass=case["klass"], kwargs=case["kwargs"], devices={})
        for dev, lst in runs.items():
            for seed, res in lst:
                d = info["devices"].setdefault(dev, [])
                d.append(dict(seed=seed, ok=res.get("ok"), error=res.get("error"),
                              converged=(res.get("converged_") or {}).get("value"),
                              n_iter=(res.get("n_iter_") or {}).get("value"),
                              ofv=(res.get("ofv_") or {}).get("value"), seconds=res.get("seconds"),
                              covariance_message=(res.get("covariance_message_") or {}).get("value"),
                              data=res.get("data")))
                if dev != "cpu" and not res.get("ok"):
                    failures += 1
        # cpu vs gpu bits, per seed
        bits = []
        if "cpu" in runs and "gpu" in runs:
            gpu = dict(runs["gpu"])
            for seed, res in runs["cpu"]:
                g = gpu.get(seed)
                if res.get("ok") and g is not None and g.get("ok"):
                    bits.append((seed, _bits(res, g)))
        info["bits"] = bits
        cases_out.append(info)
        # ours: the first seed; Monte Carlo sd over the seeds (SAEM)
        good = [(s, q) for s, _, q, _ in extracted if q is not None]
        first = good[0][1] if good else None
        mc = {}
        if case["klass"] == "SAEM" and len(good) > 1:
            keys = set(good[0][1])
            for k in keys:
                vals = [q[k] for _, q in good if k in q and q[k] is not None and math.isfinite(q[k])]
                if len(vals) > 1:
                    m = sum(vals) / len(vals)
                    mc[k] = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        err0 = extracted[0][3] if extracted else "no CPU run"
        for fit_id, override in case["compares"]:
            fit = published.FITS[fit_id]
            klass = override or case["klass"]
            for key, (text, scale) in fit["values"].items():
                ours = first.get(key) if first else None
                se_known = None
                if not key.startswith("se:") and first:
                    pse = fit["values"].get("se:" + key)
                    se_known = float(pse[0]) if pse else first.get("se:" + key)
                    if se_known is not None and not math.isfinite(se_known):
                        se_known = None
                diff, rel, tol, status = compare(key, text, scale, ours, klass, mc.get(key), se_known)
                if first is None:
                    status = "FAILED: " + str(err0)[:200]
                rows.append(dict(case=case["id"], fit=fit_id, key=key, published=text, scale=scale, ours=ours,
                                 diff=diff, rel=rel, tol=tol, status=status, klass=klass, mc_sd=mc.get(key),
                                 n_seeds=len(good)))
    return rows, cases_out, failures


CONVENTIONS = __doc__.split("CONVENTIONS, handled here and written into the report (``CONVENTIONS``):")[1].split(
    "TOLERANCES")[0].strip()
TOLERANCES = "TOLERANCES" + __doc__.split("TOLERANCES")[1].split("PARALLEL PLAN")[0].rstrip()


def write_report(out_dir, meta, rows, cases_out, nmtran, failures):
    counts = {}
    for r in rows:
        k = r["status"].split(":")[0].split(" ")[0]
        counts[k] = counts.get(k, 0) + 1
    md = [f"# Pharmacometrics end-to-end comparison", ""]
    md += [f"- {k}: {v}" for k, v in meta.items()]
    md += [f"- rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"; failed units {failures}", ""]
    md += ["## Conventions", "", CONVENTIONS, "", "## Tolerances", "", TOLERANCES, ""]
    md += ["## Fits", ""]
    for c in cases_out:
        md += [f"### {c['id']} ({c['klass']}; data `{c['dataset']}`, model `{c['model']}`)", "", c["note"], "",
               "settings: `" + json.dumps(c["kwargs"]) + "`", ""]
        for dev, lst in sorted(c["devices"].items()):
            for d in lst:
                tag = f"{dev}" + (f" seed {d['seed']}" if d["seed"] is not None else "")
                if d["ok"]:
                    md.append(f"- {tag}: converged {d['converged']}, n_iter {d['n_iter']}, ofv_ {_fmt(d['ofv'], 12)}, "
                              f"{_fmt(d['seconds'], 3)} s" + (f", covariance: {d['covariance_message']}"
                                                                if d["covariance_message"] else ""))
                else:
                    md.append(f"- {tag}: FAILED {d['error']}")
        if c["devices"].get("cpu") and c["devices"]["cpu"][0].get("data"):
            md.append(f"- data: {c['devices']['cpu'][0]['data']}")
        if c["bits"]:
            same = [s for s, d in c["bits"] if not d]
            diff = [(s, d) for s, d in c["bits"] if d]
            md.append(f"- cpu vs gpu: same bits in {len(same)} of {len(c['bits'])} run(s)"
                      + ("" if not diff else "; DIFFERENT: " + "; ".join(f"seed {s}: {', '.join(d)}" for s, d in diff)))
        elif "gpu" in meta.get("devices", ""):
            md.append("- cpu vs gpu: not compared (a run failed)")
        md.append("")
    md += ["## Comparison", "",
           "Ours is the CPU (host column) run; for SAEM the first seed, with the Monte Carlo sd over the seeds.", ""]
    for fit_id in dict.fromkeys(r["fit"] for r in rows):
        fit = published.FITS[fit_id]
        sub = [r for r in rows if r["fit"] == fit_id]
        cases = ", ".join(dict.fromkeys(r["case"] for r in sub))
        md += [f"### {fit_id}: {fit['software']} {fit['version']}, {fit['method']} (PUBLISHED_ESTIMATES.md "
               f"{fit['section']}; {fit['source']}); ours: {cases}", "",
               "| case | parameter | published | scale | ours | difference | relative | tolerance | MC sd | status |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            md.append(f"| {r['case']} | {r['key']} | {r['published']} | {r['scale']} | {_fmt(r['ours'])} | "
                      f"{_fmt(r['diff'], 4)} | {_fmt(r['rel'], 3)} | {_fmt(r['tol'], 3)} | {_fmt(r['mc_sd'], 3)} | "
                      f"{r['status']} |")
        md.append("")
    md += ["## Published fits not expressible yet (the estimator's gap list)", ""]
    md += [f"- {what}: {why}" for what, why in published.NOT_EXPRESSIBLE]
    md += ["", "## NM-TRAN control streams (mojolearn.pharmacometrics.read_nmtran)", "",
           "| control stream | status | detail |", "|---|---|---|"]
    for name, res in nmtran:
        detail = (res.get("detail") or res.get("error") or "").replace("|", "/").replace("\n", " ")[:300]
        md.append(f"| {name} | {res.get('status', 'FAILED')} | {detail} |")
    md.append("")
    with open(os.path.join(out_dir, REPORT + ".md"), "w") as handle:
        handle.write("\n".join(md))
    with open(os.path.join(out_dir, REPORT + ".json"), "w") as handle:
        json.dump(dict(meta=meta, rows=rows, cases=cases_out, nmtran=nmtran, failures=failures,
                       not_expressible=published.NOT_EXPRESSIBLE), handle, indent=1, default=str)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", default="auto", help="auto (cpu, plus gpu when this install has one), cpu, cpu,gpu")
    ap.add_argument("--seeds", type=int, default=5, help="SAEM runs per case (Monte Carlo error), at most 10")
    ap.add_argument("--workers", type=int, default=0, help="CPU units at once (default: the allocation's cores)")
    ap.add_argument("--gpu-workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per unit")
    a = ap.parse_args(argv)
    out_dir = os.path.abspath(a.out)
    for sub in ("units", "logs"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    gpu, vendor = _gpu_present()
    if a.devices == "auto":
        devices = ["cpu", "gpu"] if gpu else ["cpu"]
    else:
        devices = [d.strip() for d in a.devices.split(",") if d.strip()]
    n_seeds = max(1, min(a.seeds, len(SAEM_SEEDS)))
    cores = _cores()
    workers = a.workers or cores
    jobs = build_jobs(devices, n_seeds)
    cpu_jobs = [j for j in jobs if j["device"] != "gpu"]
    gpu_jobs = [j for j in jobs if j["device"] == "gpu"]
    # longest first: SAEM units, then the rest
    cpu_jobs.sort(key=lambda j: 0 if j.get("seed") is not None else 1)
    gpu_jobs.sort(key=lambda j: 0 if j.get("seed") is not None else 1)
    print(f"PMXE2E parallel plan: {len(cpu_jobs)} cpu units on {workers} workers (cores {cores}), "
          f"{len(gpu_jobs)} gpu units on {a.gpu_workers if gpu_jobs else 0} workers; vendor {vendor}", flush=True)
    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as cpu_pool, \
            ThreadPoolExecutor(max_workers=max(1, a.gpu_workers)) as gpu_pool:
        futures = [cpu_pool.submit(_launch, j, out_dir, a.timeout) for j in cpu_jobs]
        futures += [gpu_pool.submit(_launch, j, out_dir, a.timeout) for j in gpu_jobs]
        for fut in futures:
            uid, res = fut.result()
            results[uid] = res
    import loaders
    n_dose, max_dose_diff = loaders.theophylline_dose_check()
    try:
        import mojolearn
        version = getattr(mojolearn, "__version__", "?")
    except Exception as error:  # reported
        version = f"import failed: {error}"
    meta = {"mojolearn": version, "vendor": vendor, "devices": ",".join(devices), "seeds (SAEM)": n_seeds,
            "source commit": os.environ.get("SOURCE_COMMIT", "?"), "cores": cores, "workers": workers,
            "wall seconds": round(time.time() - t0, 1),
            "Theoph dose rule check": f"Dose x Wt against theo.saemix's Dose: {n_dose} subjects, largest difference "
                                      f"{max_dose_diff:.6g} mg"}
    rows, cases_out, failures = analyse(jobs, results, devices, n_seeds)
    nmtran = [(j["uid"].split(".", 1)[1] + ".ctl", results[j["uid"]]) for j in jobs if j["kind"] == "nmtran"]
    failures += sum(1 for _, r in nmtran if not r.get("ok"))
    counts = write_report(out_dir, meta, rows, cases_out, nmtran, failures)
    for k, v in sorted(counts.items()):
        print(f"PMXE2E rows {k} {v}", flush=True)
    print(f"PMXE2E failed units {failures}; report {os.path.join(out_dir, REPORT + '.md')}", flush=True)
    if failures:
        return 1
    return 2 if counts.get("OUTSIDE", 0) or counts.get("NO", 0) else 0


if __name__ == "__main__":
    if "--unit-out" in sys.argv:
        sys.exit(_child(sys.argv[1:]))
    sys.exit(main())
