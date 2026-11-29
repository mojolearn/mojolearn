# SPDX-License-Identifier: Apache-2.0
"""The published fits the comparison reads (test tooling, lane pmx-e2e-1, 2026-11-29).

Every value is the STRING printed in ``PUBLISHED_ESTIMATES.md`` (copied from the public sources named there, same
digits, same scale); nothing here is computed, rounded or adjusted. The comparison takes the printed precision from
the string (half a unit of its last digit) so a value printed to three figures is not held to five.

``FITS`` maps a published-fit id to its provenance (software, version, method, source URL, section of
PUBLISHED_ESTIMATES.md) and its values: ``{quantity: (value, scale)}``; standard errors are the quantity
``"se:<name>"``. Quantity names are those of the comparison's extractors in run_compare.py.
"""

NLMIXR2_SITE = "site 7.0.1, article built 2026-11-17"
U_RUNNING = "https://nlmixr2.org/articles/running_nlmixr.html"
U_HOME = "https://nlmixr2.org/"
U_SAEM = "https://nlmixr2.org/articles/saem.html"
U_LADDER = "https://nlmixr2.org/articles/linearized-quadrature-ladder.html"
U_IMP = "https://nlmixr2.org/articles/imp-impmap-qrpem.html"
U_BABEL = "https://nlmixr2.org/articles/babelmixr2-external-engines.html"
U_COV = "https://nlmixr2.org/articles/addingCovariances.html"
U_JSS = "https://www.jstatsoft.org/index.php/jss/article/download/v080i03/1144"
U_NLME = "https://raw.githubusercontent.com/cran/nlme/master/tests/extras/scripts.Rout.save"
U_PHENO_LST = "https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.lst"
U_PHENO_EXT = "https://raw.githubusercontent.com/pharmpy/pharmpy/main/src/pharmpy/internals/example_models/pheno.ext"
U_THEO_LST = ("https://raw.githubusercontent.com/pharmpy/pharmpy/main/tests/testdata/nonmem/modelfit_results/onePROB/"
              "oneEST/noSIM/theo.lst")
U_402 = ("https://raw.githubusercontent.com/nlmixr2/nonmem2rx/main/inst/mods/bauer_2019_cptpsp_tutorial_1/supp1/"
         "402.ext")


def _theo(tka, tcl, tv, sd, extra=None):
    v = {"tka": (tka, "log"), "tcl": (tcl, "log"), "tv": (tv, "log"), "add.sd": (sd, "SD")}
    v.update(extra or {})
    return v


def _cv(ka, cl, v):
    return {"cv.ka": (ka, "CV%"), "cv.cl": (cl, "CV%"), "cv.v": (v, "CV%")}


def _shrink(ka, cl, v):
    return {"shrink.ka": (ka, "%"), "shrink.cl": (cl, "%"), "shrink.v": (v, "%")}


def _om(ka, cl, v):
    return {"omega.ka": (ka, "var"), "omega.cl": (cl, "var"), "omega.v": (v, "var")}


FITS = {
    # ---- 1a. theophylline, nlmixr2 reference model (theo_sd)
    "nlmixr2-theo-focei-lincmt": dict(
        software="nlmixr2", version=NLMIXR2_SITE, method="focei (linCmt(), outer: bobyqa)", source=U_RUNNING,
        section="1a",
        values=dict(_theo("0.472", "1.01", "3.46", "0.695", {
            "se:tka": ("0.200", "log"), "se:tcl": ("0.0736", "log"), "se:tv": ("0.0429", "log"),
            "se:add.sd": ("0.0947", "SD"),
            "OBJF": ("116.8076", "-2LL NONMEM"), "AIC": ("373.4073", "AIC"), "BIC": ("393.587", "BIC"),
            "LL": ("-179.7037", "LL"),
            "ka": ("1.60", "natural"), "CL": ("2.75", "natural"), "V": ("31.8", "natural")}),
            **_cv("69.9", "27.0", "13.9"), **_shrink("1.34", "4.41", "10.4"))),
    "nlmixr2-theo-saem-running": dict(
        software="nlmixr2", version=NLMIXR2_SITE, method="saem (ODE; control=list(print=0): saemControl defaults)",
        source=U_RUNNING, section="1a",
        values=dict(_theo("0.457", "1.01", "3.45", "0.697"), **_cv("71.0", "26.9", "13.8"),
                    **_shrink("2.31", "4.01", "10.5"))),
    "nlmixr2-theo-nlme-running": dict(
        software="nlmixr2", version=NLMIXR2_SITE, method="nlme (via nlmixr, pnlsTol=0.5)", source=U_RUNNING,
        section="1a",
        values=dict(_theo("0.454", "1.03", "3.45", "0.698", {
            "OBJF": ("129.4941", "-2LL NONMEM"), "AIC": ("386.0938", "AIC"), "BIC": ("406.2734", "BIC"),
            "LL": ("-186.0469", "LL")}), **_cv("66.8", "27.0", "13.5"))),
    "nlmixr2-theo-saem-home": dict(
        software="nlmixr2", version="home page build", method="saem (saemControl(print=0))", source=U_HOME,
        section="1a",
        values=dict(_theo("0.456", "1.01", "3.45", "0.697"), **_cv("70.4", "27.2", "13.3"),
                    **_shrink("-0.398", "3.79", "9.73"))),
    "nlmixr2-theo-focei-saemarticle": dict(
        software="nlmixr2", version="article built 2026-11-17", method="focei (ODE, foceiControl(print=0L))",
        source=U_SAEM, section="1a",
        values=dict(_theo("0.463", "1.012", "3.460", "0.694"), **_om("0.400", "0.069", "0.019"))),
    "nlmixr2-theo-saem-saemarticle": dict(
        software="nlmixr2", version="article built 2026-11-17", method="saem (nBurn=250, nEm=350)", source=U_SAEM,
        section="1a",
        values=dict(_theo("0.464", "1.009", "3.456", "0.697"), **_om("0.403", "0.071", "0.019"))),
    "nlmixr2-theo-fo-ladder": dict(
        software="nlmixr2", version="article built 2026-11-17", method="fo", source=U_LADDER, section="1a",
        values={"OBJF": ("128.011", "-2LL NONMEM"), "ka": ("2.901", "natural"), "omega.ka": ("0.841", "var")}),
    "nlmixr2-theo-foi-ladder": dict(
        software="nlmixr2", version="article built 2026-11-17", method="foi", source=U_LADDER, section="1a",
        values={"OBJF": ("128.011", "-2LL NONMEM"), "ka": ("2.901", "natural"), "omega.ka": ("0.841", "var")}),
    "nlmixr2-theo-foce-ladder": dict(
        software="nlmixr2", version="article built 2026-11-17", method="foce", source=U_LADDER, section="1a",
        values={"OBJF": ("116.804", "-2LL NONMEM"), "ka": ("1.589", "natural"), "omega.ka": ("0.402", "var")}),
    "nlmixr2-theo-focei-ladder": dict(
        software="nlmixr2", version="article built 2026-11-17", method="focei", source=U_LADDER, section="1a",
        values={"OBJF": ("116.804", "-2LL NONMEM"), "ka": ("1.589", "natural"), "omega.ka": ("0.400", "var")}),
    "nlmixr2-theo-laplace-ladder": dict(
        software="nlmixr2", version="article built 2026-11-17", method="laplace", source=U_LADDER, section="1a",
        values={"OBJF": ("116.804", "-2LL NONMEM"), "ka": ("1.592", "natural"), "omega.ka": ("0.402", "var")}),
    "nlmixr2-theo-focei-imp": dict(
        software="nlmixr2", version="article built 2026-11-17", method="focei", source=U_IMP, section="1a",
        values=_theo("0.465", "1.012", "3.460", "0.695", {"OBJF": ("116.804", "-2LL NONMEM")})),
    "nlmixr2-theo-saem-imp": dict(
        software="nlmixr2", version="article built 2026-11-17", method="saem (nBurn=200, nEm=300)", source=U_IMP,
        section="1a", values=_theo("0.452", "1.014", "3.451", "0.698")),
    "saemix-babel-theo": dict(
        software="saemix via babelmixr2", version="article built 2026-11-17",
        method="SAEM (nbiter.saemix = c(200L, 100L))", source=U_BABEL, section="1a",
        values=_theo("0.464", "1.011", "3.455", "0.695")),
    "nlmer-babel-theo": dict(
        software="lme4::nlmer via babelmixr2", version="article built 2026-11-17", method="Laplace (nAGQ=1)",
        source=U_BABEL, section="1a", values=_theo("0.448", "1.025", "3.448", "0.680")),
    "nlmixr2-theo-focei-babel": dict(
        software="nlmixr2", version="article built 2026-11-17", method="focei", source=U_BABEL, section="1a",
        values=_theo("0.463", "1.012", "3.460", "0.694")),
    # ---- 1b. saemix, JSS paper (theo.saemix, Weight on CL)
    "saemix-jss-theo": dict(
        software="saemix", version="2.1 (as cited)", method="SAEM", source=U_JSS, section="1b",
        values={
            "ka": ("1.5786", "natural"), "se:ka": ("0.2947", "natural"),
            "V": ("31.6605", "natural"), "se:V": ("1.4322", "natural"),
            "CL": ("1.5521", "natural"), "se:CL": ("0.9683", "natural"),
            "beta.wt.cl": ("0.0082", "log-scale coefficient"), "se:beta.wt.cl": ("0.0089", "log-scale coefficient"),
            "a": ("0.7429", "SD"), "se:a": ("0.0569", "SD"),
            "omega2.ka": ("0.368", "var"), "omega2.V": ("0.017", "var"), "omega2.CL": ("0.065", "var"),
            "-2LL.lin": ("343.427", "-2LL (saemix linearisation)"), "AIC.lin": ("359.427", "AIC"),
            "BIC.lin": ("363.3063", "BIC"),
            "-2LL.is": ("344.8205", "-2LL (saemix importance sampling)"), "AIC.is": ("360.8205", "AIC"),
            "BIC.is": ("364.6997", "BIC"), "logLik.is": ("-172.41", "LL"),
        }),
    # ---- 1c. R nlme, Pinheiro and Bates chapter 6 (Theoph, dose mg/kg)
    "nlme-fm1Theo": dict(
        software="nlme", version="3.1-172", method="ML (Lindstrom-Bates), general positive-definite random effects",
        source=U_NLME, section="1c",
        values={
            "LL": ("-173", "LL"), "AIC": ("367", "AIC"), "BIC": ("395", "BIC"),
            "lKe": ("-2.433", "log"), "lKa": ("0.451", "log"), "lCl": ("-3.214", "log"),
            "sd.lKe": ("0.131", "SD"), "sd.lKa": ("0.638", "SD"), "sd.lCl": ("0.251", "SD"),
            "sd.resid": ("0.682", "SD"),
            "cor.lKe.lKa": ("0.012", "corr"), "cor.lKe.lCl": ("0.995", "corr"), "cor.lKa.lCl": ("-0.089", "corr"),
        }),
    # lane pmx-gaps-2: fm2Theo (pdDiag on lKe, lKa, lCl) is expressible with parameterization='rate_clearance'
    "nlme-fm2Theo": dict(
        software="nlme", version="3.1-172", method="ML (Lindstrom-Bates), pdDiag(lKe + lKa + lCl)",
        source=U_NLME, section="1c",
        values={
            "LL": ("-177", "LL"), "AIC": ("368", "AIC"), "BIC": ("388", "BIC"),
            "lKe": ("-2.455", "log"), "lKa": ("0.466", "log"), "lCl": ("-3.227", "log"),
            "sd.lKe": ("1.93e-05", "SD"), "sd.lKa": ("0.644", "SD"), "sd.lCl": ("0.167", "SD"),
            "sd.resid": ("0.709", "SD"),
        }),
    # ---- 1d. NONMEM 7.3.0 theophylline FO ($PRED; lane pmx-gaps-2: KA, KE, CL with V = CL / KE, CL = THETA(3) * WT
    # a power effect of WT with the exponent fixed at 1, additive etas under a full OMEGA, THETA bounds)
    "nonmem-theo-fo": dict(
        software="NONMEM", version="7.3.0 (listing dated 2015-04-28)", method="FO", source=U_THEO_LST, section="1d",
        values={
            "OFV": ("103.963", "NONMEM OFV"),
            "TH1.KA": ("2.81E+00", "natural"), "TH2.KE": ("7.79E-02", "natural"), "TH3.CL": ("3.62E-02", "natural"),
            "OMEGA11": ("5.71E+00", "var"), "OMEGA21": ("7.56E-03", "var"), "OMEGA22": ("2.42E-04", "var"),
            "OMEGA31": ("-8.48E-02", "var"), "OMEGA32": ("9.08E-03", "var"), "OMEGA33": ("5.12E-01", "var"),
            "SIGMA11": ("3.86E-01", "var"),
        }),
    # ---- 3a. NONMEM PHENO (FOCE INTERACTION)
    "nonmem-pheno": dict(
        software="NONMEM", version="7.5.1 (listing dated 27 May 2024)", method="FOCE with INTERACTION",
        source=U_PHENO_LST + " ; " + U_PHENO_EXT, section="3a",
        values={
            "OFV": ("586.27605628520962", "-2LL without n log 2pi"),
            "OFV+const": ("871.14700157865809", "-2LL with n log 2pi"),
            "const": ("284.87094529344853", "n log 2pi"),
            "THETA1": ("4.69555E-03", "natural"), "se:THETA1": ("2.09967E-04", "natural"),
            "THETA2": ("9.84258E-01", "natural"), "se:THETA2": ("2.68946E-02", "natural"),
            "THETA3": ("1.58920E-01", "fractional change"), "se:THETA3": ("8.37555E-02", "fractional change"),
            "OMEGA11": ("2.93508E-02", "var"), "se:OMEGA11": ("1.34156E-02", "var"),
            "OMEGA22": ("2.79060E-02", "var"), "se:OMEGA22": ("7.47591E-03", "var"),
            "SIGMA11": ("1.32410E-02", "var"), "se:SIGMA11": ("2.27991E-03", "var"),
            "ETASHRINKSD1": ("4.7580E+01", "%"), "ETASHRINKSD2": ("1.3581E+01", "%"),
            "ETASHRINKVR1": ("7.2522E+01", "%"), "ETASHRINKVR2": ("2.5317E+01", "%"),
            "EPSSHRINKSD": ("2.1198E+01", "%"), "EPSSHRINKVR": ("3.7903E+01", "%"),
        }),
    # ---- 3b. nlmixr2 PHENO (no weight scaling, additive error, correlated etas)
    "nlmixr2-pheno-saem": dict(
        software="nlmixr2", version="article built 2026-11-17", method="saem", source=U_COV, section="3b",
        values={
            "OBJF": ("688.7367", "-2LL NONMEM (FOCEi at the SAEM estimates)"), "AIC": ("985.6076", "AIC"),
            "BIC": ("1003.868", "BIC"), "LL": ("-486.8038", "LL"),
            "tcl": ("-5.00", "log"), "se:tcl": ("0.0663", "log"), "tv": ("0.347", "log"), "se:tv": ("0.0530", "log"),
            "add.err": ("2.78", "SD"),
            "cv.cl": ("51.8", "CV%"), "cv.v": ("41.6", "CV%"), "cor.v.cl": ("0.962", "corr"),
        }),
    # ---- 4. Bauer 2019 run 402 (FOCEI)
    "nonmem-bauer402": dict(
        software="NONMEM", version="not stated", method="FOCEI (METHOD=1 INTER)", source=U_402, section="4",
        values={
            "OBJ": ("196.008341625908", "NONMEM OFV"),
            "THETA1.V1": ("9.760346E+00", "natural"), "se:THETA1.V1": ("2.430660E-01", "natural"),
            "THETA2.CL": ("3.876825E+00", "natural"), "se:THETA2.CL": ("1.070020E-01", "natural"),
            "THETA3.V2": ("3.081783E+01", "natural"), "se:THETA3.V2": ("1.283077E+00", "natural"),
            "THETA4.Q": ("8.773851E+00", "natural"), "se:THETA4.Q": ("2.729691E-01", "natural"),
            "SIGMA11": ("8.841256E-03", "var"), "se:SIGMA11": ("6.588800E-04", "var"),
            "OMEGA11": ("1.486943E-02", "var"), "OMEGA22": ("1.997162E-02", "var"),
            "OMEGA33": ("2.918796E-02", "var"), "OMEGA44": ("2.318324E-02", "var"),
        }),
}


#: Published fits the estimator cannot express yet, with the feature each one needs (the estimator's gap list).
#: Keys are the PUBLISHED_ESTIMATES.md rows; nothing here is compared.
NOT_EXPRESSIBLE = [
    ("1a nlmixr2 theo: foi", "FO with interaction is not offered (method='fo' is FO without interaction; under this "
     "model's additive error the two coincide, so the published foi row equals the fo row and is compared with our "
     "fo as such)"),
    ("1a nlmixr2 theo: focep", "method 'focep' not built (nlmixr2's FOCE+ variant)"),
    ("1a nlmixr2 theo: agq (nAGQ=3)", "adaptive Gauss-Hermite quadrature of the marginal likelihood not built"),
    ("1a nlmixr2 theo: imp / impmap / qrpem (fit$objf, impObj)", "importance-sampling EM, IMPMAP and quasi-random "
     "parametric EM methods not built (SAEM's importance-sampling log-likelihood exists, but not as an estimation "
     "method)"),
    ("1a nlmixr2 theo: nlme (Lindstrom-Bates)", "the Lindstrom-Bates alternating algorithm is not built; reported "
     "beside our FOCE (its nearest method) as INFO, never as a pass"),
    ("1b saemix theo: -2LL by Gaussian quadrature (344.7868)", "quadrature log-likelihood not built (saemix ll.gq)"),
    # lane pmx-gaps-2: fm2Theo (parameterization='rate_clearance') and NONMEM theo FO (rate_clearance, a fixed WT
    # exponent, THETA bounds) are compared now (nlme-fm2-foce, nonmem-theo-fo); what remains of them:
    ("1c nlme fm2Theo.nlme (pdDiag lKe+lKa+lCl)", "the Lindstrom-Bates method itself (ours FOCE / Laplace beside it as "
     "the nearest methods, INFO)"),
    ("1c nlme fm3Theo.nlme", "values not printed in the source"),
    ("1d NONMEM 7.3.0 theo FO", "the NONMEM data file theo.csv is not on disk: R's Theoph (the same 12 subjects) is "
     "used, DATA ASSUMED"),
    ("2a warfarin PK only", "no published fit found"),
    ("2a NONMEM 7.2.0 DDMoRe warfarin SAEM", "ODE model ($DES, ADVAN13); absorption lag time with a random effect "
     "(TLAG); allometric weight effects with FIXED exponents (THETA 0.75 FIX, 1.0 FIX); a combined error whose "
     "standard deviations add (W = RUV_ADD + RUV_PROP * IPRED, nlmixr2 'combined1'; ours adds variances, "
     "'combined2'); SIGMA 1 FIX; NONMEM SAEM's -462.892 objective convention; and its data file warfarin_conc.csv "
     "is not public"),
    ("2b nlmixr2 / NONMEM warfarin PK/PD (pk.turnover.emax3)", "a transit compartment (depot -> gut -> center with "
     "ktr), a PD turnover (indirect response) model with Emax and a logit-normal parameter, a second endpoint "
     "(multiple DVID, its own additive error), a combined PK error; the nlmixr2data warfarin file is not on disk as "
     "CSV"),
    ("3a NONMEM PHENO EBVSHRINKSD", "EBV shrinkage (the EBE-variance form) is not an output"),
]
