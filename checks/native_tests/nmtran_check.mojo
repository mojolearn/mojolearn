# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""The NM-TRAN control-stream reader of the nonlinear mixed-effects family (lane nmtran-1, 2026-11-29;
nlme/nmtran.mojo, the code the door bindings/nlme_nmtran_door.mojo runs for read_nmtran, from_nmtran and to_nmtran).

    two complete control streams written for this check, each parsed to the expected spec word for word:
        theophylline, one-compartment oral (ADVAN2 TRANS2), THETAs in an order other than the catalogue's, a power
            covariate, combined error with EPS(1) proportional, FOCEI, MAXEVAL / SIGDIGITS, MATRIX=R, $TABLE, a
            synonym in $INPUT, IGNORE=@ and IGNORE=(list)
        two-compartment IV (ADVAN3 TRANS4) with exponential and linear covariates, an IF switch, an IF / ELSE switch,
            MU referencing, a proportional ETA held at zero (0 FIX), a full OMEGA block, the W form with $SIGMA 1 FIX,
            the W guard, IRES / IWRES, Laplace
    two published control streams (their text verbatim; sources below), parsed whole:
        Bauer (2019), NONMEM Tutorial Part I, CPT Pharmacometrics Syst Pharmacol, supplement run 402 (two
            compartments IV, FOCEI), as distributed in the nonmem2rx R package (inst/mods/bauer_2019_cptpsp_tutorial_1)
        the phenobarbital quick start of the NONMEM users' community (https://nmusers.github.io/docs/quick-start)
    refusals by name, each naming its line: an ODE ADVAN, $PRED, the log-transformed-both-sides error, a FIX THETA, a
        fixed covariate exponent, a scale other than the central volume, an unknown record, a THETA used twice
    the fitted values back in NONMEM's order and scale (nmtran_report) for both written streams, including the IF
        switch's exp, the IF / ELSE branch's product, W's square root and MU's log; nmtran_write keeps every other
        line and writes the final estimates into $THETA, $OMEGA and $SIGMA
"""
from std.math import exp, log, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from nlme.nmtran import (
    NmModel, NmReport, nmtran_parse, nmtran_report, nmtran_write, TH_STRUCT, TH_STRUCT_LOG, TH_COV, TH_COV_EXP,
    TH_ALT, TH_W_ADD, TH_W_PROP,
)
from nlme.layout import MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT


def _theo() -> String:
    return String("""$PROBLEM theophylline, one-compartment oral (lane nmtran-1 fixture)
$INPUT ID TIME AMT=DOSE DV=CONC WT CMT MDV EVID
$DATA theo.csv IGNORE=@ IGNORE=(ID.EQ.13)
$SUBROUTINES ADVAN2 TRANS2
$PK
  TVCL = THETA(1)*(WT/70)**THETA(4)
  TVV  = THETA(2)
  TVKA = THETA(3)
  CL = TVCL*EXP(ETA(1))
  V  = TVV*EXP(ETA(2))
  KA = TVKA*EXP(ETA(3))
  S2 = V
  F1 = 1
$ERROR
  IPRED = F
  Y = IPRED + IPRED*EPS(1) + EPS(2)
$THETA (0, 0.04) ; CL
 (0, 0.5)        ; V
 (0, 1.5, 10)    ; KA
 0.75            ; WT on CL
$OMEGA 0.1 0.1 0.5
$SIGMA 0.01 ; proportional
 0.1        ; additive
$ESTIMATION METHOD=1 INTERACTION MAXEVAL=500 SIGDIGITS=3 NOABORT PRINT=5
$COVARIANCE MATRIX=R
$TABLE ID TIME DV PRED IPRED CWRES ETA1 ETA(2) NOPRINT ONEHEADER FILE=sdtab1
""")


def _twocmt() -> String:
    return String("""$PROBLEM two-compartment IV with covariates (lane nmtran-1 fixture)
$INPUT ID TIME AMT RATE DV WT SEX AGE CRCL C=DROP
$DATA ../data/twocmt.csv IGNORE=C
$SUBROUTINE ADVAN3 TRANS4
$PK
  TVCL = THETA(1)*EXP(THETA(5)*(AGE-40))*(1+THETA(6)*(CRCL-100))
  IF (SEX.EQ.1) TVCL = TVCL*THETA(7)
  IF (WT.GT.80) THEN
    TVV1 = THETA(8)
  ELSE
    TVV1 = THETA(2)
  ENDIF
  MU_1 = LOG(TVCL)
  CL = EXP(MU_1 + ETA(1))
  V1 = TVV1*EXP(ETA(2))
  Q = THETA(3)
  V2 = THETA(4)*(1 + ETA(3))
  S1 = V1
$ERROR
  IPRED = F
  W = SQRT(THETA(9)**2 + THETA(10)**2*IPRED**2)
  IF (W.EQ.0) W = 1
  Y = IPRED + W*EPS(1)
  IRES = DV - IPRED
  IWRES = IRES/W
$THETA (0, 5) (0, 30) (0, 10) (0, 80) 0.01 0.005 (0, 0.8) (0, 40) (0, 0.1) (0, 0.2)
$OMEGA BLOCK(2) 0.09 0.01 0.04
$OMEGA 0 FIX
$SIGMA 1 FIX
$ESTIMATION METHOD=COND LAPLACIAN INTERACTION
$TABLE ID TIME IPRED IWRES CL FILE=patab
""")


def _bauer402() -> String:
    # Bauer RJ (2019) NONMEM Tutorial Part I, CPT Pharmacometrics Syst Pharmacol 8:525, supplement 1 run 402, verbatim
    # as in the nonmem2rx R package (inst/mods/bauer_2019_cptpsp_tutorial_1/supp1/402.ctl)
    return String(""";Model Desc: Base population model w. covariance step
;Project Name: chapter5
;Project ID: NO PROJECT DESCRIPTION

$PROB RUN# 402 POPULATION DATA
$INPUT C ID TIME DV AMT
$DATA  402.csv IGNORE=C
$SUBROUTINES  ADVAN3 TRANS4

$PK
  TVV1=THETA(1)
  V1=TVV1*EXP(ETA(1))

  TVCL=THETA(2)
  CL=TVCL*EXP(ETA(2))

  TVV2=THETA(3)
  V2=TVV2*EXP(ETA(3))

  TVQ=THETA(4)
  Q=TVQ*EXP(ETA(4))

  S1=V1
$ERROR
  Y=F*(1+EPS(1))

$THETA
(0,9.8) ;[V1]
(0,3.7) ;[CL]
(0,8.6) ;[V2]
(0,31)  ;[Q]

$OMEGA
    0.02 ; [P]
    0.02 ; [P]
    0.02 ; [P]
    0.02 ; [P]

$SIGMA
    0.02 ; [P]

$ESTIMATION METHOD=1 MAXEVAL=9999 INTER PRINT=5 FORMAT=,1PE13.6
$COV
$TABLE ID TIME DV IPRE=CIPRED AMT CL V1 Q V2 ETA1 ETA2 ETA3 ETA4
          CWRES IRES=CIRES IWRE=CIWRES NPD NPDE ESAMPLE=1000
          NOPRINT FILE=402.tab FORMAT=s1PE12.5
""")


def _pheno_quickstart() -> String:
    # the NONMEM users' community quick start, https://nmusers.github.io/docs/quick-start (PHENOBARB SIMPLE MODEL)
    return String("""$PROBLEM PHENOBARB  SIMPLE MODEL
$INPUT   ID TIME AMT WGT APGR DV
$DATA    PHENO
$SUBR   ADVAN1 TRANS2
$PK
      TVCL=THETA(1)
      TVV=THETA(2)
      CL=TVCL*EXP(ETA(1))
      V=TVV*EXP(ETA(2))
      S1=V
$THETA  (0,.0105)  (0,1.05)
$OMEGA  .25   .25
$ERROR
      W=F
      Y=F+W*EPS(1)
      IPRED=F         ;  individual-specific prediction
      IRES=DV-IPRED   ;  individual-specific residual
      IWRES=IRES/W    ;  individual-specific weighted residual
$SIGMA  .04
$ESTIMATION   SIGDIGITS=4 POSTHOC
$COVARIANCE
""")


def _has(notes: List[String], needle: String) -> Bool:
    for i in range(len(notes)):  # cpu-route: a check's notes
        if needle in notes[i]:
            return True
    return False


def test_theophylline_oral_spec() raises:
    var m = nmtran_parse(_theo(), String(""))
    require(m.model == MODEL_ONE_CMT_ORAL and m.model_word == "one_compartment_oral", "model")
    require(m.advan == 2 and m.trans == 2, "advan / trans")
    # catalogue order (KA, CL, V) from THETA(3), THETA(1), THETA(2)
    require(len(m.theta) == 3 and m.theta[0] == 1.5 and m.theta[1] == 0.04 and m.theta[2] == 0.5, "theta")
    require(m.eta_names[0] == "CL" and m.eta_names[1] == "V" and m.eta_names[2] == "KA", "eta order")
    require(m.eta_models[0] == "exponential" and m.eta_models[2] == "exponential", "eta models")
    require(not m.omega_full and len(m.omega) == 3 and m.omega[2] == 0.5, "omega")
    # combined: sigma = [additive (EPS(2)), proportional (EPS(1))]
    require(m.error_word == "combined" and m.sigma[0] == 0.1 and m.sigma[1] == 0.01, "sigma")
    require(m.eps_sig[0] == 1 and m.eps_sig[1] == 0, "eps map")
    require(len(m.cv_param) == 1 and m.cv_param[0] == "CL" and m.cv_col[0] == 0 and m.cv_kind[0] == "power"
            and m.cv_ref[0] == 70.0 and m.cv_init[0] == 0.75, "covariate")
    require(m.cc_label[0] == "WT" and not m.cc_has_eq[0], "COV column")
    require(m.th_role[0] == TH_STRUCT and m.th_k[0] == 1 and m.th_role[2] == TH_STRUCT and m.th_k[2] == 0
            and m.th_role[3] == TH_COV and m.th_e[3] == 0, "theta roles")
    require(m.th_has_hi[2] and m.th_hi[2] == 10.0 and m.th_label[2] == "KA", "theta bounds and labels")
    require(m.method_word == "focei" and m.has_max_iter and m.max_iter == 500, "method")
    require(m.has_tol and m.tol == 1.0e-3, "tol")
    require(m.covariance and m.matrix_word == "R", "covariance")
    require(m.in_name[2] == "AMT" and m.in_alias[2] == "DOSE" and m.in_name[3] == "DV" and m.in_alias[3] == "CONC",
            "synonyms")
    require(m.ignore_char == "@" and len(m.dc_col) == 1 and m.dc_col[0] == "ID" and m.dc_op[0] == "EQ"
            and m.dc_val[0] == 13.0, "data")
    require(len(m.tb_item) == 8 and m.tb_src[3] == "pred_" and m.tb_src[4] == "ipred_" and m.tb_src[5] == "cwres_"
            and m.tb_src[6] == "eta_[:, 0]" and m.tb_src[7] == "eta_[:, 1]" and m.tbl_file[0] == "sdtab1", "table")
    require(_has(m.notes, "NOABORT") and _has(m.notes, "PRINT=5") and _has(m.notes, "THETA(3)'s bounds"), "notes")


def test_twocmt_iv_spec() raises:
    var m = nmtran_parse(_twocmt(), String("/studies/x"))
    require(m.model == MODEL_TWO_CMT and m.model_word == "two_compartment", "model")
    require(len(m.theta) == 4 and m.theta[0] == 5.0 and m.theta[1] == 30.0 and m.theta[2] == 10.0
            and m.theta[3] == 80.0, "theta")
    require(len(m.cv_param) == 4, "four covariate effects")
    require(m.cv_param[0] == "CL" and m.cv_kind[0] == "exponential" and m.cv_ref[0] == 40.0 and m.cv_init[0] == 0.01,
            "age")
    require(m.cv_param[1] == "CL" and m.cv_kind[1] == "linear" and m.cv_ref[1] == 100.0 and m.cv_init[1] == 0.005,
            "crcl")
    require(m.cv_kind[2] == "exponential" and m.cv_ref[2] == 0.0 and m.cv_init[2] == log(Float64(0.8)), "sex switch")
    require(m.cv_param[3] == "V1" and m.cv_init[3] == log(Float64(40.0)) - log(Float64(30.0)), "IF / ELSE switch")
    require(m.cc_label[2] == "SEX.EQ.1" and m.cc_label[3] == "WT.GT.80" and m.cc_has_eq[3] and m.cc_op[3] == "GT",
            "indicator columns")
    require(m.th_role[0] == TH_STRUCT and m.th_role[6] == TH_COV_EXP and m.th_role[7] == TH_ALT and m.th_k[7] == 1,
            "theta roles")
    # ETA(3) is held at zero (OMEGA 0 FIX); the block covers the two estimated ETAs
    require(m.n_eta == 3 and m.eta_our[2] == -1 and len(m.eta_names) == 2 and m.eta_names[0] == "CL"
            and m.eta_names[1] == "V1", "etas")
    require(m.omega_full and len(m.omega) == 4 and m.omega[1] == 0.01 and m.omega[2] == 0.01 and m.omega[3] == 0.04,
            "omega block")
    require(m.err_w and m.w_s == 1.0 and m.error_word == "combined", "W form")
    var ta = Float64(0.1)  # runtime products, as the reader forms THETA**2 * SIGMA (a literal product folds exactly)
    var tb = Float64(0.2)
    require(len(m.sigma) == 2 and m.sigma[0] == ta * ta * Float64(1.0) and m.sigma[1] == tb * tb * Float64(1.0),
            "W variances")
    require(m.th_role[8] == TH_W_ADD and m.th_role[9] == TH_W_PROP, "W thetas")
    require(m.method_word == "laplace" and not m.covariance, "method")
    require(m.data_path == "/studies/x/../data/twocmt.csv" and m.ignore_char == "C" and m.in_drop[9], "data")
    require(m.tb_src[2] == "ipred_" and m.tb_src[3] == "iwres_" and m.tb_src[4] == "", "table")
    require(_has(m.notes, "guard") and _has(m.notes, "CL are not outputs"), "notes")


def test_published_bauer_402() raises:
    var m = nmtran_parse(_bauer402(), String(""))
    require(m.model == MODEL_TWO_CMT and m.method_word == "focei" and m.max_iter == 9999, "model and method")
    require(m.theta[0] == 3.7 and m.theta[1] == 9.8 and m.theta[2] == 31.0 and m.theta[3] == 8.6, "theta")
    require(m.eta_names[0] == "V1" and m.eta_names[1] == "CL" and m.eta_names[2] == "V2" and m.eta_names[3] == "Q",
            "eta order")
    require(m.error_word == "proportional" and m.sigma[0] == 0.02 and m.covariance, "error and covariance")
    require(m.tb_item[3] == "IPRE" and m.tb_src[3] == "ipred_" and _has(m.notes, "FORMAT"), "table and notes")


def test_published_pheno_quickstart() raises:
    var m = nmtran_parse(_pheno_quickstart(), String(""))
    require(m.model == MODEL_ONE_CMT and m.method_word == "fo" and m.has_tol and m.tol == 1.0e-4, "model and method")
    require(m.theta[0] == 0.0105 and m.theta[1] == 1.05 and m.omega[0] == 0.25, "estimates")
    # W = F: Y = F + F*EPS(1), the proportional error with SIGMA estimated
    require(m.error_word == "proportional" and not m.err_w and m.sigma[0] == 0.04 and m.covariance, "error")


def _refused(text: String, needle: String, line: Int) raises:
    try:
        _ = nmtran_parse(text, String(""))
    except error:
        var s = String(error)
        require(needle in s, "the refusal names " + needle + ": " + s)
        if line > 0:
            require(("line " + String(line) + ":") in s, "the refusal names line " + String(line) + ": " + s)
        return
    raise Error("not refused: " + needle)


def _replace_line(text: String, old: String, new: String) raises -> String:
    var lines = text.splitlines()
    var s = String("")
    var found = False
    for i in range(len(lines)):  # cpu-route: a fixture's lines
        var l = String(lines[i])
        if l == old:
            s += new + "\n"
            found = True
        else:
            s += l + "\n"
    require(found, "fixture line not found: " + old)
    return s^


def test_refusals_by_name() raises:
    var t = _theo()
    _refused(_replace_line(t, "$SUBROUTINES ADVAN2 TRANS2", "$SUBROUTINES ADVAN13 TOL=9"), "ADVAN13", 4)
    _refused(_replace_line(t, "  Y = IPRED + IPRED*EPS(1) + EPS(2)", "  Y = LOG(IPRED) + EPS(1)"),
             "log-transformed-both-sides", 16)
    _refused(_replace_line(t, " 0.75            ; WT on CL", " 0.75 FIX ; WT on CL"), "THETA(4) FIX", 9)
    _refused(_replace_line(t, "  TVCL = THETA(1)*(WT/70)**THETA(4)", "  TVCL = THETA(1)*(WT/70)**0.75"),
             "fixed exponent", 6)
    _refused(_replace_line(t, "  S2 = V", "  S2 = V/1000"), "scale", 12)
    _refused(_replace_line(t, "$COVARIANCE MATRIX=R", "$FOO MATRIX=R"), "$FOO", 25)
    _refused(_replace_line(t, "$PK", "$PRED"), "$PRED", 5)
    _refused(_replace_line(t, "  TVKA = THETA(3)", "  TVKA = THETA(1)"), "THETA(1) is used twice", 0)
    _refused(_replace_line(t, "  TVCL = THETA(1)*(WT/70)**THETA(4)", "  TVCL = THETA(1)*WT"), "fixed exponent", 6)


def test_report_in_nonmem_order() raises:
    var m = nmtran_parse(_theo(), String(""))
    # rep: KA CL V, the WT effect, three OMEGA variances, SIGMA additive and proportional
    var rep: List[Float64] = [1.4, 0.05, 0.45, 0.8, 0.2, 0.15, 0.4, 0.09, 0.02]
    var se: List[Float64] = [0.1, 0.01, 0.02, 0.1, 0.05, 0.04, 0.1, 0.01, 0.005]
    var p = 9
    var cov = List[Float64](length=p * p, fill=Float64(0.0))
    var om: List[Float64] = [0.2, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 0.4]
    var om_se = List[Float64](length=9, fill=Float64(0.03))
    var rp = nmtran_report(m, rep, se, cov, om, om_se, p)
    require(rp.theta[0] == 0.05 and rp.theta[1] == 0.45 and rp.theta[2] == 1.4 and rp.theta[3] == 0.8, "theta order")
    require(rp.theta_se[2] == 0.1 and rp.theta_se[0] == 0.01, "theta se")
    require(rp.omega[0] == 0.2 and rp.omega[8] == 0.4, "omega")
    require(rp.sigma[0] == 0.02 and rp.sigma[3] == 0.09 and rp.sigma[1] == 0.0, "sigma order (EPS(1) proportional)")
    require(rp.message == "", "inside the bounds")
    var text = nmtran_write(m, rp)
    require("$PROBLEM theophylline, one-compartment oral (lane nmtran-1 fixture)" in text, "other lines kept")
    require("(0.0, 0.05) ; THETA(1) CL" in text and "(0.0, 1.4, 10.0) ; THETA(3) KA" in text, "final THETAs")
    require("0.75" not in text, "the initial estimate is replaced")
    require("$SIGMA\n 0.02\n 0.09\n" in text, "final SIGMA")
    # an estimate outside its bounds is named
    rep[0] = 12.0
    var out = nmtran_report(m, rep, se, cov, om, om_se, p)
    require("THETA(3)" in out.message and "upper bound" in out.message, "bounds message")


def test_report_transformed_thetas() raises:
    var m = nmtran_parse(_twocmt(), String(""))
    # rep: CL V1 Q V2, age, crcl, sex (log), wt>80 (log ratio), OMEGA (2 variances, 1 covariance), W variances
    var rep: List[Float64] = [4.0, 25.0, 9.0, 70.0, 0.02, 0.004, -0.2, 0.3, 0.1, 0.05, 0.01, 0.0144, 0.0225]
    var p = 13
    var se = List[Float64](length=p, fill=Float64(0.01))
    var cov = List[Float64](length=p * p, fill=Float64(0.0))
    for i in range(p):  # cpu-route: a check's covariance
        cov[i * p + i] = Float64(1.0e-4)
    var om: List[Float64] = [0.1, 0.01, 0.01, 0.05]
    var om_se = List[Float64](length=4, fill=Float64(0.01))
    var rp = nmtran_report(m, rep, se, cov, om, om_se, p)
    require(rp.theta[0] == 4.0 and rp.theta[1] == 25.0, "typical values")
    require(rp.theta[6] == exp(Float64(-0.2)), "IF switch: THETA(7) = exp(beta)")
    require(rp.theta[7] == Float64(25.0) * exp(Float64(0.3)), "IF / ELSE: THETA(8) = THETA(2) exp(beta)")
    require(rp.theta[8] == sqrt(Float64(0.0144)) and rp.theta[9] == sqrt(Float64(0.0225)), "W thetas")
    require(rp.omega[0] == 0.1 and rp.omega[1] == 0.01 and rp.omega[8] == 0.0, "omega with the ETA held at 0")
    require(rp.sigma[0] == 1.0, "SIGMA FIX")
    var text = nmtran_write(m, rp)
    require("$OMEGA BLOCK(2)\n 0.1\n 0.01 0.05\n" in text and "$OMEGA\n 0.0 FIX\n" in text, "final OMEGA")
    require("$SIGMA\n 1.0 FIX\n" in text, "SIGMA kept fixed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
