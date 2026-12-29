# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NM-TRAN control-stream reader of the nonlinear mixed-effects family (lane nmtran-1, 2026-11-29;
nlme/nmtran.mojo, the code the door bindings/nlme_nmtran_door.mojo runs for read_nmtran, from_nmtran and to_nmtran).

    two complete control streams written for this check, each parsed to the expected spec word for word:
        theophylline, one-compartment oral (ADVAN2 TRANS2), THETAs in an order other than the catalogue's, a power
            covariate, combined error with EPS(1) proportional, FOCEI, MAXEVAL / SIGDIGITS, MATRIX=R, $TABLE, a
            synonym in $INPUT, IGNORE=@ and IGNORE=(list)
        two-compartment IV (ADVAN3 TRANS4) with exponential and linear covariates, an IF switch, an IF / ELSE switch,
            MU referencing, a proportional ETA held at zero (0 FIX), a full OMEGA block, the W form with $SIGMA 1 FIX,
            the W guard, IRES / IWRES, Laplace
    two more control streams written for this check (lane pmx-gaps-2) in the forms tutorial streams use, parsed
    whole: a two-compartment IV base model (FOCEI, a comment preamble, IGNORE=C, a long $TABLE) and a
    one-compartment IV model by FO with the W = F error form
    refusals by name, each naming its line: an ODE ADVAN, $PRED, the log-transformed-both-sides error, a scale other
        than the central volume, an unknown record, a THETA used twice
    lane pmx-gaps-2: $THETA bounds, THETA FIX, a numeric covariate exponent ((WT/70)**0.75, THETA(1)*WT), $OMEGA and
        $SIGMA FIX mapped to the estimator's bounds and fixed parameters
    the fitted values back in NONMEM's order and scale (nmtran_report) for both written streams, including the IF
        switch's exp, the IF / ELSE branch's product, W's square root and MU's log; nmtran_write keeps every other
        line and writes the final estimates into $THETA, $OMEGA and $SIGMA
"""
from std.math import sqrt
from checks.numerics import identical_exp64, identical_log64
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from nlme.nmtran import (
    NmModel, NmReport, nmtran_parse, nmtran_report, nmtran_write, TH_STRUCT, TH_STRUCT_LOG, TH_COV, TH_COV_EXP,
    TH_ALT, TH_W_ADD, TH_W_PROP, nm_dose_names,
)
from nlme.layout import MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL_RATE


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


def _twocmt_built() raises -> String:
    """`_twocmt` as this build reads it (LAPLACIAN is admitted and runs the directional passes)."""
    return _twocmt()


def _iv_two_cmt() -> String:
    # written for this check (lane pmx-gaps-2): a two-compartment IV base model with the record kinds and forms
    # published tutorial streams use (a comment preamble, IGNORE=C, $PK typical values, $COV, a long $TABLE)
    return String("""; two-compartment IV base model, proportional error (fixture of nmtran_check)
; every number below is made up for this check

$PROB IV TWO COMPARTMENT FIXTURE
$INPUT C ID TIME DV AMT
$DATA  ivtwo.csv IGNORE=C
$SUBROUTINES  ADVAN3 TRANS4

$PK
  TVCL=THETA(1)
  CL=TVCL*EXP(ETA(1))
  TVV1=THETA(2)
  V1=TVV1*EXP(ETA(2))
  TVQ=THETA(3)
  Q=TVQ*EXP(ETA(3))
  TVV2=THETA(4)
  V2=TVV2*EXP(ETA(4))
  S1=V1
$ERROR
  Y=F*(1+EPS(1))

$THETA
(0,2.4)  ; clearance
(0,12.5) ; central volume
(0,6.5)  ; distribution clearance
(0,40)   ; peripheral volume

$OMEGA
    0.08 ; CL
    0.05 ; V1
    0.06 ; Q
    0.04 ; V2

$SIGMA
    0.015 ; proportional

$ESTIMATION METHOD=1 MAXEVAL=5000 INTER PRINT=10 FORMAT=,1PE13.6
$COV
$TABLE ID TIME DV IPRE=CIPRED AMT CL V1 ETA1 ETA2 ETA3 ETA4
          CWRES IWRE=CIWRES NPDE ESAMPLE=500
          NOPRINT FILE=ivtwo.tab FORMAT=s1PE12.5
""")


def _one_cmt_fo() -> String:
    # written for this check (lane pmx-gaps-2): a one-compartment IV model estimated by FO with the W = F error form
    return String("""$PROBLEM ONE COMPARTMENT IV, FO FIXTURE
$INPUT   ID TIME AMT BW DV
$DATA    neonates
$SUBR   ADVAN1 TRANS2
$PK
      TVCL=THETA(1)
      TVV=THETA(2)
      CL=TVCL*EXP(ETA(1))
      V=TVV*EXP(ETA(2))
      S1=V
$THETA  (0,.021)  (0,1.4)
$OMEGA  .16   .09
$ERROR
      W=F
      Y=F+W*EPS(1)
      IPRED=F         ;  the prediction
      IRES=DV-IPRED   ;  its residual
      IWRES=IRES/W    ;  the weighted residual
$SIGMA  .025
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
    # lane pmx-gaps-2: THETA(3)'s bounds are held now (test_bounds_and_fix_mapped), not noted
    require(_has(m.notes, "NOABORT") and _has(m.notes, "PRINT=5") and not _has(m.notes, "THETA(3)'s bounds"), "notes")


def test_twocmt_iv_spec() raises:
    var m = nmtran_parse(_twocmt_built(), String("/studies/x"))
    require(m.model == MODEL_TWO_CMT and m.model_word == "two_compartment", "model")
    require(len(m.theta) == 4 and m.theta[0] == 5.0 and m.theta[1] == 30.0 and m.theta[2] == 10.0
            and m.theta[3] == 80.0, "theta")
    require(len(m.cv_param) == 4, "four covariate effects")
    require(m.cv_param[0] == "CL" and m.cv_kind[0] == "exponential" and m.cv_ref[0] == 40.0 and m.cv_init[0] == 0.01,
            "age")
    require(m.cv_param[1] == "CL" and m.cv_kind[1] == "linear" and m.cv_ref[1] == 100.0 and m.cv_init[1] == 0.005,
            "crcl")
    require(m.cv_kind[2] == "exponential" and m.cv_ref[2] == 0.0 and m.cv_init[2] == identical_log64(Float64(0.8)), "sex switch")
    require(m.cv_param[3] == "V1" and m.cv_init[3] == identical_log64(Float64(40.0)) - identical_log64(Float64(30.0)),
            "IF / ELSE switch")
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


def test_iv_two_cmt_tutorial_form() raises:
    var m = nmtran_parse(_iv_two_cmt(), String(""))
    require(m.model == MODEL_TWO_CMT and m.method_word == "focei" and m.max_iter == 5000, "model and method")
    require(m.theta[0] == 2.4 and m.theta[1] == 12.5 and m.theta[2] == 6.5 and m.theta[3] == 40.0, "theta")
    require(m.eta_names[0] == "CL" and m.eta_names[1] == "V1" and m.eta_names[2] == "Q" and m.eta_names[3] == "V2",
            "eta order")
    require(m.error_word == "proportional" and m.sigma[0] == 0.015 and m.covariance, "error and covariance")
    require(m.tb_item[3] == "IPRE" and m.tb_src[3] == "ipred_" and _has(m.notes, "FORMAT"), "table and notes")


def test_one_cmt_fo_w_form() raises:
    var m = nmtran_parse(_one_cmt_fo(), String(""))
    require(m.model == MODEL_ONE_CMT and m.method_word == "fo" and m.has_tol and m.tol == 1.0e-4, "model and method")
    require(m.theta[0] == 0.021 and m.theta[1] == 1.4 and m.omega[0] == 0.16, "estimates")
    # W = F: Y = F + F*EPS(1), the proportional error with SIGMA estimated
    require(m.error_word == "proportional" and not m.err_w and m.sigma[0] == 0.025 and m.covariance, "error")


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
    _refused(_replace_line(t, "  Y = IPRED + IPRED*EPS(1) + EPS(2)", "  Y = LOG(IPRED) + IPRED*EPS(1) + EPS(2)"),
             "depends on F", 16)
    _refused(_replace_line(t, "  S2 = V", "  S2 = V/1000"), "scale", 12)
    _refused(_replace_line(t, "$COVARIANCE MATRIX=R", "$FOO MATRIX=R"), "$FOO", 25)
    _refused(_replace_line(t, "$PK", "$PRED"), "$PRED", 5)
    _refused(_replace_line(t, "  TVKA = THETA(3)", "  TVKA = THETA(1)"), "THETA(1) is used twice", 0)


def test_trans1_rate_constants_mapped() raises:
    # lane pmx-gaps-2: TRANS1 with the rate constants as parameters -> parameterization='rate'
    var text = String("""$PROBLEM rate constants (written for this check)
$INPUT ID TIME AMT DV
$DATA rates.csv IGNORE=@
$SUBROUTINES ADVAN4 TRANS1
$PK
  KA = THETA(1)*EXP(ETA(1))
  K = THETA(2)*EXP(ETA(2))
  VC = THETA(3)
  K23 = THETA(4)
  K32 = THETA(5)
  S2 = VC
$ERROR
  Y = F*(1+EPS(1))
$THETA (0, 1.1) (0, 0.15) (0, 12) (0, 0.4) (0, 0.08)
$OMEGA 0.2 0.1
$SIGMA 0.02
$ESTIMATION METHOD=1 INTERACTION
""")
    var m = nmtran_parse(text, String(""))
    require(m.param_word == "rate" and m.model == MODEL_TWO_CMT_ORAL_RATE, "the rate form of ADVAN4")
    require(m.param_names[0] == "KA" and m.param_names[2] == "V1" and m.param_names[3] == "K12", "catalogue names")
    require(m.nm_param_names[2] == "VC" and m.nm_param_names[3] == "K23", "NONMEM names")
    require(m.theta[0] == 1.1 and m.theta[1] == 0.15 and m.theta[2] == 12.0 and m.theta[3] == 0.4
            and m.theta[4] == 0.08, "theta in catalogue order")
    require(m.eta_names[0] == "KA" and m.eta_names[1] == "K", "etas")


def test_lag_bioavailability_and_sd_sum_mapped() raises:
    # lane pmx-gaps-2: ALAG1 / F1 as parameters -> dose_parameters; W = THETA(a) + THETA(b)*F -> 'combined1'
    var text = String("""$PROBLEM lag, bioavailability and an sd-sum error (written for this check)
$INPUT ID TIME AMT DV
$DATA lag.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  KA = THETA(1)
  CL = THETA(2)*EXP(ETA(1))
  V = THETA(3)
  ALAG1 = THETA(4)*EXP(ETA(2))
  F1 = THETA(5)
  S2 = V
$ERROR
  IPRED = F
  W = THETA(6) + THETA(7)*IPRED
  Y = IPRED + W*EPS(1)
$THETA (0, 1.4) (0, 3.0) (0, 25) (0, 0.6) (0, 0.7, 1) 0.3 0.15
$OMEGA 0.1 0.2
$SIGMA 1 FIX
$ESTIMATION METHOD=1 INTERACTION
""")
    var m = nmtran_parse(text, String(""))
    require(m.dose_alag and m.dose_f and len(m.param_names) == 5 and m.param_names[3] == "ALAG1"
            and m.param_names[4] == "F1", "dose parameters after the model's own")
    require(m.theta[3] == 0.6 and m.theta[4] == 0.7 and m.t_has_hi[4] and m.t_hi[4] == 1.0, "their initial values")
    require(m.eta_names[1] == "ALAG1", "an eta on ALAG1")
    require(m.error_word == "combined1" and len(m.sigma) == 2, "the sd-sum W form")


def test_modelled_rate_and_duration_mapped() raises:
    # lane w802: R1 and D1 as parameters -> dose_parameters, after ALAG1 and F1 whatever the order $PK writes them
    # in (they were refused by name); a modelled rate of another compartment is still refused by name
    var text = String("""$PROBLEM a modelled duration and rate (written for this check)
$INPUT ID TIME AMT RATE DV
$DATA zero.csv IGNORE=@
$SUBROUTINES ADVAN2 TRANS2
$PK
  KA = THETA(1)
  CL = THETA(2)*EXP(ETA(1))
  V = THETA(3)
  D1 = THETA(4)*EXP(ETA(2))
  R1 = THETA(5)
  F1 = THETA(6)
  S2 = V
$ERROR
  Y = F + F*EPS(1)
$THETA (0, 1.4) (0, 3.0) (0, 25) (0, 2.0) (0, 40) (0, 0.7, 1)
$OMEGA 0.1 0.2
$SIGMA 0.01
$ESTIMATION METHOD=1 INTERACTION
""")
    var m = nmtran_parse(text, String(""))
    require(m.dose_f and m.dose_r and m.dose_d and not m.dose_alag and len(m.param_names) == 6,
            "three dose parameters after the model's three")
    require(m.param_names[3] == "F1" and m.param_names[4] == "R1" and m.param_names[5] == "D1",
            "in the estimator's order: F1, R1, D1")
    require(m.theta[3] == 0.7 and m.theta[4] == 40.0 and m.theta[5] == 2.0, "their initial values, by name")
    require(m.eta_names[1] == "D1", "an eta on D1")
    var names = nm_dose_names(m)
    require(len(names) == 3 and names[0] == "F1" and names[1] == "R1" and names[2] == "D1", "dose_parameters")
    _refused(_replace_line(text, "  R1 = THETA(5)", "  R2 = THETA(5)"), "only R1 and D1", 10)


def test_bounds_and_fix_mapped() raises:
    # lane pmx-gaps-2: what the reader refused before fixed parameters existed is now the estimator's
    var t = _theo()
    # the $THETA bounds (catalogue order KA, CL, V: KA's (0, 1.5, 10))
    var m = nmtran_parse(t, String(""))
    require(m.t_has_hi[0] and m.t_hi[0] == 10.0 and not m.t_has_lo[0] and not m.t_has_hi[1], "theta bounds")
    require(not m.t_fixed[0] and not m.c_fixed[0], "nothing fixed")
    # THETA FIX on the covariate exponent
    var f = nmtran_parse(_replace_line(t, " 0.75            ; WT on CL", " 0.75 FIX ; WT on CL"), String(""))
    require(f.c_fixed[0] and f.cv_init[0] == 0.75, "THETA(4) FIX -> covariate_fixed")
    # a numeric exponent: the power effect with the exponent held (THETA(4) then has no role: dropped)
    var e = nmtran_parse(_replace_line(_replace_line(t, "  TVCL = THETA(1)*(WT/70)**THETA(4)",
                                                     "  TVCL = THETA(1)*(WT/70)**0.75"),
                                       " 0.75            ; WT on CL", ""), String(""))
    require(len(e.cv_param) == 1 and e.cv_kind[0] == "power" and e.cv_ref[0] == 70.0 and e.cv_init[0] == 0.75
            and e.c_fixed[0], "(WT/70)**0.75 -> a fixed power effect")
    # THETA(1)*WT: the exponent fixed at 1, reference 1 (the phenobarbital streams' TVCL = THETA(1)*WGT)
    var w = nmtran_parse(_replace_line(_replace_line(t, "  TVCL = THETA(1)*(WT/70)**THETA(4)", "  TVCL = THETA(1)*WT"),
                                       " 0.75            ; WT on CL", ""), String(""))
    require(len(w.cv_param) == 1 and w.cv_ref[0] == 1.0 and w.cv_init[0] == 1.0 and w.c_fixed[0], "THETA(1)*WT")
    # $OMEGA and $SIGMA FIX
    var o = nmtran_parse(_replace_line(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA 0.1 (0.1 FIX) 0.5"),
                                       "$SIGMA 0.01 ; proportional", "$SIGMA 0.01 FIX ; proportional"), String(""))
    require(len(o.om_fixed) == 3 and o.om_fixed[1] and not o.om_fixed[0] and not o.om_block_fixed, "OMEGA FIX")
    # sigma order: additive (EPS(2)) then proportional (EPS(1), fixed)
    require(len(o.sg_fixed) == 2 and o.sg_fixed[1] and not o.sg_fixed[0], "SIGMA FIX")


def test_block_same() raises:
    # BLOCK SAME of a fixed block: its number once more, a fixed block of its own; of an estimated one: refused
    var t = _theo()
    var m = nmtran_parse(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA BLOCK(1) 0.3 FIX\n$OMEGA BLOCK(1) SAME(2)"),
                         String(""))
    require(not m.omega_full and len(m.omega) == 3 and m.omega[0] == 0.3 and m.omega[1] == 0.3 and m.omega[2] == 0.3,
            "three equal variances")
    require(m.om_fixed[0] and m.om_fixed[1] and m.om_fixed[2], "all fixed")
    var s = nmtran_parse(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA 0.1 0.2\n$OMEGA BLOCK(1) 0.3 FIX")
                         .replace("$SIGMA 0.01 ; proportional\n 0.1        ; additive",
                                  "$SIGMA BLOCK(1) 0.04 FIX\n$SIGMA BLOCK SAME"), String(""))
    require(len(s.sigma) == 2 and s.sigma[0] == 0.04 and s.sigma[1] == 0.04 and s.sg_fixed[0] and s.sg_fixed[1],
            "SIGMA BLOCK SAME")
    _refused(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA BLOCK(1) 0.3\n$OMEGA BLOCK(1) SAME(2)"),
             "BLOCK SAME of an estimated block", 22)
    _refused(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA BLOCK(1) 0.3 FIX\n$OMEGA BLOCK(2) SAME"), "block of size 1", 22)
    _refused(_replace_line(t, "$OMEGA 0.1 0.1 0.5", "$OMEGA BLOCK(1) SAME"), "before it", 21)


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
    var m = nmtran_parse(_twocmt_built(), String(""))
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
    require(rp.theta[6] == identical_exp64(Float64(-0.2)), "IF switch: THETA(7) = exp(beta)")
    require(rp.theta[7] == Float64(25.0) * identical_exp64(Float64(0.3)), "IF / ELSE: THETA(8) = THETA(2) exp(beta)")
    require(rp.theta[8] == sqrt(Float64(0.0144)) and rp.theta[9] == sqrt(Float64(0.0225)), "W thetas")
    require(rp.omega[0] == 0.1 and rp.omega[1] == 0.01 and rp.omega[8] == 0.0, "omega with the ETA held at 0")
    require(rp.sigma[0] == 1.0, "SIGMA FIX")
    var text = nmtran_write(m, rp)
    require("$OMEGA BLOCK(2)\n 0.1\n 0.01 0.05\n" in text and "$OMEGA\n 0.0 FIX\n" in text, "final OMEGA")
    require("$SIGMA\n 1.0 FIX\n" in text, "SIGMA kept fixed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
