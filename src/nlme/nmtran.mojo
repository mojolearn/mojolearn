# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NM-TRAN control streams for the nonlinear mixed-effects family (lane nmtran-1, 2026-11-29). Typed Mojo only:
no Python object, import or call. The door (bindings/nlme_nmtran_door.mojo) hands the control stream over as ONE
String and packs what this module returns.

`nmtran_parse(text, base_dir)` reads a control stream into an `NmModel`: the records as written, and the
estimator's declarative spec (nlme/settings.mojo `NlmeSettings` words: model, method, THETA / OMEGA / SIGMA initial
values, which parameter carries which ETA and in which form, the covariate effects) plus the map from NONMEM's
THETA(i), OMEGA(i,j), SIGMA(i,j) to the estimator's parameters. `nmtran_report` turns the estimator's fitted vectors
back into NONMEM's order and scale; `nmtran_write` writes them into the control stream as final estimates.

THE RECORDS (case-insensitive; record names may be abbreviated to their first three or more letters; `;` starts a
comment; `&` at the end of an abbreviated-code line continues it):
    $PROBLEM      the title
    $INPUT        column names, NAME=DROP / NAME=SKIP, reserved items ID TIME DV AMT RATE EVID MDV CMT SS II ADDL,
                  synonyms LABEL=NAME either way round (the reserved label is the column's name)
    $DATA         the file name (as written and resolved against the control stream's directory) and the IGNORE=c,
                  IGNORE=(list) and ACCEPT=(list) simple forms (COL.EQ.v, .NE., .GT., .GE., .LT., .LE., ==). The data
                  are NOT read here: the caller reads the file and passes the columns (the spec names their positions)
    $SUBROUTINES  ADVAN1, 2, 3, 4, 11, 12 with TRANS2 / TRANS4 (the catalogue's own parameters) or TRANS1 written as
                  ratios of the catalogue's parameters (K = CL/V ...); ODE ADVANs, TRANS3, TRANS5, TRANS6 are refused
    $PK           TV = THETA(i) * covariate factors ((COV/ref)**THETA, EXP(THETA*(COV-ref)), (1+THETA*(COV-ref)),
                  THETA**COV); P = TV*EXP(ETA(j)) / TV+ETA(j) / TV*(1+ETA(j)) / TV; MU_n = LOG(TV) | LOG(THETA(i)) |
                  THETA(i) with P = EXP(MU_n+ETA(j)); IF (COV.EQ.v) TV = TV*THETA(i); IF (COV.EQ.v) THEN TV = THETA(a)
                  ELSE TV = THETA(b) ENDIF; S<central> = central volume; F1 = 1; ALAG1 = 0
    $ERROR        IPRED = F; Y = F+EPS(1) | F*(1+EPS(1)) | F+F*EPS(1) | F*EXP(EPS(1)) | F+F*EPS(1)+EPS(2) |
                  F+W*EPS(1) with W = THETA(a), THETA(b)*F or SQRT(THETA(a)**2+THETA(b)**2*F**2) and $SIGMA 1 FIX;
                  IRES = DV-IPRED, IWRES = IRES/W; IF (W.EQ.0) W = 1 (a guard, noted)
    $THETA        init, (lo, init), (lo, init, hi), -INF / INF, FIX: the bounds and FIX are the estimator's
                  theta_bounds / covariate_bounds and theta_fixed / covariate_fixed / sigma_fixed (lane pmx-gaps-2)
    $OMEGA $SIGMA diagonal values, DIAGONAL(n), BLOCK(n), FIX (omega_fixed / sigma_fixed), VARIANCE / COVARIANCE,
                  BLOCK SAME of a block that is FIX
    $ESTIMATION   METHOD=0|ZERO|1|COND|SAEM, INTERACTION, LAPLACIAN, MAXEVAL, SIGDIGITS, NBURN, NITER, ISAMPLE, SEED,
                  POSTHOC, NOABORT and PRINT (noted); a second record METHOD=IMP EONLY=1 after SAEM
    $COVARIANCE   MATRIX=R | S (default: the sandwich), PRINT=E, UNCONDITIONAL
    $TABLE        items mapped to the estimator's outputs (PRED pred_, IPRED ipred_, CWRES cwres_, IWRES iwres_, ETAn
                  eta_ column) or to the caller's input columns; FILE= and the format options noted
    $SIZES        noted (NONMEM's array sizes)
A covariate factor written with a number where a THETA could be is that effect with the number held fixed: (COV/ref)**v,
COV/ref, COV alone as in THETA(1)*WGT; EXP(v*(COV-ref)), v**COV; 1 + v*(COV-ref). A variable of the data items (SIZE =
(WT/70)**0.75) stands for its expression where a parameter's product names it, and a parameter without a THETA (KA =
1.5, V = 20*(WT/70)) is a typical value held at its number. Y = LOG(F) + EPS(1) is error='log_additive'; MAXEVAL=0 is
max_iter 0; LAPLACIAN without INTERACTION is the Laplace method where the error is additive. TRANS1 with the rate constants as parameters is parameterization='rate'; ALAG1 and F1
defined as parameters are dose_parameters; W = THETA(a) + THETA(b)*F is error='combined1' (lane pmx-gaps-2). R1 and
D1 defined as parameters (the modelled rate and duration of the data's RATE -1 and RATE -2 records into compartment
1) are dose_parameters too (lane w802).
Everything else is refused with its record, line number and text. What the estimator cannot hold (an OMEGA block over
some of the ETAs, an IF branch's THETA fixed alone, a lag time, bioavailability, modelled rate or duration of another
compartment, ODE models) is refused BY NAME, never approximated.

SOURCES: what each record means is NONMEM's published record documentation (the NM-TRAN reference), read as a
description of the language; no NONMEM code was read or used.

COST: none for any existing estimator call. This module runs only inside the three NM-TRAN operations of the door
and, once per fit of an estimator built by `from_nmtran`, in its PACK (one parse and one report). No loop over data.
MODULE STATE: none (constants only).
"""
from std.math import sqrt
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from checks.numerics import identical_exp64, identical_log64, identical_mul64
from std.collections.string import chr
from nlme.layout import (
    MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT, MODEL_THREE_CMT_ORAL, MQ,
    MC, MODEL_ONE_CMT_RATE,
)

# ---- record kinds
comptime REC_PROBLEM = 1
comptime REC_INPUT = 2
comptime REC_DATA = 3
comptime REC_SUB = 4
comptime REC_PK = 5
comptime REC_ERROR = 6
comptime REC_THETA = 7
comptime REC_OMEGA = 8
comptime REC_SIGMA = 9
comptime REC_EST = 10
comptime REC_COV = 11
comptime REC_TABLE = 12
comptime REC_SIZES = 13
comptime REC_ABBR = 14       # $ABBREVIATED REPLACE NAME=ETA(n) (also THETA(n), EPS(n))

# ---- the role of a NONMEM THETA in the estimator (NmModel.th_role)
comptime TH_STRUCT = 1       # the typical value of structural parameter th_k (theta_[k])
comptime TH_STRUCT_LOG = 2   # its log (MU_n = THETA(i)): THETA = log theta_[k]
comptime TH_COV = 3          # covariate effect th_e (covariate_theta_[e])
comptime TH_COV_EXP = 4      # exp of covariate effect th_e (THETA**COV, IF (COV.EQ.v) TV = TV*THETA)
comptime TH_ALT = 5          # the IF branch of an IF / ELSE switch: theta_[k] * exp(covariate_theta_[e])
comptime TH_W_ADD = 6        # W's additive THETA: sqrt(sigma_[th_e] / SIGMA FIX)
comptime TH_W_PROP = 7       # W's proportional THETA

# ---- expression nodes
comptime N_NUM = 1
comptime N_VAR = 2
comptime N_THETA = 3
comptime N_ETA = 4
comptime N_EPS = 5
comptime N_ADD = 6
comptime N_SUB = 7
comptime N_MUL = 8
comptime N_DIV = 9
comptime N_POW = 10
comptime N_NEG = 11
comptime N_EXP = 12
comptime N_LOG = 13
comptime N_SQRT = 14

# ---- code tokens
comptime K_NUM = 1
comptime K_NAME = 2
comptime K_CALL = 3
comptime K_OP = 4

# ---- operator stack words (the expression parser is a shunting-yard: no recursion on the bindings' import path)
comptime O_LPAREN = 1
comptime O_ADD = 2
comptime O_SUB = 3
comptime O_MUL = 4
comptime O_DIV = 5
comptime O_POW = 6
comptime O_NEG = 7
comptime O_FUNC = 8

# ---- statements
comptime S_ASSIGN = 1
comptime S_IFTHEN = 2
comptime S_ELSE = 3
comptime S_ENDIF = 4

# ---- symbols of $PK / $ERROR
comptime SY_TV = 1
comptime SY_PARAM = 2
comptime SY_MU = 3
comptime SY_RATIO = 4
comptime SY_ALIAS = 5
comptime SY_W = 6
comptime SY_IRES = 7
comptime SY_IWRES = 8
comptime SY_REF = 9          # NAME = another parameter or typical value (V = VC): `tv` holds the target
comptime SY_DERIVED = 10     # a variable of data items only (TAD = TIME - BTIME): a table output, not the model
comptime SY_LOGF = 11        # IPRED = LOG(F): the logarithm of the prediction

# ---- factor kinds of a product
comptime F_NONE = 0
comptime F_THETA = 1
comptime F_VAR = 2
comptime F_POWER = 3
comptime F_EXPCOV = 4
comptime F_LINEAR = 5
comptime F_THETAPOW = 6
comptime F_ETAEXP = 7
comptime F_ETAPROP = 8
comptime F_FIXEDCOV = 9
comptime F_FIXEDEXP = 10     # EXP(v*(COV-ref)) or v**COV with v a number
comptime F_FIXEDLIN = 11     # 1 + v*(COV-ref) with v a number

# ---- covariate effect kinds
comptime E_POWER = 1
comptime E_EXP = 2
comptime E_LINEAR = 3
comptime E_THETAPOW = 4
comptime E_IND = 5
comptime E_ALT = 6
comptime E_INDLIN = 7        # IF (c) TV = TV*(1+THETA(n)): a linear effect of the indicator (c)
comptime E_FIXEDPOW = 8      # lane pmx-gaps-2: (COV/ref)**v or COV with no THETA: a power effect, exponent v fixed
comptime E_FIXEDEXP = 9      # EXP(v*(COV-ref)): an exponential effect, coefficient v fixed
comptime E_FIXEDLIN = 10     # 1 + v*(COV-ref): a linear effect, coefficient v fixed

comptime ETA_KIND_EXP = 0
comptime ETA_KIND_ADD = 1
comptime ETA_KIND_PROP = 2


struct NmModel(Copyable, Movable):
    """A parsed control stream: what was written, the estimator's spec and the NONMEM map."""
    # the text
    var lines: List[String]          # raw lines, as written
    var code: List[String]           # each line without its comment (ASCII), the record name removed on its first line
    var comment: List[String]        # each line's comment text (ASCII, stripped; "" when none)
    var rec_kind: List[Int]
    var rec_first: List[Int]
    var rec_last: List[Int]          # exclusive
    # $PROBLEM, $SUBROUTINES
    var problem: String
    var advan: Int
    var trans: Int
    var model: Int                   # nlme/layout.mojo MODEL_*
    var model_word: String
    var param_word: String           # lane pmx-gaps-2: the estimator's parameterization ('clearance' or 'rate')
    # the estimator's spec (the constructor's words, bindings/mojolearn/_pmx_estimator.py)
    var theta: List[Float64]         # K initial typical values, catalogue order
    var param_names: List[String]    # the catalogue's parameter names (K)
    var nm_param_names: List[String] # NONMEM's names of the same parameters
    var eta_names: List[String]      # per estimated ETA, OMEGA's order
    var eta_models: List[String]
    var omega: List[Float64]         # q variances, or q x q row-major when omega_full
    var omega_full: Bool
    var sigma: List[Float64]
    var error_word: String
    var cv_param: List[String]       # covariate effects (parameter, COV column, kind, reference, initial)
    var cv_col: List[Int]
    var cv_kind: List[String]
    var cv_ref: List[Float64]
    var cv_init: List[Float64]
    # lane pmx-gaps-2: the estimator's bounds and fixed parameters (theta_bounds, theta_fixed, covariate_bounds,
    # covariate_fixed, omega_fixed, sigma_fixed), catalogue / covariate-effect / OMEGA / SIGMA order
    var t_has_lo: List[Bool]
    var t_lo: List[Float64]
    var t_has_hi: List[Bool]
    var t_hi: List[Float64]
    var t_fixed: List[Bool]
    var c_has_lo: List[Bool]
    var c_lo: List[Float64]
    var c_has_hi: List[Bool]
    var c_hi: List[Float64]
    var c_fixed: List[Bool]
    var om_fixed: List[Bool]         # per estimated ETA (a diagonal OMEGA)
    var om_block_fixed: Bool         # the whole OMEGA (a fixed full block)
    var sg_fixed: List[Bool]         # per estimator sigma
    var dose_alag: Bool              # $PK defines ALAG1 as a parameter (the estimator's dose_parameters)
    var dose_f: Bool                 # $PK defines F1 as a parameter
    var dose_r: Bool                 # lane w802: $PK defines R1 (the modelled rate of RATE -1 records) as a parameter
    var dose_d: Bool                 # $PK defines D1 (the modelled duration of RATE -2 records) as a parameter
    var cc_label: List[String]       # the COV columns, in order: label, $INPUT column, indicator value
    var cc_source: List[String]
    var cc_has_eq: List[Bool]
    var cc_eq: List[Float64]
    var cc_op: List[String]          # the indicator's operator (EQ NE GT GE LT LE), "" for a plain column
    var method_word: String
    var has_max_iter: Bool
    var max_iter: Int
    var has_tol: Bool
    var tol: Float64
    var covariance: Bool
    var matrix_word: String
    var has_n_exploratory: Bool
    var n_exploratory: Int
    var has_n_smoothing: Bool
    var n_smoothing: Int
    var has_n_chains: Bool
    var n_chains: Int
    var has_seed: Bool
    var seed: Int
    var has_n_is: Bool
    var n_is: Int
    # $INPUT
    var in_name: List[String]
    var in_alias: List[String]
    var in_drop: List[Bool]
    # $DATA
    var data_file: String
    var data_path: String
    var ignore_char: String
    var dc_col: List[String]
    var dc_op: List[String]
    var dc_val: List[Float64]
    var dc_accept: List[Bool]
    # $THETA, in NONMEM's order
    var th_init: List[Float64]
    var th_lo: List[Float64]
    var th_hi: List[Float64]
    var th_has_lo: List[Bool]
    var th_has_hi: List[Bool]
    var th_nval: List[Int]           # 1 init, 2 (lo, init), 3 (lo, init, hi)
    var th_fix: List[Bool]
    var th_label: List[String]
    var th_role: List[Int]
    var th_k: List[Int]
    var th_e: List[Int]
    var th_desc: List[String]
    # $OMEGA / $SIGMA blocks (a diagonal record holds one block of size 1 per value)
    var ob_size: List[Int]
    var ob_fix: List[Bool]
    var ob_block: List[Bool]
    var ob_rec: List[Int]
    var ob_vals: List[Float64]       # each block's lower triangle, row by row, blocks in order
    var n_eta: Int
    var eta_our: List[Int]           # per NONMEM ETA: the estimator's eta index, -1 for an ETA held at 0 (0 FIX)
    var sb_size: List[Int]
    var sb_fix: List[Bool]
    var sb_block: List[Bool]
    var sb_rec: List[Int]
    var sb_vals: List[Float64]
    var n_eps: Int
    var eps_sig: List[Int]           # per EPS: the estimator's sigma index (-1 for the EPS of a W form)
    var err_w: Bool
    var w_s: Float64                 # the fixed SIGMA of a W form
    # $TABLE
    var tb_item: List[String]
    var tb_src: List[String]
    var tb_of: List[Int]
    var tbl_file: List[String]
    # $ABBREVIATED REPLACE: a name standing for THETA(n) / ETA(n) / EPS(n)
    var rp_name: List[String]
    var rp_kind: List[Int]           # N_THETA, N_ETA, N_EPS
    var rp_idx: List[Int]
    # what was accepted with a note
    var notes: List[String]

    def __init__(out self):
        self.lines = List[String]()
        self.code = List[String]()
        self.comment = List[String]()
        self.rec_kind = List[Int]()
        self.rec_first = List[Int]()
        self.rec_last = List[Int]()
        self.problem = String("")
        self.advan = 0
        self.trans = 0
        self.model = 0
        self.model_word = String("")
        self.param_word = String("clearance")
        self.theta = List[Float64]()
        self.param_names = List[String]()
        self.nm_param_names = List[String]()
        self.eta_names = List[String]()
        self.eta_models = List[String]()
        self.omega = List[Float64]()
        self.omega_full = False
        self.sigma = List[Float64]()
        self.error_word = String("")
        self.cv_param = List[String]()
        self.cv_col = List[Int]()
        self.cv_kind = List[String]()
        self.cv_ref = List[Float64]()
        self.cv_init = List[Float64]()
        self.t_has_lo = List[Bool]()
        self.t_lo = List[Float64]()
        self.t_has_hi = List[Bool]()
        self.t_hi = List[Float64]()
        self.t_fixed = List[Bool]()
        self.c_has_lo = List[Bool]()
        self.c_lo = List[Float64]()
        self.c_has_hi = List[Bool]()
        self.c_hi = List[Float64]()
        self.c_fixed = List[Bool]()
        self.om_fixed = List[Bool]()
        self.om_block_fixed = False
        self.sg_fixed = List[Bool]()
        self.dose_alag = False
        self.dose_f = False
        self.dose_r = False
        self.dose_d = False
        self.cc_label = List[String]()
        self.cc_source = List[String]()
        self.cc_has_eq = List[Bool]()
        self.cc_eq = List[Float64]()
        self.cc_op = List[String]()
        self.method_word = String("fo")
        self.has_max_iter = False
        self.max_iter = 0
        self.has_tol = False
        self.tol = Float64(0.0)
        self.covariance = False
        self.matrix_word = String("sandwich")
        self.has_n_exploratory = False
        self.n_exploratory = 0
        self.has_n_smoothing = False
        self.n_smoothing = 0
        self.has_n_chains = False
        self.n_chains = 0
        self.has_seed = False
        self.seed = 0
        self.has_n_is = False
        self.n_is = 0
        self.in_name = List[String]()
        self.in_alias = List[String]()
        self.in_drop = List[Bool]()
        self.data_file = String("")
        self.data_path = String("")
        self.ignore_char = String("#")
        self.dc_col = List[String]()
        self.dc_op = List[String]()
        self.dc_val = List[Float64]()
        self.dc_accept = List[Bool]()
        self.th_init = List[Float64]()
        self.th_lo = List[Float64]()
        self.th_hi = List[Float64]()
        self.th_has_lo = List[Bool]()
        self.th_has_hi = List[Bool]()
        self.th_nval = List[Int]()
        self.th_fix = List[Bool]()
        self.th_label = List[String]()
        self.th_role = List[Int]()
        self.th_k = List[Int]()
        self.th_e = List[Int]()
        self.th_desc = List[String]()
        self.ob_size = List[Int]()
        self.ob_fix = List[Bool]()
        self.ob_block = List[Bool]()
        self.ob_rec = List[Int]()
        self.ob_vals = List[Float64]()
        self.n_eta = 0
        self.eta_our = List[Int]()
        self.sb_size = List[Int]()
        self.sb_fix = List[Bool]()
        self.sb_block = List[Bool]()
        self.sb_rec = List[Int]()
        self.sb_vals = List[Float64]()
        self.n_eps = 0
        self.eps_sig = List[Int]()
        self.err_w = False
        self.w_s = Float64(1.0)
        self.tb_item = List[String]()
        self.tb_src = List[String]()
        self.tb_of = List[Int]()
        self.tbl_file = List[String]()
        self.rp_name = List[String]()
        self.rp_kind = List[Int]()
        self.rp_idx = List[Int]()
        self.notes = List[String]()


struct NmReport(Copyable, Movable):
    """The fitted values in NONMEM's order and scale (`nmtran_report`)."""
    var theta: List[Float64]
    var theta_se: List[Float64]
    var omega: List[Float64]         # n_eta x n_eta
    var omega_se: List[Float64]
    var sigma: List[Float64]         # n_eps x n_eps
    var sigma_se: List[Float64]
    var message: String              # the estimates outside their NONMEM bounds ("" when none)

    def __init__(out self):
        self.theta = List[Float64]()
        self.theta_se = List[Float64]()
        self.omega = List[Float64]()
        self.omega_se = List[Float64]()
        self.sigma = List[Float64]()
        self.sigma_se = List[Float64]()
        self.message = String("")


# ------------------------------------------------------------------------------------------------ text helpers


@always_inline
def _is_letter(c: Int) -> Bool:
    return (c >= 65 and c <= 90) or (c >= 97 and c <= 122)


@always_inline
def _is_digit(c: Int) -> Bool:
    return c >= 48 and c <= 57


@always_inline
def _up(c: Int) -> Int:
    return c - 32 if c >= 97 and c <= 122 else c


def _bytes(s: String) -> List[Int]:
    var b = s.as_bytes()
    var r = List[Int](capacity=len(b))
    for i in range(len(b)):  # cpu-route: control-stream text read once per call (a line's bytes)
        r.append(Int(b[i]))
    return r^


def _text(b: List[Int], lo: Int, hi: Int) -> String:
    var s = String("")
    for i in range(lo, hi):  # cpu-route: control-stream text read once per call (a token's bytes)
        s += chr(b[i])
    return s^


def _upper(s: String) -> String:
    var b = _bytes(s)
    var r = String("")
    for i in range(len(b)):  # cpu-route: control-stream text read once per call (a token's bytes)
        r += chr(_up(b[i]))
    return r^


def _strip(s: String) -> String:
    var b = _bytes(s)
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9):  # cpu-route: control-stream text (leading blanks)
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9):  # cpu-route: control-stream text (trailing blanks)
        hi -= 1
    return _text(b, lo, hi)


def _starts(s: String, prefix: String) -> Bool:
    var a = _bytes(s)
    var p = _bytes(prefix)
    if len(p) > len(a):
        return False
    for i in range(len(p)):  # cpu-route: control-stream text (a keyword's bytes)
        if a[i] != p[i]:
            return False
    return True


def _scale10(m: Float64, p: Int) -> Float64:
    """m * 10**p: one correctly rounded operation for |p| <= 22 (so a literal with at most 15 digits reads as the
    nearest double, as Python's float() reads it)."""
    var v = m
    var n = p if p >= 0 else -p
    while n > 0:  # cpu-route: control-stream text (a literal's exponent, in steps of 22)
        var step = n if n <= 22 else 22
        var t = Float64(1.0)
        for _ in range(step):  # cpu-route: control-stream text (exact powers of ten)
            t = t * Float64(10.0)
        if p > 0:
            v = v * t
        else:
            v = v / t
        n -= step
    return v


def _dot_word(b: List[Int], i: Int) -> Int:
    """The length of a Fortran dot operator (.EQ. .NE. .GT. .GE. .LT. .LE. .AND. .OR. .EQN. .NEN.) at b[i], else 0."""
    if i >= len(b) or b[i] != 46:
        return 0
    var j = i + 1
    while j < len(b) and _is_letter(b[j]):  # cpu-route: control-stream text (an operator's letters)
        j += 1
    if j >= len(b) or b[j] != 46 or j == i + 1:
        return 0
    var w = _upper(_text(b, i + 1, j))
    if (w == "EQ" or w == "NE" or w == "GT" or w == "GE" or w == "LT" or w == "LE" or w == "AND" or w == "OR"
            or w == "EQN" or w == "NEN"):
        return j + 1 - i
    return 0


def _scan_num(b: List[Int], start: Int, mut stop: Int, mut ok: Bool) -> Float64:
    """A Fortran literal at b[start]: digits [. digits] [(E|D) [+|-] digits] (or . digits)."""
    var i = start
    var mant = Float64(0.0)
    var digits = 0
    var frac = 0
    while i < len(b) and _is_digit(b[i]):  # cpu-route: control-stream text (a literal's digits)
        mant = identical_mul64(mant, Float64(10.0)) + Float64(b[i] - 48)
        digits += 1
        i += 1
    if i < len(b) and b[i] == 46 and _dot_word(b, i) == 0:
        i += 1
        while i < len(b) and _is_digit(b[i]):  # cpu-route: control-stream text (a literal's digits)
            mant = identical_mul64(mant, Float64(10.0)) + Float64(b[i] - 48)
            digits += 1
            frac += 1
            i += 1
    ok = digits > 0
    var e = 0
    if ok and i < len(b) and (_up(b[i]) == 69 or _up(b[i]) == 68):
        var j = i + 1
        var sign = 1
        if j < len(b) and (b[j] == 43 or b[j] == 45):
            if b[j] == 45:
                sign = -1
            j += 1
        var ed = 0
        var ev = 0
        while j < len(b) and _is_digit(b[j]):  # cpu-route: control-stream text (an exponent's digits)
            ev = ev * 10 + (b[j] - 48)
            ed += 1
            j += 1
        if ed > 0:
            e = sign * ev
            i = j
    stop = i
    return _scale10(mant, e - frac)


def _number(tok: String, mut v: Float64) -> Int:
    """A whole token as a number: 0 not a number, 1 finite, 2 +INF, 3 -INF."""
    var u = _upper(tok)
    if u == "INF" or u == "+INF":
        return 2
    if u == "-INF":
        return 3
    var b = _bytes(u)
    var i = 0
    var neg = False
    if i < len(b) and (b[i] == 43 or b[i] == 45):
        neg = b[i] == 45
        i += 1
    var stop = 0
    var ok = False
    var x = _scan_num(b, i, stop, ok)
    if not ok or stop != len(b):
        return 0
    v = -x if neg else x
    return 1


def _fmt(x: Float64) -> String:
    """A value as NM-TRAN reads it back."""
    if x != x:
        return String("NaN")
    return String(x)


def _fmt_value(x: Float64) -> String:
    """A condition's value as written in a label: an integer without its decimal point."""
    if x == x and x > Float64(-1.0e15) and x < Float64(1.0e15) and x == Float64(Int(x)):
        return String(Int(x))
    return _fmt(x)


def nm_dose_names(m: NmModel) -> List[String]:
    """The estimator's dose_parameters of a control stream, in the estimator's order (ALAG1, F1, R1, D1): the one
    list both of its forms are written from (nlme/nmtran_values.mojo, nlme/nmtran_entry.mojo); empty for none."""
    var dp = List[String]()
    if m.dose_alag:
        dp.append(String("ALAG1"))
    if m.dose_f:
        dp.append(String("F1"))
    if m.dose_r:
        dp.append(String("R1"))
    if m.dose_d:
        dp.append(String("D1"))
    return dp^


def _refuse(m: NmModel, line: Int, what: String) raises:
    var text = String("")
    if line >= 0 and line < len(m.lines):
        text = _strip(m.lines[line])
    raise Error("ValueError: NM-TRAN line " + String(line + 1) + ": " + what + " [" + text + "]")


# ------------------------------------------------------------------------------------------------ lines and records


def _record_kind(word: String) -> Int:
    """A record name (as written after `$`) -> REC_*; 0 for a record this reader does not take; -1 for a name that
    is no NM-TRAN record it knows."""
    var w = _upper(word)
    if w == "PK":
        return REC_PK
    if len(_bytes(w)) < 3:
        return -1
    if _starts(String("PROBLEM"), w):
        return REC_PROBLEM
    if _starts(String("INPUT"), w):
        return REC_INPUT
    if _starts(String("DATA"), w):
        return REC_DATA
    if _starts(String("SUBROUTINES"), w) or w == "SUBS":
        return REC_SUB
    if _starts(String("ERROR"), w):
        return REC_ERROR
    if _starts(String("THETA"), w):
        return REC_THETA
    if _starts(String("OMEGA"), w):
        return REC_OMEGA
    if _starts(String("SIGMA"), w):
        return REC_SIGMA
    if _starts(String("ESTIMATION"), w) or w == "ESTIMATE":
        return REC_EST
    if _starts(String("COVARIANCE"), w):
        return REC_COV
    if _starts(String("TABLE"), w):
        return REC_TABLE
    if _starts(String("SIZES"), w):
        return REC_SIZES
    if _starts(String("ABBREVIATED"), w):
        return REC_ABBR
    return 0


#: What a refused structural model can be written as instead.
comptime _SERVED_MODELS = " (served: the closed-form models ADVAN1, 2, 3, 4, 11 and 12 with $PK)"


def _record_refusal(word: String) -> String:
    var w = _upper(word)
    if w == "DES" or _starts(String("MODEL"), w) and len(_bytes(w)) >= 3:
        return String("$" + w + ": ODE and general linear models ($MODEL, $DES; ADVAN5 to ADVAN10, ADVAN13) are not "
                      "built in the estimator" + _SERVED_MODELS)
    if w == "PRED":
        return String("$PRED: a user-written prediction (no ADVAN) is not built in the estimator, whose derivatives are "
                      "those of its own models" + _SERVED_MODELS)
    if _starts(String("SIMULATION"), w) and len(_bytes(w)) >= 3:
        return String("$SIMULATION: simulate with NonlinearMixedEffects.simulate (n_replicates for NSUBPROBLEMS)")
    if _starts(String("PRIOR"), w) and len(_bytes(w)) >= 3:
        return String("$PRIOR: priors are not built in the estimator; a parameter known beforehand can be held (FIX) or "
                      "bounded ((lo, init, hi)) in $THETA")
    if w == "MIX":
        return String("$MIX: mixture models (subpopulations) are not built in the estimator; a subpopulation the data "
                      "name is a covariate: IF (COV.EQ.v) TV = TV*THETA(n)")
    return String("record $" + w + " is not supported by this reader")


def _split_lines(mut m: NmModel, text: String) raises:
    """Raw lines, each line's code (comment removed, ASCII) and comment; records by their `$` lines."""
    for line in text.splitlines():  # cpu-route: control-stream text read once per call (its lines)
        m.lines.append(String(line))
    var current = -1
    for li in range(len(m.lines)):  # cpu-route: control-stream text read once per call (its lines)
        var b = _bytes(m.lines[li])
        var semi = len(b)
        for i in range(len(b)):  # cpu-route: control-stream text (a line's bytes)
            if b[i] == 59:
                semi = i
                break
        var ascii_comment = True
        for i in range(semi, len(b)):  # cpu-route: control-stream text (a comment's bytes)
            if b[i] > 126:
                ascii_comment = False
        for i in range(semi):  # cpu-route: control-stream text (a line's bytes)
            if b[i] > 126:
                _refuse(m, li, "a character outside ASCII outside a comment")
        var code = _text(b, 0, semi)
        var comment = _strip(_text(b, semi + 1, len(b))) if (semi < len(b) and ascii_comment) else String("")
        # a record line: the first non-blank character is $
        var j = 0
        while j < semi and (b[j] == 32 or b[j] == 9):  # cpu-route: control-stream text (leading blanks)
            j += 1
        if j < semi and b[j] == 36:
            var k = j + 1
            while k < semi and (_is_letter(b[k]) or _is_digit(b[k]) or b[k] == 95):  # cpu-route: a record name
                k += 1
            var name = _text(b, j + 1, k)
            var kind = _record_kind(name)
            if kind < 0:
                _refuse(m, li, "'$" + _upper(name) + "' is not an NM-TRAN record")
            if kind == 0:
                _refuse(m, li, _record_refusal(name))
            if current >= 0:
                m.rec_last.append(li)
            m.rec_kind.append(kind)
            m.rec_first.append(li)
            current = len(m.rec_kind) - 1
            code = _text(b, k, semi)
        elif current < 0 and len(_bytes(_strip(code))) > 0:
            _refuse(m, li, "text before the first record")
        m.code.append(code^)
        m.comment.append(comment^)
    if current >= 0:
        m.rec_last.append(len(m.lines))


struct _RTok(Movable):
    """A record's tokens: words, '(' ')' '=' '==' (blanks and commas separate), with their line."""
    var raw: List[String]
    var up: List[String]
    var line: List[Int]

    def __init__(out self):
        self.raw = List[String]()
        self.up = List[String]()
        self.line = List[Int]()


def _rtokens(m: NmModel, r: Int) -> _RTok:
    var t = _RTok()
    for li in range(m.rec_first[r], m.rec_last[r]):  # cpu-route: control-stream text (a record's lines)
        var b = _bytes(m.code[li])
        var i = 0
        while i < len(b):  # cpu-route: control-stream text (a line's bytes)
            var c = b[i]
            if c == 32 or c == 9 or c == 44:
                i += 1
                continue
            if c == 40 or c == 41:
                t.raw.append(chr(c))
                t.up.append(chr(c))
                t.line.append(li)
                i += 1
                continue
            if c == 61:
                var w = String("=")
                if i + 1 < len(b) and b[i + 1] == 61:
                    w = String("==")
                    i += 1
                t.raw.append(w)
                t.up.append(w)
                t.line.append(li)
                i += 1
                continue
            if c == 39 or c == 34:
                var j = i + 1
                while j < len(b) and b[j] != c:  # cpu-route: control-stream text (a quoted token)
                    j += 1
                var q = _text(b, i + 1, j)
                t.raw.append(q)
                t.up.append(_upper(q))
                t.line.append(li)
                i = j + 1
                continue
            var j = i
            while j < len(b) and b[j] != 32 and b[j] != 9 and b[j] != 44 and b[j] != 40 and b[j] != 41 and b[j] != 61:
                j += 1  # cpu-route: control-stream text (a word)
            var w = _text(b, i, j)
            t.raw.append(w)
            t.up.append(_upper(w))
            t.line.append(li)
            i = j
    return t^


# ------------------------------------------------------------------------------------------------ expressions


struct _Ast(Movable):
    var kind: List[Int]
    var l: List[Int]
    var r: List[Int]
    var idx: List[Int]
    var val: List[Float64]
    var name: List[String]

    def __init__(out self):
        self.kind = List[Int]()
        self.l = List[Int]()
        self.r = List[Int]()
        self.idx = List[Int]()
        self.val = List[Float64]()
        self.name = List[String]()


def _node(mut a: _Ast, kind: Int, x: Int, y: Int, i: Int, v: Float64, s: String) -> Int:
    a.kind.append(kind)
    a.l.append(x)
    a.r.append(y)
    a.idx.append(i)
    a.val.append(v)
    a.name.append(s)
    return len(a.kind) - 1


struct _Ctok(Movable):
    var kind: List[Int]
    var s: List[String]
    var v: List[Float64]

    def __init__(out self):
        self.kind = List[Int]()
        self.s = List[String]()
        self.v = List[Float64]()


def _lex(m: NmModel, b: List[Int], lo: Int, hi: Int, line: Int) raises -> _Ctok:
    """Tokens of an expression (upper case, no blanks)."""
    var t = _Ctok()
    var i = lo
    while i < hi:  # cpu-route: control-stream text (an expression's bytes)
        var c = b[i]
        if _is_digit(c) or (c == 46 and i + 1 < hi and _is_digit(b[i + 1])):
            var stop = i
            var ok = False
            var v = _scan_num(b, i, stop, ok)
            if not ok or stop > hi:
                _refuse(m, line, "a number that does not read")
            t.kind.append(K_NUM)
            t.s.append(String(""))
            t.v.append(v)
            i = stop
            continue
        if _is_letter(c):
            var j = i
            while j < hi and (_is_letter(b[j]) or _is_digit(b[j]) or b[j] == 95):  # cpu-route: a name's bytes
                j += 1
            var w = _text(b, i, j)
            t.kind.append(K_CALL if (j < hi and b[j] == 40) else K_NAME)
            t.s.append(w)
            t.v.append(Float64(0.0))
            i = j
            continue
        if c == 42 and i + 1 < hi and b[i + 1] == 42:
            t.kind.append(K_OP)
            t.s.append(String("**"))
            t.v.append(Float64(0.0))
            i += 2
            continue
        if c == 43 or c == 45 or c == 42 or c == 47 or c == 40 or c == 41:
            t.kind.append(K_OP)
            t.s.append(chr(c))
            t.v.append(Float64(0.0))
            i += 1
            continue
        _refuse(m, line, "the character '" + chr(c) + "' is not part of a recognised expression")
    return t^


@always_inline
def _prec(op: Int) -> Int:
    if op == O_ADD or op == O_SUB:
        return 1
    if op == O_NEG:
        return 2
    if op == O_MUL or op == O_DIV:
        return 3
    if op == O_POW:
        return 4
    return 0


def _apply(m: NmModel, mut a: _Ast, mut vals: List[Int], op: Int, fname: String, line: Int) raises:
    if op == O_NEG:
        if len(vals) < 1:
            _refuse(m, line, "an expression that does not parse")
        var x = vals.pop()
        vals.append(_node(a, N_NEG, x, -1, 0, Float64(0.0), String("")))
        return
    if op == O_FUNC:
        if len(vals) < 1:
            _refuse(m, line, "an empty argument list")
        var x = vals.pop()
        if fname == "THETA" or fname == "ETA" or fname == "EPS" or fname == "ERR":
            if a.kind[x] != N_NUM or a.val[x] < Float64(1.0) or a.val[x] != Float64(Int(a.val[x])):
                _refuse(m, line, fname + "( ) needs a positive integer index")
            var kind = N_THETA if fname == "THETA" else (N_ETA if fname == "ETA" else N_EPS)
            vals.append(_node(a, kind, -1, -1, Int(a.val[x]), Float64(0.0), fname))
            return
        if fname == "EXP" or fname == "DEXP":
            vals.append(_node(a, N_EXP, x, -1, 0, Float64(0.0), String("")))
            return
        if fname == "LOG" or fname == "DLOG":
            vals.append(_node(a, N_LOG, x, -1, 0, Float64(0.0), String("")))
            return
        if fname == "SQRT" or fname == "DSQRT":
            vals.append(_node(a, N_SQRT, x, -1, 0, Float64(0.0), String("")))
            return
        _refuse(m, line, "the function " + fname + "( ) is not part of a recognised form")
    if len(vals) < 2:
        _refuse(m, line, "an expression that does not parse")
    var y = vals.pop()
    var x = vals.pop()
    var kind = N_ADD
    if op == O_SUB:
        kind = N_SUB
    elif op == O_MUL:
        kind = N_MUL
    elif op == O_DIV:
        kind = N_DIV
    elif op == O_POW:
        kind = N_POW
    vals.append(_node(a, kind, x, y, 0, Float64(0.0), String("")))


def _parse_expr(m: NmModel, mut a: _Ast, b: List[Int], lo: Int, hi: Int, line: Int) raises -> Int:
    """The node of b[lo:hi] (shunting-yard; Fortran precedence: ** right-associative over unary minus over * / over
    + -)."""
    var t = _lex(m, b, lo, hi, line)
    var vals = List[Int]()
    var ops = List[Int]()
    var fnames = List[String]()
    var want = True
    for i in range(len(t.kind)):  # cpu-route: control-stream text (an expression's tokens)
        var k = t.kind[i]
        if k == K_NUM:
            vals.append(_node(a, N_NUM, -1, -1, 0, t.v[i], String("")))
            want = False
            continue
        if k == K_NAME:
            var rp = -1
            for j in range(len(m.rp_name)):  # cpu-route: control-stream symbols ($ABBREVIATED REPLACE names)
                if m.rp_name[j] == t.s[i]:
                    rp = j
            if rp >= 0:
                vals.append(_node(a, m.rp_kind[rp], -1, -1, m.rp_idx[rp], Float64(0.0), t.s[i]))
            else:
                vals.append(_node(a, N_VAR, -1, -1, 0, Float64(0.0), t.s[i]))
            want = False
            continue
        if k == K_CALL:
            ops.append(O_FUNC)
            fnames.append(t.s[i])
            continue
        var s = t.s[i]
        if s == "(":
            ops.append(O_LPAREN)
            fnames.append(String(""))
            want = True
            continue
        if s == ")":
            var closed = False
            while len(ops) > 0:  # cpu-route: control-stream text (the operator stack)
                var op = ops.pop()
                var fname = fnames.pop()
                if op == O_LPAREN:
                    closed = True
                    break
                _apply(m, a, vals, op, fname, line)
            if not closed:
                _refuse(m, line, "a ')' without its '('")
            if len(ops) > 0 and ops[len(ops) - 1] == O_FUNC:
                var op = ops.pop()
                var fname = fnames.pop()
                _apply(m, a, vals, op, fname, line)
            want = False
            continue
        var op = O_ADD
        if s == "+":
            if want:
                continue
            op = O_ADD
        elif s == "-":
            if want:
                ops.append(O_NEG)
                fnames.append(String(""))
                continue
            op = O_SUB
        elif s == "*":
            op = O_MUL
        elif s == "/":
            op = O_DIV
        else:
            op = O_POW
        if want:
            _refuse(m, line, "an operator where a value is expected")
        var p = _prec(op)
        while len(ops) > 0:  # cpu-route: control-stream text (the operator stack)
            var top = ops[len(ops) - 1]
            if top == O_LPAREN or top == O_FUNC:
                break
            var tp = _prec(top)
            if (op == O_POW and tp > p) or (op != O_POW and tp >= p):
                _ = ops.pop()
                var fname = fnames.pop()
                _apply(m, a, vals, top, fname, line)
            else:
                break
        ops.append(op)
        fnames.append(String(""))
        want = True
    while len(ops) > 0:  # cpu-route: control-stream text (the operator stack)
        var op = ops.pop()
        var fname = fnames.pop()
        if op == O_LPAREN or op == O_FUNC:
            _refuse(m, line, "a '(' without its ')'")
        _apply(m, a, vals, op, fname, line)
    if len(vals) != 1:
        _refuse(m, line, "an expression that does not parse")
    return vals[0]


struct _Stmts(Movable):
    var kind: List[Int]
    var lhs: List[String]
    var rhs: List[Int]
    var cond_col: List[String]       # "" without a condition
    var cond_val: List[Float64]
    var cond_op: List[String]        # EQ NE GT GE LT LE
    var line: List[Int]

    def __init__(out self):
        self.kind = List[Int]()
        self.lhs = List[String]()
        self.rhs = List[Int]()
        self.cond_col = List[String]()
        self.cond_val = List[Float64]()
        self.cond_op = List[String]()
        self.line = List[Int]()


def _add_stmt(mut st: _Stmts, kind: Int, lhs: String, rhs: Int, col: String, v: Float64, op: String, line: Int):
    st.kind.append(kind)
    st.lhs.append(lhs)
    st.rhs.append(rhs)
    st.cond_col.append(col)
    st.cond_val.append(v)
    st.cond_op.append(op)
    st.line.append(line)


def _condition(m: NmModel, b: List[Int], lo: Int, hi: Int, line: Int, mut col: String, mut op: String) raises -> Float64:
    """COL.OP.value (.EQ. .NE. .GT. .GE. .LT. .LE., or == /= > >= < <=), the only conditions a covariate switch, a
    derived variable or a W guard takes: the column, the operator word, the value."""
    var i = lo
    if i >= hi or not _is_letter(b[i]):
        _refuse(m, line, "a condition other than COLUMN.OP.value")
    while i < hi and (_is_letter(b[i]) or _is_digit(b[i]) or b[i] == 95):  # cpu-route: a name's bytes
        i += 1
    col = _text(b, lo, i)
    var n = _dot_word(b, i)
    if n > 0:
        var w = _text(b, i + 1, i + n - 1)
        if w == "EQN":
            w = String("EQ")
        if w == "NEN":
            w = String("NE")
        if w == "AND" or w == "OR":
            _refuse(m, line, "a condition joined by ." + w + ". (one COLUMN.OP.value per IF)")
        op = w
        i += n
    elif i + 1 < hi and b[i] == 61 and b[i + 1] == 61:
        op = String("EQ")
        i += 2
    elif i + 1 < hi and b[i] == 47 and b[i + 1] == 61:
        op = String("NE")
        i += 2
    elif i + 1 < hi and b[i] == 62 and b[i + 1] == 61:
        op = String("GE")
        i += 2
    elif i + 1 < hi and b[i] == 60 and b[i + 1] == 61:
        op = String("LE")
        i += 2
    elif i < hi and b[i] == 62:
        op = String("GT")
        i += 1
    elif i < hi and b[i] == 60:
        op = String("LT")
        i += 1
    else:
        _refuse(m, line, "a condition other than COLUMN.OP.value")
    var neg = False
    if i < hi and (b[i] == 45 or b[i] == 43):
        neg = b[i] == 45
        i += 1
    var stop = i
    var ok = False
    var v = _scan_num(b, i, stop, ok)
    if not ok or stop != hi:
        _refuse(m, line, "a condition other than COLUMN.EQ.value")
    return -v if neg else v


def _code_stmts(m: NmModel, r: Int, mut a: _Ast) raises -> _Stmts:
    """The statements of an abbreviated-code record: blanks removed, upper case, `&` continuations joined."""
    var st = _Stmts()
    var pending = List[Int]()
    var pending_line = -1
    for li in range(m.rec_first[r], m.rec_last[r]):  # cpu-route: control-stream text (a record's lines)
        var raw = _bytes(m.code[li])
        var b = List[Int]()
        for i in range(len(raw)):  # cpu-route: control-stream text (a line's bytes)
            if raw[i] != 32 and raw[i] != 9:
                b.append(_up(raw[i]))
        if len(b) == 0 and len(pending) == 0:
            continue
        if pending_line < 0:
            pending_line = li
        var cont = len(b) > 0 and b[len(b) - 1] == 38
        for i in range(len(b) - 1 if cont else len(b)):  # cpu-route: control-stream text (a line's bytes)
            pending.append(b[i])
        if cont:
            continue
        _one_stmt(m, a, pending, pending_line, st)
        pending = List[Int]()
        pending_line = -1
    if len(pending) > 0:
        _refuse(m, pending_line, "a continuation '&' with no line after it")
    return st^


def _one_stmt(m: NmModel, mut a: _Ast, b: List[Int], line: Int, mut st: _Stmts) raises:
    var n = len(b)
    var w = _text(b, 0, n)
    if w == "ELSE":
        _add_stmt(st, S_ELSE, String(""), -1, String(""), Float64(0.0), String(""), line)
        return
    if w == "ENDIF":
        _add_stmt(st, S_ENDIF, String(""), -1, String(""), Float64(0.0), String(""), line)
        return
    if _starts(w, String("ELSEIF")):
        _refuse(m, line, "ELSE IF chains are not a recognised covariate switch")
    var col = String("")
    var cop = String("")
    var cv = Float64(0.0)
    var lo = 0
    if _starts(w, String("IF(")):
        var depth = 0
        var close = -1
        for i in range(2, n):  # cpu-route: control-stream text (a condition's bytes)
            if b[i] == 40:
                depth += 1
            elif b[i] == 41:
                depth -= 1
                if depth == 0:
                    close = i
                    break
        if close < 0:
            _refuse(m, line, "an IF without its closing ')'")
        cv = _condition(m, b, 3, close, line, col, cop)
        if _text(b, close + 1, n) == "THEN":
            _add_stmt(st, S_IFTHEN, String(""), -1, col, cv, cop, line)
            return
        lo = close + 1
    # NAME = expression
    var eq = -1
    for i in range(lo, n):  # cpu-route: control-stream text (a statement's bytes)
        if b[i] == 61:
            eq = i
            break
    if eq < 0:
        _refuse(m, line, "a statement that is not an assignment, IF, ELSE or ENDIF")
    if eq == lo or not _is_letter(b[lo]):
        _refuse(m, line, "an assignment to something that is not a name")
    for i in range(lo, eq):  # cpu-route: control-stream text (a name's bytes)
        if not (_is_letter(b[i]) or _is_digit(b[i]) or b[i] == 95):
            _refuse(m, line, "an assignment to something that is not a name")
    var lhs = _text(b, lo, eq)
    var rhs = _parse_expr(m, a, b, eq + 1, n, line)
    _add_stmt(st, S_ASSIGN, lhs, rhs, col, cv, cop, line)


# ------------------------------------------------------------------------------------------------ $PK / $ERROR symbols


struct _Pk(Movable):
    var name: List[String]
    var kind: List[Int]
    var tv: List[Int]
    var theta: List[Int]
    var scale: List[Int]
    var eta: List[Int]
    var etakind: List[Int]
    var used: List[Bool]
    var line: List[Int]
    var num: List[Int]
    var den: List[Int]
    var wadd: List[Int]
    var wprop: List[Int]
    var wsum: List[Bool]             # lane pmx-gaps-2: W = THETA(a) + THETA(b)*F (the sds add: 'combined1')
    var expr: List[Int]              # SY_DERIVED: the expression's node (-1: set under an IF, no one expression)
    var fixv: List[Float64]          # SY_TV without a THETA (`theta` 0): the number that is the typical value
    var e_sym: List[Int]
    var e_kind: List[Int]
    var e_theta: List[Int]
    var e_col: List[String]
    var e_ref: List[Float64]
    var e_has_eq: List[Bool]
    var e_eq: List[Float64]
    var e_op: List[String]
    var s_index: Int
    var s_var: String
    var s_line: Int
    var y_kind: Int                  # 0 none; 1 EPS forms; 2 W form
    var y_add: Int                   # EPS numbers (0 none)
    var y_prop: Int
    var y_w: Int                     # the W symbol
    var y_weps: Int
    var y_line: Int
    var y_log: Bool                  # Y is LOG(F) + EPS: DV holds logarithms
    var ipred: String
    var iwres: String

    def __init__(out self):
        self.name = List[String]()
        self.kind = List[Int]()
        self.tv = List[Int]()
        self.theta = List[Int]()
        self.scale = List[Int]()
        self.eta = List[Int]()
        self.etakind = List[Int]()
        self.used = List[Bool]()
        self.line = List[Int]()
        self.num = List[Int]()
        self.den = List[Int]()
        self.wadd = List[Int]()
        self.wprop = List[Int]()
        self.wsum = List[Bool]()
        self.expr = List[Int]()
        self.fixv = List[Float64]()
        self.e_sym = List[Int]()
        self.e_kind = List[Int]()
        self.e_theta = List[Int]()
        self.e_col = List[String]()
        self.e_ref = List[Float64]()
        self.e_has_eq = List[Bool]()
        self.e_eq = List[Float64]()
        self.e_op = List[String]()
        self.s_index = 0
        self.s_var = String("")
        self.s_line = -1
        self.y_kind = 0
        self.y_add = 0
        self.y_prop = 0
        self.y_w = -1
        self.y_weps = 0
        self.y_line = -1
        self.y_log = False
        self.ipred = String("")
        self.iwres = String("")


def _sym(mut pk: _Pk, name: String, kind: Int, line: Int) -> Int:
    pk.name.append(name)
    pk.kind.append(kind)
    pk.tv.append(-1)
    pk.theta.append(0)
    pk.scale.append(0)
    pk.eta.append(0)
    pk.etakind.append(ETA_KIND_EXP)
    pk.used.append(False)
    pk.line.append(line)
    pk.num.append(-1)
    pk.den.append(-1)
    pk.wadd.append(0)
    pk.wprop.append(0)
    pk.wsum.append(False)
    pk.expr.append(-1)
    pk.fixv.append(Float64(0.0))
    return len(pk.name) - 1


def _lookup(pk: _Pk, name: String) -> Int:
    if name == "":
        return -1
    for i in range(len(pk.name)):  # cpu-route: control-stream symbols (a model's names)
        if pk.name[i] == name:
            return i
    return -1


def _effect(mut pk: _Pk, tv: Int, kind: Int, theta: Int, col: String, refv: Float64, has_eq: Bool, eqv: Float64,
            op: String):
    pk.e_sym.append(tv)
    pk.e_kind.append(kind)
    pk.e_theta.append(theta)
    pk.e_col.append(col)
    pk.e_ref.append(refv)
    pk.e_has_eq.append(has_eq)
    pk.e_eq.append(eqv)
    pk.e_op.append(op)


def _deref(pk: _Pk, s: Int) -> Int:
    """The parameter or typical value a chain of NAME = NAME aliases names."""
    var x = s
    var steps = 0
    while x >= 0 and pk.kind[x] == SY_REF and steps < len(pk.name):  # cpu-route: control-stream symbols (an alias chain)
        x = pk.tv[x]
        steps += 1
    return x


def _derived_expr(m: NmModel, pk: _Pk, a: _Ast, r: Int) -> Bool:
    """An expression of numbers, $INPUT columns and derived variables only (no THETA, ETA, EPS, no model symbol)."""
    var stack = List[Int]()
    stack.append(r)
    while len(stack) > 0:  # cpu-route: control-stream expression (its nodes)
        var x = stack.pop()
        var k = a.kind[x]
        if k == N_THETA or k == N_ETA or k == N_EPS:
            return False
        if k == N_VAR:
            if a.name[x] == "F":
                return False
            var s = _lookup(pk, a.name[x])
            if s >= 0:
                if pk.kind[s] != SY_DERIVED:
                    return False
            elif not _is_input(m, a.name[x]):
                return False
        if a.l[x] >= 0:
            stack.append(a.l[x])
        if a.r[x] >= 0:
            stack.append(a.r[x])
    return True


def _is_input(m: NmModel, name: String) -> Bool:
    for i in range(len(m.in_name)):  # cpu-route: control-stream symbols ($INPUT's columns)
        if not m.in_drop[i] and (m.in_name[i] == name or m.in_alias[i] == name):
            return True
    return False


def _input_label(m: NmModel, name: String) -> String:
    """The column's name as the spec gives it (its reserved label when it has one)."""
    for i in range(len(m.in_name)):  # cpu-route: control-stream symbols ($INPUT's columns)
        if not m.in_drop[i] and (m.in_name[i] == name or m.in_alias[i] == name):
            return m.in_name[i]
    return name


def _is_reserved(name: String) -> Bool:
    return (name == "ID" or name == "TIME" or name == "DV" or name == "AMT" or name == "RATE" or name == "EVID"
            or name == "MDV" or name == "CMT" or name == "SS" or name == "II" or name == "ADDL")


def _cov_arg(m: NmModel, a: _Ast, n: Int, mut col: String, mut refv: Float64) -> Bool:
    """COV or (COV - ref) with COV an input column."""
    if a.kind[n] == N_VAR and _is_input(m, a.name[n]):
        col = a.name[n]
        refv = Float64(0.0)
        return True
    if a.kind[n] == N_SUB and a.kind[a.l[n]] == N_VAR and a.kind[a.r[n]] == N_NUM and _is_input(m, a.name[a.l[n]]):
        col = a.name[a.l[n]]
        refv = a.val[a.r[n]]
        return True
    return False


def _num_node(a: _Ast, n: Int, mut v: Float64) -> Bool:
    """A number, or a number with a minus sign before it."""
    if a.kind[n] == N_NUM:
        v = a.val[n]
        return True
    if a.kind[n] == N_NEG and a.kind[a.l[n]] == N_NUM:
        v = -a.val[a.l[n]]
        return True
    return False


def _num_cov_arg(m: NmModel, a: _Ast, n: Int, mut v: Float64, mut col: String, mut refv: Float64) -> Bool:
    """v*(COV-ref) with v a number: v*COV, COV*v, COV/w (v = 1/w), COV alone (v = 1), each with a minus sign or
    without, COV being an input column or (column - ref)."""
    var sign = Float64(1.0)
    var x = n
    if a.kind[x] == N_NEG:
        sign = Float64(-1.0)
        x = a.l[x]
    if _cov_arg(m, a, x, col, refv):
        v = sign
        return True
    if a.kind[x] != N_MUL and a.kind[x] != N_DIV:
        return False
    var c = Float64(0.0)
    if _num_node(a, a.r[x], c) and _cov_arg(m, a, a.l[x], col, refv):
        if a.kind[x] == N_MUL:
            v = identical_mul64(sign, c)
            return True
        if c == Float64(0.0):
            return False
        v = sign / c
        return True
    if a.kind[x] == N_MUL and _num_node(a, a.l[x], c) and _cov_arg(m, a, a.r[x], col, refv):
        v = identical_mul64(sign, c)
        return True
    return False


@fieldwise_init
struct _Fac(Copyable, Movable):
    var kind: Int
    var theta: Int
    var eta: Int
    var name: String
    var refv: Float64
    var expo: Float64                # F_FIXEDCOV's exponent, F_FIXEDEXP's and F_FIXEDLIN's coefficient (a number)


def _factor(m: NmModel, a: _Ast, n: Int) -> _Fac:
    var f = _Fac(F_NONE, 0, 0, String(""), Float64(0.0), Float64(0.0))
    var k = a.kind[n]
    if k == N_THETA:
        f.kind = F_THETA
        f.theta = a.idx[n]
        return f^
    if k == N_VAR:
        f.kind = F_VAR
        f.name = a.name[n]
        return f^
    if (k == N_DIV and a.kind[a.l[n]] == N_VAR and a.kind[a.r[n]] == N_NUM and _is_input(m, a.name[a.l[n]])
            and a.val[a.r[n]] > Float64(0.0)):
        # lane pmx-gaps-2: (COV/ref) alone is the power effect with the exponent fixed at 1
        return _Fac(F_FIXEDCOV, 0, 0, a.name[a.l[n]], a.val[a.r[n]], Float64(1.0))
    var col = String("")
    var rv = Float64(0.0)
    var num = Float64(0.0)
    if k == N_EXP:
        var x = a.l[n]
        if a.kind[x] == N_ETA:
            f.kind = F_ETAEXP
            f.eta = a.idx[x]
            return f^
        if a.kind[x] == N_MUL:
            var p = a.l[x]
            var q = a.r[x]
            if a.kind[p] == N_THETA and _cov_arg(m, a, q, col, rv):
                return _Fac(F_EXPCOV, a.idx[p], 0, col, rv, Float64(0.0))
            if a.kind[q] == N_THETA and _cov_arg(m, a, p, col, rv):
                return _Fac(F_EXPCOV, a.idx[q], 0, col, rv, Float64(0.0))
        if _num_cov_arg(m, a, x, num, col, rv):
            return _Fac(F_FIXEDEXP, 0, 0, col, rv, num)
        return f^
    if k == N_POW:
        var bs = a.l[n]
        var ex = a.r[n]
        var is_base = False
        if a.kind[bs] == N_VAR and _is_input(m, a.name[bs]):
            col = a.name[bs]
            rv = Float64(1.0)
            is_base = True
        elif (a.kind[bs] == N_DIV and a.kind[a.l[bs]] == N_VAR and a.kind[a.r[bs]] == N_NUM
              and _is_input(m, a.name[a.l[bs]])):
            col = a.name[a.l[bs]]
            rv = a.val[a.r[bs]]
            is_base = True
        if is_base and a.kind[ex] == N_THETA:
            return _Fac(F_POWER, a.idx[ex], 0, col, rv, Float64(0.0))
        if is_base and _num_node(a, ex, num):
            return _Fac(F_FIXEDCOV, 0, 0, col, rv, num)
        if a.kind[bs] == N_THETA and a.kind[ex] == N_VAR and _is_input(m, a.name[ex]):
            return _Fac(F_THETAPOW, a.idx[bs], 0, a.name[ex], Float64(0.0), Float64(0.0))
        if a.kind[bs] == N_NUM and a.val[bs] > Float64(0.0) and a.kind[ex] == N_VAR and _is_input(m, a.name[ex]):
            # v**COV = EXP(log(v)*COV)
            return _Fac(F_FIXEDEXP, 0, 0, a.name[ex], Float64(0.0), identical_log64(a.val[bs]))
        return f^
    if k == N_SUB:
        # 1 - v*(COV-ref)
        if a.kind[a.l[n]] == N_NUM and a.val[a.l[n]] == Float64(1.0) and _num_cov_arg(m, a, a.r[n], num, col, rv):
            return _Fac(F_FIXEDLIN, 0, 0, col, rv, -num)
        return f^
    if k == N_ADD:
        var p = a.l[n]
        var q = a.r[n]
        var x = -1
        if a.kind[p] == N_NUM and a.val[p] == Float64(1.0):
            x = q
        elif a.kind[q] == N_NUM and a.val[q] == Float64(1.0):
            x = p
        if x < 0:
            return f^
        if a.kind[x] == N_ETA:
            f.kind = F_ETAPROP
            f.eta = a.idx[x]
            return f^
        if a.kind[x] == N_MUL:
            var u = a.l[x]
            var v = a.r[x]
            if a.kind[u] == N_THETA and _cov_arg(m, a, v, col, rv):
                return _Fac(F_LINEAR, a.idx[u], 0, col, rv, Float64(0.0))
            if a.kind[v] == N_THETA and _cov_arg(m, a, u, col, rv):
                return _Fac(F_LINEAR, a.idx[v], 0, col, rv, Float64(0.0))
        if _num_cov_arg(m, a, x, num, col, rv):
            return _Fac(F_FIXEDLIN, 0, 0, col, rv, num)
        return f^
    return f^


def _flatten(a: _Ast, n: Int, kind: Int) -> List[Int]:
    """The operands of a chain of `kind` nodes (N_MUL or N_ADD), left to right (an explicit stack, no recursion)."""
    var items = List[Int]()
    var stack = List[Int]()
    stack.append(n)
    while len(stack) > 0:  # cpu-route: control-stream expression (a product's or sum's nodes)
        var x = stack.pop()
        if a.kind[x] == kind:
            stack.append(a.r[x])
            stack.append(a.l[x])
        else:
            items.append(x)
    return items^


def _product(m: NmModel, mut pk: _Pk, a: _Ast, n: Int, lhs: String, line: Int, mut tv: Int, mut eta: Int,
             mut ek: Int) raises:
    """A typical value times covariate factors, at most one random-effect factor: the TV symbol (an existing one, or
    a new anonymous one carrying the THETA, or the number where the product has no THETA), the ETA number and form (0
    without). A factor named by a variable of the data items ($PK's SIZE = (WT/70)**0.75) is that variable's own
    expression, its factors read here."""
    var items = _flatten(a, n, N_MUL)
    # the product's plain numbers: num / den
    var num = Float64(1.0)
    var den = Float64(1.0)
    var base_theta = 0
    var base_sym = -1
    var facs = List[_Fac]()
    eta = 0
    ek = ETA_KIND_EXP
    var at = 0
    while at < len(items):  # cpu-route: control-stream expression (a product's factors)
        var item = items[at]
        at += 1
        if a.kind[item] == N_NUM:
            num = identical_mul64(num, a.val[item])
            continue
        var f = _factor(m, a, item)
        if f.kind == F_NONE and a.kind[item] == N_DIV and a.kind[a.r[item]] == N_NUM:
            # THETA(1)*WT/70: the quotient of a product by a number
            den = identical_mul64(den, a.val[a.r[item]])
            var over = _flatten(a, a.l[item], N_MUL)
            for x in range(len(over)):  # cpu-route: control-stream expression (the quotient's factors)
                items.append(over[x])
            continue
        if f.kind == F_NONE:
            _refuse(m, line, "a factor of " + lhs + " that is not a recognised form (THETA, a covariate effect, "
                    "EXP(ETA), (1+ETA) or a typical value)")
        # lane pmx-gaps-2: a covariate factor with a fixed exponent ((WT/70)**0.75, WT/70) is a power effect whose
        # exponent the estimator holds fixed (covariate_fixed); it falls through to the covariate factors below
        if f.kind == F_THETA:
            if base_theta != 0 or base_sym >= 0:
                _refuse(m, line, lhs + " has two typical values (each parameter takes one THETA)")
            base_theta = f.theta
        elif f.kind == F_VAR:
            var s = _lookup(pk, f.name)
            if s >= 0 and pk.kind[s] == SY_REF:
                pk.used[s] = True
                s = _deref(pk, s)
            if s >= 0 and pk.kind[s] == SY_DERIVED:
                if pk.expr[s] < 0:
                    _refuse(m, line, f.name + " is set under an IF; " + lhs + " cannot be built on it (write the "
                            "switch on the typical value: IF (COV.OP.v) TV = TV*THETA(n))")
                pk.used[s] = True
                var own = _flatten(a, pk.expr[s], N_MUL)
                for x in range(len(own)):  # cpu-route: control-stream expression (the variable's factors)
                    items.append(own[x])
                continue
            if s < 0:
                if _is_input(m, f.name):
                    # lane pmx-gaps-2: THETA(1)*WGT, the covariate's power effect with the exponent fixed at 1
                    facs.append(_Fac(F_FIXEDCOV, 0, 0, f.name, Float64(1.0), Float64(1.0)))
                    continue
                _refuse(m, line, f.name + " is not defined before " + lhs)
            if pk.kind[s] != SY_TV:
                _refuse(m, line, f.name + " is not a typical value (it carries a random effect or is not a "
                        "parameter); " + lhs + " cannot be built on it")
            if pk.used[s]:
                _refuse(m, line, "the typical value " + f.name + " is used by two parameters (each parameter takes "
                        "its own THETA)")
            if base_theta != 0 or base_sym >= 0:
                _refuse(m, line, lhs + " has two typical values (each parameter takes one THETA)")
            base_sym = s
        elif f.kind == F_ETAEXP or f.kind == F_ETAPROP:
            if eta != 0:
                _refuse(m, line, lhs + " carries two random effects")
            eta = f.eta
            ek = ETA_KIND_EXP if f.kind == F_ETAEXP else ETA_KIND_PROP
        else:
            facs.append(f.copy())
    var is_number = base_theta == 0 and base_sym < 0
    if num != den and not is_number:
        # a number beside the typical value belongs to a covariate's plain factor (WT/70 is WT with the reference 70)
        var home = -1
        for i in range(len(facs)):  # cpu-route: control-stream expression (a product's covariate factors)
            if facs[i].kind == F_FIXEDCOV and facs[i].expo == Float64(1.0):
                home = i
        if home < 0 or not (num > Float64(0.0)) or not (den > Float64(0.0)):
            _refuse(m, line, "a number that multiplies the typical value of " + lhs + ": write it into the THETA's "
                    "initial value and bounds (the estimator's typical value is the THETA itself)")
        facs[home].refv = identical_mul64(facs[home].refv, den) / num
    if is_number and (not (num > Float64(0.0)) or not (den > Float64(0.0))):
        _refuse(m, line, "the typical value of " + lhs + " is not a positive number")
    if base_sym >= 0:
        for x in range(len(pk.name)):  # cpu-route: control-stream symbols (aliases of the typical value)
            if pk.kind[x] == SY_REF and _deref(pk, x) == base_sym:
                _refuse(m, line, pk.name[base_sym] + " is used by " + pk.name[x] + " and by " + lhs + " (each "
                        "parameter takes its own THETA)")
        tv = base_sym
        pk.used[base_sym] = True
    else:
        tv = _sym(pk, String(""), SY_TV, line)
        pk.theta[tv] = base_theta
        # no THETA: the typical value is a number the estimator holds fixed (theta_fixed)
        pk.fixv[tv] = num / den
    for i in range(len(facs)):  # cpu-route: control-stream expression (a product's covariate factors)
        var kind = E_POWER
        if facs[i].kind == F_EXPCOV:
            kind = E_EXP
        elif facs[i].kind == F_LINEAR:
            kind = E_LINEAR
        elif facs[i].kind == F_THETAPOW:
            kind = E_THETAPOW
        elif facs[i].kind == F_FIXEDCOV:
            kind = E_FIXEDPOW
        elif facs[i].kind == F_FIXEDEXP:
            kind = E_FIXEDEXP
        elif facs[i].kind == F_FIXEDLIN:
            kind = E_FIXEDLIN
        # an E_FIXED* effect carries its number in the effect's eq word (it has no THETA and no condition)
        _effect(pk, tv, kind, facs[i].theta, facs[i].name, facs[i].refv, False, facs[i].expo, String(""))


def _pk_assign(mut m: NmModel, mut pk: _Pk, a: _Ast, lhs: String, r: Int, line: Int) raises:
    var lb = _bytes(lhs)
    if _lookup(pk, lhs) >= 0:
        _refuse(m, line, lhs + " is assigned twice (outside a recognised IF switch)")
    # scale, bioavailability, lag, modelled rate / duration
    if len(lb) == 2 and lb[0] == 83 and _is_digit(lb[1]):
        if a.kind[r] != N_VAR:
            _refuse(m, line, "a scale " + lhs + " other than the central volume: the observations are the central "
                    "compartment's concentration (amount / volume)")
        if pk.s_index != 0:
            _refuse(m, line, "a second scale statement")
        pk.s_index = lb[1] - 48
        pk.s_var = a.name[r]
        pk.s_line = line
        return
    if len(lb) == 2 and lb[0] == 70 and _is_digit(lb[1]):
        if a.kind[r] == N_NUM and a.val[r] == Float64(1.0):
            m.notes.append(lhs + " = 1 is the catalogue's bioavailability (line " + String(line + 1) + ")")
            return
        # lane pmx-gaps-2: F1 as a parameter (dose_parameters, resolved as a role in `_resolve`)
        if lb[1] != 49:
            _refuse(m, line, "bioavailability " + lhs + " other than 1 is not built in the estimator (only F1, of "
                    "doses into compartment 1, as an estimated parameter)")
    if _starts(lhs, String("ALAG")) and len(lb) == 5 and _is_digit(lb[4]):
        if a.kind[r] == N_NUM and a.val[r] == Float64(0.0):
            m.notes.append(lhs + " = 0 is the catalogue's lag time (line " + String(line + 1) + ")")
            return
        # lane pmx-gaps-2: ALAG1 as a parameter (dose_parameters)
        if lb[4] != 49:
            _refuse(m, line, "a lag time " + lhs + " is not built in the estimator (only ALAG1, of doses into "
                    "compartment 1, as an estimated parameter)")
    if len(lb) == 2 and (lb[0] == 82 or lb[0] == 68) and _is_digit(lb[1]):
        # lane w802: R1 and D1 as parameters (dose_parameters, resolved as roles in `_resolve`): NONMEM's modelled
        # rate and duration of the RATE -1 and RATE -2 records into compartment 1
        if lb[1] != 49:
            _refuse(m, line, "a modelled infusion rate or duration " + lhs + " is not built in the estimator (only "
                    "R1 and D1, of infusions into compartment 1, as estimated parameters)")
    # NAME = another parameter or typical value (V = VC)
    if a.kind[r] == N_VAR:
        var t = _deref(pk, _lookup(pk, a.name[r]))
        if t >= 0 and (pk.kind[t] == SY_TV or pk.kind[t] == SY_PARAM) and not pk.used[t]:
            var s = _sym(pk, lhs, SY_REF, line)
            pk.tv[s] = _lookup(pk, a.name[r])
            return
    # a variable of the data items only (TAD = TIME - BTIME, KA = 1.5, SIZE = (WT/70)**0.75): kept as a derived
    # variable with its expression; part of the model where a parameter's product or a role names it (`_product`,
    # `_role_symbol`), noted in `_resolve` where none does
    if _derived_expr(m, pk, a, r) and not _starts(lhs, String("MU_")):
        var s = _sym(pk, lhs, SY_DERIVED, line)
        pk.expr[s] = r
        return
    # MU referencing
    if _starts(lhs, String("MU_")):
        var s = _sym(pk, lhs, SY_MU, line)
        if a.kind[r] == N_THETA:
            var tv = _sym(pk, String(""), SY_TV, line)
            pk.theta[tv] = a.idx[r]
            pk.scale[tv] = 1
            pk.used[tv] = True
            pk.tv[s] = tv
            return
        if a.kind[r] == N_LOG:
            var x = a.l[r]
            if a.kind[x] == N_THETA:
                var tv = _sym(pk, String(""), SY_TV, line)
                pk.theta[tv] = a.idx[x]
                pk.used[tv] = True
                pk.tv[s] = tv
                return
            if a.kind[x] == N_VAR:
                var t = _lookup(pk, a.name[x])
                if t >= 0 and pk.kind[t] == SY_TV and not pk.used[t]:
                    pk.used[t] = True
                    pk.tv[s] = t
                    return
        _refuse(m, line, lhs + " is not MU = THETA, LOG(THETA) or LOG(a typical value)")
    # a ratio of two parameters (TRANS1 micro constants)
    if a.kind[r] == N_DIV and a.kind[a.l[r]] == N_VAR and a.kind[a.r[r]] == N_VAR:
        var u = _lookup(pk, a.name[a.l[r]])
        var v = _lookup(pk, a.name[a.r[r]])
        if u >= 0 and pk.kind[u] == SY_REF:
            pk.used[u] = True
            u = _deref(pk, u)
        if v >= 0 and pk.kind[v] == SY_REF:
            pk.used[v] = True
            v = _deref(pk, v)
        # a side written with numbers and data items only (V = 20) is a parameter held fixed (`_role_symbol`)
        if u >= 0 and v >= 0 and pk.kind[u] == SY_DERIVED:
            u = _role_symbol(m, pk, a, a.name[a.l[r]])
        if u >= 0 and v >= 0 and pk.kind[v] == SY_DERIVED:
            v = _role_symbol(m, pk, a, a.name[a.r[r]])
        if u >= 0 and v >= 0:
            var s = _sym(pk, lhs, SY_RATIO, line)
            pk.num[s] = u
            pk.den[s] = v
            return
        _refuse(m, line, lhs + " is a ratio of names that are not parameters defined before it")
    # P = EXP(MU_n [+ ETA(j)])
    if a.kind[r] == N_EXP:
        var x = a.l[r]
        var mu = -1
        var eta = 0
        if a.kind[x] == N_VAR:
            mu = _lookup(pk, a.name[x])
        elif a.kind[x] == N_ADD:
            var p = a.l[x]
            var q = a.r[x]
            if a.kind[p] == N_VAR and a.kind[q] == N_ETA:
                mu = _lookup(pk, a.name[p])
                eta = a.idx[q]
            elif a.kind[q] == N_VAR and a.kind[p] == N_ETA:
                mu = _lookup(pk, a.name[q])
                eta = a.idx[p]
        if mu >= 0 and pk.kind[mu] == SY_MU:
            if pk.used[mu]:
                _refuse(m, line, pk.name[mu] + " is used by two parameters")
            pk.used[mu] = True
            var s = _sym(pk, lhs, SY_PARAM, line)
            pk.tv[s] = pk.tv[mu]
            pk.eta[s] = eta
            pk.etakind[s] = ETA_KIND_EXP
            return
    # P = TV + ETA(j)
    var tv = -1
    var eta = 0
    var ek = ETA_KIND_EXP
    if a.kind[r] == N_ADD and (a.kind[a.r[r]] == N_ETA or a.kind[a.l[r]] == N_ETA) and not (
            a.kind[a.l[r]] == N_NUM or a.kind[a.r[r]] == N_NUM):
        var e_node = a.r[r] if a.kind[a.r[r]] == N_ETA else a.l[r]
        var x = a.l[r] if a.kind[a.r[r]] == N_ETA else a.r[r]
        var e2 = 0
        var k2 = ETA_KIND_EXP
        _product(m, pk, a, x, lhs, line, tv, e2, k2)
        if e2 != 0:
            _refuse(m, line, lhs + " carries two random effects")
        eta = a.idx[e_node]
        ek = ETA_KIND_ADD
    else:
        _product(m, pk, a, r, lhs, line, tv, eta, ek)
    if eta == 0 and pk.name[tv] == "" :
        # a typical value of its own name (TVCL = THETA(1) * ...), or a parameter without a random effect
        pk.name[tv] = lhs
        pk.line[tv] = line
        return
    # an anonymous typical value (V = THETA(2)*EXP(ETA(2))) belongs to this parameter alone: it is used by it, as a
    # named one is in `_product` (pk.used[base_sym]) and a MU's is above; without this the unused-symbol check of
    # `_resolve` refused every parameter written with its THETA inline
    if pk.name[tv] == "":
        pk.used[tv] = True
    var s = _sym(pk, lhs, SY_PARAM, line)
    pk.tv[s] = tv
    pk.eta[s] = eta
    pk.etakind[s] = ek


def _pk_switch(mut m: NmModel, mut pk: _Pk, a: _Ast, st: _Stmts, i: Int) raises:
    """IF (COV.OP.v) TV = TV*THETA(n): an exponential effect of the indicator (COV OP v) on TV; IF (COV.OP.v)
    TV = TV*(1+THETA(n)): a linear effect of it. A conditional assignment of data items only (IF (AMT.GT.0)
    BTIME = TIME) is a derived variable."""
    var lhs = st.lhs[i]
    var r = st.rhs[i]
    var line = st.line[i]
    var s = _lookup(pk, lhs)
    if (s < 0 or pk.kind[s] == SY_DERIVED) and _derived_expr(m, pk, a, r):
        if s < 0:
            _ = _sym(pk, lhs, SY_DERIVED, line)
            return
        if pk.used[s]:
            _refuse(m, line, lhs + " is changed after a parameter used it")
        pk.expr[s] = -1  # no one expression any more
        return
    var th = 0
    var kind = E_IND
    if a.kind[r] == N_MUL:
        var p = a.l[r]
        var q = a.r[r]
        var other = -1
        if a.kind[p] == N_VAR and a.name[p] == lhs:
            other = q
        elif a.kind[q] == N_VAR and a.name[q] == lhs:
            other = p
        if other >= 0 and a.kind[other] == N_THETA:
            th = a.idx[other]
        elif other >= 0 and a.kind[other] == N_ADD:
            var u = a.l[other]
            var v = a.r[other]
            if a.kind[u] == N_NUM and a.val[u] == Float64(1.0) and a.kind[v] == N_THETA:
                th = a.idx[v]
                kind = E_INDLIN
            elif a.kind[v] == N_NUM and a.val[v] == Float64(1.0) and a.kind[u] == N_THETA:
                th = a.idx[u]
                kind = E_INDLIN
    if th == 0 or s < 0 or pk.kind[s] != SY_TV:
        _refuse(m, line, "an IF switch other than IF (COV.OP.v) TV = TV*THETA(n) or TV = TV*(1+THETA(n)) on a "
                "typical value defined before it")
    if pk.used[s]:
        _refuse(m, line, "the typical value " + lhs + " is changed after a parameter used it")
    for x in range(len(pk.name)):  # cpu-route: control-stream symbols (aliases of this typical value)
        if pk.kind[x] == SY_REF and _deref(pk, x) == s:
            _refuse(m, line, "the typical value " + lhs + " is changed after " + pk.name[x] + " took its value")
    if not _is_input(m, st.cond_col[i]):
        _refuse(m, line, "the switch's condition names " + st.cond_col[i] + ", which is not an $INPUT column")
    _effect(pk, s, kind, th, st.cond_col[i], Float64(0.0), True, st.cond_val[i], st.cond_op[i])


def _pk_record(mut m: NmModel, mut pk: _Pk, a: _Ast, st: _Stmts) raises:
    var i = 0
    var n = len(st.kind)
    while i < n:  # cpu-route: control-stream statements ($PK's statements, in order)
        var k = st.kind[i]
        if k == S_ASSIGN:
            if st.cond_col[i] != "":
                _pk_switch(m, pk, a, st, i)
            else:
                _pk_assign(m, pk, a, st.lhs[i], st.rhs[i], st.line[i])
            i += 1
            continue
        if k != S_IFTHEN:
            _refuse(m, st.line[i], "ELSE or ENDIF without its IF ... THEN")
        # IF (c) THEN  one assignment  [ELSE  one assignment]  ENDIF
        var line = st.line[i]
        if i + 2 < n and st.kind[i + 1] == S_ASSIGN and st.cond_col[i + 1] == "" and st.kind[i + 2] == S_ENDIF:
            var one = _Stmts()
            _add_stmt(one, S_ASSIGN, st.lhs[i + 1], st.rhs[i + 1], st.cond_col[i], st.cond_val[i], st.cond_op[i],
                      st.line[i + 1])
            _pk_switch(m, pk, a, one, 0)
            i += 3
            continue
        if (i + 4 < n and st.kind[i + 1] == S_ASSIGN and st.cond_col[i + 1] == "" and st.kind[i + 2] == S_ELSE
                and st.kind[i + 3] == S_ASSIGN and st.cond_col[i + 3] == "" and st.kind[i + 4] == S_ENDIF
                and st.lhs[i + 1] == st.lhs[i + 3] and a.kind[st.rhs[i + 1]] == N_THETA
                and a.kind[st.rhs[i + 3]] == N_THETA):
            # IF (c) THEN TV = THETA(a) ELSE TV = THETA(b): TV = THETA(b) * exp(beta (c)), THETA(a) = THETA(b) e^beta
            var lhs = st.lhs[i + 1]
            if _lookup(pk, lhs) >= 0:
                _refuse(m, line, lhs + " is assigned before the IF / ELSE switch that defines it")
            if not _is_input(m, st.cond_col[i]):
                _refuse(m, line, "the switch's condition names " + st.cond_col[i] + ", which is not an $INPUT column")
            var tv = _sym(pk, lhs, SY_TV, line)
            pk.theta[tv] = a.idx[st.rhs[i + 3]]
            _effect(pk, tv, E_ALT, a.idx[st.rhs[i + 1]], st.cond_col[i], Float64(0.0), True, st.cond_val[i],
                    st.cond_op[i])
            i += 5
            continue
        _refuse(m, line, "an IF block other than one TV = TV*THETA switch or one TV = THETA(a) ELSE TV = THETA(b)")


def _is_f(pk: _Pk, a: _Ast, n: Int) -> Bool:
    if a.kind[n] != N_VAR:
        return False
    if a.name[n] == "F":
        return True
    var s = _lookup(pk, a.name[n])
    return s >= 0 and pk.kind[s] == SY_ALIAS


def _is_log_f(pk: _Pk, a: _Ast, n: Int) -> Bool:
    """LOG(F), or a name $ERROR gave it (IPRED = LOG(F))."""
    if a.kind[n] == N_LOG:
        return _is_f(pk, a, a.l[n])
    if a.kind[n] != N_VAR:
        return False
    var s = _lookup(pk, a.name[n])
    return s >= 0 and pk.kind[s] == SY_LOGF


def _w_sym(pk: _Pk, a: _Ast, n: Int) -> Int:
    if a.kind[n] != N_VAR:
        return -1
    var s = _lookup(pk, a.name[n])
    return s if (s >= 0 and pk.kind[s] == SY_W) else -1


def _squared_theta(a: _Ast, n: Int) -> Int:
    if a.kind[n] == N_POW and a.kind[a.l[n]] == N_THETA and a.kind[a.r[n]] == N_NUM and a.val[a.r[n]] == Float64(2.0):
        return a.idx[a.l[n]]
    return 0


def _w_prop_term(pk: _Pk, a: _Ast, n: Int) -> Int:
    """(THETA*F)**2, (F*THETA)**2, THETA**2*F**2 or F**2*THETA**2: the THETA, else 0."""
    if a.kind[n] == N_POW and a.kind[a.r[n]] == N_NUM and a.val[a.r[n]] == Float64(2.0) and a.kind[a.l[n]] == N_MUL:
        var x = a.l[n]
        if a.kind[a.l[x]] == N_THETA and _is_f(pk, a, a.r[x]):
            return a.idx[a.l[x]]
        if a.kind[a.r[x]] == N_THETA and _is_f(pk, a, a.l[x]):
            return a.idx[a.r[x]]
    if a.kind[n] == N_MUL:
        var p = a.l[n]
        var q = a.r[n]
        var tp = _squared_theta(a, p)
        var tq = _squared_theta(a, q)
        if tp != 0 and a.kind[q] == N_POW and _is_f(pk, a, a.l[q]) and a.kind[a.r[q]] == N_NUM and a.val[a.r[q]] == Float64(2.0):
            return tp
        if tq != 0 and a.kind[p] == N_POW and _is_f(pk, a, a.l[p]) and a.kind[a.r[p]] == N_NUM and a.val[a.r[p]] == Float64(2.0):
            return tq
    return 0


def _error_assign(mut m: NmModel, mut pk: _Pk, a: _Ast, lhs: String, r: Int, line: Int) raises:
    if _lookup(pk, lhs) >= 0 and lhs != "Y":
        _refuse(m, line, lhs + " is assigned twice")
    if lhs == "Y":
        _error_y(m, pk, a, r, line)
        return
    if a.kind[r] == N_VAR and a.name[r] == "F":
        _ = _sym(pk, lhs, SY_ALIAS, line)
        if _starts(lhs, String("IPRE")):
            pk.ipred = lhs
        return
    if _is_log_f(pk, a, r):
        _ = _sym(pk, lhs, SY_LOGF, line)
        if _starts(lhs, String("IPRE")):
            pk.ipred = lhs
        return
    # W forms
    if a.kind[r] == N_THETA:
        var s = _sym(pk, lhs, SY_W, line)
        pk.wadd[s] = a.idx[r]
        return
    if a.kind[r] == N_MUL:
        var p = a.l[r]
        var q = a.r[r]
        if a.kind[p] == N_THETA and _is_f(pk, a, q):
            var s = _sym(pk, lhs, SY_W, line)
            pk.wprop[s] = a.idx[p]
            return
        if a.kind[q] == N_THETA and _is_f(pk, a, p):
            var s = _sym(pk, lhs, SY_W, line)
            pk.wprop[s] = a.idx[q]
            return
    if a.kind[r] == N_SQRT and a.kind[a.l[r]] == N_ADD:
        var x = a.l[r]
        var add = _squared_theta(a, a.l[x])
        var prop = _w_prop_term(pk, a, a.r[x])
        if add == 0 or prop == 0:
            add = _squared_theta(a, a.r[x])
            prop = _w_prop_term(pk, a, a.l[x])
        if add != 0 and prop != 0:
            var s = _sym(pk, lhs, SY_W, line)
            pk.wadd[s] = add
            pk.wprop[s] = prop
            return
    # lane pmx-gaps-2: W = THETA(a) + THETA(b)*F (either order): the standard deviations add ('combined1')
    if a.kind[r] == N_ADD:
        var p = a.l[r]
        var q = a.r[r]
        var add = 0
        var prop = 0
        for side in range(2):  # cpu-route: the sum's two terms
            var x = p if side == 0 else q
            var y = q if side == 0 else p
            if a.kind[x] == N_THETA and a.kind[y] == N_MUL:
                if a.kind[a.l[y]] == N_THETA and _is_f(pk, a, a.r[y]):
                    add = a.idx[x]
                    prop = a.idx[a.l[y]]
                elif a.kind[a.r[y]] == N_THETA and _is_f(pk, a, a.l[y]):
                    add = a.idx[x]
                    prop = a.idx[a.r[y]]
            if add != 0:
                break
        if add != 0 and prop != 0:
            var s = _sym(pk, lhs, SY_W, line)
            pk.wadd[s] = add
            pk.wprop[s] = prop
            pk.wsum[s] = True
            return
    # IRES = DV - IPRED, IWRES = IRES / W or (DV - IPRED) / W
    if a.kind[r] == N_SUB and a.kind[a.l[r]] == N_VAR and a.name[a.l[r]] == "DV" and (
            _is_f(pk, a, a.r[r]) or _is_log_f(pk, a, a.r[r])):
        _ = _sym(pk, lhs, SY_IRES, line)
        return
    if a.kind[r] == N_DIV and (_w_sym(pk, a, a.r[r]) >= 0 or _is_f(pk, a, a.r[r])):
        var x = a.l[r]
        var ires = False
        if a.kind[x] == N_VAR:
            var s = _lookup(pk, a.name[x])
            ires = s >= 0 and pk.kind[s] == SY_IRES
        elif a.kind[x] == N_SUB and a.kind[a.l[x]] == N_VAR and a.name[a.l[x]] == "DV" and (
                _is_f(pk, a, a.r[x]) or _is_log_f(pk, a, a.r[x])):
            ires = True
        if ires:
            _ = _sym(pk, lhs, SY_IWRES, line)
            pk.iwres = lhs
            return
    _refuse(m, line, "a $ERROR statement that is not a recognised form (IPRED = F, W, Y, IRES, IWRES)")


def _error_y(mut m: NmModel, mut pk: _Pk, a: _Ast, r: Int, line: Int) raises:
    if pk.y_kind != 0:
        _refuse(m, line, "Y is assigned twice")
    var terms = _flatten(a, r, N_ADD)
    var base = 0
    var add = 0
    var prop = 0
    var weps = 0
    var w = -1
    for i in range(len(terms)):  # cpu-route: control-stream expression (Y's terms)
        var t = terms[i]
        if _is_f(pk, a, t):
            base += 1
            continue
        if a.kind[t] == N_EPS:
            if add != 0:
                _refuse(m, line, "two additive EPS terms")
            add = a.idx[t]
            continue
        if _is_log_f(pk, a, t):
            # the log-transformed-both-sides error, Y = LOG(F) + EPS(1): error='log_additive'
            base += 1
            pk.y_log = True
            continue
        if a.kind[t] == N_SUB or a.kind[t] == N_NEG:
            _refuse(m, line, "a residual term that is subtracted")
        if a.kind[t] == N_MUL:
            var p = a.l[t]
            var q = a.r[t]
            var fx = p if _is_f(pk, a, p) else (q if _is_f(pk, a, q) else -1)
            var ox = q if fx == p else p
            if fx >= 0 and a.kind[ox] == N_EPS:
                if prop != 0:
                    _refuse(m, line, "two proportional EPS terms")
                prop = a.idx[ox]
                continue
            if fx >= 0 and a.kind[ox] == N_ADD:
                var u = a.l[ox]
                var v = a.r[ox]
                var e = -1
                if a.kind[u] == N_NUM and a.val[u] == Float64(1.0) and a.kind[v] == N_EPS:
                    e = v
                elif a.kind[v] == N_NUM and a.val[v] == Float64(1.0) and a.kind[u] == N_EPS:
                    e = u
                if e >= 0:
                    if prop != 0:
                        _refuse(m, line, "two proportional EPS terms")
                    base += 1
                    prop = a.idx[e]
                    continue
            if fx >= 0 and a.kind[ox] == N_EXP and a.kind[a.l[ox]] == N_EPS:
                if prop != 0:
                    _refuse(m, line, "two proportional EPS terms")
                base += 1
                prop = a.idx[a.l[ox]]
                m.notes.append("Y = F*EXP(EPS) (line " + String(line + 1) + ") is the proportional error: NONMEM's "
                               "estimation methods linearise in EPS, where it equals F*(1+EPS)")
                continue
            var wx = _w_sym(pk, a, p)
            var ex = q
            if wx < 0:
                wx = _w_sym(pk, a, q)
                ex = p
            if wx >= 0 and a.kind[ex] == N_EPS:
                if w >= 0:
                    _refuse(m, line, "two W terms")
                w = wx
                weps = a.idx[ex]
                continue
        _refuse(m, line, "a term of Y that is not F, EPS, F*EPS, F*(1+EPS), F*EXP(EPS) or W*EPS")
    if base != 1:
        _refuse(m, line, "Y must hold the prediction F exactly once")
    if w >= 0 and (add != 0 or prop != 0):
        _refuse(m, line, "a W term beside other EPS terms")
    if w < 0 and add == 0 and prop == 0:
        _refuse(m, line, "Y has no residual error term")
    if pk.y_log:
        if prop != 0 or (w >= 0 and pk.wprop[w] != 0):
            _refuse(m, line, "Y = LOG(F) with a residual term that depends on F: on the logarithm the estimator has the "
                    "additive error (EPS(1), or W*EPS(1) with W = THETA(n))")
        m.notes.append("Y = LOG(F) + EPS (line " + String(line + 1) + ") is error='log_additive': DV holds logarithms, "
                       "and so do pred_, ipred_ and the simulated values")
        var ip = _lookup(pk, pk.ipred)
        if ip >= 0 and pk.kind[ip] == SY_ALIAS:
            m.notes.append(pk.ipred + " is F while Y holds LOG(F): ipred_ is LOG(" + pk.ipred + ")")
    pk.y_line = line
    if w >= 0:
        pk.y_kind = 2
        pk.y_w = w
        pk.y_weps = weps
        pk.used[w] = True
    else:
        pk.y_kind = 1
        pk.y_add = add
        pk.y_prop = prop


def _error_record(mut m: NmModel, mut pk: _Pk, a: _Ast, st: _Stmts) raises:
    for i in range(len(st.kind)):  # cpu-route: control-stream statements ($ERROR's statements, in order)
        var line = st.line[i]
        if st.kind[i] != S_ASSIGN:
            _refuse(m, line, "an IF block in $ERROR (only the guard IF (W.EQ.0) W = 1 is recognised)")
        if st.cond_col[i] != "":
            var s = _lookup(pk, st.cond_col[i])
            var r = st.rhs[i]
            if (s >= 0 and pk.kind[s] == SY_W and st.lhs[i] == st.cond_col[i] and st.cond_val[i] == Float64(0.0)
                    and st.cond_op[i] == "EQ"
                    and a.kind[r] == N_NUM and a.val[r] == Float64(1.0)):
                m.notes.append("IF (" + st.lhs[i] + ".EQ.0) " + st.lhs[i] + " = 1 (line " + String(line + 1) + ") is "
                               "a guard: the estimator's residual standard deviations are positive")
                continue
            _refuse(m, line, "an IF in $ERROR other than the guard IF (W.EQ.0) W = 1")
        _error_assign(m, pk, a, st.lhs[i], st.rhs[i], line)
    if pk.y_kind == 0:
        _refuse(m, m.rec_first[_first_record(m, REC_ERROR)], "$ERROR does not define Y")


# ------------------------------------------------------------------------------------------------ the records


def _first_record(m: NmModel, kind: Int) -> Int:
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records
        if m.rec_kind[r] == kind:
            return r
    return -1


def _count_records(m: NmModel, kind: Int) -> Int:
    var n = 0
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records
        if m.rec_kind[r] == kind:
            n += 1
    return n


def _input_record(mut m: NmModel, r: Int) raises:
    var t = _rtokens(m, r)
    var i = 0
    while i < len(t.up):  # cpu-route: control-stream tokens ($INPUT's items)
        var w = t.up[i]
        var line = t.line[i]
        if w == "(" or w == ")" or w == "=" or w == "==":
            _refuse(m, line, "an $INPUT item that is not NAME or NAME=SYNONYM")
        var name = w
        var alias = String("")
        var drop = False
        if i + 2 < len(t.up) and t.up[i + 1] == "=":
            var v = t.up[i + 2]
            if v == "DROP" or v == "SKIP":
                drop = True
            elif _is_reserved(v) and not _is_reserved(w):
                name = v
                alias = w
            else:
                alias = v
            i += 3
        else:
            if w == "DROP" or w == "SKIP":
                drop = True
                name = String("")
            i += 1
        if not drop:
            # items with a meaning only while NONMEM reads the file, or for a model the estimator does not have: each
            # refusal says what to do instead
            if name == "DATE" or name == "DAT1" or name == "DAT2" or name == "DAT3":
                _refuse(m, line, "the data item " + name + ": NONMEM turns it and TIME into the hours since the subject's "
                        "first record while it reads the file; give TIME as those hours and write " + name + "=DROP")
            if name == "CONT":
                _refuse(m, line, "the data item CONT joins several lines of the file into one record; give one row per "
                        "record and write CONT=DROP")
            if name == "CALL":
                m.notes.append("CALL (line " + String(line + 1) + ") is ignored: the parameters and the prediction are "
                               "evaluated at every record")
            if name == "PCMT":
                _refuse(m, line, "the data item PCMT predicts another compartment on a record that is no observation; "
                        "every prediction is the central compartment's concentration (write PCMT=DROP)")
            if name == "L1" or name == "L2" or _starts(name, String("XVID")):
                _refuse(m, line, "the data item " + name + " shares random effects between records; the estimator's "
                        "residual errors are independent (write " + name + "=DROP for that model)")
            for j in range(len(m.in_name)):  # cpu-route: control-stream tokens ($INPUT's earlier columns)
                if not m.in_drop[j] and (m.in_name[j] == name or (alias != "" and m.in_alias[j] == alias)):
                    _refuse(m, line, "the column " + name + " is named twice in $INPUT")
        m.in_name.append(name)
        m.in_alias.append(alias)
        m.in_drop.append(drop)
    for need in ["ID", "TIME", "DV"]:  # cpu-route: the three required data items
        if not _is_input(m, String(need)):
            _refuse(m, m.rec_first[r], "$INPUT has no " + String(need) + " column")


def _data_record(mut m: NmModel, r: Int, base_dir: String) raises:
    var t = _rtokens(m, r)
    if len(t.raw) == 0:
        _refuse(m, m.rec_first[r], "$DATA names no file")
    m.data_file = t.raw[0]
    var fb = _bytes(m.data_file)
    if len(fb) > 0 and fb[0] != 47 and base_dir != "":
        m.data_path = base_dir + "/" + m.data_file
    else:
        m.data_path = m.data_file
    var i = 1
    while i < len(t.up):  # cpu-route: control-stream tokens ($DATA's options)
        var w = t.up[i]
        var line = t.line[i]
        var accept = w == "ACCEPT" or w == "ACC"
        if (w == "IGNORE" or w == "IGN" or accept) and i + 2 < len(t.up) and t.up[i + 1] == "=":
            if t.up[i + 2] != "(":
                if accept:
                    _refuse(m, line, "ACCEPT takes a list of conditions in parentheses")
                var c = t.raw[i + 2]
                if len(_bytes(c)) != 1:
                    _refuse(m, line, "IGNORE= takes one character or a list of conditions in parentheses")
                m.ignore_char = c
                i += 3
                continue
            var j = i + 3
            while j < len(t.up) and t.up[j] != ")":  # cpu-route: control-stream tokens (a condition list)
                var cw = t.up[j]
                var col = String("")
                var op = String("")
                var vtxt = String("")
                var b = _bytes(cw)
                var k = 0
                while k < len(b) and b[k] != 46:  # cpu-route: a condition's bytes
                    k += 1
                if k < len(b) and _dot_word(b, k) > 0:
                    var n = _dot_word(b, k)
                    col = _text(b, 0, k)
                    op = _text(b, k + 1, k + n - 1)
                    vtxt = _text(b, k + n, len(b))
                    j += 1
                elif j + 2 < len(t.up) and t.up[j + 1] == "==":
                    col = cw
                    op = String("EQ")
                    vtxt = t.up[j + 2]
                    j += 3
                else:
                    _refuse(m, line, "a data condition other than COLUMN.OP.value")
                if op == "EQN":
                    op = String("EQ")
                if op == "NEN":
                    op = String("NE")
                if op == "AND" or op == "OR":
                    _refuse(m, line, "a data condition with ." + op + ".")
                var v = Float64(0.0)
                if _number(vtxt, v) != 1:
                    _refuse(m, line, "a data condition whose value is not a number")
                if not _is_input(m, col):
                    _refuse(m, line, "a data condition on " + col + ", which is not an $INPUT column")
                m.dc_col.append(_input_label(m, col))
                m.dc_op.append(op)
                m.dc_val.append(v)
                m.dc_accept.append(accept)
            if j >= len(t.up):
                _refuse(m, line, "a condition list without its ')'")
            i = j + 1
            continue
        _refuse(m, line, "the $DATA option " + w + " is not supported (the caller reads the data file)")


def _abbr_record(mut m: NmModel, r: Int) raises:
    """$ABBREVIATED REPLACE NAME=ETA(n) (THETA(n), EPS(n), ERR(n)): NAME stands for that quantity in $PK / $ERROR."""
    var t = _rtokens(m, r)
    var i = 0
    while i < len(t.up):  # cpu-route: control-stream tokens ($ABBREVIATED's items)
        var line = t.line[i]
        if (t.up[i] == "REPLACE" and i + 6 < len(t.up) and t.up[i + 2] == "=" and t.up[i + 4] == "("
                and t.up[i + 6] == ")"):
            var what = t.up[i + 3]
            var v = Float64(0.0)
            if _number(t.up[i + 5], v) != 1 or v < Float64(1.0) or v != Float64(Int(v)):
                _refuse(m, line, "REPLACE needs an integer index")
            var kind = 0
            if what == "THETA":
                kind = N_THETA
            elif what == "ETA":
                kind = N_ETA
            elif what == "EPS" or what == "ERR":
                kind = N_EPS
            else:
                _refuse(m, line, "REPLACE of " + what + " (only THETA, ETA and EPS names are read)")
            m.rp_name.append(t.up[i + 1])
            m.rp_kind.append(kind)
            m.rp_idx.append(Int(v))
            i += 7
            continue
        _refuse(m, line, "the $ABBREVIATED option " + t.up[i] + " is not supported (REPLACE NAME=ETA(n) only)")


def _sub_record(mut m: NmModel, r: Int) raises:
    var t = _rtokens(m, r)
    var other = -1
    for i in range(len(t.up)):  # cpu-route: control-stream tokens ($SUBROUTINES's items)
        var w = t.up[i]
        var line = t.line[i]
        var b = _bytes(w)
        if _starts(w, String("ADVAN")) and len(b) > 5:
            var v = Float64(0.0)
            if _number(_text(b, 5, len(b)), v) != 1:
                _refuse(m, line, "an ADVAN without its number")
            m.advan = Int(v)
        elif _starts(w, String("TRANS")) and len(b) > 5:
            var v = Float64(0.0)
            if _number(_text(b, 5, len(b)), v) != 1:
                _refuse(m, line, "a TRANS without its number")
            m.trans = Int(v)
        elif other < 0:
            other = i
    var line = m.rec_first[r]
    var adv = m.advan
    if adv == 0:
        _refuse(m, line, "$SUBROUTINES names no ADVAN")
    if adv == 6 or adv == 8 or adv == 9 or adv == 13 or adv == 14 or adv == 15 or adv == 16 or adv == 17 or adv == 18:
        _refuse(m, line, "ADVAN" + String(adv) + ": ODE models (with $DES) are not built in the estimator"
                + _SERVED_MODELS)
    if adv == 5 or adv == 7:
        _refuse(m, line, "ADVAN" + String(adv) + ": general linear models (with $MODEL) are not built in the "
                "estimator" + _SERVED_MODELS)
    if adv == 10:
        _refuse(m, line, "ADVAN10: Michaelis-Menten elimination is not built in the estimator" + _SERVED_MODELS)
    if not (adv == 1 or adv == 2 or adv == 3 or adv == 4 or adv == 11 or adv == 12):
        _refuse(m, line, "ADVAN" + String(adv) + " is not an NM-TRAN library model this reader knows")
    if other >= 0:
        _refuse(m, t.line[other], "the $SUBROUTINES item " + t.up[other] + " is not supported (ADVAN and TRANS only)")
    if m.trans == 0:
        m.trans = 1
    var tr = m.trans
    var two = adv == 1 or adv == 2
    if tr == 2 and not two:
        _refuse(m, line, "ADVAN" + String(adv) + " does not take TRANS2")
    if tr == 4 and two:
        _refuse(m, line, "ADVAN" + String(adv) + " does not take TRANS4")
    if tr == 3 or tr == 5 or tr == 6:
        _refuse(m, line, "TRANS" + String(tr) + ": random effects on VSS or on the hybrid rate constants are not the "
                "catalogue's parameterisation (use TRANS4, or TRANS1 written as ratios of CL, V, Q)")
    if tr != 1 and tr != 2 and tr != 4:
        _refuse(m, line, "TRANS" + String(tr) + " is not a TRANS this reader knows")
    if adv == 1:
        m.model = MODEL_ONE_CMT
        m.model_word = String("one_compartment")
    elif adv == 2:
        m.model = MODEL_ONE_CMT_ORAL
        m.model_word = String("one_compartment_oral")
    elif adv == 3:
        m.model = MODEL_TWO_CMT
        m.model_word = String("two_compartment")
    elif adv == 4:
        m.model = MODEL_TWO_CMT_ORAL
        m.model_word = String("two_compartment_oral")
    elif adv == 11:
        m.model = MODEL_THREE_CMT
        m.model_word = String("three_compartment")
    else:
        m.model = MODEL_THREE_CMT_ORAL
        m.model_word = String("three_compartment_oral")


def _theta_record(mut m: NmModel, r: Int) raises:
    var t = _rtokens(m, r)
    var i = 0
    var first_on_line = List[Int]()
    while i < len(t.up):  # cpu-route: control-stream tokens ($THETA's values)
        var line = t.line[i]
        var vals = List[Float64]()
        var codes = List[Int]()
        var fix = False
        if t.up[i] == "(":
            var j = i + 1
            while j < len(t.up) and t.up[j] != ")":  # cpu-route: control-stream tokens (one THETA's values)
                if t.up[j] == "FIX" or t.up[j] == "FIXED":
                    fix = True
                else:
                    var v = Float64(0.0)
                    var c = _number(t.up[j], v)
                    if c == 0:
                        _refuse(m, line, "a $THETA value that is not a number: " + t.raw[j])
                    vals.append(v)
                    codes.append(c)
                j += 1
            if j >= len(t.up):
                _refuse(m, line, "a $THETA '(' without its ')'")
            i = j + 1
        else:
            var v = Float64(0.0)
            var c = _number(t.up[i], v)
            if c == 0:
                _refuse(m, line, "a $THETA item that is not a number: " + t.raw[i])
            vals.append(v)
            codes.append(c)
            i += 1
        if i < len(t.up) and (t.up[i] == "FIX" or t.up[i] == "FIXED"):
            fix = True
            i += 1
        if i < len(t.up) and _starts(t.up[i], String("X")) and len(_bytes(t.up[i])) > 1:
            _refuse(m, line, "the repeat form (...)xN is not supported")
        var nv = len(vals)
        if nv < 1 or nv > 3:
            _refuse(m, line, "a THETA takes init, (lo, init) or (lo, init, hi)")
        var init_at = 0 if nv == 1 else 1
        if codes[init_at] != 1:
            _refuse(m, line, "a THETA's initial value must be finite")
        m.th_init.append(vals[init_at])
        var has_lo = nv >= 2 and codes[0] == 1
        var has_hi = nv == 3 and codes[2] == 1
        if nv >= 2 and codes[0] == 2:
            _refuse(m, line, "a THETA lower bound of +INF")
        if nv == 3 and codes[2] == 3:
            _refuse(m, line, "a THETA upper bound of -INF")
        m.th_lo.append(vals[0] if has_lo else Float64(0.0))
        m.th_hi.append(vals[2] if has_hi else Float64(0.0))
        m.th_has_lo.append(has_lo)
        m.th_has_hi.append(has_hi)
        if has_lo and not (vals[0] < vals[init_at]):
            _refuse(m, line, "a THETA whose initial value is not above its lower bound")
        if has_hi and not (vals[init_at] < vals[2]):
            _refuse(m, line, "a THETA whose initial value is not below its upper bound")
        m.th_nval.append(nv)
        m.th_fix.append(fix)
        m.th_label.append(String(""))
        first_on_line.append(line)
        m.th_role.append(0)
        m.th_k.append(-1)
        m.th_e.append(-1)
        m.th_desc.append(String(""))
    # a THETA alone on its line takes the line's comment as its label
    var base = len(m.th_init) - len(first_on_line)
    for k in range(len(first_on_line)):  # cpu-route: control-stream tokens (this record's THETAs)
        var count = 0
        for j in range(len(first_on_line)):  # cpu-route: control-stream tokens (this record's THETAs)
            if first_on_line[j] == first_on_line[k]:
                count += 1
        if count == 1:
            m.th_label[base + k] = m.comment[first_on_line[k]]


def _same_record(mut m: NmModel, r: Int, is_omega: Bool, t: _RTok, at: Int) raises:
    """$OMEGA / $SIGMA BLOCK[(n)] SAME[(count)], `SAME` at token `at`: the block before it once more (`count` times), the
    same numbers. A FIXed block's numbers stay the same, so its copies are blocks of their own, FIXed too; an estimated
    one would need one variance estimated for several random effects, which the estimator has no parameter for."""
    var what = String("$OMEGA") if is_omega else String("$SIGMA")
    var line = t.line[at]
    var n_blocks = len(m.ob_size) if is_omega else len(m.sb_size)
    if n_blocks == 0 or not (m.ob_block[n_blocks - 1] if is_omega else m.sb_block[n_blocks - 1]):
        _refuse(m, line, what + " BLOCK SAME with no " + what + " BLOCK(n) before it")
    var size = m.ob_size[n_blocks - 1] if is_omega else m.sb_size[n_blocks - 1]
    var v = Float64(0.0)
    if at == 4 and (t.up[3] != ")" or _number(t.up[2], v) != 1 or v != Float64(size)):
        _refuse(m, line, what + " BLOCK(" + t.up[2] + ") SAME after a block of size " + String(size))
    var copies = 1
    var stop = at + 1
    if len(t.up) > at + 3 and t.up[at + 1] == "(" and t.up[at + 3] == ")":
        if _number(t.up[at + 2], v) != 1 or v < Float64(1.0) or v != Float64(Int(v)):
            _refuse(m, line, what + " BLOCK SAME( ) needs a count")
        copies = Int(v)
        stop = at + 4
    if stop != len(t.up):
        _refuse(m, line, what + " BLOCK SAME takes no value: " + t.raw[stop])
    if not (m.ob_fix[n_blocks - 1] if is_omega else m.sb_fix[n_blocks - 1]):
        _refuse(m, line, what + " BLOCK SAME of an estimated block: one variance shared by several random effects (between "
                "occasions) is not built in the estimator (served: SAME after a block that is FIX)")
    var words = size * (size + 1) // 2
    for _ in range(copies):  # cpu-route: control-stream values (the copies of one block)
        if is_omega:
            m.ob_size.append(size)
            m.ob_fix.append(True)
            m.ob_block.append(True)
            m.ob_rec.append(r)
            m.n_eta += size
        else:
            m.sb_size.append(size)
            m.sb_fix.append(True)
            m.sb_block.append(True)
            m.sb_rec.append(r)
            m.n_eps += size
        for _ in range(words):  # cpu-route: control-stream values (the block's triangle)
            if is_omega:
                var x = m.ob_vals[len(m.ob_vals) - words]
                m.ob_vals.append(x)
            else:
                var x = m.sb_vals[len(m.sb_vals) - words]
                m.sb_vals.append(x)


def _matrix_record(mut m: NmModel, r: Int, is_omega: Bool) raises:
    """$OMEGA / $SIGMA: diagonal values (each a block of size 1) or one BLOCK(n)."""
    var t = _rtokens(m, r)
    var what = String("$OMEGA") if is_omega else String("$SIGMA")
    var i = 0
    var block = 0
    var rec_fix = False
    var vals = List[Float64]()
    var fixes = List[Bool]()
    var line0 = m.rec_first[r]
    if len(t.up) > 1 and t.up[0] == "BLOCK":
        var at = 4 if t.up[1] == "(" else 1
        if len(t.up) > at and t.up[at] == "SAME":
            _same_record(m, r, is_omega, t, at)
            return
    while i < len(t.up):  # cpu-route: control-stream tokens (the record's items)
        var w = t.up[i]
        var line = t.line[i]
        if (w == "BLOCK" or w == "DIAGONAL") and i + 3 < len(t.up) and t.up[i + 1] == "(" and t.up[i + 3] == ")":
            var v = Float64(0.0)
            if _number(t.up[i + 2], v) != 1 or v < Float64(1.0):
                _refuse(m, line, what + " " + w + "( ) needs a size")
            if w == "BLOCK":
                block = Int(v)
            i += 4
            continue
        if w == "SAME":
            _refuse(m, line, what + " SAME follows BLOCK or BLOCK(n), with no value before it")
        if w == "FIX" or w == "FIXED":
            if block > 0:
                rec_fix = True
            elif len(fixes) > 0:
                fixes[len(fixes) - 1] = True
            else:
                rec_fix = True
            i += 1
            continue
        if w == "VARIANCE" or w == "COVARIANCE":
            i += 1
            continue
        if (w == "SD" or w == "STANDARD" or w == "CORRELATION" or w == "CHOLESKY" or w == "VALUES"
                or _starts(w, String("VALUES"))):
            _refuse(m, line, what + " " + w + ": only variances and covariances are read")
        if w == "(":
            var j = i + 1
            var got = False
            while j < len(t.up) and t.up[j] != ")":  # cpu-route: control-stream tokens (one value)
                if t.up[j] == "FIX" or t.up[j] == "FIXED":
                    if block > 0:
                        rec_fix = True
                    elif got:
                        fixes[len(fixes) - 1] = True
                else:
                    var v = Float64(0.0)
                    if _number(t.up[j], v) != 1 or got:
                        _refuse(m, line, what + " (value [FIX]) holds one finite value")
                    vals.append(v)
                    fixes.append(False)
                    got = True
                j += 1
            i = j + 1
            continue
        var v = Float64(0.0)
        if _number(w, v) != 1:
            _refuse(m, line, what + " item " + t.raw[i] + " is not a value")
        vals.append(v)
        fixes.append(False)
        i += 1
    if block > 0:
        if len(vals) != block * (block + 1) // 2:
            _refuse(m, line0, what + " BLOCK(" + String(block) + ") needs " + String(block * (block + 1) // 2)
                    + " values (the lower triangle by rows)")
        if is_omega:
            m.ob_size.append(block)
            m.ob_fix.append(rec_fix)
            m.ob_block.append(True)
            m.ob_rec.append(r)
        else:
            m.sb_size.append(block)
            m.sb_fix.append(rec_fix)
            m.sb_block.append(True)
            m.sb_rec.append(r)
        for v in range(len(vals)):  # cpu-route: control-stream values (the block's triangle)
            if is_omega:
                m.ob_vals.append(vals[v])
            else:
                m.sb_vals.append(vals[v])
        if is_omega:
            m.n_eta += block
        else:
            m.n_eps += block
        return
    if len(vals) == 0:
        _refuse(m, line0, what + " holds no value")
    for v in range(len(vals)):  # cpu-route: control-stream values (the record's diagonal)
        if is_omega:
            m.ob_size.append(1)
            m.ob_fix.append(fixes[v] or rec_fix)
            m.ob_block.append(False)
            m.ob_rec.append(r)
            m.ob_vals.append(vals[v])
            m.n_eta += 1
        else:
            m.sb_size.append(1)
            m.sb_fix.append(fixes[v] or rec_fix)
            m.sb_block.append(False)
            m.sb_rec.append(r)
            m.sb_vals.append(vals[v])
            m.n_eps += 1


def _diag_value(sizes: List[Int], vals: List[Float64], j: Int, mut fixed_block: Int) -> Float64:
    """The diagonal value of entry j (0-based) of a list of blocks; `fixed_block` gets its block index."""
    var start = 0
    var off = 0
    for b in range(len(sizes)):  # cpu-route: control-stream values (the blocks)
        var n = sizes[b]
        if j < start + n:
            var i = j - start
            fixed_block = b
            return vals[off + i * (i + 1) // 2 + i]
        start += n
        off += n * (n + 1) // 2
    fixed_block = -1
    return Float64(0.0)


def _est_records(mut m: NmModel) raises:
    var count = 0
    var saem = False
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records ($ESTIMATION records)
        if m.rec_kind[r] != REC_EST:
            continue
        count += 1
        var t = _rtokens(m, r)
        var method = 0
        var inter = False
        var lap = False
        var eonly = False
        var isample = -1
        var i = 0
        var words = List[String]()
        var values = List[String]()
        var wline = List[Int]()
        while i < len(t.up):  # cpu-route: control-stream tokens ($ESTIMATION's options)
            var w = t.up[i]
            var v = String("")
            if i + 2 < len(t.up) and t.up[i + 1] == "=":
                v = t.up[i + 2]
                i += 3
            else:
                i += 1
            words.append(w)
            values.append(v)
            wline.append(t.line[i - 1])
        for j in range(len(words)):  # cpu-route: control-stream tokens ($ESTIMATION's options)
            var w = words[j]
            var v = values[j]
            var line = wline[j]
            if w == "METHOD" or w == "METH":
                if v == "0" or v == "ZERO":
                    method = 0
                elif v == "1" or v == "COND" or v == "CONDITIONAL":
                    method = 1
                elif v == "SAEM":
                    method = 2
                elif v == "IMP":
                    method = 3
                else:
                    _refuse(m, line, "METHOD=" + v + " is not built in the estimator (0, 1 / COND, SAEM)")
            elif w == "INTERACTION" or w == "INTER":
                inter = True
            elif w == "NOINTERACTION" or w == "NOINTER":
                inter = False
            elif w == "LAPLACIAN" or w == "LAPLACE":
                lap = True
            elif w == "EONLY":
                eonly = v == "1"
            elif w == "NOABORT":
                m.notes.append("NOABORT (line " + String(line + 1) + ") is ignored: the estimator has no abort "
                               "options")
            elif w == "PRINT":
                m.notes.append("PRINT=" + v + " (line " + String(line + 1) + ") is ignored: the estimator prints "
                               "nothing; the iteration count is n_iter_")
            elif w == "POSTHOC" or w == "POST":
                m.notes.append("POSTHOC: the empirical Bayes estimates are always computed (eta_)")
            elif w == "FORMAT" or w == "MSFO" or w == "FILE" or w == "NOTITLE" or w == "NOLABEL":
                m.notes.append("$ESTIMATION " + w + (("=" + v) if v != "" else String("")) + " (line " + String(line + 1)
                               + ") is ignored: an output-file option; the results are the fitted attributes")
            else:
                var val = Float64(0.0)
                var is_num = _number(v, val) == 1
                if not is_num or val != Float64(Int(val)):
                    _refuse(m, line, "the $ESTIMATION option " + w + (("=" + v) if v != "" else String(""))
                            + " is not supported")
                var n = Int(val)
                if w == "MAXEVAL" or w == "MAXEVALS" or w == "MAX":
                    if n < 0:
                        _refuse(m, line, "MAXEVAL=" + v + ": a number of evaluations is at least 0")
                    m.has_max_iter = True
                    m.max_iter = n
                    if n == 0:
                        m.notes.append("MAXEVAL=0 evaluates the objective at the initial values (max_iter 0): nothing "
                                       "is estimated")
                        continue
                    m.notes.append("MAXEVAL=" + v + " caps the estimator's outer iterations (max_iter), not its "
                                   "objective evaluations")
                elif w == "SIGDIGITS" or w == "SIGDIG" or w == "SIG" or w == "NSIG":
                    if n < 1:
                        _refuse(m, line, "SIGDIGITS must be at least 1")
                    m.has_tol = True
                    m.tol = _scale10(Float64(1.0), -n)
                    m.notes.append("SIGDIGITS=" + v + " sets tol = 1e-" + v + ", the estimator's relative change of "
                                   "the OFV at which it stops (not significant digits of the estimates)")
                elif w == "NBURN":
                    m.has_n_exploratory = True
                    m.n_exploratory = n
                elif w == "NITER":
                    m.has_n_smoothing = True
                    m.n_smoothing = n
                elif w == "ISAMPLE":
                    isample = n
                elif w == "SEED":
                    m.has_seed = True
                    m.seed = n
                else:
                    _refuse(m, line, "the $ESTIMATION option " + w + " is not supported")
        var line = m.rec_first[r]
        if count == 1:
            if method == 3:
                _refuse(m, line, "METHOD=IMP as the estimation is not built (SAEM computes the importance-sampling "
                        "likelihood itself)")
            if method == 0:
                if inter or lap:
                    _refuse(m, line, "METHOD=0 with INTERACTION or LAPLACIAN")
                m.method_word = String("fo")
            elif method == 1:
                # without INTERACTION the residual variance is taken at eta = 0; an additive error's variance does not
                # depend on the prediction, so the two objectives are one function there
                if lap and not inter and m.error_word != "additive" and m.error_word != "log_additive":
                    _refuse(m, line, "LAPLACIAN without INTERACTION with a residual variance that depends on F: add "
                            "INTERACTION (the estimator's Laplace objective takes the variance at the individual "
                            "prediction)")
                m.method_word = String("laplace") if lap else (String("focei") if inter else String("foce"))
            else:
                saem = True
                m.method_word = String("saem")
                if isample >= 0:
                    m.has_n_chains = True
                    m.n_chains = isample
                    m.notes.append("ISAMPLE=" + String(isample) + " of SAEM is n_chains (chains per subject)")
            if (m.has_n_exploratory or m.has_n_smoothing) and not saem:
                _refuse(m, line, "NBURN / NITER are SAEM options")
        elif count == 2 and saem and method == 3 and eonly:
            if isample >= 0:
                m.has_n_is = True
                m.n_is = isample
            m.notes.append("$ESTIMATION METHOD=IMP EONLY=1 after SAEM: the SAEM fit computes the importance-sampling "
                           "log-likelihood itself (loglik_is_, ofv_); ISAMPLE is n_is_samples")
        else:
            _refuse(m, line, "a further $ESTIMATION (chained estimation) other than METHOD=IMP EONLY=1 after SAEM")
    if count == 0:
        _refuse(m, len(m.lines) - 1, "the control stream has no $ESTIMATION record")


def _cov_record(mut m: NmModel) raises:
    var n = _count_records(m, REC_COV)
    if n == 0:
        m.covariance = False
        return
    var r = _first_record(m, REC_COV)
    if n > 1:
        _refuse(m, m.rec_first[r], "a second $COVARIANCE record")
    m.covariance = True
    var t = _rtokens(m, r)
    var i = 0
    while i < len(t.up):  # cpu-route: control-stream tokens ($COVARIANCE's options)
        var w = t.up[i]
        var line = t.line[i]
        if (w == "MATRIX" or w == "MAT") and i + 2 < len(t.up) and t.up[i + 1] == "=":
            var v = t.up[i + 2]
            if v == "R":
                m.matrix_word = String("R")
            elif v == "S":
                m.matrix_word = String("S")
            else:
                _refuse(m, line, "MATRIX=" + v + " (R or S)")
            i += 3
        elif w == "PRINT" and i + 2 < len(t.up) and t.up[i + 1] == "=":
            m.notes.append("$COVARIANCE PRINT=" + t.up[i + 2] + ": the correlation matrix and its eigenvalues are "
                           "always computed (correlation_, covariance_eigenvalues_)")
            i += 3
        elif w == "UNCONDITIONAL" or w == "UNCOND":
            m.notes.append("UNCONDITIONAL: the covariance step always runs")
            i += 1
        else:
            _refuse(m, line, "the $COVARIANCE option " + w + " is not supported")


# ------------------------------------------------------------------------------------------------ resolution


def _roles(m: NmModel, mut ours: List[String], mut theirs: List[String]):
    """The catalogue's parameter names and NONMEM's TRANS2 / TRANS4 names of the same parameters, catalogue order."""
    var adv = m.advan
    if adv == 1:
        ours = ["CL", "V"]
        theirs = ["CL", "V"]
    elif adv == 2:
        ours = ["KA", "CL", "V"]
        theirs = ["KA", "CL", "V"]
    elif adv == 3:
        ours = ["CL", "V1", "Q", "V2"]
        theirs = ["CL", "V1", "Q", "V2"]
    elif adv == 4:
        ours = ["KA", "CL", "V1", "Q", "V2"]
        theirs = ["KA", "CL", "V2", "Q", "V3"]
    elif adv == 11:
        ours = ["CL", "V1", "Q2", "V2", "Q3", "V3"]
        theirs = ["CL", "V1", "Q2", "V2", "Q3", "V3"]
    else:
        ours = ["KA", "CL", "V1", "Q2", "V2", "Q3", "V3"]
        theirs = ["KA", "CL", "V2", "Q3", "V3", "Q4", "V4"]


def _micro(m: NmModel, mut names: List[String], mut nums: List[Int], mut dens: List[Int]):
    """TRANS1's rate constants as ratios of catalogue parameters (index into the catalogue order)."""
    var adv = m.advan
    if adv == 1:
        names = ["K"]
        nums = [0]
        dens = [1]
    elif adv == 2:
        names = ["K"]
        nums = [1]
        dens = [2]
    elif adv == 3:
        names = ["K", "K12", "K21"]
        nums = [0, 2, 2]
        dens = [1, 1, 3]
    elif adv == 4:
        names = ["K", "K23", "K32"]
        nums = [1, 3, 3]
        dens = [2, 2, 4]
    elif adv == 11:
        names = ["K", "K12", "K21", "K13", "K31"]
        nums = [0, 2, 2, 4, 4]
        dens = [1, 1, 3, 1, 5]
    else:
        names = ["K", "K23", "K32", "K24", "K42"]
        nums = [1, 3, 3, 5, 5]
        dens = [2, 2, 4, 2, 6]


def _trans1_direct(pk: _Pk) -> Bool:
    """TRANS1 whose K is a parameter of its own (not a ratio K = CL/V): the rate-constant parameterisation."""
    var s = _lookup(pk, String("K"))
    return s >= 0 and pk.kind[s] != SY_RATIO


def _rate_direct(mut m: NmModel, mut pk: _Pk, a: _Ast, mut ours: List[String], mut theirs: List[String],
                 mut role_sym: List[Int], oral: Bool, sub_line: Int) raises:
    """Lane pmx-gaps-2: TRANS1 as the estimator's rate-constant form (nlme/layout.mojo codes 7-12). The catalogue
    order and names (ours), NONMEM's names (theirs: ADVAN4 / ADVAN12 number from the depot, K23 K32 K24 K42), each
    role's $PK symbol; the central volume is the symbol the scale S<central> names."""
    var adv = m.advan
    if adv == 1:
        ours = ["K", "V"]
        theirs = ["K", ""]
    elif adv == 2:
        ours = ["KA", "K", "V"]
        theirs = ["KA", "K", ""]
    elif adv == 3:
        ours = ["K", "V1", "K12", "K21"]
        theirs = ["K", "", "K12", "K21"]
    elif adv == 4:
        ours = ["KA", "K", "V1", "K12", "K21"]
        theirs = ["KA", "K", "", "K23", "K32"]
    elif adv == 11:
        ours = ["K", "V1", "K12", "K21", "K13", "K31"]
        theirs = ["K", "", "K12", "K21", "K13", "K31"]
    else:
        ours = ["KA", "K", "V1", "K12", "K21", "K13", "K31"]
        theirs = ["KA", "K", "", "K23", "K32", "K24", "K42"]
    var vc = 2 if oral else 1
    var s_name = pk.s_var.copy()
    var s_sym = _role_symbol(m, pk, a, s_name)
    if s_sym < 0 or (pk.kind[s_sym] != SY_TV and pk.kind[s_sym] != SY_PARAM):
        _refuse(m, sub_line, "TRANS1 with rate constants needs the scale S" + String(2 if oral else 1) + " to name "
                "the central volume, a parameter defined by a recognised form")
    for k in range(len(ours)):  # cpu-route: control-stream symbols (the catalogue's parameters)
        if k == vc:
            role_sym[k] = s_sym
            theirs[k] = pk.name[s_sym]
            continue
        var s = _role_symbol(m, pk, a, theirs[k])
        if s < 0 or (pk.kind[s] != SY_TV and pk.kind[s] != SY_PARAM):
            _refuse(m, sub_line, "ADVAN" + String(adv) + " TRANS1 with rate constants needs $PK to define "
                    + theirs[k] + " (or every rate constant as a ratio of CL, V, Q)")
        role_sym[k] = s
    m.param_names = ours.copy()
    m.nm_param_names = theirs.copy()
    m.model = m.model + (MODEL_ONE_CMT_RATE - MODEL_ONE_CMT)
    m.param_word = String("rate")


def _cov_column(mut m: NmModel, col: String, has_eq: Bool, eqv: Float64, op: String) -> Int:
    """The COV column of a covariate effect: the $INPUT column, or for an IF switch its indicator (COL.OP.v: 1 where
    it holds, 0 elsewhere), each once, in the order of first use."""
    var src = _input_label(m, col)
    var label = src
    if has_eq:
        label = src + "." + op + "." + _fmt_value(eqv)
    for i in range(len(m.cc_label)):  # cpu-route: control-stream symbols (the COV columns so far)
        if m.cc_label[i] == label:
            return i
    m.cc_label.append(label)
    m.cc_source.append(src)
    m.cc_has_eq.append(has_eq)
    m.cc_eq.append(eqv)
    m.cc_op.append(op)
    return len(m.cc_label) - 1


def _role_symbol(m: NmModel, mut pk: _Pk, a: _Ast, name: String) raises -> Int:
    """The parameter or typical value a catalogue role names (through NAME = NAME aliases). A role written with
    numbers and data items only (KA = 1.5, V = 20*(WT/70)) is a typical value of its own: its number is held fixed
    (theta_fixed), its covariate factors too."""
    var s = _lookup(pk, name)
    if s >= 0 and pk.kind[s] == SY_REF:
        pk.used[s] = True
        s = _deref(pk, s)
    if s >= 0 and pk.kind[s] == SY_DERIVED:
        var at = pk.line[s]
        var node = pk.expr[s]
        if node < 0:
            _refuse(m, at, name + " is set under an IF: a parameter needs one expression (TV = ..., then IF (COV.OP.v) "
                    "TV = TV*THETA(n))")
        if pk.used[s]:
            _refuse(m, at, name + " is used by another parameter as well")
        var tv = -1
        var eta = 0
        var ek = ETA_KIND_EXP
        _product(m, pk, a, node, name, at, tv, eta, ek)
        pk.name[tv] = name
        pk.kind[s] = SY_REF
        pk.tv[s] = tv
        pk.used[s] = True
        return tv
    return s


def _use_theta(mut m: NmModel, th: Int, line: Int, role: Int, k: Int, e: Int, desc: String) raises:
    if th < 1 or th > len(m.th_init):
        _refuse(m, line, "THETA(" + String(th) + ") has no $THETA entry")
    if m.th_role[th - 1] != 0:
        _refuse(m, line, "THETA(" + String(th) + ") is used twice")
    # lane pmx-gaps-2: a FIX THETA is held by the estimator (theta_fixed / covariate_fixed / sigma_fixed, mapped in
    # `_resolve`); the one form that cannot hold it is refused there (an IF branch fixed without its ELSE branch)
    m.th_role[th - 1] = role
    m.th_k[th - 1] = k
    m.th_e[th - 1] = e
    m.th_desc[th - 1] = desc


def _resolve(mut m: NmModel, mut pk: _Pk, a: _Ast) raises:
    var sub_line = m.rec_first[_first_record(m, REC_SUB)]
    var ours = List[String]()
    var theirs = List[String]()
    _roles(m, ours, theirs)
    var kk = len(ours)
    m.param_names = ours.copy()
    m.nm_param_names = theirs.copy()
    var role_sym = List[Int](length=kk, fill=-1)
    var oral = m.advan == 2 or m.advan == 4 or m.advan == 12
    if m.trans != 1:
        for k in range(kk):  # cpu-route: control-stream symbols (the catalogue's parameters)
            var s = _role_symbol(m, pk, a, theirs[k])
            if s < 0 or (pk.kind[s] != SY_TV and pk.kind[s] != SY_PARAM):
                _refuse(m, sub_line, "ADVAN" + String(m.advan) + " TRANS" + String(m.trans) + " needs $PK to define "
                        + theirs[k])
            role_sym[k] = s
    elif _trans1_direct(pk):
        # lane pmx-gaps-2: TRANS1 with the rate constants as parameters of their own (K = THETA(i)*EXP(ETA(j)) ...):
        # the estimator's parameterization='rate' (K, V1, K12, K21 ...; the central volume is the scale's)
        _rate_direct(m, pk, a, ours, theirs, role_sym, oral, sub_line)
        kk = len(ours)
    else:
        var names = List[String]()
        var nums = List[Int]()
        var dens = List[Int]()
        _micro(m, names, nums, dens)
        for j in range(len(names)):  # cpu-route: control-stream symbols (TRANS1's rate constants)
            var s = _lookup(pk, names[j])
            if s < 0 or pk.kind[s] != SY_RATIO:
                _refuse(m, sub_line, "TRANS1 needs " + names[j] + " written as a ratio of the parameters (" + names[j]
                        + " = " + ours[nums[j]] + "/" + ours[dens[j]] + ")")
            pk.used[s] = True
            for side in range(2):  # cpu-route: the ratio's two sides
                var at = nums[j] if side == 0 else dens[j]
                var sym = pk.num[s] if side == 0 else pk.den[s]
                if role_sym[at] >= 0 and role_sym[at] != sym:
                    _refuse(m, pk.line[s], names[j] + " does not use the same " + ours[at] + " as the other rate "
                            "constants")
                role_sym[at] = sym
        if oral:
            var s = _role_symbol(m, pk, a, String("KA"))
            if s < 0:
                _refuse(m, sub_line, "TRANS1 of an oral model needs KA")
            role_sym[0] = s
        for k in range(kk):  # cpu-route: control-stream symbols (the catalogue's parameters)
            var s = role_sym[k]
            if s < 0 or (pk.kind[s] != SY_TV and pk.kind[s] != SY_PARAM):
                _refuse(m, sub_line, "TRANS1: the " + ours[k] + " of the rate constants is not a parameter defined "
                        "by a recognised form")
            theirs[k] = pk.name[s]
        m.nm_param_names = theirs.copy()
    # lane pmx-gaps-2: ALAG1 and F1 defined as parameters ($PK ALAG1 = THETA(i)*EXP(ETA(j)) ...) are the estimator's
    # dose_parameters, structural parameters after the model's own (ALAG1 first); lane w802: then R1 and D1, the
    # modelled rate and duration of the RATE -1 and RATE -2 records (the estimator's order: nlme/settings.mojo)
    for which in range(4):  # cpu-route: the four dose parameters
        var nm = String("ALAG1")
        if which == 1:
            nm = String("F1")
        elif which == 2:
            nm = String("R1")
        elif which == 3:
            nm = String("D1")
        if _lookup(pk, nm) < 0:
            continue
        var ds = _role_symbol(m, pk, a, nm)
        if ds < 0 or (pk.kind[ds] != SY_TV and pk.kind[ds] != SY_PARAM):
            _refuse(m, pk.line[_lookup(pk, nm)], nm + " is not a parameter defined by a recognised form")
        ours.append(nm)
        theirs.append(nm)
        role_sym.append(ds)
        if which == 0:
            m.dose_alag = True
        elif which == 1:
            m.dose_f = True
        elif which == 2:
            m.dose_r = True
        else:
            m.dose_d = True
    kk = len(ours)
    m.param_names = ours.copy()
    m.nm_param_names = theirs.copy()
    # the scale: the central volume
    var central = 2 if oral else 1
    var vc = 2 if oral else 1
    if pk.s_index == 0:
        _refuse(m, sub_line, "$PK has no S" + String(central) + " = " + theirs[vc] + ": without it the prediction is "
                "an amount, not a concentration")
    var s_sym = _lookup(pk, pk.s_var)
    if s_sym >= 0 and pk.kind[s_sym] == SY_REF:
        pk.used[s_sym] = True
    if pk.s_index != central or _deref(pk, s_sym) != role_sym[vc]:
        _refuse(m, pk.s_line, "the scale must be S" + String(central) + " = " + pk.name[role_sym[vc]] + " (the "
                "central volume)")
    # each role: its typical value, its ETA
    var role_eta = List[Int](length=kk, fill=0)
    var role_ek = List[Int](length=kk, fill=ETA_KIND_EXP)
    for k in range(kk):  # cpu-route: control-stream symbols (the catalogue's parameters)
        var s = role_sym[k]
        for j in range(k):  # cpu-route: the earlier parameters
            if role_sym[j] == s:
                _refuse(m, pk.line[s], pk.name[s] + " is used as two parameters")
        if pk.used[s]:
            _refuse(m, pk.line[s], pk.name[s] + " is used by another parameter as well")
        pk.used[s] = True
        var tv = s
        if pk.kind[s] == SY_PARAM:
            tv = pk.tv[s]
            role_eta[k] = pk.eta[s]
            role_ek[k] = pk.etakind[s]
        var line = pk.line[s]
        var th = pk.theta[tv]
        var alt = -1
        for e in range(len(pk.e_sym)):  # cpu-route: control-stream symbols (the covariate effects)
            if pk.e_sym[e] == tv and pk.e_kind[e] == E_ALT:
                alt = e
        var v0 = Float64(0.0)
        if th >= 1 and th <= len(m.th_init):
            v0 = m.th_init[th - 1]
        if th == 0:
            # the typical value is a number of $PK (`_product`): held fixed, no THETA of the control stream
            m.theta.append(pk.fixv[tv])
            m.t_has_lo.append(False)
            m.t_lo.append(Float64(0.0))
            m.t_has_hi.append(False)
            m.t_hi.append(Float64(0.0))
        elif pk.scale[tv] == 1:
            _use_theta(m, th, line, TH_STRUCT_LOG, k, -1, "log typical value of " + theirs[k] + " (MU)")
            m.theta.append(identical_exp64(v0))
            # lane pmx-gaps-2: the bounds of a log typical value are the typical value's bounds exp(lo), exp(hi)
            m.t_has_lo.append(m.th_has_lo[th - 1])
            m.t_lo.append(identical_exp64(m.th_lo[th - 1]) if m.th_has_lo[th - 1] else Float64(0.0))
            m.t_has_hi.append(m.th_has_hi[th - 1])
            m.t_hi.append(identical_exp64(m.th_hi[th - 1]) if m.th_has_hi[th - 1] else Float64(0.0))
        else:
            _use_theta(m, th, line, TH_STRUCT, k, -1, "typical value of " + theirs[k] + (
                String(" (ELSE branch)") if alt >= 0 else String("")))
            if not (v0 > Float64(0.0)):
                _refuse(m, line, "THETA(" + String(th) + ") is the typical value of " + theirs[k] + ": its initial "
                        "value must be positive")
            m.theta.append(v0)
            # lane pmx-gaps-2: the bounds are held; a lower bound at or below 0 is the typical value's own (positive)
            var lo_pos = m.th_has_lo[th - 1] and m.th_lo[th - 1] > Float64(0.0)
            m.t_has_lo.append(lo_pos)
            m.t_lo.append(m.th_lo[th - 1] if lo_pos else Float64(0.0))
            m.t_has_hi.append(m.th_has_hi[th - 1])
            m.t_hi.append(m.th_hi[th - 1] if m.th_has_hi[th - 1] else Float64(0.0))
        m.t_fixed.append(True if th == 0 else m.th_fix[th - 1])
        # covariate effects of this typical value, in the order written
        for e in range(len(pk.e_sym)):  # cpu-route: control-stream symbols (the covariate effects)
            if pk.e_sym[e] != tv:
                continue
            var et = pk.e_theta[e]
            var ec = len(m.cv_param)
            if ec >= MC:
                _refuse(m, line, "more than " + String(MC) + " covariate effects")
            var kind = pk.e_kind[e]
            var col = _cov_column(m, pk.e_col[e], pk.e_has_eq[e], pk.e_eq[e], pk.e_op[e])
            var cond = pk.e_col[e] + "." + pk.e_op[e] + "." + _fmt_value(pk.e_eq[e])
            var ei = Float64(0.0)
            if et >= 1 and et <= len(m.th_init):
                ei = m.th_init[et - 1]
            var what = String("")
            if kind == E_POWER:
                _use_theta(m, et, line, TH_COV, k, ec, "power effect of " + pk.e_col[e] + " on " + theirs[k])
                m.cv_kind.append(String("power"))
                m.cv_ref.append(pk.e_ref[e])
                m.cv_init.append(ei)
                what = String("cov")
            elif kind == E_EXP:
                _use_theta(m, et, line, TH_COV, k, ec, "exponential effect of " + pk.e_col[e] + " on " + theirs[k])
                m.cv_kind.append(String("exponential"))
                m.cv_ref.append(pk.e_ref[e])
                m.cv_init.append(ei)
                what = String("cov")
            elif kind == E_LINEAR:
                _use_theta(m, et, line, TH_COV, k, ec, "linear effect of " + pk.e_col[e] + " on " + theirs[k])
                m.cv_kind.append(String("linear"))
                m.cv_ref.append(pk.e_ref[e])
                m.cv_init.append(ei)
                what = String("cov")
            elif kind == E_INDLIN:
                _use_theta(m, et, line, TH_COV, k, ec, "factor (1 + THETA) when " + cond + " on " + theirs[k])
                m.cv_kind.append(String("linear"))
                m.cv_ref.append(Float64(0.0))
                m.cv_init.append(ei)
                what = String("cov")
            elif kind == E_THETAPOW or kind == E_IND:
                var d = String("factor THETA**") + pk.e_col[e] if kind == E_THETAPOW else (
                    "factor THETA when " + cond)
                _use_theta(m, et, line, TH_COV_EXP, k, ec, d + " on " + theirs[k])
                if not (ei > Float64(0.0)):
                    _refuse(m, line, "THETA(" + String(et) + ") multiplies " + theirs[k] + ": its initial value must be "
                            "positive")
                m.cv_kind.append(String("exponential"))
                m.cv_ref.append(Float64(0.0))
                m.cv_init.append(identical_log64(ei))
                what = String("exp")
            elif kind == E_FIXEDPOW:
                # lane pmx-gaps-2: (COV/ref)**v with v a number, or COV alone (v = 1): no THETA, the exponent held
                if pk.e_ref[e] <= Float64(0.0):
                    _refuse(m, line, "the fixed covariate factor of " + pk.e_col[e] + " on " + theirs[k] + " needs a "
                            "positive reference")
                m.cv_kind.append(String("power"))
                m.cv_ref.append(pk.e_ref[e])
                m.cv_init.append(pk.e_eq[e])
                what = String("fixed")
            elif kind == E_FIXEDEXP or kind == E_FIXEDLIN:
                # EXP(v*(COV-ref)), v**COV and 1 + v*(COV-ref) with v a number: no THETA, the coefficient held
                m.cv_kind.append(String("exponential") if kind == E_FIXEDEXP else String("linear"))
                m.cv_ref.append(pk.e_ref[e])
                m.cv_init.append(pk.e_eq[e])
                what = String("fixed")
            else:
                _use_theta(m, et, line, TH_ALT, k, ec, "typical value of " + theirs[k] + " when " + cond
                           + " (IF branch)")
                if m.th_fix[et - 1] and not m.th_fix[th - 1]:
                    _refuse(m, line, "THETA(" + String(et) + ") FIX as the IF branch's typical value of " + theirs[k]
                            + " while its ELSE branch THETA(" + String(th) + ") is estimated: the estimator holds the "
                            "branches' ratio (fix both or neither)")
                if not (ei > Float64(0.0)):
                    _refuse(m, line, "THETA(" + String(et) + ") is a typical value of " + theirs[k] + ": its initial "
                            "value must be positive")
                m.cv_kind.append(String("exponential"))
                m.cv_ref.append(Float64(0.0))
                m.cv_init.append(identical_log64(ei) - identical_log64(v0))
                what = String("exp")
            m.cv_param.append(ours[k])
            m.cv_col.append(col)
            # lane pmx-gaps-2: the effect's bounds and FIX, on the estimator's scale: a covariate THETA as is; the
            # log of a multiplying THETA (THETA**COV, IF (c) TV*THETA) by the logs of its bounds; the IF branch of an
            # IF / ELSE switch (a log-ratio of two THETAs) carries no bound of its own (noted, checked after the fit)
            var c_lo_on = False
            var c_lo = Float64(0.0)
            var c_hi_on = False
            var c_hi = Float64(0.0)
            var c_fix = False
            if what == "fixed":
                c_fix = True
            elif what == "cov":
                c_lo_on = m.th_has_lo[et - 1]
                c_lo = m.th_lo[et - 1] if c_lo_on else Float64(0.0)
                c_hi_on = m.th_has_hi[et - 1]
                c_hi = m.th_hi[et - 1] if c_hi_on else Float64(0.0)
                c_fix = m.th_fix[et - 1]
            elif kind == E_THETAPOW or kind == E_IND:
                c_lo_on = m.th_has_lo[et - 1] and m.th_lo[et - 1] > Float64(0.0)
                c_lo = identical_log64(m.th_lo[et - 1]) if c_lo_on else Float64(0.0)
                c_hi_on = m.th_has_hi[et - 1] and m.th_hi[et - 1] > Float64(0.0)
                c_hi = identical_log64(m.th_hi[et - 1]) if c_hi_on else Float64(0.0)
                c_fix = m.th_fix[et - 1]
            else:
                c_fix = m.th_fix[et - 1]
                if m.th_has_lo[et - 1] and m.th_lo[et - 1] > Float64(0.0) or m.th_has_hi[et - 1]:
                    m.notes.append("THETA(" + String(et) + ")'s bounds are not held by the estimator (an IF branch is "
                                   "the ratio of two THETAs); the fitted value is checked against them")
            m.c_has_lo.append(c_lo_on)
            m.c_lo.append(c_lo)
            m.c_has_hi.append(c_hi_on)
            m.c_hi.append(c_hi)
            m.c_fixed.append(c_fix)
    # every $PK symbol is used
    for s in range(len(pk.name)):  # cpu-route: control-stream symbols
        var kd = pk.kind[s]
        if kd == SY_DERIVED and not pk.used[s]:
            m.notes.append(pk.name[s] + " (line " + String(pk.line[s] + 1) + ") is a variable of the data items only: "
                           "not part of the model and not an output of the estimator")
        if (kd == SY_TV or kd == SY_PARAM or kd == SY_MU or kd == SY_RATIO or kd == SY_REF) and not pk.used[s]:
            _refuse(m, pk.line[s], (pk.name[s] if pk.name[s] != "" else String("a typical value")) + " is defined "
                    "but not used by ADVAN" + String(m.advan) + " TRANS" + String(m.trans))
    # OMEGA: each ETA enters exactly one parameter; 0 FIX holds an ETA at zero
    var eta_param = List[Int](length=m.n_eta, fill=-1)
    for k in range(kk):  # cpu-route: control-stream symbols (the catalogue's parameters)
        var j = role_eta[k]
        if j == 0:
            continue
        if j > m.n_eta:
            _refuse(m, pk.line[role_sym[k]], "ETA(" + String(j) + ") has no $OMEGA entry")
        if eta_param[j - 1] >= 0:
            _refuse(m, pk.line[role_sym[k]], "ETA(" + String(j) + ") enters two parameters")
        eta_param[j - 1] = k
    var om_line = m.rec_first[_first_record(m, REC_OMEGA)]
    var q = 0
    var blocks_used = 0
    var block_of_eta = List[Int](length=m.n_eta, fill=-1)
    for j in range(m.n_eta):  # cpu-route: control-stream values (the ETAs)
        var fb = -1
        var d = _diag_value(m.ob_size, m.ob_vals, j, fb)
        block_of_eta[j] = fb
        var absent = (not m.ob_block[fb]) and m.ob_fix[fb] and d == Float64(0.0)
        if eta_param[j] < 0:
            _refuse(m, om_line, "ETA(" + String(j + 1) + ") has an $OMEGA entry but enters no parameter")
        if absent:
            m.eta_our.append(-1)
            m.notes.append("OMEGA(" + String(j + 1) + "," + String(j + 1) + ") = 0 FIX: " + theirs[eta_param[j]]
                           + " has no random effect")
            continue
        # lane pmx-gaps-2: OMEGA FIX is held by the estimator (omega_fixed: per variance of a diagonal OMEGA, or the
        # whole full block, set after the block shape is known below)
        m.om_fixed.append(m.ob_fix[fb])
        if not (d > Float64(0.0)):
            _refuse(m, m.rec_first[m.ob_rec[fb]], "OMEGA(" + String(j + 1) + "," + String(j + 1) + ") must be "
                    "positive")
        m.eta_our.append(q)
        m.eta_names.append(ours[eta_param[j]])
        var ek = role_ek[eta_param[j]]
        m.eta_models.append(String("exponential") if ek == ETA_KIND_EXP else (
            String("additive") if ek == ETA_KIND_ADD else String("proportional")))
        q += 1
    if q < 1:
        _refuse(m, om_line, "no estimated random effect: the estimator needs at least one")
    if q > MQ:
        _refuse(m, om_line, String(q) + " random effects: the estimator takes at most " + String(MQ))
    var n_block = 0
    var big = -1
    for b in range(len(m.ob_size)):  # cpu-route: control-stream values (the OMEGA blocks)
        if m.ob_block[b] and m.ob_size[b] > 1:
            n_block += 1
            big = b
        elif m.ob_block[b] and m.ob_size[b] == 1:
            blocks_used += 1
    if n_block > 1 or (n_block == 1 and m.ob_size[big] != q):
        _refuse(m, om_line, "OMEGA blocks that cover only some of the random effects: the estimator takes a "
                "diagonal OMEGA or one full block of every estimated ETA")
    m.omega_full = n_block == 1
    if m.omega_full:
        # lane pmx-gaps-2: a full block is fixed whole ($OMEGA BLOCK(n) FIX); its per-ETA flags all say so
        m.om_block_fixed = m.ob_fix[big]
        m.om_fixed = List[Bool]()
        var start = 0
        var off = 0
        for b in range(big):  # cpu-route: control-stream values (the earlier blocks)
            start += m.ob_size[b]
            off += m.ob_size[b] * (m.ob_size[b] + 1) // 2
        for a_ in range(q):  # cpu-route: control-stream values (the block's rows)
            for b_ in range(q):  # cpu-route: control-stream values (the block's columns)
                var i = a_ if a_ >= b_ else b_
                var j = b_ if a_ >= b_ else a_
                m.omega.append(m.ob_vals[off + i * (i + 1) // 2 + j])
        _ = start
    else:
        for j in range(m.n_eta):  # cpu-route: control-stream values (the ETAs)
            if m.eta_our[j] >= 0:
                var fb = -1
                m.omega.append(_diag_value(m.ob_size, m.ob_vals, j, fb))
    # SIGMA and the error model
    var sg_line = m.rec_first[_first_record(m, REC_SIGMA)]
    for b in range(len(m.sb_size)):  # cpu-route: control-stream values (the SIGMA blocks)
        if m.sb_size[b] > 1:
            _refuse(m, sg_line, "a SIGMA block: the estimator's residual errors are independent")
    m.eps_sig = List[Int](length=m.n_eps, fill=-1)
    var y_line = pk.y_line
    if pk.y_kind == 1:
        m.err_w = False
        var used = 0
        if pk.y_add != 0:
            used += 1
        if pk.y_prop != 0:
            used += 1
        for e in [pk.y_add, pk.y_prop]:  # cpu-route: the two EPS of the error model
            if e != 0 and (e > m.n_eps):
                _refuse(m, y_line, "EPS(" + String(e) + ") has no $SIGMA entry")
        if m.n_eps != used:
            _refuse(m, sg_line, "$SIGMA has " + String(m.n_eps) + " entries; Y uses " + String(used) + " EPS")
        for e in range(m.n_eps):  # cpu-route: control-stream values (the EPS)
            if not (m.sb_vals[e] > Float64(0.0)):
                _refuse(m, sg_line, "SIGMA(" + String(e + 1) + "," + String(e + 1) + ") must be positive")
        if pk.y_add != 0 and pk.y_prop != 0:
            m.error_word = String("combined")
            m.sigma.append(m.sb_vals[pk.y_add - 1])
            m.sigma.append(m.sb_vals[pk.y_prop - 1])
            m.eps_sig[pk.y_add - 1] = 0
            m.eps_sig[pk.y_prop - 1] = 1
        elif pk.y_add != 0:
            m.error_word = String("additive")
            m.sigma.append(m.sb_vals[pk.y_add - 1])
            m.eps_sig[pk.y_add - 1] = 0
        else:
            m.error_word = String("proportional")
            m.sigma.append(m.sb_vals[pk.y_prop - 1])
            m.eps_sig[pk.y_prop - 1] = 0
        # lane pmx-gaps-2: SIGMA FIX is held by the estimator (sigma_fixed, the estimator's sigma order)
        m.sg_fixed = List[Bool](length=len(m.sigma), fill=False)
        for e in range(m.n_eps):  # cpu-route: control-stream values (the EPS)
            if m.sb_fix[e]:
                m.sg_fixed[m.eps_sig[e]] = True
    else:
        m.err_w = True
        var w = pk.y_w
        if m.n_eps != 1 or pk.y_weps != 1:
            _refuse(m, y_line, "a W form takes one EPS(1) and one $SIGMA entry")
        if not m.sb_fix[0]:
            _refuse(m, sg_line, "a W form of THETAs needs $SIGMA FIX (THETA and SIGMA together are not identifiable)")
        if not (m.sb_vals[0] > Float64(0.0)):
            _refuse(m, sg_line, "SIGMA(1,1) must be positive")
        m.w_s = m.sb_vals[0]
        var wl = pk.line[w]
        var add = pk.wadd[w]
        var prop = pk.wprop[w]
        var ia = len(m.sigma)
        if add != 0:
            _use_theta(m, add, wl, TH_W_ADD, -1, ia, "additive residual standard deviation (W)")
            var v = m.th_init[add - 1]
            if v == Float64(0.0):
                _refuse(m, wl, "THETA(" + String(add) + ") of W must not start at 0")
            m.sigma.append(v * v * m.w_s)
        if prop != 0:
            _use_theta(m, prop, wl, TH_W_PROP, -1, len(m.sigma), "proportional residual standard deviation (W)")
            var v = m.th_init[prop - 1]
            if v == Float64(0.0):
                _refuse(m, wl, "THETA(" + String(prop) + ") of W must not start at 0")
            m.sigma.append(v * v * m.w_s)
        m.error_word = String("combined") if (add != 0 and prop != 0) else (
            String("additive") if add != 0 else String("proportional"))
        if pk.wsum[w]:
            # lane pmx-gaps-2: W = THETA(a) + THETA(b)*F, sd = sqrt(SIGMA) (THETA(a) + THETA(b) F): the estimator's
            # 'combined1' with sigma = [THETA(a)**2 SIGMA, THETA(b)**2 SIGMA] (the same squares as above)
            m.error_word = String("combined1")
        # lane pmx-gaps-2: a W THETA FIX holds its residual variance (sigma_fixed)
        m.sg_fixed = List[Bool]()
        if add != 0:
            m.sg_fixed.append(m.th_fix[add - 1])
        if prop != 0:
            m.sg_fixed.append(m.th_fix[prop - 1])
        m.notes.append("W with $SIGMA " + _fmt(m.w_s) + " FIX: the estimator estimates the residual variance "
                       "THETA**2 * SIGMA; the THETA is reported as its square root (positive)")
    if pk.y_log:
        # `_error_y` admitted the additive forms alone
        m.error_word = String("log_additive")
    for s in range(len(pk.name)):  # cpu-route: control-stream symbols ($ERROR's W)
        if pk.kind[s] == SY_W and not pk.used[s]:
            _refuse(m, pk.line[s], pk.name[s] + " is defined but not used in Y")
    # every THETA has a role
    for i in range(len(m.th_init)):  # cpu-route: control-stream values (the THETAs)
        if m.th_role[i] == 0:
            _refuse(m, m.rec_first[_first_record(m, REC_THETA)], "THETA(" + String(i + 1) + ") is not used by a "
                    "recognised form")


def _table_records(mut m: NmModel, pk: _Pk) raises:
    var ti = 0
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records ($TABLE records)
        if m.rec_kind[r] != REC_TABLE:
            continue
        var t = _rtokens(m, r)
        var file = String("")
        var i = 0
        var noted = False
        var unproduced = List[String]()
        while i < len(t.up):  # cpu-route: control-stream tokens ($TABLE's items)
            var w = t.up[i]
            var line = t.line[i]
            if w == "FILE" and i + 2 < len(t.up) and t.up[i + 1] == "=":
                file = t.raw[i + 2]
                i += 3
                continue
            if ((w == "FORMAT" or w == "ESAMPLE" or w == "SEED" or w == "RFORMAT" or w == "LFORMAT" or w == "VARCALC"
                    or w == "NPDTYPE" or w == "CLOCKSEED") and i + 2 < len(t.up) and t.up[i + 1] == "="):
                i += 3
                noted = True
                continue
            if (w == "NOPRINT" or w == "PRINT" or w == "ONEHEADER" or w == "NOHEADER" or w == "NOAPPEND"
                    or w == "FIRSTONLY" or w == "ONEHEADERALL" or w == "NOTITLE" or w == "NOLABEL" or w == "NOFORWARD"
                    or w == "FORWARD" or w == "WRESCHOL" or w == "NOSUB" or w == "APPEND"):
                noted = True
                i += 1
                continue
            # an item, its column label, and (LABEL=SOURCE) the quantity it shows
            var label = w
            var item = w
            if i + 2 < len(t.up) and t.up[i + 1] == "=":
                item = t.up[i + 2]
                i += 2
            elif w == "ETA" and i + 3 < len(t.up) and t.up[i + 1] == "(" and t.up[i + 3] == ")":
                item = String("ETA") + t.up[i + 2]
                label = item
                i += 3
            for j in range(len(m.rp_name)):  # cpu-route: control-stream symbols ($ABBREVIATED REPLACE names)
                if m.rp_name[j] == item and m.rp_kind[j] == N_ETA:
                    item = String("ETA") + String(m.rp_idx[j])
            var src = String("")
            var ib = _bytes(item)
            if item == "PRED":
                src = String("pred_")
            elif item == "IPRED" or item == "CIPRED" or item == "CIPREDI" or (pk.ipred != "" and item == pk.ipred):
                src = String("ipred_")
            elif item == "CWRES" or item == "CWRESI":
                src = String("cwres_")
            elif item == "IWRES" or item == "CIWRES" or item == "CIWRESI" or (pk.iwres != "" and item == pk.iwres):
                src = String("iwres_")
            elif _starts(item, String("ETA")) and len(ib) > 3 and _is_digit(ib[3]):
                var v = Float64(0.0)
                if _number(_text(ib, 3, len(ib)), v) != 1 or Int(v) < 1 or Int(v) > m.n_eta:
                    _refuse(m, line, "the $TABLE item " + item + " names no ETA of $OMEGA")
                var e = m.eta_our[Int(v) - 1]
                src = String("eta_[:, ") + String(e) + "]" if e >= 0 else String("0 (OMEGA 0 FIX)")
            elif _is_input(m, item):
                src = String("input ") + _input_label(m, item)
            else:
                # not an output of the estimator (an individual parameter, RES, WRES, NPDE, a derived variable):
                # listed with no source, and named in a note
                unproduced.append(label)
            m.tb_item.append(label)
            m.tb_src.append(src)
            m.tb_of.append(ti)
            i += 1
        if noted:
            m.notes.append("$TABLE (line " + String(m.rec_first[r] + 1) + "): the outputs are returned as arrays; "
                           "the file and format options are not acted on")
        if len(unproduced) > 0:
            var names = String("")
            for j in range(len(unproduced)):  # cpu-route: control-stream tokens (the table's unproduced items)
                names += (", " if j > 0 else "") + unproduced[j]
            m.notes.append("$TABLE (line " + String(m.rec_first[r] + 1) + "): " + names + " are not outputs of the "
                           "estimator (its per-record outputs are pred_, ipred_, iwres_, cwres_ and eta_); not produced")
        m.tbl_file.append(file)
        ti += 1


def nmtran_parse(text: String, base_dir: String) raises -> NmModel:
    """Parse a control stream (module docstring); a refusal raises "ValueError: NM-TRAN line n: ..." with the text."""
    var m = NmModel()
    _split_lines(m, text)
    if len(m.rec_kind) == 0:
        raise Error("ValueError: NM-TRAN: the text holds no record ($PROBLEM, $INPUT, ...)")
    for kind in [REC_INPUT, REC_DATA, REC_SUB, REC_PK, REC_ERROR, REC_THETA, REC_OMEGA, REC_SIGMA]:
        var n = _count_records(m, kind)  # cpu-route: the required records
        if n == 0:
            var names: List[String] = ["", "$PROBLEM", "$INPUT", "$DATA", "$SUBROUTINES", "$PK", "$ERROR", "$THETA",
                                       "$OMEGA", "$SIGMA"]
            raise Error("ValueError: NM-TRAN: the control stream has no " + names[kind] + " record")
        if n > 1 and (kind == REC_INPUT or kind == REC_DATA or kind == REC_SUB or kind == REC_PK or kind == REC_ERROR):
            _refuse(m, m.rec_first[_first_record(m, kind)], "a second record of this kind")
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records
        var k = m.rec_kind[r]
        if k == REC_PROBLEM:
            if m.problem == "":
                m.problem = _strip(m.code[m.rec_first[r]])
            for li in range(m.rec_first[r] + 1, m.rec_last[r]):  # cpu-route: the record's further lines
                if len(_bytes(_strip(m.code[li]))) > 0:
                    _refuse(m, li, "$PROBLEM holds one line")
        elif k == REC_SIZES:
            m.notes.append("$SIZES (line " + String(m.rec_first[r] + 1) + ") is ignored: NONMEM's array sizes have "
                           "no meaning here")
    _input_record(m, _first_record(m, REC_INPUT))
    _data_record(m, _first_record(m, REC_DATA), base_dir)
    _sub_record(m, _first_record(m, REC_SUB))
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records (THETA, OMEGA, SIGMA in order)
        if m.rec_kind[r] == REC_THETA:
            _theta_record(m, r)
        elif m.rec_kind[r] == REC_OMEGA:
            _matrix_record(m, r, True)
        elif m.rec_kind[r] == REC_SIGMA:
            _matrix_record(m, r, False)
    for r in range(len(m.rec_kind)):  # cpu-route: control-stream records ($ABBREVIATED, before the code)
        if m.rec_kind[r] == REC_ABBR:
            _abbr_record(m, r)
    var a = _Ast()
    var pk = _Pk()
    var pst = _code_stmts(m, _first_record(m, REC_PK), a)
    _pk_record(m, pk, a, pst)
    var est = _code_stmts(m, _first_record(m, REC_ERROR), a)
    _error_record(m, pk, a, est)
    _resolve(m, pk, a)
    _est_records(m)
    _cov_record(m)
    _table_records(m, pk)
    return m^


# ------------------------------------------------------------------------------------------------ back to NONMEM


def nmtran_report(m: NmModel, rep: List[Float64], se: List[Float64], cov: List[Float64], om: List[Float64],
                  om_se: List[Float64], p: Int) -> NmReport:
    """The fitted values in NONMEM's order and scale. `rep`, `se` are the estimator's reported vector and its
    standard errors (THETA, covariate THETAs, OMEGA's parameters, SIGMA; nlme/driver.mojo `nlme_reported`), `cov`
    their covariance (p x p), `om` / `om_se` OMEGA and its standard errors (q x q). Standard errors of transformed
    THETAs are by the delta method."""
    var rp = NmReport()
    var nan0 = nan_f64()
    # without the covariance step the standard errors and the covariance may be absent: NaN standard errors
    var se_ = se.copy()
    while len(se_) < p:  # cpu-route: the parameter vector (model size)
        se_.append(nan0)
    var cov_ = cov.copy()
    while len(cov_) < p * p:  # cpu-route: the covariance entries (model size)
        cov_.append(nan0)
    return _report(m, rep, se_, cov_, om, om_se, p, rp^)


def nmtran_dirname(path: String) -> String:
    """The directory of a control stream's path ("" for a bare file name or a path outside ASCII)."""
    var b = _bytes(path)
    var last = -1
    for i in range(len(b)):  # cpu-route: a path's bytes
        if b[i] > 126:
            return String("")
        if b[i] == 47:
            last = i
    if last < 0:
        return String("")
    if last == 0:
        return String("/")
    return _text(b, 0, last)


def _report(m: NmModel, rep: List[Float64], se: List[Float64], cov: List[Float64], om: List[Float64],
            om_se: List[Float64], p: Int, var rp: NmReport) -> NmReport:
    var k = len(m.theta)
    var c = len(m.cv_param)
    var q = len(m.eta_names)
    var nom = q + (q * (q - 1)) // 2 if m.omega_full else q
    var sg = k + c + nom
    var nan = nan_f64()
    for i in range(len(m.th_init)):  # cpu-route: the THETAs (model size)
        var role = m.th_role[i]
        var v = nan
        var s = nan
        if role == TH_STRUCT:
            v = rep[m.th_k[i]]
            s = se[m.th_k[i]]
        elif role == TH_STRUCT_LOG:
            v = identical_log64(rep[m.th_k[i]])
            s = se[m.th_k[i]] / rep[m.th_k[i]]
        elif role == TH_COV:
            v = rep[k + m.th_e[i]]
            s = se[k + m.th_e[i]]
        elif role == TH_COV_EXP:
            v = identical_exp64(rep[k + m.th_e[i]])
            s = v * se[k + m.th_e[i]]
        elif role == TH_ALT:
            var kb = m.th_k[i]
            var ke = k + m.th_e[i]
            var b = rep[kb]
            var g = identical_exp64(rep[ke])
            v = b * g
            # Every product is pinned: a fused multiply-add here would give the Mac host column other bits
            # than the Linux one. Same operations, same order.
            var cross = identical_mul64(identical_mul64(Float64(2.0), b), cov[kb * p + ke])
            var quad = identical_mul64(identical_mul64(b, b), cov[ke * p + ke])
            var var_ = identical_mul64(identical_mul64(g, g), cov[kb * p + kb] + cross + quad)
            s = sqrt(var_) if var_ >= Float64(0.0) else nan
        elif role == TH_W_ADD or role == TH_W_PROP:
            var sv = rep[sg + m.th_e[i]]
            v = sqrt(sv / m.w_s)
            s = se[sg + m.th_e[i]] / (Float64(2.0) * sqrt(sv * m.w_s))
        rp.theta.append(v)
        rp.theta_se.append(s)
        if m.th_has_lo[i] and not (v > m.th_lo[i]):
            rp.message += ("THETA(" + String(i + 1) + ") = " + _fmt(v) + " is not above its lower bound "
                           + _fmt(m.th_lo[i]) + ". ")
        if m.th_has_hi[i] and not (v < m.th_hi[i]):
            rp.message += ("THETA(" + String(i + 1) + ") = " + _fmt(v) + " is not below its upper bound "
                           + _fmt(m.th_hi[i]) + ". ")
    var ne = m.n_eta
    for i in range(ne):  # cpu-route: OMEGA's rows (model size)
        for j in range(ne):  # cpu-route: OMEGA's columns
            var a_ = m.eta_our[i]
            var b_ = m.eta_our[j]
            if a_ >= 0 and b_ >= 0:
                rp.omega.append(om[a_ * q + b_])
                rp.omega_se.append(om_se[a_ * q + b_])
            else:
                rp.omega.append(Float64(0.0))
                rp.omega_se.append(nan)
    var nps = m.n_eps
    for i in range(nps):  # cpu-route: SIGMA's rows (model size)
        for j in range(nps):  # cpu-route: SIGMA's columns
            if i != j:
                rp.sigma.append(Float64(0.0))
                rp.sigma_se.append(nan)
            elif m.err_w:
                rp.sigma.append(m.w_s)
                rp.sigma_se.append(nan)
            else:
                rp.sigma.append(rep[sg + m.eps_sig[i]])
                rp.sigma_se.append(se[sg + m.eps_sig[i]])
    return rp^


def _bound_text(m: NmModel, i: Int, lo: Bool) -> String:
    if lo:
        return _fmt(m.th_lo[i]) if m.th_has_lo[i] else String("-INF")
    return _fmt(m.th_hi[i]) if m.th_has_hi[i] else String("INF")


def _matrix_lines(sizes: List[Int], fixes: List[Bool], blocks: List[Bool], recs: List[Int], rec: Int, full: List[Float64],
                  n: Int, name: String) -> String:
    """The record(s) for the blocks of record `rec`, values from the n x n matrix `full`."""
    var s = String("")
    var start = 0
    var diag_open = False
    for b in range(len(sizes)):  # cpu-route: the blocks (model size)
        var sz = sizes[b]
        if recs[b] == rec:
            if blocks[b]:
                s += name + " BLOCK(" + String(sz) + ")" + (String(" FIX") if fixes[b] else String("")) + "\n"
                for i in range(sz):  # cpu-route: the block's rows
                    var row = String("")
                    for j in range(i + 1):  # cpu-route: the block's columns
                        row += " " + _fmt(full[(start + i) * n + start + j])
                    s += row + "\n"
            else:
                if not diag_open:
                    s += name + "\n"
                    diag_open = True
                s += " " + _fmt(full[start * n + start]) + (String(" FIX") if fixes[b] else String("")) + "\n"
        start += sz
    return s^


def nmtran_write(m: NmModel, rp: NmReport) -> String:
    """The control stream with $THETA, $OMEGA and $SIGMA holding the final estimates (bounds, FIX and block shapes as
    written; every other line unchanged)."""
    var s = String("")
    var done_theta = False
    for li in range(len(m.lines)):  # cpu-route: the control stream's lines
        var r = -1
        for x in range(len(m.rec_kind)):  # cpu-route: the records
            if li >= m.rec_first[x] and li < m.rec_last[x]:
                r = x
        var k = m.rec_kind[r] if r >= 0 else 0
        if k != REC_THETA and k != REC_OMEGA and k != REC_SIGMA:
            s += m.lines[li] + "\n"
            continue
        if li != m.rec_first[r]:
            continue
        if k == REC_THETA:
            if done_theta:
                continue
            done_theta = True
            s += "$THETA\n"
            for i in range(len(m.th_init)):  # cpu-route: the THETAs (model size)
                var v = _fmt(rp.theta[i])
                var nv = m.th_nval[i]
                var item = v
                if nv == 2:
                    item = "(" + _bound_text(m, i, True) + ", " + v + ")"
                elif nv == 3:
                    item = "(" + _bound_text(m, i, True) + ", " + v + ", " + _bound_text(m, i, False) + ")"
                if m.th_fix[i]:
                    item += " FIX"
                var label = m.th_label[i]
                s += " " + item + " ; THETA(" + String(i + 1) + ")" + ((" " + label) if label != "" else String("")) + "\n"
        elif k == REC_OMEGA:
            s += _matrix_lines(m.ob_size, m.ob_fix, m.ob_block, m.ob_rec, r, rp.omega, m.n_eta, String("$OMEGA"))
        else:
            s += _matrix_lines(m.sb_size, m.sb_fix, m.sb_block, m.sb_rec, r, rp.sigma, m.n_eps, String("$SIGMA"))
    return s^
