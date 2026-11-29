# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fixed layouts of the nonlinear mixed-effects family (lane nlme-1): the
model catalogue's codes, the estimation methods, the typed spec words every
body reads, the record words, the outer parameter vector and the per-record
scratch. One file, read by the host column, the device kernels, the door and
the native check. Typed Mojo only (no Python import).

THE OUTER PARAMETER VECTOR `phi` (what the outer optimiser moves):

    [0, K)                log THETA of each structural parameter (positive)
    [K, K + C)            the covariate-effect THETAs, unconstrained
    [K + C, K + C + NOM)  OMEGA = L L' by its Cholesky factor L: the log of each
                          diagonal entry (q of them), then, for a full OMEGA,
                          the strict lower entries row by row (a = 1..q-1,
                          b = 0..a-1)
    [K + C + NOM, P)      SIGMA by the log of each residual standard deviation:
                          additive -> [log sd_add], proportional -> [log sd_prop],
                          combined -> [log sd_add, log sd_prop]

The reported THETA, OMEGA and SIGMA (variances, as NONMEM reports them) are
functions of phi (nlme/driver.mojo `nlme_reported`).
"""

# ---- limits (the per-subject bodies keep these sizes in registers / local memory)
comptime MK = 5      # structural parameters of the largest catalogue model
comptime MQ = 5      # random effects (etas)
comptime MC = 8      # covariate effects
comptime MZ = MK + MC + MQ   # 18: log thetas, covariate thetas, etas
comptime MZF = MK + MC       # 13: the outer parameters predictions depend on
comptime MNOM = 15   # OMEGA parameters of a full 5 x 5 block
comptime MP = MK + MC + MNOM + 2  # 30 outer parameters at most
comptime MH = 15     # packed upper triangle of a 5 x 5 Hessian

# ---- the catalogue (NONMEM ADVAN numbering of the compartments)
comptime MODEL_ONE_CMT = 1        # ADVAN1: CL, V           (CMT 1 central)
comptime MODEL_ONE_CMT_ORAL = 2   # ADVAN2: KA, CL, V       (CMT 1 depot, 2 central)
comptime MODEL_TWO_CMT = 3        # ADVAN3: CL, V1, Q, V2   (CMT 1 central)
comptime MODEL_TWO_CMT_ORAL = 4   # ADVAN4: KA, CL, V1, Q, V2 (CMT 1 depot, 2 central)

# ---- estimation methods
comptime METHOD_FO = 0
comptime METHOD_FOCE = 1
comptime METHOD_FOCEI = 2
# lane nlme-2: Laplace (NONMEM METHOD=COND LAPLACIAN INTERACTION): the full
# Hessian of the individual objective in eta. Its own objective variant
# (nlme/subject.mojo `nlme_subject_objective[LAPLACE=True]`, selected once per
# fit by the backends), so the three methods above run the code they ran.
comptime METHOD_LAPLACE = 3
# SAEM and importance sampling are later methods: a new code takes the next
# number, and the subject body's method switch gains one arm tested after these.
# SAEM (lane saem-1) takes 4, after Laplace's 3 (lane nlme-2), and never reaches
# the subject body's switch: the door routes it to its own driver
# (nlme/saem_driver.mojo) before any FO / FOCE / FOCEI / Laplace code runs.
comptime METHOD_SAEM = 4

# ---- covariance step forms (NONMEM $COVARIANCE MATRIX=; lane nlme-2)
comptime COVMAT_SANDWICH = 0   # the default: R^-1 S R^-1
comptime COVMAT_R = 1          # MATRIX=R: 2 R^-1
comptime COVMAT_S = 2          # MATRIX=S: 4 S^-1

# ---- residual error models
comptime ERROR_ADDITIVE = 0
comptime ERROR_PROPORTIONAL = 1
comptime ERROR_COMBINED = 2

# ---- random-effect forms
comptime ETA_EXPONENTIAL = 0   # P = TV * exp(eta)
comptime ETA_ADDITIVE = 1      # P = TV + eta
comptime ETA_PROPORTIONAL = 2  # P = TV * (1 + eta)

# ---- covariate-effect formula codes (TV = THETA * prod over effects)
comptime COV_POWER = 0         # (x / ref) ** theta
comptime COV_EXPONENTIAL = 1   # exp(theta * (x - ref))
comptime COV_LINEAR = 2        # 1 + theta * (x - ref)

# ---- spec words (Int32)
comptime SP_MODEL = 0
comptime SP_METHOD = 1
comptime SP_ERROR = 2
comptime SP_K = 3
comptime SP_Q = 4
comptime SP_C = 5
comptime SP_OMFULL = 6
comptime SP_NSIG = 7
comptime SP_P = 8
comptime SP_MAXINNER = 9
comptime SP_NCOV = 10
comptime SP_ZF = 11
comptime SP_NOM = 12
comptime SP_ETA_OF = 13        # MK words: eta index of parameter k, -1 for none
comptime SP_ETA_KIND = 18      # MK words
comptime SP_COV_PARAM = 23     # MC words
comptime SP_COV_COL = 31       # MC words
comptime SP_COV_KIND = 39      # MC words
comptime SPEC_WORDS = 48

# ---- float spec words
comptime FS_COV_REF = 0        # MC words
comptime FS_INNER_TOL = 8
comptime FSPEC_WORDS = 16

# ---- record words, after admission (records sorted by subject, then time). The first four words of each row are
# the dosing-event engine's (pkpd/engine.mojo `pk_record_read`: TIME, AMT, RATE, II and EVID, CMT, SS, ADDL), which
# reads them at these strides (lane pkpd-unify-1); word 5 is the subject ID (nlme/records.mojo).
comptime RF_TIME = 0
comptime RF_AMT = 1
comptime RF_RATE = 2
comptime RF_II = 3
comptime RF_DV = 4
comptime RF_STRIDE = 6
comptime RI_EVID = 0           # normalised: 0 observation, 1 dose, 2 other, 3 reset, 4 reset and dose
comptime RI_CMT = 1            # normalised dose compartment, 1-based: an oral model's depot 1, central 2; an IV
                               # model's central 1; 0 on a row that is not a dose
comptime RI_SS = 2
comptime RI_ADDL = 3
# TOMBSTONE: RI_RESET (the sorted index of the record nlme-1's dose sum started at) deleted 2026-11-29 by lane
# pkpd-unify-1: the engine resets its own state at EVID 3 / 4 and SS = 1. Recoverable at dd1866cf39.
comptime RI_STRIDE = 4

comptime EVID_OBS = 0
comptime EVID_DOSE = 1
comptime EVID_OTHER = 2
comptime EVID_RESET = 3
comptime EVID_RESET_DOSE = 4

# ---- per-record scratch (float32 words; the objective's final pass)
comptime WS_STRIDE = 128
comptime W_F = 0               # f at the subject's eta
comptime W_F0 = 1              # f at eta = 0 (FO, FOCE: the residual variance's prediction)
comptime W_FZ = 2              # MZ words: df/dz
comptime W_FEZ = W_FZ + MZ     # MQ * MZ words: d2f / d eta_a dz (row a)
comptime W_F0Z = W_FEZ + MQ * MZ   # MZF words: df0/dz (FOCE)

# ---- per-subject output words: OFV_i, then dOFV_i / dphi (P <= 30 words), and
# in the last word the low part of OFV_i (its compensated sum, lane nlme-2): the
# subject tree sums that word together with the rounding errors of word 0's
# own tree (nlme/reduce.mojo `red_chunk_lo`), so OFV = sum[0] + sum[OUT_LO]
# carries no rounding of the sum over subjects.
comptime OUT_STRIDE = 32
comptime OUT_LO = OUT_STRIDE - 1

# ---- shrinkage sums per subject (nlme/diagnostics.mojo nlme_subject_stats): 3 + 2q words
comptime ST_STRIDE = 16

# ---- diagnostics words per record (nlme/subject.mojo nlme_subject_diagnostics)
comptime DG_PRED = 0
comptime DG_IPRED = 1
comptime DG_IWRES = 2
comptime DG_CWRES = 3
comptime DG_STRIDE = 4


@always_inline
def model_params(model: Int) -> Int:
    """Structural parameter count of a catalogue model (0 for an unknown code)."""
    if model == MODEL_ONE_CMT:
        return 2
    if model == MODEL_ONE_CMT_ORAL:
        return 3
    if model == MODEL_TWO_CMT:
        return 4
    if model == MODEL_TWO_CMT_ORAL:
        return 5
    return 0


@always_inline
def model_is_oral(model: Int) -> Bool:
    return model == MODEL_ONE_CMT_ORAL or model == MODEL_TWO_CMT_ORAL


@always_inline
def omega_params(q: Int, full: Bool) -> Int:
    return q + (q * (q - 1)) // 2 if full else q


@always_inline
def sigma_params(error: Int) -> Int:
    return 2 if error == ERROR_COMBINED else 1


@always_inline
def hix(i: Int, j: Int) -> Int:
    """Packed index of (i, j) in the upper triangle of a 5 x 5 symmetric
    matrix (row-major over i <= j)."""
    var a = i if i <= j else j
    var b = j if i <= j else i
    return a * MK - (a * (a - 1)) // 2 + (b - a)


# ---- third derivatives (lane nlme-2): the packed i <= j <= k entries of a
# symmetric 5 x 5 x 5 tensor, 35 of them, held in a 64-lane SIMD (nlme/jet.mojo)
comptime MT = 35
comptime T3 = 64


@always_inline
def h3ix(i: Int, j: Int, k: Int) -> Int:
    """Packed index of (i, j, k) among the sorted triples a <= b <= c of
    range(MK), lexicographic: the triples with a smaller first index, then the
    packed upper-triangle index of (b - a, c - a) in size MK - a."""
    var a = min(i, min(j, k))
    var c = max(i, max(j, k))
    var b = i + j + k - a - c
    var off = 0
    for x in range(a):
        off += ((MK - x) * (MK - x + 1)) // 2
    var n = MK - a
    var bb = b - a
    var cc = c - a
    return off + bb * n - (bb * (bb - 1)) // 2 + (cc - bb)
