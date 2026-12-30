# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from std.sys.compile import is_defined

# ---- limits (the per-subject bodies keep these sizes in registers / local memory)
#
# THE DERIVATIVE WIDTH K (lane pmx-gaps-1): a compile-time setting per structural model. The jets
# (nlme/jet.mojo `JetN[K, T]`), the per-subject arrays and the per-record scratch are laid out for K
# structural parameters. The one- and two-compartment models (codes 1-4, at most 5 parameters) run K = MK = 5,
# exactly the sizes and the derivative work they ran before the width existed; the three-compartment models
# (codes 5, 6: 6 or 7 parameters) run K = MK3 = 7 (`model_width`). The columns pick the instantiation once per
# public call (nlme/host_column.mojo, nlme/device_column.mojo); nothing inside a loop tests the width.
comptime MK = 5      # structural parameters of the one- and two-compartment models (their width)
comptime MK3 = 7     # the three-compartment models' width
comptime MKMAX = 8   # spec slots per structural parameter (eta index, eta kind): every width fits
# lane pmx-gaps-2: THE EXTENDED WIDTH. A fit that asks for what the first two widths do not compile -- the combined
# error with standard deviations adding (ERROR_COMBINED1), the absorption lag time ALAG1 or the bioavailability F1
# as estimated parameters (SP_ALAG_K, SP_F_K), or (lane w802) the modelled infusion rate R1 or duration D1 (SP_R_K,
# SP_D_K) -- runs at width MKX (spec word SP_EXT set; the columns pick it once
# per public call). Only the MKX instantiation compiles that code (`comptime if K == MKX`), so a fit at MK or MK3
# runs exactly the code it ran before; MKX holds up to 8 structural parameters (a model's own plus ALAG1, F1, R1,
# D1).
comptime MKX = 8
comptime MQ = 5      # random effects (etas)
comptime MC = 8      # covariate effects
comptime MZ = MK + MC + MQ   # 18: log thetas, covariate thetas, etas (width MK; `nlme_mz(K)` in general)
comptime MZF = MK + MC       # 13: the outer parameters predictions depend on (width MK; `nlme_mzf(K)`)
comptime MNOM = 15   # OMEGA parameters of a full 5 x 5 block
comptime MP = 30     # outer parameters at most, every width (the per-subject output row holds 1 + MP + its low word)
comptime MH = 15     # packed upper triangle of a 5 x 5 Hessian

# ---- the catalogue (NONMEM ADVAN numbering of the compartments)
comptime MODEL_ONE_CMT = 1        # ADVAN1: CL, V           (CMT 1 central)
comptime MODEL_ONE_CMT_ORAL = 2   # ADVAN2: KA, CL, V       (CMT 1 depot, 2 central)
comptime MODEL_TWO_CMT = 3        # ADVAN3: CL, V1, Q, V2   (CMT 1 central)
comptime MODEL_TWO_CMT_ORAL = 4   # ADVAN4: KA, CL, V1, Q, V2 (CMT 1 depot, 2 central)
# lane pmx-gaps-1: the three-compartment closed forms (width MK3)
comptime MODEL_THREE_CMT = 5      # ADVAN11: CL, V1, Q2, V2, Q3, V3          (CMT 1 central)
comptime MODEL_THREE_CMT_ORAL = 6 # ADVAN12: KA, CL, V1, Q2, V2, Q3, V3      (CMT 1 depot, 2 central)
# lane pmx-gaps-2: the same six models parameterised by their rate constants (NONMEM's TRANS1: the elimination
# rate K and the transfer rates, with the central volume as the scale), and the one-compartment models by K and CL
# (V = CL / K: nlme's SSfol, the NONMEM theophylline $PRED form). Odd codes are IV, even codes oral, as above
# (`model_is_oral`); each is the same closed form, its parameters mapped to the clearance form's once per subject
# pass in nlme/pk.mojo `pk_modes` (arms tested after the six above).
comptime MODEL_ONE_CMT_RATE = 7         # K, V
comptime MODEL_ONE_CMT_ORAL_RATE = 8    # KA, K, V
comptime MODEL_TWO_CMT_RATE = 9         # K, V1, K12, K21
comptime MODEL_TWO_CMT_ORAL_RATE = 10   # KA, K, V1, K12, K21
comptime MODEL_THREE_CMT_RATE = 11      # K, V1, K12, K21, K13, K31
comptime MODEL_THREE_CMT_ORAL_RATE = 12 # KA, K, V1, K12, K21, K13, K31
comptime MODEL_ONE_CMT_KCL = 13         # K, CL
comptime MODEL_ONE_CMT_ORAL_KCL = 14    # KA, K, CL

# ---- estimation methods
comptime METHOD_FO = 0
comptime METHOD_FOCE = 1
comptime METHOD_FOCEI = 2
# lane nlme-2: Laplace (NONMEM METHOD=COND LAPLACIAN INTERACTION): the full
# Hessian of the individual objective in eta (nlme/laplace_hd.mojo).
comptime METHOD_LAPLACE = 3
# EVERY METHOD IS DIRECTIONAL PASSES (lanes laplace-scratch-1/2, nlme-passes-1; Andrew, 2026-12-01: "if it is smaller
# or much smaller just replace it"): FO, FOCE, FOCEI (nlme/passes.mojo), Laplace (nlme/laplace_hd.mojo) and SAEM
# (nlme/saem.mojo) compute every derivative as a directional derivative of an eight-word number (nlme/hd.mojo) through
# the one catalogue (nlme/pk.mojo): the same few kernels at every width.
# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: the jets over the structural parameters (nlme/jet.mojo, the jet catalogue, the jet objective), and
# with them the jet Laplace's define MOJOLEARN_NLME_LAPLACE (`NLME_LAPLACE_BUILT`, `NLME_LAPLACE_REFUSAL`) and the
# A/B define MOJOLEARN_NLME_FAST_PASSES (`NLME_PASSES`, never merged); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


@always_inline
def nlme_removed_defines():
    """The refusal of the family's removed experiment defines (docs/TOMBSTONES.md), instantiated by both backends."""
    comptime assert not is_defined["MOJOLEARN_NLME_LAPLACE"](), "removed 2026-12-01 (lane nlme-passes-1; replaced on size by Andrew's direction): MOJOLEARN_NLME_LAPLACE built the third-order jet Laplace (8.5 / 38 / 54 MB of Metal code a kernel); every NLME method is the directional passes (nlme/passes.mojo, nlme/laplace_hd.mojo). Restore: docs/TOMBSTONES.md, MOJOLEARN_NLME_JETS"


# SAEM and importance sampling are later methods: a new code takes the next
# number, and the subject body's method switch gains one arm tested after these.
# SAEM (lane saem-1) takes 4, after Laplace's 3 (lane nlme-2), and never reaches
# the subject body's switch: the door routes it to its own driver
# (nlme/saem_driver.mojo) before any FO / FOCE / FOCEI / Laplace code runs.
comptime METHOD_SAEM = 4

# ---- the objective variants a backend instantiation compiles (lane nlme-light-1; nlme/host_backend.mojo
# NlmeHost[K, L], nlme/device_backend.mojo NlmeDevice[K, L]): both, chosen per evaluation by the spec's method (the
# native checks' form), the FO / FOCE / FOCEI objective only, or the Laplace objective only (the binary units).
comptime NLME_OBJ_BOTH = -1
comptime NLME_OBJ_PLAIN = 0
comptime NLME_OBJ_LAPLACE = 1

# ---- covariance step forms (NONMEM $COVARIANCE MATRIX=; lane nlme-2)
comptime COVMAT_SANDWICH = 0   # the default: R^-1 S R^-1
comptime COVMAT_R = 1          # MATRIX=R: 2 R^-1
comptime COVMAT_S = 2          # MATRIX=S: 4 S^-1
#: lane w1120c: no form of the covariance step and no constructor value (nlme/settings_words.mojo answers 0 .. 2): the
#: word the member sets on a request to ask a column's fit operation for THE DATA RUN at the fitted estimates in place
#: of a fit: the OFV's gradient in the observations and its derivative along each free estimate (nlme/driver.mojo
#: `nlme_data_derivative`; nlme/fit.mojo `nlme_fit_on` tests it once per call)
comptime COVMAT_DATA = 3

# ---- residual error models
comptime ERROR_ADDITIVE = 0
comptime ERROR_PROPORTIONAL = 1
comptime ERROR_COMBINED = 2      # variances add: V = a^2 + b^2 f^2 (NONMEM Y = F + F*EPS(1) + EPS(2); nlmixr2
                                 # 'combined2', its default)
# lane pmx-gaps-2: standard deviations add, V = (a + b f)^2 (nlmixr2 'combined1'; NONMEM Y = F + W*EPS(1) with
# W = THETA(a) + THETA(b)*F and $SIGMA 1 FIX). Width MKX only.
comptime ERROR_COMBINED1 = 3
# the additive error of the log-transformed prediction (NONMEM Y = LOG(F) + EPS(1), DV holding logs): a word of the
# settings only. nlme/settings.mojo turns it into ERROR_ADDITIVE with the spec word SP_LOG_F, so the residual model of
# every pass is the additive one and the dosing state hands over log f with its derivatives (nlme/pk.mojo `HdDose`)
comptime ERROR_LOG_ADDITIVE = 4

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
comptime SP_ETA_OF = 13        # MKMAX words: eta index of parameter k, -1 for none (lane pmx-gaps-1: MKMAX slots)
comptime SP_ETA_KIND = 21      # MKMAX words
comptime SP_COV_PARAM = 29     # MC words
comptime SP_COV_COL = 37       # MC words
comptime SP_COV_KIND = 45      # MC words
# lane pmx-gaps-2: the extended width's words (read only at width MKX)
comptime SP_EXT = 53           # 1: the fit runs at width MKX
comptime SP_ALAG_K = 54        # the structural parameter that is ALAG1 (the lag of doses into CMT 1), -1 for none
comptime SP_F_K = 55           # the structural parameter that is F1 (their bioavailability), -1 for none
# lane w802: the modelled rate and duration of infusions into CMT 1 (NONMEM's R1, D1: RATE -1 and RATE -2 records)
comptime SP_R_K = 56           # the structural parameter that is R1, -1 for none
comptime SP_D_K = 57           # the structural parameter that is D1, -1 for none
comptime SP_LOG_F = 58         # 1: the prediction is log f (the X variant's: nlme/column_route.mojo `nlme_records_x`)
comptime SPEC_WORDS = 59

# WHAT A HOST SPLIT'S UNIT COSTS, in the scalar operations of the one grain rule (core/host_predict_threads.mojo
# HOST_MIN_TASK_WORK): estimates from the bodies, never a data set's size. A record's part of one evaluation with
# derivatives: up to three modes advanced (an exponential each), the residual model and their eight derivative words.
# Its value alone is about a quarter. A subject's search takes some eight evaluations (Newton from a warm start, a
# halving or two, the polish); a subject's stage without records is products of 5 x 5 matrices with every parameter.
comptime NLME_RECORD_WORK = 1024
comptime NLME_VALUE_WORK = 256
comptime NLME_SEARCH_EVALS = 8
comptime NLME_SUBJECT_WORK = 1024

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
# The same layout at width K (lane pmx-gaps-1): the values above are width MK's (WS_STRIDE 128); width MK3's
# 2 + 20 + 5 x 20 + 15 = 137 words take a 144-word stride.


@always_inline
def nlme_mz(k: Int) -> Int:
    """Outer prediction parameters plus etas at width k (MZ for width MK)."""
    return k + MC + MQ


@always_inline
def nlme_w_fez(k: Int) -> Int:
    return W_FZ + nlme_mz(k)


comptime WS_STRIDE3 = 144   # the per-record scratch stride at width MK3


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
#: lane w1120c, THE DATA RUN's use of the same words (it runs no diagnostics; nlme/passes.mojo `pas_stage_data`,
#: nlme/laplace_hd.mojo `lap_stage_data`): d OFV / d DV of each record at the estimates; the difference of two points'
#: gradients over their step (one row of the mixed derivative); and Laplace's running sum over its passes
comptime DG_DATA_BASE = 0
comptime DG_DATA_DIFF = 1
comptime DG_DATA_SUM = 2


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
    if model == MODEL_THREE_CMT:
        return 6
    if model == MODEL_THREE_CMT_ORAL:
        return 7
    # lane pmx-gaps-2: the rate-constant forms (after the six above)
    if model == MODEL_ONE_CMT_RATE or model == MODEL_ONE_CMT_KCL:
        return 2
    if model == MODEL_ONE_CMT_ORAL_RATE or model == MODEL_ONE_CMT_ORAL_KCL:
        return 3
    if model == MODEL_TWO_CMT_RATE:
        return 4
    if model == MODEL_TWO_CMT_ORAL_RATE:
        return 5
    if model == MODEL_THREE_CMT_RATE:
        return 6
    if model == MODEL_THREE_CMT_ORAL_RATE:
        return 7
    return 0


@always_inline
def model_width(model: Int) -> Int:
    """The derivative width K a model runs at (lane pmx-gaps-1): MK for codes 1-4, MK3 for the
    three-compartment models (lane pmx-gaps-2: their rate-constant forms 11, 12 too)."""
    return MK3 if (model == MODEL_THREE_CMT or model == MODEL_THREE_CMT_ORAL or model == MODEL_THREE_CMT_RATE
                   or model == MODEL_THREE_CMT_ORAL_RATE) else MK


@always_inline
def nlme_dose_word(f_k: Int, r_k: Int, d_k: Int) -> Int:
    """Lane w802, the X variant of a pass (nlme/pk.mojo `HdWords`): the structural parameters that are F1, R1 and
    D1 (each -1 for none) as one word, each index + 1 in four bits; 0 for none of the three. Made by
    nlme/spec.mojo `spec_read[K, True]` in `Spec.f_k`, read back by nlme/pk.mojo `HdDose[A, True]` alone."""
    return (f_k + 1) | ((r_k + 1) << 4) | ((d_k + 1) << 8)


#: the bit beside the dose word's twelve that says the prediction is log f (SP_LOG_F)
comptime NLME_LOG_F_BIT = 1 << 12


@always_inline
def model_is_oral(model: Int) -> Bool:
    """Even catalogue codes are the oral models (lane pmx-gaps-2: one parity test where three compares were)."""
    return model > 0 and (model & 1) == 0


@always_inline
def omega_params(q: Int, full: Bool) -> Int:
    return q + (q * (q - 1)) // 2 if full else q


@always_inline
def sigma_params(error: Int) -> Int:
    # lane pmx-gaps-2: both combined forms (codes 2, 3) have two
    return 2 if error == ERROR_COMBINED or error == ERROR_COMBINED1 else 1


@always_inline
def hixk[K: Int](i: Int, j: Int) -> Int:
    """Packed index of (i, j) in the upper triangle of a K x K symmetric
    matrix (row-major over i <= j; lane pmx-gaps-1: the width as a parameter)."""
    var a = i if i <= j else j
    var b = j if i <= j else i
    return a * K - (a * (a - 1)) // 2 + (b - a)


@always_inline
def hix(i: Int, j: Int) -> Int:
    """`hixk` at width MK (5 x 5)."""
    return hixk[MK](i, j)


# ---- third derivatives (lane nlme-2): the packed i <= j <= k entries of a
# symmetric 5 x 5 x 5 tensor, 35 of them, held in a 64-lane SIMD (nlme/jet.mojo)
comptime MT = 35
comptime T3 = 64
# at width MK3 (lane pmx-gaps-1): 84 entries in a 128-lane SIMD
comptime MT3 = 84
comptime T3K3 = 128


@always_inline
def h3ixk[K: Int](i: Int, j: Int, k: Int) -> Int:
    """Packed index of (i, j, k) among the sorted triples a <= b <= c of
    range(K), lexicographic: the triples with a smaller first index, then the
    packed upper-triangle index of (b - a, c - a) in size K - a."""
    var a = min(i, min(j, k))
    var c = max(i, max(j, k))
    var b = i + j + k - a - c
    var off = 0
    for x in range(a):
        off += ((K - x) * (K - x + 1)) // 2
    var n = K - a
    var bb = b - a
    var cc = c - a
    return off + bb * n - (bb * (bb - 1)) // 2 + (cc - bb)


@always_inline
def h3ix(i: Int, j: Int, k: Int) -> Int:
    """`h3ixk` at width MK."""
    return h3ixk[MK](i, j, k)
