# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE, MixedLM and MixedGLM as MEMBERS of family 48 MixedModels (core/member_abi.mojo; lane N-MIXBAYES, pass 3,
2026-12-06; C_LIBRARY_PASS3_SPEC.md 5.1: "families / covariance structures as enum or SPEC values; Results =
attributes").

One entry, `mixedmodels_member_v2`. The C path (core/member_route_rows_p3mixbayes.mojo) hands it the route of this
library's column: `route.entry` is the table "mojolearn.mixedmodels.v1" of the host image
(mixedmodels/host/native.mojo) on the CPU column or of the device image (mixedmodels/native.mojo) on a GPU column,
the SAME entries the Python doors call (bindings/mixedmodels_gee_door.mojo, mixedmodels_lmm_door.mojo,
mixedmodels_results_door.mojo through `neural_descriptor_execute`), on the same words: GEE_FIT, LMM_FIT, GLMM_FIT,
CONF_INT, PREDICT. So the bits are the doors' on each column; nothing in a fit body changes.

THE SHAPE OF THE CLASSES. Python's models take their data at construction (statsmodels' form: `GEE(endog, exog,
groups, ...)`) and `fit(...)` returns a Results object. Here the state IS the model and, once fitted, its result: the
data arrive as constructor values (float64, exact: the schema packs each array's words after the NEW words), `fit`
takes no X (its keywords are the fit's arguments), and every Results attribute and method (`params`, `bse`,
`conf_int`, `predict`, `cov_params`, ...) is the fitted state's (core/schema/mixedmodels.json).

Kinds: 0 GEE, 1 MixedLM, 2 MixedGLM; the specifications 3-9 (mixedmodels/mixedmodels_schema.mojo: Gaussian,
Binomial, Poisson, Independence, Exchangeable, Autoregressive): NEW keeps their words, nothing else.

MEMBER_OP_NEW parameters (float64 words) of a model, as core/schema/mixedmodels.json packs them:
  [0] kind  [1] family (MM_FAMILY_*: the hook `mm_family_hook`; MixedLM 0)  [2] cov_struct (MM_COV_*: GEE)
  [3] update_dep (GEE)  [4] use_sqrt (MixedLM)  [5..7] reserved
  [8 + 3 a] array a given (0: None), [9 + 3 a] its element count, [10 + 3 a] its columns (0: a vector), for the
  arrays a = 0 endog, 1 exog, 2 groups, 3 time, 4 offset, 5 exposure, 6 exog_re (groups: the hook's FORM, count and
  columns or TEXT byte count, mixedmodels/mixedmodels_schema.mojo `mm_groups_hook`), of GEE 7 weights, 8 dep_data, 9
  constraint (its rows [L_i, R_i]), of MixedLM 7 exog_vc (`mm_vc_hook`); then, from word `_head` (GEE 38, MixedLM 32,
  MixedGLM 29), the given arrays' elements (row-major float64) in the kind's parameter order: GEE endog, exog, groups,
  dep_data, constraint, weights, time, offset, exposure; MixedLM endog, exog, exog_re, groups, exog_vc; MixedGLM endog,
  exog, exog_re, groups.
FIT option words (MEMBER_FIT_OPTIONS, the fit's keywords; absent: the defaults below):
  GEE      [0] maxiter (60)  [1] ctol (1e-6)  [2] cov_type (0 robust, 1 naive, 2 bias_reduced) [3] ddof_scale given  [4] ddof_scale
           [5] scaling_factor (1.0)  [6] start_params given  [7] its count  [8] its columns
           [9] the scale's rule (gee_general_words.mojo GEE_SCALE_*)  [10] the scale given  [11] params_niter (1)
           [12] first_dep_update (0); start_params from word 13
  MixedLM  [0] reml (1)  [1] maxiter (1000)  [2] xatol (1e-6)  [3] fatol (1e-8)  [4..6] start_params given / count /
           columns  [7..9] free  [10..12] fe_pen  [13] cov_pen (0)  [14] method (0 None)  [15] do_cg (1); start_params,
           fe_pen and free from word 16
  MixedGLM [0] maxiter (1000)  [1] xatol (1e-6)  [2] fatol (1e-8)
PREDICT queries (MEMBER_FAMILY_QUERY, X-less; option words from the call's keywords; outputs are RESULT blocks):
  4 score_test (GEE with a constraint; no keyword)                         -> FAMILY+16, +17, +18, each 1 x 1
  1 conf_int   [0] alpha (0.05)  [1] cov_type (GEE: 0 the fit's, 1 robust, 2 naive, 3 bias_reduced) -> FAMILY+13, p x 2
  2 cov_params (no keyword)                                                -> FAMILY+4 (cov_params_default)
  3 predict    [0..2] exog given / count / columns, [3..5] offset, [6..8] exposure, their values from word 9 in that
               order; exog None: the model's own exog, offset and exposure (the door's rule)       -> FAMILY+14, n

THE FIT'S ADMISSION is the doors' (word for word, in their order, after the reader's fit-stage checks of the
parameters; bindings/mixedmodels_gee_door.mojo:46-130, mixedmodels_lmm_door.mojo:53-90, :128-151, :230-246): the
arrays' rank, finiteness and row counts, the group labels (the one label encoder's prepare_targets, as the door's
`classical_encode_labels` runs it), start_params, ddof_scale against the rows, the response's range. The doors keep
their copy until the Python pass switches them to this body (owed, the lane's RESULT).

Fitted-state blocks (MEMBER_OP_EXPORT; MEMBER_BLOCK_BY_INDEX walks SCALARS then the fitted FAMILY blocks of the
kind, never the call blocks +13 / +14):
  MEMBER_BLOCK_SCALARS float64 1 x 20: [0] scale, [1] dep_params, [2] score_norm, [3] converged, [4] n_iter,
    [5] n_eval, [6] nobs, [7] n_groups, [8] k_fe (p), [9] k_re (q), [10] llf, [11] aic, [12] bic, [13] deviance,
    [14] reml, [15] cov_type, [16] family code, [17] objective, [18] sum log y!, [19] reserved
  FAMILY+0 params (1 x p)  +1 bse  +2 tvalues  +3 pvalues  +4 cov_params_default (p x p)  +5 cov_robust  +6 cov_naive
  (GEE)  +7 fittedvalues (1 x n)  +8 resid (1 x n)  +9 cov_re (q x q)  +10 random_effects (groups x q)  +11 theta_
  (1 x q (q + 1) / 2)  +12 groups_ (the sorted labels in their own dtype: 1 x groups float64 or int64, or the TEXT
  classes 1 x their byte count, U8)  +13 conf_int (p x 2, the last call)  +14 predict (1 x rows, the last call)
  +20 cov_type code (1 x 1, GEE)  +21 method code (1 x 1: 0 REML, 1 ML; MixedLM)  +23 model (1 x (1 + NEW words):
  the kind, then the NEW words; built at its read, not in the BY_INDEX walk)  +36 design_ (n x p)  +37 design_re_
  (n x q)  +38 group_codes_ (1 x n)  +39 spec_codes_ (1 x 5, int64 words): the rows the fit read and which equations it
  solved, made at their first read (`_fit_rows`), not in the BY_INDEX walk.

LIFETIME: the state owns every word (its NEW words hold the data; the fit's outputs are its lists): nothing points
into a caller buffer after a call. THE GIL: MEMBER_GIL_FREE (the doors release the GIL around the same entry calls;
the store has its own lock). The store is one process slot by name (core/manifold_member.mojo's form), so the images
that compile this file share it. SERIAL BY NATURE here: the store's bookkeeping, the admission scans' task split
(the finite scans and the label encoder run across the host's cores inside), the coefficient table (p words); the
fits are the entries' own parallel work (groups in leaves over the cores, or the device).
"""
from std.memory import unsafe_memcpy, bitcast
from cholesky.chol_cell import chol_factor64
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_U8,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
    member_publish, member_call_from_spans, member_unsupported,
)
# lane w19-core: THE STATE WALK read back (`_import`) through the walk's common part
from core.member_abi import MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE, MEMBER_DTYPE_MASK
from core.member_walk import walk_take_scalars, walk_take_words
from core.member_abi import MEMBER_BLOCK_NOTICES, MEMBER_CAN_NOTICES  # audit w1005a: GEE's projection warning
from core.member_notices import MEMBER_NOTICE_WORDS, member_notice_add
from core.member_notice_code_gee_projection import MEMBER_NOTICE_GEE_PROJECTION  # a leaf
from core.member_abi import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY  # lane w833
from core.member_convert import member_convert
from core.member_device_io import MemberHanded, member_handoff_finite, member_handoff_route, member_word_view
from core.member_families import MEMBER_FAMILY_MIXEDMODELS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import entry_ref_call
from core.host_finite_scan import host_all_finite_f64
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_TEXT
from core.cluster_member_words import member_words_byte_slots
from core.member_lent import member_tail_count, member_tail_slots, member_tail_lent, member_tail_address  # lane LENT
from core.normal_dist_helpers_run import normal_inv_cdf64
from mixedmodels.common import (
    F64P, I32P, MM_FAMILY_GAUSSIAN, mm_endog_bad, mm_theta_count, mm_theta_identity, mm_layout,
    sqrtd,
)
from mixedmodels.gee import MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1, MM_COV_ROBUST, MM_COV_NAIVE, MM_COV_BIAS_REDUCED
from mixedmodels.plan import (
    MM_NATIVE_OP_GEE_FIT, MM_NATIVE_OP_LMM_FIT, MM_NATIVE_OP_GLMM_FIT, MM_NATIVE_OP_CONF_INT, MM_NATIVE_OP_PREDICT,
    GA_LEN, GW_LEN, GA_Y, GA_X, GA_OFF, GA_CODES, GA_TIME, GA_BETA0, GA_EXPOSURE, GA_PARAMS, GA_ROBUST, GA_NAIVE,
    GA_MU, GA_RESID, GA_SCALARS, GA_COUNTS, GW_N, GW_P, GW_GROUPS, GW_FAMILY, GW_COV, GW_UPDATE_DEP, GW_MAXITER,
    GW_DDOF, GW_HAS_TIME, GW_HAS_OFFSET, GW_HAS_EXPOSURE, GW_START, GW_DEP_EVERY, GW_DEP_FIRST,
    LA_LEN, LW_LEN, LA_Y, LA_X, LA_Z, LA_CODES, LA_FE, LA_COV, LA_COV_RE, LA_RE, LA_FITTED, LA_RESID, LA_THETA,
    LA_SCALARS, LA_COUNTS, LW_N, LW_P, LW_Q, LW_GROUPS, LW_REML, LW_MAXITER, GLW_FAMILY,
    CA_LEN, CA_PARAMS, CA_BSE, CA_OUT, PA_LEN, PA_X, PA_OFFSET, PA_EXPOSURE, PA_PARAMS, PA_OUT, PA_BAD, PW_LEN, PW_N,
    PW_P, PW_FAMILY, PW_HAS_OFFSET, PW_HAS_EXPOSURE, MM_NATIVE_OP_GEE_GENERAL, MM_NATIVE_OP_LMM_GENERAL,
)
from mixedmodels.plan import (  # lane w1116: GEE_JOINT's words (`_gee_joint`)
    MM_NATIVE_OP_GEE_JOINT, JA_LEN, JA_Y, JA_X, JA_OFF, JA_EXPOSURE, JA_CODES, JA_TIME, JA_PARAMS, JA_OUT, JW_LEN, JW_N,
    JW_P, JW_GROUPS, JW_FAMILY, JW_COV, JW_ESTIMATED, JW_DDOF, JW_HAS_TIME, JW_HAS_OFFSET, JW_HAS_EXPOSURE,
)
from mixedmodels.plan import (  # lane w1116: GLMM_CURVATURE's words and LMM_SLOPE (`_glmm_curvature`, `_lmm_slope`)
    MM_NATIVE_OP_GLMM_CURVATURE, MM_NATIVE_OP_LMM_SLOPE, KA_LEN, KA_Y, KA_X, KA_Z, KA_CODES, KA_POINT, KA_OUT, KW_LEN,
    KW_N, KW_P, KW_Q, KW_GROUPS, KW_FAMILY,
)
from mixedmodels.results import mm_coef_table, mm_lmm_criteria, mm_glmm_criteria
from mixedmodels.mixedmodels_schema import (
    MM_KIND_GEE, MM_KIND_MIXEDLM, MM_KIND_MIXEDGLM, MM_SPEC_GAUSSIAN, MM_SPEC_AUTOREGRESSIVE, MM_KIND_COUNT,
    MM_SCHEMA_COV_INDEPENDENCE, MM_SCHEMA_COV_EXCHANGEABLE, MM_SCHEMA_COV_AR1, MM_SCHEMA_COV_NESTED, MM_SPEC_NESTED,
    MM_SCHEMA_COV_NESTED_NEAREST,
    mm_is_spec, MM_GROUPS_NONE, MM_GROUPS_F64, MM_GROUPS_I64, MM_GROUPS_TEXT,
)
from mixedmodels.gee_general_words import MMW_COV_NESTED, GEE_SCALE_DEFAULT, GEE_SCALE_GIVEN
from mixedmodels.gee_general import (
    GeeConstraint, gee_any_negative, GG_ADDRESSES, GG_Y, GG_X, GG_OFF, GG_EXPOSURE, GG_CODES,
    GG_TIME, GG_BETA0, GG_WEIGHTS, GG_NEST, GG_BASIS, GG_PARAMS, GG_ROBUST, GG_NAIVE, GG_MU, GG_RESID, GG_SCALARS,
    GG_BIAS, GG_COUNTS, GG_DEP, GG_LAST, GI_BIAS, GI_NEAREST, GI_LEN, GI_HAS_WEIGHTS, GI_LEVELS, GI_FREE, GI_SCALE_MODE,
)
from mixedmodels.lmm_general import (
    LG_ADDRESSES, LG_Y, LG_X, LG_Z, LG_CODES, LG_COMP, LG_FREE, LG_START, LG_FE_PEN, LG_FE,
    LG_COV, LG_COV_RE, LG_VCOMP, LG_RE, LG_FITTED, LG_RESID, LG_THETA, LG_SCALARS, LG_COUNTS, LI_LEN, LI_N, LI_P,
    LI_Q0, LI_Q, LI_COMPS, LI_GROUPS, LI_REML, LI_MAXITER, LI_METHOD,
)
from mixedmodels.descent import LMM_METHOD_BFGS, LMM_METHOD_NM

# ---- the NEW words (module note)
comptime MM_W_KIND = 0
comptime MM_W_FAMILY = 1
comptime MM_W_COV = 2
comptime MM_W_UPDATE_DEP = 3
comptime MM_ARRAY_BASE = 8
comptime MM_A_ENDOG = 0
comptime MM_A_EXOG = 1
comptime MM_A_GROUPS = 2
comptime MM_A_TIME = 3
comptime MM_A_OFFSET = 4
comptime MM_A_EXPOSURE = 5
comptime MM_A_EXOG_RE = 6
# lane w988: GEE's weights, dep_data and constraint (its rows [L_i, R_i]), MixedLM's exog_vc (one vector:
# mixedmodels/mixedmodels_schema.mojo `mm_vc_hook`)
comptime MM_A_WEIGHTS = 7
comptime MM_A_DEP = 8
comptime MM_A_CONSTRAINT = 9
comptime MM_A_VC = 7
comptime MM_ARRAYS = 10
#: MixedLM's use_sqrt: how start_params states the covariance
comptime MM_W_USE_SQRT = 4
#: the fewest NEW words of a model before its arrays' values
comptime MM_HEAD = 29


def _head(kind: Int) -> Int:
    """The model's NEW words before its arrays' values (core/schema/mixedmodels.json "words")."""
    if kind == MM_KIND_GEE:
        return MM_ARRAY_BASE + 3 * 10
    return MM_ARRAY_BASE + 3 * 8 if kind == MM_KIND_MIXEDLM else MM_HEAD



# ---- the fit's option words
comptime _GEE_MAXITER = 0
comptime _GEE_CTOL = 1
comptime _GEE_COV_TYPE = 2
comptime _GEE_DDOF_GIVEN = 3
comptime _GEE_DDOF = 4
comptime _GEE_SCALING = 5
comptime _GEE_START = 6       # given, count, columns
comptime _GEE_SCALE_MODE = 9  # mixedmodels/gee_general_words.mojo GEE_SCALE_*
comptime _GEE_SCALE = 10
comptime _GEE_DEP_EVERY = 11
comptime _GEE_DEP_FIRST = 12
comptime _GEE_OPTIONS = 13
comptime _LMM_REML = 0
comptime _LMM_MAXITER = 1
comptime _LMM_XATOL = 2
comptime _LMM_FATOL = 3
comptime _LMM_START = 4       # given, count, columns, as the two after it
comptime _LMM_FREE = 7
comptime _LMM_FE_PEN = 10
comptime _LMM_COV_PEN = 13
comptime _LMM_METHOD = 14      # mixedmodels/descent.mojo LMM_METHOD_*
comptime _LMM_DO_CG = 15  # 0: no search, the results at the start
comptime _LMM_OPTIONS = 16
comptime _GLMM_MAXITER = 0
comptime _GLMM_XATOL = 1
comptime _GLMM_FATOL = 2
# ---- the queries and their option words
comptime MM_QUERY_CONF_INT = 1
comptime MM_QUERY_COV_PARAMS = 2
comptime MM_QUERY_PREDICT = 3
comptime MM_QUERY_SCORE_TEST = 4  # GEE: the constraint's score test, read by its block right after the call
comptime _PREDICT_OPTIONS = 9
# ---- the blocks
comptime MM_SCALAR_COUNT = 20
comptime MM_S_SCALE = 0
comptime MM_S_DEP = 1
comptime MM_S_SCORE_NORM = 2
comptime MM_S_CONVERGED = 3
comptime MM_S_N_ITER = 4
comptime MM_S_N_EVAL = 5
comptime MM_S_NOBS = 6
comptime MM_S_GROUPS = 7
comptime MM_S_K_FE = 8
comptime MM_S_K_RE = 9
comptime MM_S_LLF = 10
comptime MM_S_AIC = 11
comptime MM_S_BIC = 12
comptime MM_S_DEVIANCE = 13
comptime MM_S_REML = 14
comptime MM_S_COV_TYPE = 15
comptime MM_S_FAMILY = 16
comptime MM_S_OBJECTIVE = 17
comptime MM_S_LOG_FACT = 18
comptime MM_B_PARAMS = 0
comptime MM_B_BSE = 1
comptime MM_B_TVALUES = 2
comptime MM_B_PVALUES = 3
comptime MM_B_COV = 4
comptime MM_B_COV_ROBUST = 5
comptime MM_B_COV_NAIVE = 6
comptime MM_B_FITTED = 7
comptime MM_B_RESID = 8
comptime MM_B_COV_RE = 9
comptime MM_B_RE = 10
comptime MM_B_THETA = 11
comptime MM_B_GROUPS = 12
comptime MM_B_CONF_INT = 13
comptime MM_B_PREDICT = 14
comptime MM_B_VCOMP = 15  # GEE: Nested's components; MixedLM: the variance components (0 columns without any)
comptime MM_B_SCORE_TEST = 16  # GEE: the statistic; 17 its degrees of freedom, 18 its p-value (0 columns without a constraint)
comptime MM_B_COV_REDUCED = 19  # GEE: the bias-reduced covariance (0 columns unless the fit asked it)
comptime MM_B_COV_TYPE = 20
comptime MM_B_METHOD = 21
#: `model` (decision (d): a NEW state from [kind, the NEW words]; built at its read, never in the BY_INDEX walk)
comptime MM_B_MODEL = 23
#: MixedLM: params, bse, tvalues, pvalues and cov_params over the packed parameters (`_packed`), in the order of
#: MM_B_PARAMS .. MM_B_COV, which hold the fixed effects' (fe_params, bse_fe)
comptime MM_B_PACKED = 24
comptime MM_B_BSE_RE = 29  # MixedLM: the variance parameters' standard errors in cov_re's own units
#: lane w1116: what a gradient through the fit reads. GEE: the Jacobian of the estimating equations at the answer, the
#: system's residual there and why the dependence parameter's row is what it is (`_gee_joint`: the three are made
#: together at the first read of any of them, never by the fit, and are no part of the BY_INDEX walk or of a saved state)
comptime MM_B_SCORE_JACOBIAN = 30
comptime MM_B_SCORE_RESIDUAL = 31
comptime MM_B_DEP_HELD = 32
#: the fit's own words those reads need and no attribute holds: GEE [ddof_scale as used, the scale's rule] (1 x 2;
#: private: never exported, walked or saved, so a loaded state has none)
comptime MM_B_FIT_WORDS = 33
#: MixedLM: [1 for the general fit, cov_pen, free (p + theta words), fe_pen (p)], or [0, 0] for the plain fit (every
#: parameter free, no penalty); MixedGLM keeps none.
#: `objective_gradient` (MixedLM: in theta_; MixedGLM: in (fe_params, theta_)) and MixedGLM's `objective_hessian`, each
#: made at its first read (`_lmm_slope`, `_glmm_curvature`), never by the fit, walked or saved
comptime MM_B_OBJ_GRADIENT = 34
comptime MM_B_OBJ_HESSIAN = 35
#: lane w1120b: THE ROWS THE FIT READ, for a rule that states the fit's estimating equations (mixedmodels/rules_fit.mojo):
#: `design_` (exog, n x p), `design_re_` (MixedLM, MixedGLM: exog_re, or the column of ones a model without one takes,
#: n x q), `group_codes_` (1 x n: each row's group as its place among the sorted labels groups_) and `spec_codes_`
#: (1 x 5 whole numbers, int64 words: the family's code, the working correlation's, 1 for a REML fit, what the fit had
#: that the plain equations do not state (`_fit_rows` says which bit is what), and the dependence estimator's ddof).
#: Made together at the first read of any of them (`_fit_rows`), never by the fit, walked or saved
comptime MM_B_DESIGN = 36
comptime MM_B_DESIGN_RE = 37
comptime MM_B_GROUP_CODES = 38
comptime MM_B_SPEC_CODES = 39
comptime MM_SPEC_CODES = 5
comptime MM_BLOCKS = 40

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the entries
# (mixedmodels/native.mojo, host/native.mojo) are API tables published once; no other state is reached. So its C
# calls take no process lock.
# MEMBER_CAN_IMPORT (lane w19-core): the BY_INDEX walk read back (`_import`), so a fitted model is pickled, cloned
# fitted, nested and moved between columns through the core's state blob (the C smoke's restore check skipped all three)
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
    | MEMBER_IGNORES_Y | MEMBER_CAN_NOTICES)


def _kind_name(kind: Int) -> String:
    """The public class of a kind (the refusals' words)."""
    if kind == MM_KIND_GEE:
        return String("GEE")
    if kind == MM_KIND_MIXEDLM:
        return String("MixedLM")
    if kind == MM_KIND_MIXEDGLM:
        return String("MixedGLM")
    if kind == MM_SPEC_GAUSSIAN:
        return String("Gaussian")
    if kind == MM_SPEC_GAUSSIAN + 1:
        return String("Binomial")
    if kind == MM_SPEC_GAUSSIAN + 2:
        return String("Poisson")
    if kind == MM_SPEC_GAUSSIAN + 3:
        return String("Independence")
    if kind == MM_SPEC_GAUSSIAN + 4:
        return String("Exchangeable")
    if kind == MM_SPEC_NESTED:
        return String("Nested")
    return String("Autoregressive")


struct MixedMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]           # the NEW words (the data included)
    var scalars: List[Float64]          # MM_SCALAR_COUNT words once fitted
    var blocks: List[List[Float64]]     # FAMILY + k, k < MM_BLOCKS
    var rows: List[Int]
    var cols: List[Int]
    var dtypes: List[Int]               # each block's MEMBER_* dtype (MEMBER_F64 but groups_: its labels' own)
    var notices: List[Float64]          # the last fit's warnings (core/member_notices.mojo); no part of a saved state

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.blocks = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.dtypes = List[Int]()
        self.notices = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# MixedMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's lists are freed after the unlock). V2: the store became MemberStoreTable[MixedMemberSlot] (generation / live
# moved from the slot to the store's cell). V3: the slot gained `notices`; name and version moved together each time.
# V5 (lane w1120b): a slot's lists hold MM_BLOCKS = 40 blocks (four more: the rows the fit read, `_fit_rows`).
comptime _STORE = MemberStore[MixedMemberSlot, "MojolearnMixedModelsMemberStoreV5", 5, "mixed-models", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[MixedMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _empty_blocks(mut slot: MixedMemberSlot):
    # (audit store-rollout) by reference, so _mint fills its new state with this one body (as pls_member's
    # _empty_blocks), not a second copy of these lines
    slot.scalars = List[Float64]()
    slot.blocks = List[List[Float64]](length=MM_BLOCKS, fill=List[Float64]())
    slot.rows = List[Int](length=MM_BLOCKS, fill=0)
    slot.cols = List[Int](length=MM_BLOCKS, fill=0)
    slot.dtypes = List[Int](length=MM_BLOCKS, fill=MEMBER_F64)
    slot.notices = List[Float64]()


def _mint(words: F64P, count: Int, kind: Int) raises -> Int:
    """A new state holding the NEW words and empty blocks (built here, outside the store's lock)."""
    var state = MixedMemberSlot()
    state.kind = kind
    var params = List[Float64](unsafe_uninit_length=count)
    if count > 0:
        # the NEW words, data included: one copy; a LENT array's data is not in them (one address word: lane LENT,
        # read in the caller's memory at every fit and predict, core/member_lent.mojo)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)
    state.params = params^
    _empty_blocks(state)
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the data the construction packed


@fieldwise_init
struct _Arr(ImplicitlyCopyable, Movable):
    """One constructor array in the NEW words: given (not None), its first word, its rows and columns (a vector: n x
    1; `matrix` False), as the doors' `mm_vec` / `mm_mat` see it. `form`: the groups' MM_GROUPS_* (a numeric array:
    MM_GROUPS_F64); `bytes` the byte count of TEXT labels. `address` where its elements are (lane LENT): word `start`
    of the state's words, or the caller's memory of a LENT array (core/member_lent.mojo: read in place, no copy);
    resolved once per fit / predict by `_arrays`, read by `_ptr` (0 for a method keyword's array: `start` is read)."""
    var given: Bool
    var start: Int
    var rows: Int
    var cols: Int
    var matrix: Bool
    var form: Int
    var bytes: Int
    var address: Int


def _order(kind: Int) -> List[Int]:
    """The arrays in the kind's parameter order (the order of their values after the NEW words)."""
    if kind == MM_KIND_GEE:
        return [MM_A_ENDOG, MM_A_EXOG, MM_A_GROUPS, MM_A_DEP, MM_A_CONSTRAINT, MM_A_WEIGHTS, MM_A_TIME, MM_A_OFFSET,
                MM_A_EXPOSURE]
    if kind == MM_KIND_MIXEDLM:
        return [MM_A_ENDOG, MM_A_EXOG, MM_A_EXOG_RE, MM_A_GROUPS, MM_A_VC]
    return [MM_A_ENDOG, MM_A_EXOG, MM_A_EXOG_RE, MM_A_GROUPS]


def _arrays(w: List[Float64], kind: Int) raises -> List[_Arr]:
    """Every array of the state's NEW words (module note), once per fit or predict."""
    var head = _head(kind)
    if len(w) < head:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes " + String(head) + " NEW words and its "
            + "arrays' values")
    var found = List[_Arr](length=MM_ARRAYS, fill=_Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0))
    var at = head
    var order = _order(kind)
    var words = Int(w.unsafe_ptr())
    for i in range(len(order)):  # small-loop(the arrays of one model: at most six)
        var a = order[i]
        var base = MM_ARRAY_BASE + 3 * a
        if w[base] == 0.0:
            continue
        var form = Int(w[base]) if a == MM_A_GROUPS else MM_GROUPS_F64
        # lane LENT (core/member_lent.mojo): a negative count word is a LENT array, one tail word its address
        var count_word = w[base + 1]
        var count = member_tail_count(count_word)
        if form == MM_GROUPS_TEXT:
            # TEXT labels (the groups hook, mixedmodels/mixedmodels_schema.mojo): `count` labels in `bytes` bytes, each
            # NUL-ended, eight per word
            var nbytes = Int(w[base + 2])
            var slots = member_words_byte_slots(nbytes)
            if count < 0 or nbytes < count or at + slots > len(w):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _kind_name(kind) + " member's group labels overrun its NEW words")
            found[a] = _Arr(True, at, count, 1, False, form, nbytes, words + 8 * at)
            at += slots
            continue
        if form != MM_GROUPS_F64 and form != MM_GROUPS_I64:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _kind_name(kind) + " member's array " + String(a) + " has form "
                + String(form))
        var cols = Int(w[base + 2])
        var matrix = cols > 0
        var width = cols if matrix else 1
        var rows = count // width if width > 0 else 0
        var slots = member_tail_slots(count_word)  # its elements, or one address word (lane LENT)
        if count < 0 or at + slots > len(w) or rows * width != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _kind_name(kind) + " member's array " + String(a) + " overruns its NEW words")
        if member_tail_lent(count_word) and (form != MM_GROUPS_F64 or count == 0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + _kind_name(kind) + " member's lent array " + String(a) + " is not float64")
        found[a] = _Arr(True, at, rows, width, matrix, form, 0, member_tail_address(words, count_word, at))
        at += slots
    return found^


def _owned_words(w: List[Float64], kind: Int) raises -> List[Float64]:
    """The NEW words with every LENT array's elements in them (its count word positive, its elements as the tail a
    copied array has): the words of a model that owns its data. Audit fix-trees-meta I (smoke 193a89cbe1
    smoke_lent.h:133, "the lent and the copied MixedLM digests differ"): Results.model (MM_B_MODEL) handed out the
    state's words as they are, so a lent fit's model carried the caller's ADDRESS (and a negative count) where a copied
    fit's carried the data: two equal fits answered two digests, and the model state read the caller's memory past
    the call that lent it (the lent contract keeps that memory alive for THIS state, not for a state made from it).
    Once per read of `model`; a state with no lent array copies its words as before."""
    var found = _arrays(w, kind)
    var lent = False
    for a in range(len(found)):  # small-loop(the model's arrays: at most six)
        if found[a].given and found[a].form != MM_GROUPS_TEXT and found[a].address != Int(w.unsafe_ptr()) + 8 * found[a].start:
            lent = True
    if not lent:
        return w.copy()
    var dst = List[Float64](capacity=len(w))
    for k in range(_head(kind)):  # small-loop(the head words, once per read)
        dst.append(w[k])
    var end = _head(kind)
    var order = _order(kind)
    for i in range(len(order)):  # small-loop(the arrays of one model: at most six)
        var arr = found[order[i]]
        if not arr.given:
            continue
        var base = MM_ARRAY_BASE + 3 * order[i]
        var slots = member_words_byte_slots(arr.bytes) if arr.form == MM_GROUPS_TEXT else member_tail_slots(w[base + 1])
        if arr.form == MM_GROUPS_TEXT:
            for k in range(slots):  # data movement: the labels' words, once per read
                dst.append(w[arr.start + k])
        else:
            var count = arr.rows * arr.cols
            if member_tail_lent(w[base + 1]):
                dst[base + 1] = Float64(count)  # the copied form's count word
            var src = _ptr(w, arr)
            for k in range(count):  # data movement: the array's elements into the owned words, once per read
                dst.append(src[unsafe_offset=k])
        end = arr.start + slots
    for k in range(end, len(w)):  # small-loop(any words after the arrays)
        dst.append(w[k])
    return dst^


@always_inline
def _ptr(w: List[Float64], a: _Arr) -> F64P:
    """Where array `a`'s elements are (lane LENT: the state's words, or the caller's memory of a lent array)."""
    return F64P(unsafe_from_address=a.address)


def _vec(w: List[Float64], a: _Arr, who: String, name: String) raises:
    """The door's `mm_vec` (bindings/mixedmodels_unpack.mojo:40-52): one-dimensional (or an (n, 1) column), then
    finite."""
    if a.matrix and a.cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if not host_all_finite_f64(_ptr(w, a), a.rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _mat(w: List[Float64], a: _Arr, who: String, name: String) raises:
    """The door's `mm_mat` (:55-67): finite (a vector is one column)."""
    if not host_all_finite_f64(_ptr(w, a), a.rows * a.cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


#: the TEXT dtype code of an export block (core/member_schema_types.mojo SCHEMA_DTYPE_TEXT; core/member_abi.mojo "5 is
#: TEXT", one byte per element)
comptime _MM_DTYPE_TEXT = 5


@fieldwise_init
struct _Groups(Movable):
    """The encoded groups: one int32 code per row, the class count, and `classes` the groups_ block's words (float64
    values, int64 bit patterns, or the TEXT classes' bytes eight per word) in `dtype` (MEMBER_F64, MEMBER_I64,
    _MM_DTYPE_TEXT with `bytes` its byte count)."""
    var codes: List[Int32]
    var count: Int
    var classes: List[Float64]
    var dtype: Int
    var bytes: Int


def _groups(w: List[Float64], a: _Arr, n: Int, who: String) raises -> _Groups:
    """The door's `mm_groups` (bindings/mixedmodels_unpack.mojo:87-96): required, then the one label encoder
    (bindings/classical_labels_door.mojo `classical_encode_labels`: numbers by one prepare_targets call, float64 or
    the exact int64 of integer labels, sorted classes, int32 codes, a NaN label in its words; TEXT labels by the
    str-label encoder, core/member_labels.mojo `member_labels_encode_text`, classes in code-point order), then one
    label per row. groups_ keeps the labels' own type, as Python's `labels.classes` (audit-p3-n-mixbayes)."""
    if not a.given:
        raise Error("ValueError: " + who + ": groups is required")
    if a.form == MM_GROUPS_TEXT:
        var count = a.rows
        var first = Int(_ptr(w, a))
        # the hook packed exactly `count` NUL-ended labels in `bytes`; a state made from raw words is refused here
        # rather than read past its words (one scan of the bytes, once per fit)
        var nuls = 0
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first)
        for b in range(a.bytes):  # native input marshaling: the label bytes' NULs
            if src[unsafe_offset=b] == 0:
                nuls += 1
        if nuls != count or (a.bytes > 0 and src[unsafe_offset=a.bytes - 1] != 0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + who + " member's TEXT group labels are not " + String(count)
                + " NUL-ended values")
        if count != n:
            raise Error("ValueError: " + who + ": groups has " + String(count) + " labels for " + String(n) + " rows")
        var codes = List[Int32]()
        var labels = member_labels_encode_text(MemberMatrix(first, count, 1, MEMBER_LABELS_TEXT), who, codes)
        var k = labels.count()
        var text = labels.text_bytes()
        var block = List[Float64](length=member_words_byte_slots(len(text)) if len(text) > 0 else 1, fill=0.0)
        if len(text) > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(block.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(text.unsafe_ptr())),
                          count=len(text))
        _ = len(text)  # read through its address above
        # lane wiring-rows (parity-main G05 W5): the TEXT classes are marked TEXT (core/member_schema_types.mojo
        # SCHEMA_DTYPE_TEXT 5, as training/schedule_member.mojo:369 and core/cross_vendor_member.mojo:874 mark theirs),
        # so the reader tells them from a uint8 / bool block of numbers (a dtype_from_block attribute read U8 as text)
        return _Groups(codes^, k, block^, _MM_DTYPE_TEXT, len(text))
    var count = a.rows * a.cols
    var integers = a.form == MM_GROUPS_I64
    var codes = List[Int32](length=count if count > 0 else 1, fill=Int32(0))
    var wide = List[UInt64](length=count if count > 0 else 1, fill=UInt64(0))
    var k = 0
    if count > 0:
        # the encoder's dtype code: 1 float64, 3 int64 (core/member_labels.mojo `_label_code`)
        var request = LabelsPrepareRequest(Int(_ptr(w, a)), Int(wide.unsafe_ptr()), Int(codes.unsafe_ptr()), 0,
                                           3 if integers else 1, count, 0, 0)
        try:
            k = labels_prepare_targets[LabelsHostKernels](request)
        except error:
            var message = String(error)
            if "NaN label" in message and not message.startswith("ValueError: "):
                raise Error("ValueError: " + message)
            raise error^
    if count != n:
        raise Error("ValueError: " + who + ": groups has " + String(count) + " labels for " + String(n) + " rows")
    var classes = List[Float64](length=k if k > 0 else 1, fill=0.0)
    for c in range(k):  # small-loop(the distinct groups, once per fit)
        classes[c] = bitcast[DType.float64](wide[c])  # a float64 value, or an int64's bit pattern
    if k == 0:
        classes = List[Float64]()
    _ = len(wide)  # written through its address above
    return _Groups(codes^, k, classes^, MEMBER_I64 if integers else MEMBER_F64, 0)


from core.member_call_words import member_option as _option


def _option_tail(call: _CallPtr, head: Int, given_at: Int, order: List[Int]) -> _Arr:
    """The array keyword whose (given, count, columns) words start at `given_at`: its values follow the option words
    (`head` of them) after the earlier array keywords' values in `order` (their given words)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0:
        return _Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0)
    var words = F64P(unsafe_from_address=call[].params)
    var at = head
    for i in range(len(order)):  # small-loop(the array keywords of one method: at most three)
        var g = order[i]
        if g + 2 >= call[].param_count or words[unsafe_offset=g] == 0.0:
            continue
        var count = Int(words[unsafe_offset=g + 1])
        var cols = Int(words[unsafe_offset=g + 2])
        var width = cols if cols > 0 else 1
        if g == given_at:
            return _Arr(True, at, count // width, width, cols > 0, MM_GROUPS_F64, 0, call[].params + 8 * at)
        at += count
    return _Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0)


def _set(slot: _SlotPtr, k: Int, var values: List[Float64], rows: Int, cols: Int):
    slot[].blocks[k] = values^
    slot[].rows[k] = rows
    slot[].cols[k] = cols
    slot[].dtypes[k] = MEMBER_F64


def _set_groups(slot: _SlotPtr, mut groups: _Groups):
    """groups_ in its labels' own dtype (float64 / int64 words, or the TEXT classes: 1 x their byte count, TEXT)."""
    var cols = groups.bytes if groups.dtype == _MM_DTYPE_TEXT else groups.count
    var words = List[Float64]()
    swap(words, groups.classes)  # moved out, not copied
    slot[].blocks[MM_B_GROUPS] = words^
    slot[].rows[MM_B_GROUPS] = 1
    slot[].cols[MM_B_GROUPS] = cols
    slot[].dtypes[MM_B_GROUPS] = groups.dtype


def _coefs(slot: _SlotPtr, var params: List[Float64], var cov: List[Float64], p: Int, first: Int = MM_B_PARAMS):
    """params, bse, tvalues, pvalues and cov_params_default (the doors' PACK: mixedmodels/results.mojo). The fit's
    own params and covariance are MOVED in (lane care-survival: both were copied; the callers read neither after).
    `first`: MM_B_PARAMS, or MM_B_PACKED, whose five blocks stand in the same order."""
    var table = mm_coef_table(params, cov, p)
    var at = first - MM_B_PARAMS
    _set(slot, at + MM_B_PARAMS, params^, 1, p)
    var bse = List[Float64]()
    swap(bse, table.bse)  # moved out, not copied
    _set(slot, at + MM_B_BSE, bse^, 1, p)
    var tvalues = List[Float64]()
    swap(tvalues, table.tvalues)  # moved out, not copied
    _set(slot, at + MM_B_TVALUES, tvalues^, 1, p)
    var pvalues = List[Float64]()
    swap(pvalues, table.pvalues)  # moved out, not copied
    _set(slot, at + MM_B_PVALUES, pvalues^, 1, p)
    _set(slot, at + MM_B_COV, cov^, p, p)


def _packed(slot: _SlotPtr, var fe: List[Float64], var cov: List[Float64], p: Int, cov_re: List[Float64], q0: Int,
            vcomp: List[Float64], comps: Int, scale: Float64):
    """A MixedLM fit's two tables: the fixed effects' (statsmodels' fe_params, bse_fe), and that of its packed parameters
    (`get_packed`): the fixed effects, the lower triangle of cov_re / scale row by row, then vcomp / scale, under the
    inverse observed information `cov`."""
    var w = p + mm_theta_count(q0) + comps
    var packed = List[Float64](capacity=w)
    for k in range(p):  # small-loop(coefficients)
        packed.append(fe[k])
    for i in range(q0):  # small-loop(the covariance's lower triangle)
        for j in range(i + 1):  # small-loop
            packed.append(cov_re[i * q0 + j] / scale)
    for c in range(comps):  # small-loop(the components)
        packed.append(vcomp[c] / scale)
    var fixed = List[Float64](length=p * p, fill=0.0)
    for i in range(p):  # small-loop(coefficients)
        for j in range(p):  # small-loop(coefficients)
            fixed[i * p + j] = cov[i * w + j]
    var errors = List[Float64](capacity=w - p)  # statsmodels' bse_re: the roots of scale times their variances
    for k in range(p, w):  # small-loop(the variance parameters)
        errors.append(sqrtd(scale * cov[k * w + k]))
    _set(slot, MM_B_BSE_RE, errors^, 1, w - p)
    _coefs(slot, fe^, fixed^, p)
    _coefs(slot, packed^, cov^, w, MM_B_PACKED)


# ---------------------------------------------------------------- GEE.fit


def _fit_gee(slot: _SlotPtr, call: _CallPtr) raises:
    """GEE.fit: the door's admission (bindings/mixedmodels_gee_door.mojo:46-130), then GEE_FIT on the route's table,
    then the result's words (its PACK :183-202)."""
    var who = String("GEE")
    ref w = slot[].params
    var arr = _arrays(w, MM_KIND_GEE)
    var ya = arr[MM_A_ENDOG]
    if not ya.given:
        raise Error("ValueError: GEE: endog must be one-dimensional")
    _vec(w, ya, who, "endog")
    var n = ya.rows
    var xa = arr[MM_A_EXOG]
    if not xa.given:
        raise Error("ValueError: GEE: exog must be one- or two-dimensional")
    _mat(w, xa, who, "exog")
    if xa.rows != n:
        raise Error("ValueError: GEE: exog has " + String(xa.rows) + " rows for " + String(n) + " endog values")
    var p = xa.cols
    if p < 1:
        raise Error("ValueError: GEE: exog must have at least one column")
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var family = Int(w[MM_W_FAMILY])
    var cov = Int(w[MM_W_COV])
    var nearest = cov == MM_SCHEMA_COV_NESTED_NEAREST
    if nearest:
        cov = MMW_COV_NESTED
    var update_dep = w[MM_W_UPDATE_DEP] != 0.0
    var none_word = List[Float64](length=1, fill=0.0)
    var dummy = Int(none_word.unsafe_ptr())
    var ta = arr[MM_A_TIME]
    if ta.given:
        _vec(w, ta, who, "time")
        if ta.rows != n:
            raise Error("ValueError: GEE: time has " + String(ta.rows) + " values for " + String(n) + " rows")
    var oa = arr[MM_A_OFFSET]
    if oa.given:
        _vec(w, oa, who, "offset")
        if oa.rows != n:
            raise Error("ValueError: GEE: offset has " + String(oa.rows) + " values for " + String(n) + " rows")
    var ea = arr[MM_A_EXPOSURE]
    if ea.given:
        _vec(w, ea, who, "exposure")
        if ea.rows != n:
            raise Error("ValueError: GEE: exposure has " + String(ea.rows) + " values for " + String(n) + " rows")
    # the fit's arguments (their kinds and ranges were checked by the reader at the fit stage)
    var maxiter = Int(_option(call, _GEE_MAXITER, 60.0))
    var ctol = _option(call, _GEE_CTOL, 1e-06)
    var cov_type = Int(_option(call, _GEE_COV_TYPE, Float64(MM_COV_ROBUST)))
    var beta0 = List[Float64](length=p, fill=0.0)
    var start_order: List[Int] = [_GEE_START]
    var sa = _option_tail(call, _GEE_OPTIONS, _GEE_START, start_order)
    if sa.given:
        var sp = F64P(unsafe_from_address=call[].params + 8 * sa.start)
        if sa.matrix and sa.cols != 1:
            raise Error("ValueError: GEE: start_params must be one-dimensional")
        if not host_all_finite_f64(sp, sa.rows):
            raise Error("ValueError: GEE: start_params must be finite (NaN or infinity found)")
        if sa.rows != p:
            raise Error("ValueError: GEE: start_params has " + String(sa.rows) + " values for " + String(p)
                + " coefficients")
        for k in range(p):  # small-loop(coefficients)
            beta0[k] = sp[unsafe_offset=k]
    # weights, a constraint, a nested correlation or a stated scale: mixedmodels/gee_general.mojo
    var wa = arr[MM_A_WEIGHTS]
    var da = arr[MM_A_DEP]
    var ca = arr[MM_A_CONSTRAINT]
    var scale_mode = Int(_option(call, _GEE_SCALE_MODE, 0.0))
    var scale_given = _option(call, _GEE_SCALE, 0.0)
    # (the bias-reduced covariance is one pass more of that fit)
    var reduced = cov_type == MM_COV_BIAS_REDUCED
    var general = wa.given or ca.given or cov == MMW_COV_NESTED or scale_mode != GEE_SCALE_DEFAULT or reduced
    if reduced and wa.given:
        # (statsmodels' _bc_covmat multiplies a group's p scores by its rows' weights, two lengths that do not match)
        raise Error("ValueError: GEE: cov_type='bias_reduced' is not defined with weights; use 'robust'")
    if wa.given:
        _vec(w, wa, who, "weights")
        if wa.rows != n:
            raise Error("ValueError: GEE: weights has " + String(wa.rows) + " values for " + String(n) + " rows")
        if gee_any_negative(_ptr(w, wa), n):
            raise Error("ValueError: GEE: weights must not be negative")
        if cov_type == MM_COV_NAIVE:  # statsmodels' refusal (GEE.fit)
            raise Error("ValueError: when using weights, cov_type may not be naive")
    if da.given != (cov == MMW_COV_NESTED):
        raise Error("ValueError: GEE: dep_data holds the labels of the nested groups inside each group: give it with "
            + "cov_struct=Nested(), and only with it")
    if da.given:
        _mat(w, da, who, "dep_data")
        if da.rows != n:
            raise Error("ValueError: GEE: dep_data has " + String(da.rows) + " rows for " + String(n) + " endog values")
    if scale_mode == GEE_SCALE_GIVEN and not (scale_given > 0.0 and scale_given - scale_given == 0.0):
        raise Error("ValueError: GEE: scale must be positive")
    var free = p
    if ca.given:
        _mat(w, ca, who, "constraint")
        if ca.cols != p + 1:
            raise Error("ValueError: GEE: constraint's L has " + String(ca.cols - 1) + " columns for " + String(p)
                + " coefficients")
        free = p - ca.rows
    var ddof = free if free > 0 else p
    if _option(call, _GEE_DDOF_GIVEN, 0.0) != 0.0:
        ddof = Int(_option(call, _GEE_DDOF, Float64(p)))
    if not (n > ddof):
        raise Error("ValueError: GEE: there must be more rows (" + String(n) + ") than ddof_scale (" + String(ddof)
            + ")")
    var scaling = _option(call, _GEE_SCALING, 1.0)
    if mm_endog_bad(_ptr(w, ya), n, family, False):
        raise Error("ValueError: GEE: endog must be in [0, 1] for the binomial family and non-negative for the "
            + "Poisson family")
    # RUN: GEE_FIT on the route's table (the door's words, :139-174)
    var g_count = groups.count
    var params = List[Float64](length=p, fill=0.0)
    var cov_robust = List[Float64](length=p * p, fill=0.0)
    var cov_naive = List[Float64](length=p * p, fill=0.0)
    var mu = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var scalars = List[Float64](length=3, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var addresses = List[Int](length=GA_LEN, fill=0)
    addresses[GA_Y] = Int(_ptr(w, ya))
    addresses[GA_X] = Int(_ptr(w, xa))
    addresses[GA_OFF] = Int(_ptr(w, oa)) if oa.given else dummy
    addresses[GA_EXPOSURE] = Int(_ptr(w, ea)) if ea.given else dummy
    addresses[GA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[GA_TIME] = Int(_ptr(w, ta)) if ta.given else dummy
    addresses[GA_PARAMS] = Int(params.unsafe_ptr())
    addresses[GA_ROBUST] = Int(cov_robust.unsafe_ptr())
    addresses[GA_NAIVE] = Int(cov_naive.unsafe_ptr())
    addresses[GA_MU] = Int(mu.unsafe_ptr())
    addresses[GA_RESID] = Int(resid.unsafe_ptr())
    addresses[GA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[GA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=GW_LEN, fill=0)
    words[GW_N] = n
    words[GW_P] = p
    words[GW_GROUPS] = g_count
    words[GW_FAMILY] = family
    words[GW_COV] = cov
    words[GW_UPDATE_DEP] = 1 if update_dep else 0
    words[GW_MAXITER] = maxiter
    words[GW_DDOF] = ddof
    words[GW_HAS_TIME] = 1 if ta.given else 0
    words[GW_HAS_OFFSET] = 1 if oa.given else 0
    words[GW_HAS_EXPOSURE] = 1 if ea.given else 0
    words[GW_START] = 1 if family != MM_FAMILY_GAUSSIAN and not sa.given else 0
    words[GW_DEP_EVERY] = Int(_option(call, _GEE_DEP_EVERY, 1.0))
    words[GW_DEP_FIRST] = Int(_option(call, _GEE_DEP_FIRST, 0.0))
    var floats: List[Float64] = [ctol, scaling]
    slot[].fitted = False
    var vcomp = List[Float64]()
    var tested = List[Float64]()
    var cov_reduced = List[Float64]()
    if general:
        var levels = da.cols if da.given else 0
        var dep = List[Float64](length=2 * (levels + 1), fill=0.0)
        var last = List[Float64](length=2 * p * p + p, fill=0.0)
        # the free directions: the constraint's null space, or every coordinate
        var basis = List[Float64](length=p * p, fill=0.0)
        for k in range(p):  # small-loop(coefficients)
            basis[k * p + k] = 1.0
        var constraint = List[GeeConstraint]()
        if ca.given:
            var lhs = List[Float64](length=ca.rows * p, fill=0.0)
            var rhs = List[Float64](length=ca.rows, fill=0.0)
            for i in range(ca.rows):  # small-loop(the constraint's rows)
                for k in range(p):  # small-loop(coefficients)
                    lhs[i * p + k] = _ptr(w, ca)[unsafe_offset=i * (p + 1) + k]
                rhs[i] = _ptr(w, ca)[unsafe_offset=i * (p + 1) + p]
            constraint.append(GeeConstraint(lhs, rhs, ca.rows, p, beta0))
            basis = constraint[0].basis.copy()
            beta0 = constraint[0].beta0.copy()
        var ga = List[Int](length=GG_ADDRESSES, fill=dummy)
        ga[GG_Y] = addresses[GA_Y]
        ga[GG_X] = addresses[GA_X]
        ga[GG_OFF] = addresses[GA_OFF]
        ga[GG_EXPOSURE] = addresses[GA_EXPOSURE]
        ga[GG_CODES] = addresses[GA_CODES]
        ga[GG_TIME] = addresses[GA_TIME]
        ga[GG_BETA0] = Int(beta0.unsafe_ptr())
        if wa.given:
            ga[GG_WEIGHTS] = Int(_ptr(w, wa))
        if da.given:
            ga[GG_NEST] = Int(_ptr(w, da))
        ga[GG_BASIS] = Int(basis.unsafe_ptr())
        ga[GG_PARAMS] = addresses[GA_PARAMS]
        ga[GG_ROBUST] = addresses[GA_ROBUST]
        ga[GG_NAIVE] = addresses[GA_NAIVE]
        ga[GG_MU] = addresses[GA_MU]
        ga[GG_RESID] = addresses[GA_RESID]
        ga[GG_SCALARS] = addresses[GA_SCALARS]
        ga[GG_COUNTS] = addresses[GA_COUNTS]
        ga[GG_DEP] = Int(dep.unsafe_ptr())
        ga[GG_LAST] = Int(last.unsafe_ptr())
        if reduced:
            cov_reduced = List[Float64](length=p * p, fill=0.0)
            ga[GG_BIAS] = Int(cov_reduced.unsafe_ptr())
        var gi = List[Int](length=GI_LEN, fill=0)
        for k in range(GW_LEN):  # small-loop(the plain fit's integer words: the general fit's first ones)
            gi[k] = words[k]
        gi[GI_HAS_WEIGHTS] = 1 if wa.given else 0
        gi[GI_LEVELS] = levels
        gi[GI_FREE] = free
        gi[GI_SCALE_MODE] = scale_mode
        gi[GI_BIAS] = 1 if reduced else 0
        gi[GI_NEAREST] = 1 if nearest else 0
        var gf: List[Float64] = [ctol, scaling, scale_given]
        _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GEE_GENERAL, ga, gi, gf)
        _ = len(basis)
        if da.given:
            for k in range(levels + 1):  # small-loop(the counts of shared labels)
                vcomp.append(dep[levels + 1 + k])
        if ca.given:
            var test = constraint[0].score_test(last)
            tested = [test[0], Float64(ca.rows), test[1]]
        _ = len(dep)
        _ = len(last)
    else:
        # (taken here, not with the others: the general fit above replaces `beta0` and hands on its own address)
        addresses[GA_BETA0] = Int(beta0.unsafe_ptr())
        _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GEE_FIT, addresses, words, floats)
    _ = len(none_word)  # the dummy word was read through its address above
    _ = len(beta0)
    _ = len(groups.codes)
    # PACK's words (:184-202): the covariance cov_type chose, both covariances, the scalars
    _empty_blocks(slot[])
    var chosen = cov_robust.copy() if cov_type == MM_COV_ROBUST else cov_naive.copy()
    if reduced:
        chosen = cov_reduced.copy()
        _set(slot, MM_B_COV_REDUCED, cov_reduced^, p, p)
    _coefs(slot, params^, chosen^, p)
    _set(slot, MM_B_COV_ROBUST, cov_robust^, p, p)
    _set(slot, MM_B_COV_NAIVE, cov_naive^, p, p)
    _set(slot, MM_B_FITTED, mu^, 1, n)
    _set(slot, MM_B_RESID, resid^, 1, n)
    _set_groups(slot, groups)
    var code: List[Float64] = [Float64(cov_type)]
    _set(slot, MM_B_COV_TYPE, code^, 1, 1)
    if len(vcomp) > 0:
        var components = len(vcomp)
        _set(slot, MM_B_VCOMP, vcomp^, 1, components)
    for k in range(len(tested)):  # small-loop(the score test's statistic, degrees of freedom and p-value)
        var number: List[Float64] = [tested[k]]
        _set(slot, MM_B_SCORE_TEST + k, number^, 1, 1)
    if counts[2] != 0:
        member_notice_add(slot[].notices, MEMBER_NOTICE_GEE_PROJECTION, Float64(counts[2]))
    var kept: List[Float64] = [Float64(ddof), Float64(scale_mode)]  # lane w1116: `_gee_joint` reads them (once per fit)
    _set(slot, MM_B_FIT_WORDS, kept^, 1, 2)
    var s = List[Float64](length=MM_SCALAR_COUNT, fill=0.0)
    s[MM_S_SCALE] = scalars[0]
    s[MM_S_DEP] = scalars[1]
    s[MM_S_SCORE_NORM] = scalars[2]
    s[MM_S_CONVERGED] = 1.0 if counts[1] != 0 else 0.0
    s[MM_S_N_ITER] = Float64(counts[0])
    s[MM_S_NOBS] = Float64(n)
    s[MM_S_GROUPS] = Float64(g_count)
    s[MM_S_K_FE] = Float64(p)
    s[MM_S_COV_TYPE] = Float64(cov_type)
    s[MM_S_FAMILY] = Float64(family)
    slot[].scalars = s^
    slot[].fitted = True


def _gee_joint(slot: _SlotPtr, call: _CallPtr) raises:
    """GEE's `score_jacobian`, `score_residual` and `dep_params_held` (lane w1116; mixedmodels/gee_joint_words.mojo
    THE SYSTEM): the Jacobian of the estimating equations in (params, dep_params) at the fit's answer, the system's
    residual there, and whether the dependence parameter moves with the coefficients. MADE TOGETHER AT THE FIRST READ
    of any of the three after a fit, by GEE_JOINT on the state's route (one pass over the model's own rows, on the
    column that fitted), kept until the next fit or import. The fit computes and keeps nothing for them but two words
    (`MM_B_FIT_WORDS`): a caller who never reads them pays nothing. Defined for the fit whose equations the module
    note states: no weights, no constraint, independence / exchangeable / AR(1), the scale by its default rule."""
    if slot[].cols[MM_B_SCORE_JACOBIAN] != 0:
        return
    var who = String("GEE")
    if slot[].cols[MM_B_FIT_WORDS] != 2:
        raise Error("AttributeError: GEE: score_jacobian needs the settings of the fit that made this state; a model "
            + "loaded from its file holds none: fit it again")
    ref w = slot[].params
    var arr = _arrays(w, MM_KIND_GEE)
    var ya = arr[MM_A_ENDOG]
    var xa = arr[MM_A_EXOG]
    var n = ya.rows
    var p = xa.cols
    var cov = Int(w[MM_W_COV])
    var ddof = Int(slot[].blocks[MM_B_FIT_WORDS][0])
    var scale_mode = Int(slot[].blocks[MM_B_FIT_WORDS][1])
    var plain = cov == MM_COV_INDEPENDENCE or cov == MM_COV_EXCHANGEABLE or cov == MM_COV_AR1
    if arr[MM_A_WEIGHTS].given or arr[MM_A_CONSTRAINT].given or not plain or scale_mode != GEE_SCALE_DEFAULT:
        raise Error("AttributeError: GEE: score_jacobian is defined for a fit without weights, without a constraint, "
            + "with an Independence, Exchangeable or Autoregressive working correlation and the default scale")
    if not ya.given or not xa.given or p < 1 or slot[].cols[MM_B_PARAMS] != p:
        raise Error("AttributeError: GEE: score_jacobian needs the model's endog and exog")
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var none_word = List[Float64](length=1, fill=0.0)
    var dummy = Int(none_word.unsafe_ptr())
    var ta = arr[MM_A_TIME]
    var oa = arr[MM_A_OFFSET]
    var ea = arr[MM_A_EXPOSURE]
    var estimated = cov != MM_COV_INDEPENDENCE and w[MM_W_UPDATE_DEP] != 0.0
    var width = p + 1
    var count = width * width + width + 2
    var made = List[Float64](length=count, fill=0.0)
    var addresses = List[Int](length=JA_LEN, fill=0)
    addresses[JA_Y] = Int(_ptr(w, ya))
    addresses[JA_X] = Int(_ptr(w, xa))
    addresses[JA_OFF] = Int(_ptr(w, oa)) if oa.given else dummy
    addresses[JA_EXPOSURE] = Int(_ptr(w, ea)) if ea.given else dummy
    addresses[JA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[JA_TIME] = Int(_ptr(w, ta)) if ta.given else dummy
    addresses[JA_PARAMS] = Int(slot[].blocks[MM_B_PARAMS].unsafe_ptr())
    addresses[JA_OUT] = Int(made.unsafe_ptr())
    var words = List[Int](length=JW_LEN, fill=0)
    words[JW_N] = n
    words[JW_P] = p
    words[JW_GROUPS] = groups.count
    words[JW_FAMILY] = Int(w[MM_W_FAMILY])
    words[JW_COV] = cov
    words[JW_ESTIMATED] = 1 if estimated else 0
    words[JW_DDOF] = ddof
    words[JW_HAS_TIME] = 1 if ta.given else 0
    words[JW_HAS_OFFSET] = 1 if oa.given else 0
    words[JW_HAS_EXPOSURE] = 1 if ea.given else 0
    var floats: List[Float64] = [slot[].scalars[MM_S_DEP]]
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GEE_JOINT, addresses, words, floats)
    _ = len(none_word)  # the dummy word was read through its address above
    _ = len(groups.codes)
    var jacobian = List[Float64](capacity=width * width)
    for k in range(width * width):  # small-loop(the system's Jacobian, (p + 1)^2 words)
        jacobian.append(made[k])
    var residual = List[Float64](capacity=width)
    for k in range(width):  # small-loop(the system's residual)
        residual.append(made[width * width + k])
    var held: List[Float64] = [made[width * width + width]]
    _set(slot, MM_B_SCORE_RESIDUAL, residual^, 1, width)
    _set(slot, MM_B_DEP_HELD, held^, 1, 1)
    _set(slot, MM_B_SCORE_JACOBIAN, jacobian^, width, width)


# ---------------------------------------------------------------- MixedLM.fit and MixedGLM.fit


struct _Components(Movable):
    """exog_vc as the fit reads it: the components, and for each column of the random design past the free effects its
    component (`columns`); `design` is the whole n x q design, the free effects' columns first."""
    var count: Int
    var columns: List[Int]
    var design: List[Float64]

    def __init__(out self):
        self.count = 0
        self.columns = List[Int]()
        self.design = List[Float64]()


def _components(vc: F64P, count: Int, codes: List[Int32], groups: Int, n: Int, z: Int, q0: Int) raises -> _Components:
    """The random design [exog_re, E_1, E_2, ..] of exog_vc's packed vector (mixedmodels/mixedmodels_schema.mojo
    `mm_vc_hook`: the components, then per matrix its component, its group's first row, m, k and its values): the rows
    of a group take the rows of its matrix in the data's order; a component has as many columns as its widest matrix,
    0 where a group has fewer or none. Data movement, once per fit."""
    var made = _Components()
    made.count = Int(vc[unsafe_offset=0])
    var widest = List[Int](length=made.count, fill=0)
    var at = 1
    while at < count:  # small-loop(the matrices)
        var c = Int(vc[unsafe_offset=at])
        widest[c] = max(widest[c], Int(vc[unsafe_offset=at + 3]))
        at += 4 + Int(vc[unsafe_offset=at + 2]) * Int(vc[unsafe_offset=at + 3])
    for _ in range(q0):  # small-loop(the free effects)
        made.columns.append(0)
    var first = List[Int](length=made.count, fill=0)
    for c in range(made.count):  # small-loop(the components)
        if widest[c] < 1:
            raise Error("ValueError: MixedLM: exog_vc has a component without a matrix")
        first[c] = len(made.columns)
        for _ in range(widest[c]):  # small-loop(one component's columns)
            made.columns.append(c)
    var q = len(made.columns)
    made.design = List[Float64](length=n * q, fill=0.0)
    var zp = F64P(unsafe_from_address=z)
    var layout = mm_layout(I32P(unsafe_from_address=Int(codes.unsafe_ptr())), n, groups, zp, False)  # no times: unread
    for i in range(n if q0 > 0 else 0):  # data movement: one row of exog_re
        for k in range(q0):  # small-loop(the free effects)
            made.design[i * q + k] = zp[unsafe_offset=i * q0 + k]
    at = 1
    while at < count:  # data movement: the matrices into their groups' rows
        var c = Int(vc[unsafe_offset=at])
        var g = Int(codes[Int(vc[unsafe_offset=at + 1])])
        var m = Int(vc[unsafe_offset=at + 2])
        var k = Int(vc[unsafe_offset=at + 3])
        if m != layout.starts[g + 1] - layout.starts[g]:
            raise Error("ValueError: MixedLM: exog_vc has a matrix of " + String(m) + " rows for a group of "
                + String(layout.starts[g + 1] - layout.starts[g]) + " rows")
        for j in range(m):  # data movement: one group's rows, in the data's order
            var row = layout.order[layout.starts[g] + j]
            for l in range(k):  # small-loop(one matrix's columns)
                made.design[row * q + first[c] + l] = vc[unsafe_offset=at + 4 + j * k + l]
        at += 4 + m * k
    return made^


def _option_vector(a: _Arr, count: Int, name: String, what: String, scalar: Bool) raises -> List[Float64]:
    """An array option of MixedLM.fit as `count` finite numbers; one number stands for all of them where `scalar`."""
    if a.matrix and a.cols != 1:
        raise Error("ValueError: MixedLM: " + name + " must be one-dimensional")
    var src = F64P(unsafe_from_address=a.address)
    if not host_all_finite_f64(src, a.rows):
        raise Error("ValueError: MixedLM: " + name + " must be finite (NaN or infinity found)")
    if a.rows != count and not (scalar and a.rows == 1):
        raise Error("ValueError: MixedLM: " + name + " has " + String(a.rows) + " values for " + String(count) + " "
            + what)
    var made = List[Float64](length=count, fill=0.0)
    for k in range(count):  # small-loop(the parameters)
        made[k] = src[unsafe_offset=0 if a.rows == 1 else k]
    return made^


def _start_factor(mut start: List[Float64], p: Int, q0: Int, comps: Int) raises:
    """start_params stated as a covariance (use_sqrt=False), made the factor's words in place: the lower triangle of Psi
    to its Cholesky factor's, each component's variance to its root. Host, q0-sized, once per fit."""
    var a = List[Float64](length=max(q0 * q0, 1), fill=0.0)
    var t = p
    for i in range(q0):  # small-loop
        for j in range(i + 1):  # small-loop
            a[i * q0 + j] = start[t]
            a[j * q0 + i] = start[t]
            t += 1
    if q0 > 0 and chol_factor64(a, q0, q0) != 0:
        raise Error("ValueError: MixedLM: start_params' random-effects covariance must be positive definite")
    t = p
    for i in range(q0):  # small-loop
        for j in range(i + 1):  # small-loop
            start[t] = a[i * q0 + j]
            t += 1
    for _ in range(comps):  # small-loop(the components)
        if not (start[t] >= 0.0):
            raise Error("ValueError: MixedLM: start_params' variance components must not be negative")
        start[t] = sqrtd(start[t])
        t += 1


def _fit_lmm_general(slot: _SlotPtr, call: _CallPtr, arr: List[_Arr], mut groups: _Groups, n: Int, p: Int, q0: Int,
                     z_address: Int, reml: Bool, method_code: Int, maxiter: Int, xatol: Float64, fatol: Float64,
                     start_given: _Arr, free_given: _Arr, fe_pen_given: _Arr, cov_pen: Float64) raises:
    """MixedLM.fit by a gradient method, or with exog_vc, start_params, free, fe_pen or cov_pen: lmm_general.mojo on the route's
    table, then the result's words as the plain fit's PACK writes them. start_params and free are statsmodels' packed
    parameters: the coefficients, the lower triangle of the random effects' covariance row by row (of its Cholesky
    factor with use_sqrt, as statsmodels), then each variance component (its root with use_sqrt)."""
    ref w = slot[].params
    var g_count = groups.count
    var vc = arr[MM_A_VC]
    var parts = _Components()
    var z = z_address
    if vc.given:
        if not host_all_finite_f64(_ptr(w, vc), vc.rows):
            raise Error("ValueError: MixedLM: exog_vc must be finite (NaN or infinity found)")
        parts = _components(_ptr(w, vc), vc.rows, groups.codes, g_count, n, z_address, q0)
        z = Int(parts.design.unsafe_ptr())
    else:
        for _ in range(q0):  # small-loop(the free effects)
            parts.columns.append(0)
    var q = len(parts.columns)
    var comps = parts.count
    var words = mm_theta_count(q0) + comps
    var start = List[Float64](length=p + words, fill=0.0)
    var identity = mm_theta_identity(q0)
    for t in range(words):  # small-loop(the covariance's parameters)
        start[p + t] = identity[t] if t < words - comps else 1.0
    if start_given.given:
        if start_given.rows == words:  # statsmodels' other packed form: the covariance's parameters alone
            var tail = _option_vector(start_given, words, "start_params", "parameters", False)
            for t in range(words):  # small-loop(the covariance's parameters)
                start[p + t] = tail[t]
        else:
            start = _option_vector(start_given, p + words, "start_params", "parameters", False)
        if w[MM_W_USE_SQRT] == 0.0:
            _start_factor(start, p, q0, comps)
    var free = List[Float64](length=p + words, fill=1.0)
    var held = 0
    if free_given.given:
        free = _option_vector(free_given, p + words, "free", "parameters", False)
        for k in range(p + words):  # small-loop(the parameters)
            if free[k] != 0.0 and free[k] != 1.0:
                raise Error("ValueError: MixedLM: free holds 1 for a parameter to estimate and 0 for one held at its start")
            if free[k] == 0.0:
                held += 1
    var fe_pen = List[Float64](length=p, fill=0.0)
    if fe_pen_given.given:
        fe_pen = _option_vector(fe_pen_given, p, "fe_pen", "fixed effects", True)
        for k in range(p):  # small-loop(coefficients)
            if fe_pen[k] < 0.0:
                raise Error("ValueError: MixedLM: fe_pen must not be negative")
    if cov_pen > 0.0 and q0 == 0:
        raise Error("ValueError: MixedLM: cov_pen penalizes the random effects' covariance, which this model has not "
            + "(exog_re is None and exog_vc given)")
    var fe = List[Float64](length=p, fill=0.0)
    var cov = List[Float64](length=(p + words) * (p + words), fill=0.0)
    var cov_re = List[Float64](length=max(q0 * q0, 1), fill=0.0)
    var vcomp = List[Float64](length=max(comps, 1), fill=0.0)
    var re = List[Float64](length=g_count * q, fill=0.0)
    var fitted = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var theta = List[Float64](length=max(words, 1), fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var a = List[Int](length=LG_ADDRESSES, fill=0)
    a[LG_Y] = Int(_ptr(w, arr[MM_A_ENDOG]))
    a[LG_X] = Int(_ptr(w, arr[MM_A_EXOG]))
    a[LG_Z] = z
    a[LG_CODES] = Int(groups.codes.unsafe_ptr())
    a[LG_COMP] = Int(parts.columns.unsafe_ptr())
    a[LG_FREE] = Int(free.unsafe_ptr())
    a[LG_START] = Int(start.unsafe_ptr())
    a[LG_FE_PEN] = Int(fe_pen.unsafe_ptr())
    a[LG_FE] = Int(fe.unsafe_ptr())
    a[LG_COV] = Int(cov.unsafe_ptr())
    a[LG_COV_RE] = Int(cov_re.unsafe_ptr())
    a[LG_VCOMP] = Int(vcomp.unsafe_ptr())
    a[LG_RE] = Int(re.unsafe_ptr())
    a[LG_FITTED] = Int(fitted.unsafe_ptr())
    a[LG_RESID] = Int(resid.unsafe_ptr())
    a[LG_THETA] = Int(theta.unsafe_ptr())
    a[LG_SCALARS] = Int(scalars.unsafe_ptr())
    a[LG_COUNTS] = Int(counts.unsafe_ptr())
    var i = List[Int](length=LI_LEN, fill=0)
    i[LI_N] = n
    i[LI_P] = p
    i[LI_Q0] = q0
    i[LI_Q] = q
    i[LI_COMPS] = comps
    i[LI_GROUPS] = g_count
    i[LI_REML] = 1 if reml else 0
    i[LI_MAXITER] = maxiter
    i[LI_METHOD] = method_code
    var floats: List[Float64] = [xatol, fatol, cov_pen]
    slot[].fitted = False
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_LMM_GENERAL, a, i, floats)
    _ = len(groups.codes)
    _ = len(parts.columns)
    _ = len(parts.design)
    _ = len(free)
    _ = len(start)
    _ = len(fe_pen)
    _empty_blocks(slot[])
    # lane w1116: what `_lmm_slope` reads and no attribute holds (one small list, once per fit)
    var kept = List[Float64](capacity=2 * p + words + 2)
    kept.append(1.0)
    kept.append(cov_pen)
    for k in range(p + words):  # small-loop(the parameters)
        kept.append(free[k])
    for k in range(p):  # small-loop(coefficients)
        kept.append(fe_pen[k])
    var kept_words = len(kept)
    _set(slot, MM_B_FIT_WORDS, kept^, 1, kept_words)
    _packed(slot, fe^, cov^, p, cov_re, q0, vcomp, comps, scalars[0])
    if q0 > 0:
        _set(slot, MM_B_COV_RE, cov_re^, q0, q0)
    if comps > 0:
        _set(slot, MM_B_VCOMP, vcomp^, 1, comps)
    _set(slot, MM_B_RE, re^, g_count, q)
    _set(slot, MM_B_FITTED, fitted^, 1, n)
    _set(slot, MM_B_RESID, resid^, 1, n)
    if words > 0:
        _set(slot, MM_B_THETA, theta^, 1, words)
    _set_groups(slot, groups)
    var crit = mm_lmm_criteria(scalars[1], reml, p, q0, n, comps - held)
    var s = List[Float64](length=MM_SCALAR_COUNT, fill=0.0)
    s[MM_S_SCALE] = scalars[0]
    s[MM_S_CONVERGED] = 1.0 if counts[2] != 0 else 0.0
    s[MM_S_N_ITER] = Float64(counts[0])
    s[MM_S_N_EVAL] = Float64(counts[1])
    s[MM_S_NOBS] = Float64(n)
    s[MM_S_GROUPS] = Float64(g_count)
    s[MM_S_K_FE] = Float64(p)
    s[MM_S_K_RE] = Float64(q0)
    s[MM_S_FAMILY] = Float64(MM_FAMILY_GAUSSIAN)
    s[MM_S_LLF] = crit[0]
    s[MM_S_AIC] = crit[1]
    s[MM_S_BIC] = crit[2]
    s[MM_S_REML] = 1.0 if reml else 0.0
    s[MM_S_OBJECTIVE] = scalars[1]
    var method: List[Float64] = [0.0 if reml else 1.0]
    _set(slot, MM_B_METHOD, method^, 1, 1)
    slot[].scalars = s^
    slot[].fitted = True


def _fit_mixed(slot: _SlotPtr, call: _CallPtr, glmm: Bool) raises:
    """MixedLM.fit / MixedGLM.fit: the door's admission (bindings/mixedmodels_lmm_door.mojo `_design` :53-78, then
    groups, then the fit's checks), then LMM_FIT / GLMM_FIT on the route's table, then the result's words (its PACK
    :102-115, :193-214, :287-303)."""
    var kind = MM_KIND_MIXEDGLM if glmm else MM_KIND_MIXEDLM
    var who = _kind_name(kind)
    ref w = slot[].params
    var arr = _arrays(w, kind)
    var ya = arr[MM_A_ENDOG]
    if not ya.given:
        raise Error("ValueError: " + who + ": endog must be one-dimensional")
    _vec(w, ya, who, "endog")
    var n = ya.rows
    var xa = arr[MM_A_EXOG]
    if not xa.given:
        raise Error("ValueError: " + who + ": exog must be one- or two-dimensional")
    _mat(w, xa, who, "exog")
    if xa.rows != n:
        raise Error("ValueError: " + who + ": exog has " + String(xa.rows) + " rows for " + String(n)
            + " endog values")
    if xa.cols < 1:
        raise Error("ValueError: " + who + ": exog must have at least one column")
    # statsmodels: exog_re None is a random intercept (a column of ones)
    var ones = List[Float64](length=n if n > 0 else 1, fill=1.0)
    var za = arr[MM_A_EXOG_RE]
    var z_address = Int(ones.unsafe_ptr())
    var q = 1
    if za.given:
        _mat(w, za, who, "exog_re")
        if za.rows != n:
            raise Error("ValueError: " + who + ": exog_re has " + String(za.rows) + " rows for " + String(n)
                + " endog values")
        if za.cols < 1:
            raise Error("ValueError: " + who + ": exog_re must have at least one column")
        z_address = Int(_ptr(w, za))
        q = za.cols
    var p = xa.cols
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var family = MM_FAMILY_GAUSSIAN
    var reml = False
    var maxiter = 1000
    var xatol = 1e-06
    var fatol = 1e-08
    if glmm:
        family = Int(w[MM_W_FAMILY])
        maxiter = Int(_option(call, _GLMM_MAXITER, 1000.0))
        xatol = _option(call, _GLMM_XATOL, 1e-06)
        fatol = _option(call, _GLMM_FATOL, 1e-08)
        if mm_endog_bad(_ptr(w, ya), n, family, True):
            raise Error("ValueError: MixedGLM: endog must hold 0 and 1 for the binomial family and non-negative "
                + "integers for the Poisson family")
    else:
        reml = _option(call, _LMM_REML, 1.0) != 0.0
        var method = Int(_option(call, _LMM_METHOD, 0.0))
        maxiter = Int(_option(call, _LMM_MAXITER, -1.0))
        if maxiter < 0:  # None: statsmodels' 100 for a gradient method; the simplex takes more, shorter steps
            maxiter = 1000 if method == LMM_METHOD_NM else 100
        if _option(call, _LMM_DO_CG, 1.0) == 0.0:
            method = LMM_METHOD_BFGS
            maxiter = 0
        xatol = _option(call, _LMM_XATOL, 1e-06)
        fatol = _option(call, _LMM_FATOL, 1e-08)
        var dof = n - p if reml else n
        if not (dof > 0):
            raise Error("ValueError: MixedLM: there must be more rows (" + String(n) + ") than fixed effects ("
                + String(p) + ")")
        var tails: List[Int] = [_LMM_START, _LMM_FE_PEN, _LMM_FREE]
        var start = _option_tail(call, _LMM_OPTIONS, _LMM_START, tails)
        var fe_pen = _option_tail(call, _LMM_OPTIONS, _LMM_FE_PEN, tails)
        var free = _option_tail(call, _LMM_OPTIONS, _LMM_FREE, tails)
        var cov_pen = _option(call, _LMM_COV_PEN, 0.0)
        if (method != LMM_METHOD_NM or arr[MM_A_VC].given or start.given or fe_pen.given or free.given
                or cov_pen != 0.0):
            # statsmodels: variance components without exog_re are the model's only random effects
            var q0 = 0 if arr[MM_A_VC].given and not za.given else q
            _fit_lmm_general(slot, call, arr, groups, n, p, q0, z_address, reml, method, maxiter, xatol, fatol, start, free,
                             fe_pen, cov_pen)
            _ = len(ones)  # read through its address above (exog_re None)
            return
    # RUN (the door's words, :157-191 / :251-285)
    var g_count = groups.count
    var tq = mm_theta_count(q)
    var fe = List[Float64](length=p, fill=0.0)
    var side = p if glmm else p + tq  # MixedLM: the packed parameters' covariance; MixedGLM: the fixed effects'
    var cov = List[Float64](length=side * side, fill=0.0)
    var cov_re = List[Float64](length=q * q, fill=0.0)
    var re = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var fitted = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var theta = List[Float64](length=tq, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var addresses = List[Int](length=LA_LEN, fill=0)
    addresses[LA_Y] = Int(_ptr(w, ya))
    addresses[LA_X] = Int(_ptr(w, xa))
    addresses[LA_Z] = z_address
    addresses[LA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[LA_FE] = Int(fe.unsafe_ptr())
    addresses[LA_COV] = Int(cov.unsafe_ptr())
    addresses[LA_COV_RE] = Int(cov_re.unsafe_ptr())
    addresses[LA_RE] = Int(re.unsafe_ptr())
    addresses[LA_FITTED] = Int(fitted.unsafe_ptr())
    addresses[LA_RESID] = Int(resid.unsafe_ptr())
    addresses[LA_THETA] = Int(theta.unsafe_ptr())
    addresses[LA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[LA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=LW_LEN, fill=0)
    words[LW_N] = n
    words[LW_P] = p
    words[LW_Q] = q
    words[LW_GROUPS] = g_count
    if glmm:
        words[GLW_FAMILY] = family
    else:
        words[LW_REML] = 1 if reml else 0
    words[LW_MAXITER] = maxiter
    var floats: List[Float64] = [xatol, fatol]
    slot[].fitted = False
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GLMM_FIT if glmm else MM_NATIVE_OP_LMM_FIT, addresses, words,
                       floats)
    _ = len(ones)  # read through its address above (exog_re None)
    _ = len(groups.codes)
    # PACK's words
    _empty_blocks(slot[])
    if glmm:
        _coefs(slot, fe^, cov^, p)
    else:
        _packed(slot, fe^, cov^, p, cov_re, q, List[Float64](), 0, scalars[0])
    _set(slot, MM_B_COV_RE, cov_re^, q, q)
    re.resize(g_count * q, 0.0)
    _set(slot, MM_B_RE, re^, g_count, q)
    fitted.resize(n, 0.0)
    resid.resize(n, 0.0)
    _set(slot, MM_B_FITTED, fitted^, 1, n)
    _set(slot, MM_B_RESID, resid^, 1, n)
    _set(slot, MM_B_THETA, theta^, 1, tq)
    _set_groups(slot, groups)
    var s = List[Float64](length=MM_SCALAR_COUNT, fill=0.0)
    s[MM_S_CONVERGED] = 1.0 if counts[2] != 0 else 0.0
    s[MM_S_N_ITER] = Float64(counts[0])
    s[MM_S_N_EVAL] = Float64(counts[1])
    s[MM_S_NOBS] = Float64(n)
    s[MM_S_GROUPS] = Float64(g_count)
    s[MM_S_K_FE] = Float64(p)
    s[MM_S_K_RE] = Float64(q)
    s[MM_S_FAMILY] = Float64(family)
    if glmm:
        var crit = mm_glmm_criteria(scalars[0], scalars[1], p, q, n)
        s[MM_S_LLF] = crit[0]
        s[MM_S_AIC] = crit[1]
        s[MM_S_BIC] = crit[2]
        s[MM_S_DEVIANCE] = scalars[0]
        s[MM_S_OBJECTIVE] = scalars[0]
        s[MM_S_LOG_FACT] = scalars[1]
    else:
        var crit = mm_lmm_criteria(scalars[1], reml, p, q, n)
        s[MM_S_SCALE] = scalars[0]
        s[MM_S_LLF] = crit[0]
        s[MM_S_AIC] = crit[1]
        s[MM_S_BIC] = crit[2]
        s[MM_S_REML] = 1.0 if reml else 0.0
        s[MM_S_OBJECTIVE] = scalars[1]
        var method: List[Float64] = [0.0 if reml else 1.0]
        _set(slot, MM_B_METHOD, method^, 1, 1)
        var kept: List[Float64] = [0.0, 0.0]  # lane w1116: the plain fit, for `_lmm_slope` (once per fit)
        _set(slot, MM_B_FIT_WORDS, kept^, 1, 2)
    slot[].scalars = s^
    slot[].fitted = True


def _lmm_slope(slot: _SlotPtr, call: _CallPtr) raises:
    """MixedLM's `objective_gradient` (lane w1116): the derivative of the profiled -2 log-likelihood, with the fit's
    penalties, in every word of theta_ at the fitted theta_ (0 for a word `free` held): its size is how far the fit
    stopped from a stationary point. MADE AT THE FIRST READ after a fit by LMM_SLOPE on the state's route (one
    evaluation and one gradient pass on the column that fitted: mixedmodels/lmm_general.mojo `lmm_general_slope`),
    kept until the next fit or import; the fit keeps `MM_B_FIT_WORDS` for it and computes nothing more."""
    if slot[].cols[MM_B_OBJ_GRADIENT] != 0:
        return
    var who = String("MixedLM")
    var saved = slot[].cols[MM_B_FIT_WORDS]
    if saved < 2:
        raise Error("AttributeError: MixedLM: objective_gradient needs the settings of the fit that made this state; a "
            + "model loaded from its file holds none: fit it again")
    ref w = slot[].params
    var arr = _arrays(w, MM_KIND_MIXEDLM)
    var ya = arr[MM_A_ENDOG]
    var xa = arr[MM_A_EXOG]
    var za = arr[MM_A_EXOG_RE]
    var vc = arr[MM_A_VC]
    var n = ya.rows
    var p = xa.cols
    if not ya.given or not xa.given or p < 1 or slot[].cols[MM_B_PARAMS] != p:
        raise Error("AttributeError: MixedLM: objective_gradient needs the model's endog and exog")
    var ones = List[Float64](length=n if n > 0 else 1, fill=1.0)
    var z_address = Int(ones.unsafe_ptr())
    var q = 1
    if za.given:
        z_address = Int(_ptr(w, za))
        q = za.cols
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var g_count = groups.count
    var general = slot[].blocks[MM_B_FIT_WORDS][0] != 0.0
    var q0 = q
    var parts = _Components()
    var z = z_address
    if general and vc.given:
        q0 = 0 if not za.given else q
        parts = _components(_ptr(w, vc), vc.rows, groups.codes, g_count, n, z_address, q0)
        z = Int(parts.design.unsafe_ptr())
    else:
        for _ in range(q0):  # small-loop(the free effects)
            parts.columns.append(0)
    var q_all = len(parts.columns)
    var comps = parts.count
    var words = mm_theta_count(q0) + comps
    if words < 1 or slot[].cols[MM_B_THETA] != words or (general and saved != 2 * p + words + 2):
        raise Error("AttributeError: MixedLM: objective_gradient needs the fitted theta_")
    var start = List[Float64](length=p + words, fill=0.0)
    for k in range(p):  # small-loop(coefficients: a held one stays at its fitted value)
        start[k] = slot[].blocks[MM_B_PARAMS][k]
    for t in range(words):  # small-loop(the covariance's parameters)
        start[p + t] = slot[].blocks[MM_B_THETA][t]
    var free = List[Float64](length=p + words, fill=1.0)
    var fe_pen = List[Float64](length=p, fill=0.0)
    var cov_pen = 0.0
    if general:
        cov_pen = slot[].blocks[MM_B_FIT_WORDS][1]
        for k in range(p + words):  # small-loop(the parameters)
            free[k] = slot[].blocks[MM_B_FIT_WORDS][2 + k]
        for k in range(p):  # small-loop(coefficients)
            fe_pen[k] = slot[].blocks[MM_B_FIT_WORDS][2 + p + words + k]
    var slope = List[Float64](length=words, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var unwritten = List[Float64](length=1, fill=0.0)  # the fit's other outputs: this operation writes none of them
    var a = List[Int](length=LG_ADDRESSES, fill=Int(unwritten.unsafe_ptr()))
    a[LG_Y] = Int(_ptr(w, ya))
    a[LG_X] = Int(_ptr(w, xa))
    a[LG_Z] = z
    a[LG_CODES] = Int(groups.codes.unsafe_ptr())
    a[LG_COMP] = Int(parts.columns.unsafe_ptr())
    a[LG_FREE] = Int(free.unsafe_ptr())
    a[LG_START] = Int(start.unsafe_ptr())
    a[LG_FE_PEN] = Int(fe_pen.unsafe_ptr())
    a[LG_THETA] = Int(slope.unsafe_ptr())
    a[LG_SCALARS] = Int(scalars.unsafe_ptr())
    var i = List[Int](length=LI_LEN, fill=0)
    i[LI_N] = n
    i[LI_P] = p
    i[LI_Q0] = q0
    i[LI_Q] = q_all
    i[LI_COMPS] = comps
    i[LI_GROUPS] = g_count
    i[LI_REML] = 1 if slot[].scalars[MM_S_REML] != 0.0 else 0
    i[LI_MAXITER] = 0
    i[LI_METHOD] = LMM_METHOD_BFGS
    var floats: List[Float64] = [1e-06, 1e-08, cov_pen]
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_LMM_SLOPE, a, i, floats)
    _ = len(ones)  # read through its address above (exog_re None)
    _ = len(groups.codes)
    _ = len(parts.columns)
    _ = len(parts.design)
    _ = len(free)
    _ = len(start)
    _ = len(fe_pen)
    _ = len(scalars)
    _ = len(unwritten)
    _set(slot, MM_B_OBJ_GRADIENT, slope^, 1, words)


def _glmm_curvature(slot: _SlotPtr, call: _CallPtr) raises:
    """MixedGLM's `objective_gradient` and `objective_hessian` (lane w1116): the derivatives of the Laplace objective
    (-2 log-likelihood, the fit's own: mixedmodels/glmm.mojo) in (fe_params, theta_) at the fitted values, ANALYTIC
    (lane w1116c: mixedmodels/glmm_deriv_words.mojo, one body on both columns; a model with long groups too, audit
    w1116a: mixedmodels/glmm_curvature.mojo LONG GROUPS). MADE TOGETHER AT THE FIRST READ of either after a fit
    or a load, by GLMM_CURVATURE on the state's route (one evaluation and one pass over the groups on the column that
    fitted), kept until the next fit or import; the fit computes and keeps nothing for them."""
    if slot[].cols[MM_B_OBJ_HESSIAN] != 0:
        return
    var who = String("MixedGLM")
    ref w = slot[].params
    var arr = _arrays(w, MM_KIND_MIXEDGLM)
    var ya = arr[MM_A_ENDOG]
    var xa = arr[MM_A_EXOG]
    var za = arr[MM_A_EXOG_RE]
    var n = ya.rows
    var p = xa.cols
    var ones = List[Float64](length=n if n > 0 else 1, fill=1.0)
    var z_address = Int(ones.unsafe_ptr())
    var q = 1
    if za.given:
        z_address = Int(_ptr(w, za))
        q = za.cols
    var tq = mm_theta_count(q)
    if (not ya.given or not xa.given or p < 1 or slot[].cols[MM_B_PARAMS] != p or slot[].cols[MM_B_THETA] != tq):
        raise Error("AttributeError: MixedGLM: objective_hessian needs the model's endog and exog and the fitted theta_")
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var k = p + tq
    var point = List[Float64](capacity=k)
    for j in range(p):  # small-loop(coefficients)
        point.append(slot[].blocks[MM_B_PARAMS][j])
    for t in range(tq):  # small-loop(the covariance factor's words)
        point.append(slot[].blocks[MM_B_THETA][t])
    var made = List[Float64](length=k + k * k, fill=0.0)
    var addresses = List[Int](length=KA_LEN, fill=0)
    addresses[KA_Y] = Int(_ptr(w, ya))
    addresses[KA_X] = Int(_ptr(w, xa))
    addresses[KA_Z] = z_address
    addresses[KA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[KA_POINT] = Int(point.unsafe_ptr())
    addresses[KA_OUT] = Int(made.unsafe_ptr())
    var words = List[Int](length=KW_LEN, fill=0)
    words[KW_N] = n
    words[KW_P] = p
    words[KW_Q] = q
    words[KW_GROUPS] = groups.count
    words[KW_FAMILY] = Int(w[MM_W_FAMILY])
    var floats: List[Float64] = [0.0]  # the analytic derivatives (mixedmodels/plan.mojo KF_STEP)
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GLMM_CURVATURE, addresses, words, floats)
    _ = len(ones)  # read through its address above (exog_re None)
    _ = len(groups.codes)
    _ = len(point)
    var gradient = List[Float64](capacity=k)
    for j in range(k):  # small-loop(the point's words)
        gradient.append(made[j])
    var hessian = List[Float64](capacity=k * k)
    for j in range(k * k):  # small-loop(the Hessian, K x K)
        hessian.append(made[k + j])
    _set(slot, MM_B_OBJ_GRADIENT, gradient^, 1, k)
    _set(slot, MM_B_OBJ_HESSIAN, hessian^, k, k)


# ---------------------------------------------------------------- the result's methods


#: `spec_codes_` word 3: what the fit had that the plain estimating equations do not state, a bit each
comptime MM_SPEC_WEIGHTS = 1       # GEE: weights; MixedLM: exog_vc (variance components)
comptime MM_SPEC_CONSTRAINT = 2    # GEE: a constraint; MixedLM: a parameter `free` holds, or a penalty
comptime MM_SPEC_STRUCTURE = 4     # GEE: a working correlation that is not Independence, Exchangeable or Autoregressive
comptime MM_SPEC_SCALE = 8         # GEE: a stated scale
comptime MM_SPEC_TIME = 16         # GEE: time (the rows of a group are then taken in time's order)
comptime MM_SPEC_OFFSET = 32       # GEE: an offset
comptime MM_SPEC_EXPOSURE = 64     # GEE: an exposure
comptime MM_SPEC_UNKNOWN = 128     # the settings of the fit are not kept (a model loaded from its file)


def _fit_rows(slot: _SlotPtr) raises:
    """`design_`, `design_re_`, `group_codes_` and `spec_codes_` (lane w1120b; the blocks' note above): the rows the fit
    read, as it read them, and which estimating equations it solved. MADE TOGETHER AT THE FIRST READ of any of them
    after a fit or a load, from the state's own NEW words (the data are the model's), kept until the next fit or
    import; a caller who never reads them pays nothing, and the fit computes nothing for them. One copy of the
    model's words (a lent array's elements are read once, into words the state owns: `_owned_words`), one copy of each
    array out of them, and one run of the label encoder over the n group labels (across the host's cores inside): the
    encoder's codes are the fit's own, by the same call. SERIAL here: the copies, whole-array data movement once per
    state."""
    if slot[].cols[MM_B_SPEC_CODES] != 0:
        return
    var kind = slot[].kind
    var who = _kind_name(kind)
    var own = _owned_words(slot[].params, kind)
    var arr = _arrays(own, kind)
    var ya = arr[MM_A_ENDOG]
    var xa = arr[MM_A_EXOG]
    if not ya.given or not xa.given or xa.cols < 1 or xa.rows != ya.rows or ya.rows < 1:
        raise Error("AttributeError: " + who + ": design_ needs the model's endog and exog")
    var n = ya.rows
    var p = xa.cols
    var design = List[Float64](capacity=n * p)
    for k in range(n * p):  # data movement: the design's elements, once per state
        design.append(own[xa.start + k])
    var za = arr[MM_A_EXOG_RE]
    var q = 1
    if kind != MM_KIND_GEE and za.given:
        if za.rows != n or za.cols < 1:
            raise Error("AttributeError: " + who + ": design_re_ needs an exog_re of one row for each endog value")
        q = za.cols
    var random = List[Float64](capacity=n * q)
    if kind != MM_KIND_GEE:
        if za.given:
            for k in range(n * q):  # data movement: the random design's elements, once per state
                random.append(own[za.start + k])
        else:
            for _ in range(n):  # data movement: statsmodels' random intercept, a column of ones
                random.append(1.0)
    var groups = _groups(own, arr[MM_A_GROUPS], n, who)
    var codes = List[Float64](capacity=n)
    for j in range(n):  # data movement: each row's group code, once per state
        codes.append(Float64(Int(groups.codes[j])))
    var family = MM_FAMILY_GAUSSIAN
    var cov = 0
    var reml = 0
    var other = 0
    var ddof = p
    var kept = slot[].cols[MM_B_FIT_WORDS]
    if kind == MM_KIND_GEE:
        family = Int(own[MM_W_FAMILY])
        cov = Int(own[MM_W_COV])
        if arr[MM_A_WEIGHTS].given:
            other |= MM_SPEC_WEIGHTS
        if arr[MM_A_CONSTRAINT].given:
            other |= MM_SPEC_CONSTRAINT
        if cov != MM_COV_INDEPENDENCE and cov != MM_COV_EXCHANGEABLE and cov != MM_COV_AR1:
            other |= MM_SPEC_STRUCTURE
        if kept != 2:
            other |= MM_SPEC_UNKNOWN
        else:
            ddof = Int(slot[].blocks[MM_B_FIT_WORDS][0])
            if Int(slot[].blocks[MM_B_FIT_WORDS][1]) != GEE_SCALE_DEFAULT:
                other |= MM_SPEC_SCALE
        if arr[MM_A_TIME].given:
            other |= MM_SPEC_TIME
        if arr[MM_A_OFFSET].given:
            other |= MM_SPEC_OFFSET
        if arr[MM_A_EXPOSURE].given:
            other |= MM_SPEC_EXPOSURE
    elif kind == MM_KIND_MIXEDLM:
        reml = 1 if slot[].scalars[MM_S_REML] != 0.0 else 0
        if arr[MM_A_VC].given:
            other |= MM_SPEC_WEIGHTS
        if kept < 2:
            other |= MM_SPEC_UNKNOWN
        elif slot[].blocks[MM_B_FIT_WORDS][0] != 0.0:
            # the general fit keeps [1, cov_pen, free (the parameters), fe_pen (p)]: with every parameter free and no
            # penalty its equations are the plain model's
            ref words = slot[].blocks[MM_B_FIT_WORDS]
            if words[1] != 0.0:
                other |= MM_SPEC_CONSTRAINT
            for k in range(2, kept - p):  # small-loop(the parameters `free` names)
                if words[k] == 0.0:
                    other |= MM_SPEC_CONSTRAINT
            for k in range(max(kept - p, 2), kept):  # small-loop(the coefficients' penalties)
                if words[k] != 0.0:
                    other |= MM_SPEC_CONSTRAINT
    else:
        family = Int(own[MM_W_FAMILY])
    _ = len(own)  # (the arrays above were read out of these words, the labels through their address)
    _set(slot, MM_B_DESIGN, design^, n, p)
    if kind != MM_KIND_GEE:
        _set(slot, MM_B_DESIGN_RE, random^, n, q)
    _set(slot, MM_B_GROUP_CODES, codes^, 1, n)
    var spec: List[Float64] = [
        bitcast[DType.float64](UInt64(family)), bitcast[DType.float64](UInt64(cov)),
        bitcast[DType.float64](UInt64(reml)), bitcast[DType.float64](UInt64(other)),
        bitcast[DType.float64](UInt64(ddof)),
    ]
    slot[].blocks[MM_B_SPEC_CODES] = spec^
    slot[].rows[MM_B_SPEC_CODES] = 1
    slot[].cols[MM_B_SPEC_CODES] = MM_SPEC_CODES
    slot[].dtypes[MM_B_SPEC_CODES] = MEMBER_I64  # (whole numbers, as groups_ holds integer labels: their int64 words)


def _fitted_check(slot: _SlotPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _kind_name(slot[].kind) + " is not fitted yet: call fit first")


def _conf_int(slot: _SlotPtr, call: _CallPtr) raises:
    """`conf_int(alpha, cov_type)`: params -/+ z bse, z the normal quantile of 1 - alpha / 2 (bindings/
    mixedmodels_results_door.mojo `mm_conf_int`; alpha's kind and range were checked by the reader), CONF_INT on the
    route's table, into FAMILY+13."""
    _fitted_check(slot)
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < 1 or call[].params == 0:
        # the default lives in the schema only (core/schema/mixedmodels.json alpha 0.05): the host packs it for a
        # call given no keyword (audit-p3-m-gp SHARED NEED S1); the member restated it (audit-p3-n-mixbayes)
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: conf_int reads its option word alpha (the host packs the schema's default)")
    var alpha = F64P(unsafe_from_address=call[].params)[unsafe_offset=0]
    var first = MM_B_PACKED if slot[].kind == MM_KIND_MIXEDLM else MM_B_PARAMS  # MixedLM: of every packed parameter
    var p = slot[].cols[first]
    var z = normal_inv_cdf64(1.0 - alpha / 2.0)
    var bounds = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    var addresses = List[Int](length=CA_LEN, fill=0)
    addresses[CA_PARAMS] = Int(slot[].blocks[first].unsafe_ptr())
    var which = Int(_option(call, 1, 0.0))
    var errors = slot[].blocks[first + MM_B_BSE].copy()
    if which != 0:  # the standard errors of the covariance asked, not of the one the fit chose (GEE)
        if which == 3 and slot[].cols[MM_B_COV_REDUCED] == 0:  # statsmodels' refusal (standard_errors)
            raise Error("ValueError: GEE: `bias_reduced` covariance not available")
        ref cov = slot[].blocks[MM_B_COV_ROBUST if which == 1 else (MM_B_COV_NAIVE if which == 2 else MM_B_COV_REDUCED)]
        for k in range(p):  # small-loop(coefficients)
            errors[k] = sqrtd(cov[k * p + k])
    addresses[CA_BSE] = Int(errors.unsafe_ptr())
    addresses[CA_OUT] = Int(bounds.unsafe_ptr())
    var words: List[Int] = [p]
    var floats: List[Float64] = [z]
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_CONF_INT, addresses, words, floats)
    _ = len(errors)  # read through its address above
    bounds.resize(2 * p, 0.0)
    _set(slot, MM_B_CONF_INT, bounds^, p, 2)


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    """`predict(exog, offset, exposure)`: the fixed effects' mean of each row, g^-1(exog params + offset + log
    exposure); exog None: the model's own exog, offset and exposure (bindings/mixedmodels_results_door.mojo
    `mm_predict` :67-132, its refusals in its words), PREDICT on the route's table, into FAMILY+14."""
    _fitted_check(slot)
    var who = String("predict")
    var kind = slot[].kind
    ref w = slot[].params
    var p = slot[].cols[MM_B_PARAMS]
    var family = Int(slot[].scalars[MM_S_FAMILY])
    var order: List[Int] = [0, 3, 6]
    var xg = _option_tail(call, _PREDICT_OPTIONS, 0, order)
    var x_address = 0
    var off_address = 0
    var exp_address = 0
    var n = 0
    var none_word = List[Float64](length=1, fill=0.0)
    var dummy = Int(none_word.unsafe_ptr())
    var has_offset = False
    var has_exposure = False
    var own = not xg.given and not call[].x.given()
    var wide = List[Float64]()
    if not xg.given and call[].x.given():
        # exog as the call's X (lane w833: the inspection functions and the scorers hand a prediction's rows so; they
        # were ignored, and the model's own rows answered), its offset and exposure absent
        var x = call[].x
        n = x.rows
        if x.cols != p:
            raise Error("ValueError: predict: exog has " + String(x.cols) + " columns for " + String(p)
                + " coefficients")
        if x.data < 0:
            # a hand-off slot: tested here, widened by the device read (mixedmodels/reads_device.mojo)
            if not member_handoff_finite(call[].route, member_word_view(x.data, n, p)):
                raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
            x_address = x.data
        else:
            wide = List[Float64](length=max(n * p, 1), fill=0.0)
            member_convert(x.data, x.dtype, x.stride, Int(wide.unsafe_ptr()), MEMBER_F64, n, p, False)
            x_address = Int(wide.unsafe_ptr())
            if not host_all_finite_f64(F64P(unsafe_from_address=x_address), n * p):
                raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
    elif own:
        var arr = _arrays(w, kind)
        var xa = arr[MM_A_EXOG]
        _mat(w, xa, who, "exog")
        if xa.cols != p:
            raise Error("ValueError: predict: exog has " + String(xa.cols) + " columns for " + String(p)
                + " coefficients")
        n = xa.rows
        x_address = Int(_ptr(w, xa))
        if kind == MM_KIND_GEE:
            var oa = arr[MM_A_OFFSET]
            if oa.given:
                _vec(w, oa, who, "offset")
                if oa.rows != n:
                    raise Error("ValueError: predict: offset has " + String(oa.rows) + " values for " + String(n)
                        + " rows")
                has_offset = True
                off_address = Int(_ptr(w, oa))
            var ea = arr[MM_A_EXPOSURE]
            if ea.given:
                _vec(w, ea, who, "exposure")
                if ea.rows != n:
                    raise Error("ValueError: predict: exposure has " + String(ea.rows) + " values for " + String(n)
                        + " rows")
                has_exposure = True
                exp_address = Int(_ptr(w, ea))
    else:
        var xp = F64P(unsafe_from_address=call[].params + 8 * xg.start)
        if not host_all_finite_f64(xp, xg.rows * xg.cols):
            raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
        if xg.cols != p:
            raise Error("ValueError: predict: exog has " + String(xg.cols) + " columns for " + String(p)
                + " coefficients")
        n = xg.rows
        x_address = Int(xp)
        var og = _option_tail(call, _PREDICT_OPTIONS, 3, order)
        if og.given:
            var op = F64P(unsafe_from_address=call[].params + 8 * og.start)
            if og.matrix and og.cols != 1:
                raise Error("ValueError: predict: offset must be one-dimensional")
            if not host_all_finite_f64(op, og.rows):
                raise Error("ValueError: predict: offset must be finite (NaN or infinity found)")
            if og.rows != n:
                raise Error("ValueError: predict: offset has " + String(og.rows) + " values for " + String(n)
                    + " rows")
            has_offset = True
            off_address = Int(op)
        var eg = _option_tail(call, _PREDICT_OPTIONS, 6, order)
        if eg.given:
            var ep = F64P(unsafe_from_address=call[].params + 8 * eg.start)
            if eg.matrix and eg.cols != 1:
                raise Error("ValueError: predict: exposure must be one-dimensional")
            if not host_all_finite_f64(ep, eg.rows):
                raise Error("ValueError: predict: exposure must be finite (NaN or infinity found)")
            if eg.rows != n:
                raise Error("ValueError: predict: exposure has " + String(eg.rows) + " values for " + String(n)
                    + " rows")
            has_exposure = True
            exp_address = Int(ep)
    var mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var bad_word = List[Int](length=1, fill=0)
    var addresses = List[Int](length=PA_LEN, fill=0)
    addresses[PA_X] = x_address if x_address != 0 else dummy
    addresses[PA_OFFSET] = off_address if has_offset else dummy
    addresses[PA_EXPOSURE] = exp_address if has_exposure else dummy
    addresses[PA_PARAMS] = Int(slot[].blocks[MM_B_PARAMS].unsafe_ptr())
    addresses[PA_OUT] = Int(mu.unsafe_ptr())
    addresses[PA_BAD] = Int(bad_word.unsafe_ptr())
    var words = List[Int](length=PW_LEN, fill=0)
    words[PW_N] = n
    words[PW_P] = p
    words[PW_FAMILY] = family
    words[PW_HAS_OFFSET] = 1 if has_offset else 0
    words[PW_HAS_EXPOSURE] = 1 if has_exposure else 0
    var floats = List[Float64]()
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_PREDICT, addresses, words, floats)
    _ = len(none_word)  # read through its address above
    _ = len(wide)
    if bad_word[0] != 0:
        raise Error("ValueError: predict: exposure must be positive")
    mu.resize(n, 0.0)
    _set(slot, MM_B_PREDICT, mu^, 1, n)


def _query(slot: _SlotPtr, call: _CallPtr) raises:
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        raise Error("TypeError: a " + _kind_name(slot[].kind) + " member's predict is a query (conf_int 1, "
            + "cov_params 2, predict 3): Results.predict reads its rows from its keywords")
    var query = call[].block
    if query == MM_QUERY_CONF_INT:
        _conf_int(slot, call)
    elif query == MM_QUERY_COV_PARAMS:
        _fitted_check(slot)  # the RESULT is cov_params_default, read by its export right after this call
    elif query == MM_QUERY_PREDICT:
        _predict(slot, call)
    elif query == MM_QUERY_SCORE_TEST and slot[].kind == MM_KIND_GEE:
        _fitted_check(slot)
        if slot[].cols[MM_B_SCORE_TEST] == 0:
            raise Error("ValueError: GEE: score_test needs a model fitted with a constraint")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(slot[].kind) + " member has no query " + String(query))


# ---------------------------------------------------------------- the blocks


def _walk(kind: Int) -> List[Int]:
    """The fitted FAMILY blocks of a kind, in MEMBER_BLOCK_BY_INDEX order after SCALARS."""
    var common: List[Int] = [MM_B_PARAMS, MM_B_BSE, MM_B_TVALUES, MM_B_PVALUES, MM_B_COV, MM_B_FITTED, MM_B_RESID,
                             MM_B_GROUPS]
    if kind == MM_KIND_GEE:
        common.append(MM_B_COV_ROBUST)
        common.append(MM_B_COV_NAIVE)
        common.append(MM_B_COV_TYPE)
        common.append(MM_B_VCOMP)
        common.append(MM_B_SCORE_TEST)
        common.append(MM_B_SCORE_TEST + 1)
        common.append(MM_B_SCORE_TEST + 2)
        common.append(MM_B_COV_REDUCED)
    else:
        common.append(MM_B_COV_RE)
        common.append(MM_B_RE)
        common.append(MM_B_THETA)
        if kind == MM_KIND_MIXEDLM:
            common.append(MM_B_METHOD)
            common.append(MM_B_VCOMP)
            for k in range(5):  # small-loop(the packed parameters' table)
                common.append(MM_B_PACKED + k)
            common.append(MM_B_BSE_RE)
    return common^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block; the slot owns the words until this state's next fit, call of the same query, or free."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    _fitted_check(slot)
    var walk = _walk(slot[].kind)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > len(walk):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(slot[].kind) + " member has " + String(len(walk) + 1)
                + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + walk[block - 1]
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, MM_SCALAR_COUNT, MEMBER_F64)
    else:
        var k = block - MEMBER_BLOCK_FAMILY
        var known = False
        for i in range(len(walk)):  # small-loop(the kind's blocks)
            known = known or walk[i] == k
        if k == MM_B_CONF_INT or k == MM_B_PREDICT:
            known = True  # the last call's RESULT (an empty view before such a call)
        if k == MM_B_MODEL:
            # Results.model (decision (d), core/member_host_door.mojo `member_host_attribute_state`): word 0 the
            # member kind of the new state, then its NEW words (this model's own, the data included); one copy,
            # made only when read and kept until the state's next operation
            # (audit fix-trees-meta I) a lent array's elements put in the model's own words (`_owned_words`)
            var own = _owned_words(slot[].params, slot[].kind)
            var count = len(own)
            var made = List[Float64](length=count + 1, fill=Float64(slot[].kind))
            if count > 0:
                unsafe_memcpy(dest=F64P(unsafe_from_address=Int(made.unsafe_ptr()) + 8),
                              src=F64P(unsafe_from_address=Int(own.unsafe_ptr())), count=count)
            _ = len(own)  # read through its address above
            _set(slot, MM_B_MODEL, made^, 1, count + 1)
            known = True
        if (k == MM_B_SCORE_JACOBIAN or k == MM_B_SCORE_RESIDUAL or k == MM_B_DEP_HELD) and slot[].kind == MM_KIND_GEE:
            _gee_joint(slot, call)  # lane w1116: made at the first read of any of the three
            known = True
        if k == MM_B_OBJ_GRADIENT and slot[].kind == MM_KIND_MIXEDLM:
            _lmm_slope(slot, call)  # lane w1116: made at its first read
            known = True
        if (k == MM_B_OBJ_GRADIENT or k == MM_B_OBJ_HESSIAN) and slot[].kind == MM_KIND_MIXEDGLM:
            _glmm_curvature(slot, call)  # lane w1116: made at the first read of either
            known = True
        if (k == MM_B_DESIGN or k == MM_B_GROUP_CODES or k == MM_B_SPEC_CODES
                or (k == MM_B_DESIGN_RE and slot[].kind != MM_KIND_GEE)):
            _fit_rows(slot)  # lane w1120b: made at the first read of any of them
            known = True
        if not known or k < 0 or k >= MM_BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(slot[].kind) + " member has no fitted block " + String(block))
        call[].dst = MemberMatrix(Int(slot[].blocks[k].unsafe_ptr()), slot[].rows[k], slot[].cols[k],
                                  slot[].dtypes[k])
    call[].block = block
    call[].out_cols = len(walk) + 1


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """THE STATE WALK read back (lane w19-core; core/member_walk.mojo): SCALARS first (a new fit: every block of the
    earlier one goes), then each FAMILY block of the kind's walk (`_walk`) by the name `_export` answered, in its own
    dtype (groups_: its labels' float64 / int64 words or TEXT bytes); MEMBER_IMPORT_DONE checks the coefficients'
    sizes against the scalars' k_fe and marks the state fitted. The model's data are its NEW words, which the load's
    construction gave it. A read only: no fit body runs. One copy per block."""
    var kind = slot[].kind
    var name = _kind_name(kind)
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        var words = walk_take_scalars(call[].x, name, MM_SCALAR_COUNT)
        slot[].fitted = False
        _empty_blocks(slot[])
        slot[].scalars = words^
    else:
        if len(slot[].scalars) != MM_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + name + " state imports its scalars block first")
        var k = block - MEMBER_BLOCK_FAMILY
        var walk = _walk(kind)
        var known = False
        for i in range(len(walk)):  # small-loop(the kind's blocks)
            known = known or walk[i] == k
        if not known:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + name + " member imports no fitted block " + String(block))
        slot[].blocks[k] = walk_take_words(call[].x, name, "fitted")
        slot[].rows[k] = call[].x.rows if call[].x.rows > 0 else 0
        slot[].cols[k] = call[].x.cols if call[].x.cols > 0 else 0
        slot[].dtypes[k] = call[].x.dtype & MEMBER_DTYPE_MASK
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var p = Int(slot[].scalars[MM_S_K_FE])
    if (p < 1 or slot[].rows[MM_B_PARAMS] * slot[].cols[MM_B_PARAMS] != p
            or slot[].rows[MM_B_COV] * slot[].cols[MM_B_COV] != p * p
            or slot[].rows[MM_B_BSE] * slot[].cols[MM_B_BSE] != p):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded " + name + " state needs its scalars and every fitted block of the walk "
            + "(params, bse and cov_params of k_fe = " + String(p) + ")")
    slot[].fitted = True


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    # the schema hooks' cov codes (mixedmodels/mixedmodels_schema.mojo) are gee.mojo's (AGENTS.md part 6: a comptime
    # assert lives in a function body)
    comptime assert MM_SCHEMA_COV_INDEPENDENCE == MM_COV_INDEPENDENCE, "the schema's cov codes are gee.mojo's"
    comptime assert MM_SCHEMA_COV_EXCHANGEABLE == MM_COV_EXCHANGEABLE, "the schema's cov codes are gee.mojo's"
    comptime assert MM_SCHEMA_COV_AR1 == MM_COV_AR1, "the schema's cov codes are gee.mojo's"
    comptime assert MM_SCHEMA_COV_NESTED == MMW_COV_NESTED, "the schema's cov codes are gee_general_words.mojo's"
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a mixed-models member takes its NEW words (word 0 the kind)")
    var words = F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=MM_W_KIND])
    if kind < 0 or kind >= MM_KIND_COUNT or Float64(kind) != words[unsafe_offset=MM_W_KIND]:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown mixed-models member kind " + String(words[unsafe_offset=MM_W_KIND]))
    if not mm_is_spec(kind) and call[].param_count < _head(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes at least " + String(_head(kind)) + " NEW words")
    call[].state = _mint(words, call[].param_count, kind)


def _mixedmodels_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAPABILITIES
        var s = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if mm_is_spec(s[].kind):
            return 0
        if member_handoff_route(call[].route):
            return _CAPABILITIES | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY  # (lane w833: `_predict`)
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # every output of this family is a RESULT (data-sized: the fit's p, n and groups), read by name after the call
        member_unsupported("a mixed-models member", operation)
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if mm_is_spec(kind):
        # a specification is a value (passed as `family` / `cov_struct`), never fitted or called: Python's object
        # has no such method
        var what = String("fit") if operation == MEMBER_OP_FIT else String("this operation")
        raise Error("AttributeError: '" + _kind_name(kind) + "' object has no attribute '" + what + "'")
    if operation == MEMBER_OP_FIT:
        if call[].x.given() or call[].y.given() or call[].weights.given():
            raise Error("TypeError: " + _kind_name(kind) + ".fit() takes no data: the model's arrays are its "
                + "constructor's (endog, exog, groups, ...)")
        if call[].fit_output != 0:
            member_unsupported(_kind_name(kind), call[].fit_output)
        if kind == MM_KIND_GEE:
            _fit_gee(slot, call)
        else:
            _fit_mixed(slot, call, kind == MM_KIND_MIXEDGLM)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_kind_name(kind), operation)
    return 0


def mixedmodels_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family 48 MixedModels (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "MixedModels")
        var word = 0
        try:
            word = _mixedmodels_member(operation, address)
        finally:
            handed.close(_CallPtr(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def mixedmodels_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's MixedModels member entry (one line in an image's module initialization, after its table:
    the Python images take it in the Python pass; the C library's route row names the entry at compile time)."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_MIXEDMODELS](mode, vendor, publisher, mixedmodels_member_v2)
