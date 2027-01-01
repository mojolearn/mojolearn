# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INPUT ADMISSION OF THE SCALER, PREP AND SELECT MEMBER FAMILIES IN CORE (lane fam1-f, 2026-12-06): the
input checks their Python doors make before the member call and the members do not repeat, with the doors' words,
so a C / R / Mojo caller is refused as a Python caller is. Python-free; it imports no adapter.

THE CALL POINTS (core/member_host_door.mojo `member_host_fit_named` and core/member_host_surface.mojo
`member_host_admit` call them for MEMBER_FAMILY_SCALER / _PREP / _SELECT: that hook is pass 2, a shared file this
lane does not edit; see ~/mojolearn-evidence/briefs-20261205/fam1-f-RESULT.md). The Python doors keep their own
copies until the generated Python adapter replaces them (AGENTS.md "The order"); nothing here runs on the Python
path, so no check is made twice there.

  `prep_host_admit_x`     at X's admission (the fit's X before the fit_xy stage; every transform's X): the empty X
                          and the Int32 bound in the scaler doors' words (StandardScaler, MinMaxScaler: bindings/
                          preprocessing_input_pyapi_door.mojo:113-122; RobustScaler, MaxAbsScaler: bindings/
                          scaler_door_unpack.mojo:54 `_input` through bindings/x_prep_native_inputs_door.mojo:274),
                          scikit-learn's words for every other class (the lifecycle door's `_check_x_values`,
                          core/admitted_rows_plan.mojo `admitted_rows_shape`, the text the generic admission already
                          raises); Normalizer's finite scan (bindings/prep_transform_pyapi_unpack.mojo:56
                          `prep_finite`: the class does not allow NaN); TargetEncoder's missing y.
  `prep_host_admit_data`  after the fit_xy stage (the doors' data checks that follow their parameter reads):
                          KBinsDiscretizer's finite scan (bindings/prep_encode_words_unpack.mojo:187 `_kbins_finite`,
                          fit and transform), the two-row floor of ClippedStandardScaler and HighlyVariableGenes, the
                          batches' rows (HighlyVariableGenes), RegressOut's covariates (fit and transform), SelectKBest's
                          y rows (bindings/select_public_door.mojo:380).

ORDER AT THE HOOK (lane afam1-f, for pass 2): at a TRANSFORM the doors check X's width against n_features_in_
BEFORE these data checks (KBinsDiscretizer: bindings/prep_kbins_public_door.mojo:245-250, width then the finite
scan; RegressOut: bindings/prep_scprep_native_door.mojo:631-633, `_check_width` then the covariates), so the hook
calls `prep_host_admit_data` for a TRANSFORM after the width refusal (core/member_host_surface.mojo
`member_host_shape`, SCALARS[0]), not before the member's own. At a FIT of the stateless, encode, count-data and
selector classes the doors' X SHAPE check (bindings/public_lifecycle_owner_door.mojo `lifecycle_begin`) runs after
the device read and BEFORE every other parameter check, so `prep_host_admit_x`'s shape part belongs between the
device and the remaining "fit"-stage parameters (fam1-f / afam1-f RESULT, SCHEMA READER NEEDS R29).

Cost: once per public call. Each scan is ONE pass split over the host's cores (core/host_finite_scan.mojo
`host_all_finite_f32`), where the Python door makes the same pass; every other check is a compare of two counts.
Nothing here runs inside a member's loop, and the member's own checks are not repeated (the sample_weight length is
the member's: x_prep/prep_member.mojo `_weights`). SERIAL BY NATURE apart from the scans: a handful of compares.
"""
from core.admitted_refusals import admitted_finite_wording
from core.admitted_rows_plan import admitted_rows_shape
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.abi.abi_core import MemberMatrix, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_families import MEMBER_FAMILY_SCALER, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT
# lane split-seams-b: the kind words from their light module (the members stay out of the front's compile)
from core.prep_kinds import (
    PREP_KIND_ROBUST, PREP_KIND_MAXABS, PREP_KIND_NORMALIZER, PREP_KIND_KBINS, PREP_KIND_TARGET,
    PREP_KIND_SC_SCALE, PREP_KIND_SC_REGRESS, PREP_KIND_SC_HVG, PREP_KIND_LABEL, SELECT_KIND_KBEST,
)
from core.prep_kinds import select_kind_univariate  # lane w550-a2: the univariate selectors' rows check too

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: The scaler doors' words (one line each: the C smoke and the conformance tooling can read them).
comptime PREP_ADMIT_SCALER_EMPTY_TEXT: StaticString = "Scaler requires a nonempty two-dimensional input"
comptime PREP_ADMIT_SCALER_BOUND_TEXT: StaticString = "Scaler exceeds the native Int32 indexing bound"
#: bindings/prep_encode_native_door.mojo:820 (the class name is TargetEncoder's own: the door names the class).
comptime PREP_ADMIT_TARGET_NO_Y_TEXT: StaticString = "TargetEncoder requires y to be passed, but the target y is None."
#: bindings/prep_scprep_native_door.mojo:416 and :552.
comptime PREP_ADMIT_CSS_ROWS_TEXT: StaticString = "ValueError: ClippedStandardScaler needs at least two rows (the variance has ddof 1)"
comptime PREP_ADMIT_HVG_ROWS_TEXT: StaticString = "ValueError: HighlyVariableGenes needs at least two rows (the variance has ddof 1)"
#: bindings/prep_scprep_native_door.mojo:599 and :609.
comptime PREP_ADMIT_REGRESS_NO_Y_TEXT: StaticString = "ValueError: RegressOut needs the covariates of X's rows: pass them as y (n_samples x n_covariates)"
comptime PREP_ADMIT_REGRESS_NO_COLUMN_TEXT: StaticString = "ValueError: RegressOut needs at least one covariate column"
#: bindings/select_public_door.mojo:380 and :387.
comptime PREP_ADMIT_SELECT_ROWS_TEXT: StaticString = "mojolearn: X and y have different numbers of rows"


def prep_admit_scaler_shape(rows: Int, cols: Int) raises:
    """The scaler doors' shape refusals of a two-dimensional X: no rows or no columns, then more words than an Int32
    index reaches (bindings/preprocessing_input_pyapi_door.mojo:120-122, bindings/scaler_door_unpack.mojo:71-74)."""
    if rows < 1 or cols < 1:
        raise Error(String(PREP_ADMIT_SCALER_EMPTY_TEXT))
    if rows > 2147483647 // cols:
        raise Error(String(PREP_ADMIT_SCALER_BOUND_TEXT))


def _scaler_words(family: Int, kind: Int) -> Bool:
    """The classes whose X goes through the scaler doors' `_input` (the scaler words), not the lifecycle door."""
    if family == MEMBER_FAMILY_SCALER:
        return True
    return family == MEMBER_FAMILY_PREP and (kind == PREP_KIND_ROBUST or kind == PREP_KIND_MAXABS)


def _finite(x: MemberMatrix) -> Bool:
    """X's words are all finite (a view the scan cannot read by address is left to the member)."""
    if not x.dense_host(MEMBER_F32):
        return True
    return host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols)


def prep_host_admit_x(family: Int, kind: Int, operation: Int, x: MemberMatrix, y: MemberMatrix, est: String) raises:
    """THE X ADMISSION of a Scaler / Prep / Select member call (module note), in the doors' order: the shape (the
    scaler words or scikit-learn's), then TargetEncoder's missing y (fit), then Normalizer's finite scan. `est` is the
    public class name (core/member_host_surface.mojo `member_host_estimator`); `y` rows 0: not given. Replaces, for
    these families, the generic empty-X refusal of `member_host_admit` (whose words are scikit-learn's: the same text
    for every class but the four scalers)."""
    if family != MEMBER_FAMILY_SCALER and family != MEMBER_FAMILY_PREP and family != MEMBER_FAMILY_SELECT:
        return
    if family == MEMBER_FAMILY_PREP and kind == PREP_KIND_LABEL and not x.given():
        # LabelEncoder / LabelBinarizer (kind 18): a fit and a transform of y alone have no X to admit (their schema
        # methods are X-less, spec 2.6; lane M-PREP); the labels are the core's encoder's to admit
        return
    if _scaler_words(family, kind):
        prep_admit_scaler_shape(x.rows, x.cols)
    elif x.rows <= 0 or x.cols <= 0:
        admitted_rows_shape(x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0, est)
    if family != MEMBER_FAMILY_PREP:
        return
    if kind == PREP_KIND_TARGET and operation == MEMBER_OP_FIT and y.rows <= 0:
        raise Error(String(PREP_ADMIT_TARGET_NO_Y_TEXT))
    if kind == PREP_KIND_NORMALIZER and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
        # parallel: the finite scan splits X's words over the host's cores (host_all_finite_f32)
        if not _finite(x):
            raise Error(admitted_finite_wording(est, "X"))


def _scaler_target(rows: Int, y: MemberMatrix) raises:
    """RobustScaler / MaxAbsScaler fit(X, y): the y scikit-learn ignores, checked as the old door checked it
    (bindings/x_prep_native_inputs_door.mojo `_target` :227-271 and `_target_finite` :133-174, in its words, the class
    name MaxAbsScaler for both, as the door wrote it): a float32 / float64 y holding NaN or infinity is refused (a
    float16, integer or TEXT y is not scanned, as before), then a y whose length is not X's rows. y comes AS GIVEN
    ("y:batch[n,c]?", any dtype; a strided one already made dense by the C boundary). Once per fit given y: one parallel
    finite scan of its words (core/host_finite_scan.mojo), nothing for a fit without y."""
    var code = y.dtype & 255
    var count = y.rows * max(y.cols, 1)
    if count > 0 and y.data != 0 and (code == MEMBER_F32 or code == MEMBER_F64):
        var finite = (host_all_finite_f32(_F32P(unsafe_from_address=y.data), count) if code == MEMBER_F32
                      else host_all_finite_f64(_F64P(unsafe_from_address=y.data), count))
        if not finite:
            raise Error("ValueError: Input y contains NaN or infinity (MaxAbsScaler).")
    if y.rows != rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
            + String(y.rows) + "]")


def prep_host_admit_data(family: Int, kind: Int, operation: Int, x: MemberMatrix, y: MemberMatrix, est: String,
                         fitted_covariates: Int = -1) raises:
    """THE DATA CHECKS a Prep / Select door makes after its parameter reads (the fit_xy stage) and before the member
    call, in its words (module note). `y` rows 0: not given. `fitted_covariates`: RegressOut's n_covariates_ at a
    transform (-1: a fit, or not known)."""
    if family == MEMBER_FAMILY_SELECT:
        if select_kind_univariate(kind) and operation == MEMBER_OP_FIT and y.rows > 0 and y.rows != x.rows:
            raise Error(String(PREP_ADMIT_SELECT_ROWS_TEXT))
        return
    if family != MEMBER_FAMILY_PREP:
        return
    if operation == MEMBER_OP_FIT and (kind == PREP_KIND_ROBUST or kind == PREP_KIND_MAXABS) and y.supplied():
        _scaler_target(x.rows, y)
        return
    if kind == PREP_KIND_KBINS and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
        # parallel: the finite scan splits X's words over the host's cores (host_all_finite_f32)
        if not _finite(x):
            raise Error(admitted_finite_wording(est, "X"))
        return
    if operation == MEMBER_OP_FIT and kind == PREP_KIND_SC_SCALE and x.rows < 2:
        raise Error(String(PREP_ADMIT_CSS_ROWS_TEXT))
    if operation == MEMBER_OP_FIT and kind == PREP_KIND_SC_HVG:
        if x.rows < 2:
            raise Error(String(PREP_ADMIT_HVG_ROWS_TEXT))
        if y.rows > 0 and y.rows != x.rows:
            raise Error("ValueError: X has " + String(x.rows) + " rows but y (the batches) has " + String(y.rows))
        return
    if kind == PREP_KIND_SC_REGRESS and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM):
        # the covariates are the call's y (rows x n_covariates), in the door's `_Cov` order
        if y.rows <= 0:
            raise Error(String(PREP_ADMIT_REGRESS_NO_Y_TEXT))
        if y.rows != x.rows:
            raise Error("ValueError: X has " + String(x.rows) + " rows but the covariates have " + String(y.rows))
        if y.cols < 1:
            raise Error(String(PREP_ADMIT_REGRESS_NO_COLUMN_TEXT))
        if operation == MEMBER_OP_TRANSFORM and fitted_covariates >= 0 and y.cols != fitted_covariates:
            raise Error("ValueError: the covariates have " + String(y.cols) + " columns, RegressOut was fitted with "
                + String(fitted_covariates))
