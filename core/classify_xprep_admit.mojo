# SPDX-License-Identifier: Apache-2.0
"""THE INPUT ADMISSION OF THE x_prep CLASSIFIERS (lane fam1-b, 2026-12-06): NaiveBayes (MEMBER_FAMILY_NAIVE_BAYES,
core/naive_bayes_member.mojo) and Discriminant (MEMBER_FAMILY_DISCRIMINANT, core/discriminant_member.mojo), the two
families of the one Python door bindings/prep_classify_native_door.mojo. Every check here is one the Python door
makes BEFORE its member call and the member does not repeat (the members document X as "finite: the caller's
admission tests it"), with the door's words and in the door's order, so a caller with no Python (the C library, R,
the Mojo API) is refused as Python refuses. Python-free.

The Python door keeps its own copy for now (fam1-common.md: bindings/ is not edited in this pass; the generated
Python adapter replaces the door later). Who calls these: core/member_host_surface.mojo `member_host_admit` /
`member_host_admit_weights` dispatch to `xprep_classify_host_admit` / `naive_bayes_admit_weights` for families 9
and 10 (a two-line shared-file edit listed in fam1-b-RESULT.md; this lane edits no shared file).

THE DOOR'S ORDER (bindings/prep_classify_common_door.mojo `cls_x2d`, `encode_y`; bindings/gnb_member_public_door.mojo
`nb_weights`; bindings/da_member_public_door.mojo `_da_count_refusal`):
  X      empty      bindings/admitted_input_unpack.mojo admit_x -> core/admitted_f32_plan.mojo
                    `admitted_f32_shape_check` -> `admitted_empty_refuse` ("mojolearn: X is empty, shape ...")
         finite     core/admitted_input.mojo `admitted_check_f32`: "Input X contains NaN or infinity" (no estimator
                    name: the x_prep doors call admit_x with name "X", not the named form)
         size       cls_x2d: "mojolearn: X exceeds the native Int32 indexing bound" (n > INT32_MAX // d)
         (every operation: fit, partial_fit, predict, predict_proba, predict_log_proba, predict_joint_log_proba,
         decision_function, transform, score: each door call admits X through cls_x2d)
  y      rows       encode_y / partial_walk: "mojolearn: X and y have different numbers of rows"
         codes      the C path only (the Python door encodes labels itself): every code in 0 .. classes-1, the
                    words of core/member_host_surface.mojo's forest check
  counts (Discriminant fit) core/discriminant_member.mojo `_fit_lda` / `_fit_qda` make them at FIT; the Python
                    door makes them BEFORE its fit_data-stage parameter reads on a refusal (`_da_count_refusal`),
                    so the staged path makes them here, after X and y and before the FIT_XY / FIT_DATA stages
  weights (NaiveBayes fit / partial_fit) bindings/admitted_input_unpack.mojo `admit_weights`: shape, finite,
                    sign, all-zero (core/admitted_f32_plan.mojo `admitted_weight_shape`; the other three in one
                    pass, core/admitted_weights.mojo `admitted_weight_status`)

Cost (AGENTS.md "Care"): each scan is one pass split over the host's cores (core/host_finite_scan.mojo,
core/admitted_ids.mojo, core/admitted_input.mojo), once per public call, where the Python door makes the same
pass; nothing runs inside a member's loop and nothing runs on the Python path (the door does not call this file).
"""
from core.member_abi import MemberMatrix, MEMBER_OP_FIT, MEMBER_F32, MEMBER_I32
from core.member_families import MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT
from core.host_finite_scan import host_all_finite_f32
from core.admitted_ids import admitted_codes_in_range
from core.admitted_f32_plan import admitted_empty_refuse, admitted_weight_shape
from core.admitted_weights import admitted_weight_status, WEIGHTS_NONFINITE, WEIGHTS_NEGATIVE, WEIGHTS_ALL_ZERO

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _INT32_MAX = 2147483647

#: The public class of each kind (core/naive_bayes_member.mojo NB_KIND_*, core/discriminant_member.mojo DA_KIND_*):
#: the {estimator} of the refusals. A name list, not an import of the members (this file is admitted before a member
#: is resolved and must not pull a member's image into the C library's admission).
comptime XPREP_NB_GAUSSIAN = 0
comptime XPREP_NB_MULTINOMIAL = 1
comptime XPREP_NB_BERNOULLI = 2
comptime XPREP_NB_COMPLEMENT = 3
comptime XPREP_NB_CATEGORICAL = 4
comptime XPREP_DA_LDA = 0
comptime XPREP_DA_QDA = 1


def xprep_classify_estimator(family: Int, kind: Int) -> String:
    """The public class name of a NaiveBayes / Discriminant member kind ("" for another family or kind)."""
    if family == MEMBER_FAMILY_NAIVE_BAYES:
        if kind == XPREP_NB_GAUSSIAN:
            return String("GaussianNB")
        if kind == XPREP_NB_MULTINOMIAL:
            return String("MultinomialNB")
        if kind == XPREP_NB_BERNOULLI:
            return String("BernoulliNB")
        if kind == XPREP_NB_COMPLEMENT:
            return String("ComplementNB")
        if kind == XPREP_NB_CATEGORICAL:
            return String("CategoricalNB")
    elif family == MEMBER_FAMILY_DISCRIMINANT:
        if kind == XPREP_DA_LDA:
            return String("LinearDiscriminantAnalysis")
        if kind == XPREP_DA_QDA:
            return String("QuadraticDiscriminantAnalysis")
    return String("")


def xprep_classify_admit_x(x: MemberMatrix) raises:
    """X as `cls_x2d` admits it, in its order: empty (rows or features 0), finite (a dense host float32 view: one
    parallel scan), then the Int32 indexing bound. A view that is not dense host float32 (a CSR record, a device
    fold) is left to the member's own view refusal, as `member_host_admit` leaves it."""
    if x.rows <= 0 or x.cols <= 0:
        var rows = x.rows if x.rows > 0 else 0
        var cols = x.cols if x.cols > 0 else 0
        var shape = "(" + String(rows) + ", " + String(cols) + ")"
        admitted_empty_refuse("X", shape, rows != 0)
    if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
        raise Error("Input X contains NaN or infinity")
    if x.rows > _INT32_MAX // x.cols:
        raise Error("mojolearn: X exceeds the native Int32 indexing bound")


def xprep_classify_admit_y(x: MemberMatrix, y: MemberMatrix, classes: Int, est: String) raises:
    """y of a fit / partial_fit / score: as long as X (`encode_y`'s words), then (the C path's class codes) every
    code in 0 .. classes-1. One parallel pass over the codes, once per call."""
    if not y.given():
        return
    if y.rows != x.rows:
        raise Error("mojolearn: X and y have different numbers of rows")
    if y.dense_host(MEMBER_I32) and classes > 0 and not admitted_codes_in_range(y.data, y.rows * y.cols, 0, classes):
        raise Error("ValueError: y holds a class code outside 0 .. " + String(classes - 1)
            + " (the C API takes the labels encoded as codes; " + est + ")")


def discriminant_admit_counts(kind: Int, rows: Int, classes: Int) raises:
    """The class-count refusals of a Discriminant fit (core/discriminant_member.mojo `_fit_lda` :374, `_fit_qda`
    :444; bindings/da_member_public_door.mojo `_da_count_refusal`), made after X and y and before the parameter
    reads of the fit_data stage, as the Python door orders them. The member repeats them at FIT (two compares)."""
    if kind == XPREP_DA_LDA:
        if classes < 2 or rows <= classes:
            raise Error("mojolearn: LinearDiscriminantAnalysis needs at least two classes and more samples than classes")
    elif classes < 2:
        raise Error("mojolearn: QuadraticDiscriminantAnalysis needs at least two classes")


def naive_bayes_admit_weights(weights: MemberMatrix, rows: Int) raises:
    """A NaiveBayes fit's sample weights as `nb_weights` -> `admit_weights` admits them: the shape (one column of
    `rows` words), then finite, the sign and the all-zero rule in that precedence. ONE parallel pass
    (core/admitted_weights.mojo `admitted_weight_status`: non-finite before negative before all zero, the order of
    the door's finite scan then `admitted_weights_run`; lane afam1-b replaced the lane's two passes, a finite scan
    and a sign pass, by this one). Not given (rows 0): nothing (the unweighted fit)."""
    if not weights.given():
        return
    _ = admitted_weight_shape(1 if weights.cols <= 1 else 2, weights.rows, rows)
    if not weights.dense_host(MEMBER_F32):
        return  # another dtype: the member's own view refusal
    var status = admitted_weight_status[DType.float32](_F32P(unsafe_from_address=weights.data), weights.rows, False)
    if status == WEIGHTS_NONFINITE:
        raise Error("Input sample_weight contains NaN or infinity.")
    if status == WEIGHTS_NEGATIVE:
        raise Error("Negative values in data passed to `sample_weight`")
    if status == WEIGHTS_ALL_ZERO:
        raise Error("Sample weights must contain at least one non-zero number.")


def xprep_classify_host_admit(family: Int, kind: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                              classes: Int, est: String) raises:
    """`member_host_admit` for families 9 and 10 (module note): X for every operation; for a fit or partial_fit
    (and a score's y) the labels; for a Discriminant fit the class counts. The weights come after, from
    `naive_bayes_admit_weights` (the staged fit admits them after its FIT_XY stage, as the door does)."""
    xprep_classify_admit_x(x)
    xprep_classify_admit_y(x, y, classes, est)
    if family == MEMBER_FAMILY_DISCRIMINANT and operation == MEMBER_OP_FIT:
        discriminant_admit_counts(kind, x.rows, classes)
