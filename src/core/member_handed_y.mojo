# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SUPERVISED FIT'S y IN A HAND-OFF SLOT, AT THE HOST DOOR (lane w1090; core/member_abi.mojo MEMBER_DEVICE_Y_FIT): what
core/member_host_door.mojo `_fit_steps` does to a host y before the member's FIT, done where y's words lie. A
classifier's labels become its class codes in a second slot, by the library's one encoder run on the device, and only the
classes come home, which classes_ is; a regressor's targets are tested finite there, whole numbers rounded once to float32
there. A y that is refused comes home for the refusal alone: the host's own encoder then says it, in its words and its
order. The slots made here are the fit's (`held`), freed when its frame ends.

THE SAMPLE WEIGHTS IN A SLOT (lane w1090c; MEMBER_DEVICE_W_FIT) are admitted here too, where they lie: `handed_weights`,
the host admission's tests in its order and its words, from three flag words.

COST: once a fit given a y (or weights) in a slot; nothing for any other fit. No state."""
from core.admitted_weights import (
    admitted_weight_verdict, WEIGHTS_NONFINITE, WEIGHTS_NEGATIVE, WEIGHTS_ALL_ZERO, WEIGHTS_WORDS_NONFINITE,
    WEIGHTS_WORDS_NEGATIVE, WEIGHTS_WORDS_ZERO, WEIGHTS_WORDS_RANK,
)
from core.device_route import DeviceRoute
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_admit_words import member_value_error_finite
from core.member_device_io import (
    member_handoff_finite, member_handoff_home, member_handoff_label_codes, member_words_view, member_y_floats,
    member_handoff_weight_marks, HANDED_W_NONFINITE, HANDED_W_NEGATIVE, HANDED_W_POSITIVE,
)
from core.member_families import MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE
from core.member_families import MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_GBDT  # lane w1090e: `handed_y_words`
from core.member_labels import member_labels_encode
from core.member_labels_types import MemberLabels
from core.member_predict_dst import MemberLeft


def handed_labels(route: DeviceRoute, mut y: MemberMatrix, est: String, mut held: List[MemberLeft]) raises -> MemberLabels:
    """The classes of the labels of the hand-off view `y` (float32 or int32, one column), which becomes the view of their
    int32 codes (core/member_labels.mojo `member_labels_encode`, MEMBER_LABELS_CLASSES)."""
    var words = List[UInt64]()
    var codes = member_handoff_label_codes(route, y, words)
    if not codes.given():
        var home = member_handoff_home(route, y)
        var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
        var none = List[Int32]()
        var said = member_labels_encode(view, est, none)  # (raises: it holds a NaN, an infinity or a fraction)
        _ = len(home)  # read through its address above
        raise Error("RuntimeError: mojolearn core: the device refused labels the host encodes as " + String(said.count())
                    + " classes")
    var view = codes.view()
    view.dtype = MEMBER_I32
    held.append(MemberLeft(codes^))
    var dtype = MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64
    y = view
    return MemberLabels(dtype, words^)


#: The kinds whose host fit refuses a non-finite y in words of their own, restated (this module imports no family's
#: words): glm/linear_models_admit.mojo `_QN_REGRESSOR`; gbdt/gbdt_member.mojo `_KIND_REGRESSOR`
comptime _HANDED_QN_REGRESSOR = 1
comptime _HANDED_GBDT_REGRESSOR = 2


def handed_y_words(family: Int, kind: Int, wide: Bool, est: String) -> String:
    """THE WORDS OF A NON-FINITE y, ONE RULE FOR BOTH PATHS (lane w1090e): what the fit of this family and kind says of a
    host y that holds a NaN or an infinity, for the door to say of a y in a slot. Empty: scikit-learn's words with the
    estimator's name, X named first when it is not finite either (LinearRegression and Ridge, the forests and trees,
    core/member_host_surface.mojo `member_host_admit`; LinearSVR, glm/member_admit_linear.mojo; the neighbours' regressors,
    cluster/member_admit_neighbors.mojo; SGD, Lasso and ElasticNet, the LinearExt kinds and PLS, whose entries' refusal
    `member_host_entry_refuse` maps to them). The families that name y alone, in their own words, each read from its
    source: QNRegressor (glm/linear_models_admit.mojo LINEAR_MODELS_NONFINITE_Y); SVR and NuSVR
    (kernel_methods/kernel_family_admit.mojo `kernel_svm_admit_fit`, y before X); KernelRidge (`kernel_ridge_admit_fit`);
    the boosting family (gbdt/gbdt_member.mojo, at its targets: a regressor kind's, any other kind's, `wide` for several
    targets). Refusal path only."""
    if family == MEMBER_FAMILY_LOGISTIC and kind == _HANDED_QN_REGRESSOR:
        return String("Input y contains NaN or infinity")
    if family == MEMBER_FAMILY_KERNEL_SVM:
        return "Input y contains NaN or infinity (" + est + ")."
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return String("ValueError: Input y contains NaN or infinity")
    if family == MEMBER_FAMILY_GBDT:
        if kind == _HANDED_GBDT_REGRESSOR:
            return String("y must be finite")
        return "Input y contains NaN or infinity" + (String(" (the class labels)") if wide else String("")) + " (GradientBoosting)."
    return String("")


def handed_targets(route: DeviceRoute, x: MemberMatrix, mut y: MemberMatrix, est: String,
                   mut held: List[MemberLeft], x_any: Bool = False, family: Int = -1, kind: Int = -1) raises:
    """The targets of the hand-off view `y` (rows x targets words: one column, or several for a family that reads them so)
    as a regressor reads them: float32, finite. A y that is not is refused in scikit-learn's words, X first when it is not
    finite either, as the host door refuses them. `x_any` (lane w1090c, asked by lane w1090d): the kind takes missing
    values in X (the boosting family, whose host admission tests no X), so a NaN in X is never the refusal: y alone is
    named."""
    if y.dtype == MEMBER_I32:
        var floats = member_y_floats(route, y)
        y = floats.view()
        held.append(MemberLeft(floats^))
        return  # (an int32 is finite)
    if not member_handoff_finite(route, y):
        # (lane w1090e: the words this family's fit says of a host y, `handed_y_words`; a family with its own names y alone)
        var own = handed_y_words(family, kind, y.cols > 1, est)
        if own.byte_length() > 0:
            raise Error(own)
        if not x_any and not member_handoff_finite(route, x):
            raise Error(member_value_error_finite(est, "X"))
        raise Error(member_value_error_finite(est, "y"))
    y.dtype = MEMBER_F32


def handed_weights(route: DeviceRoute, family: Int, weights: MemberMatrix, rows: Int) raises:
    """The sample weights of the hand-off view `weights` as the host door admits a host array of them
    (core/member_host_surface.mojo `member_host_admit_weights`; `rows`: X's rows), tested on the device in one pass:
    LinearRegression and Ridge a NaN or an infinity; the linear-model families (glm/linear_models_admit.mojo) their shape,
    then a NaN or an infinity, a negative weight, all zero; the kernel families (kernel_methods/kernel_family_admit.mojo)
    those three, their length being the member's. The same words in the same order. Only a kind that reads its weights
    in a slot (MEMBER_DEVICE_W_FIT) is given them there, so no other family comes here."""
    var linear = family == MEMBER_FAMILY_LINEAR
    if not linear and family != MEMBER_FAMILY_KERNEL_SVM and family != MEMBER_FAMILY_KERNEL_RIDGE:
        if weights.cols != 1:
            raise Error(WEIGHTS_WORDS_RANK)
        if weights.rows != rows:
            raise Error("sample_weight.shape == (" + String(weights.rows) + ",), expected (" + String(rows) + ",)!")
    var marks = member_handoff_weight_marks(route, weights)
    if linear:
        if (marks & HANDED_W_NONFINITE) != 0:
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")  # decision (n), as the host door
        return
    var status = admitted_weight_verdict((marks & HANDED_W_NONFINITE) != 0, (marks & HANDED_W_NEGATIVE) != 0,
                                         (marks & HANDED_W_POSITIVE) != 0, False)
    if status == WEIGHTS_NONFINITE:
        raise Error(WEIGHTS_WORDS_NONFINITE)
    if status == WEIGHTS_NEGATIVE:
        raise Error(WEIGHTS_WORDS_NEGATIVE)
    if status == WEIGHTS_ALL_ZERO:
        raise Error(WEIGHTS_WORDS_ZERO)
