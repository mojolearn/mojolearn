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
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.family_cast_impl import family_min_f32
from core.member_admit_words import member_value_error_finite
from core.io.io_columns import member_handoff_columns
from core.io.io_core import member_handoff_finite, member_handoff_home, member_handoff_new, member_words_view
from core.io.io_words import (
    member_handoff_label_codes, member_handoff_recoded, member_y_floats, member_handoff_weight_marks,
    HANDED_W_NONFINITE, HANDED_W_NEGATIVE, HANDED_W_POSITIVE,
)
from core.member_families import MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE
from core.member_families import MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_TREE
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_XCLUSTER
from core.member_families import MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_XNEIGHBORS
from core.member_families import MEMBER_FAMILY_LINEAR_EXT, MEMBER_FAMILY_ENSEMBLE
from core.member_families import MEMBER_FAMILY_SURVIVAL, MEMBER_FAMILY_SURVX  # lane w1132c
from core.member_families import MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ  # lane w1132d
from core.member_families import MEMBER_FAMILY_FORECAST_X, MEMBER_FAMILY_NLME  # lane w1180
from core.member_families import MEMBER_FAMILY_GRAPH, MEMBER_FAMILY_MANIFOLD  # lane w1144
from core.member_families import MEMBER_FAMILY_PREP  # lane w1145: `handed_weights`
from core.member_families import MEMBER_FAMILY_CAUSAL  # `handed_targets`: an int32 outcome as float64
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL  # lane w1150: `handed_targets`
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.member_family_dummy import MEMBER_FAMILY_DUMMY
from core.member_labels import member_labels_encode, member_labels_indicator, MEMBER_LABELS_ANY_FINITE, MEMBER_LABELS_CLASSES
from core.member_labels_types import MemberLabels
from core.member_predict_dst import MemberLeft
from core.meta_words import meta_labels_without, meta_unlabelled_class, meta_unlabelled_places  # the label -1's words
from std.memory import bitcast


def handed_labels(route: DeviceRoute, mut y: MemberMatrix, est: String, mut held: List[MemberLeft],
                  any_finite: Bool = False) raises -> MemberLabels:
    """The classes of the labels of the hand-off view `y` (float32 or int32, one column), which becomes the view of their
    int32 codes (core/member_labels.mojo `member_labels_encode`, MEMBER_LABELS_CLASSES). `any_finite` (lane w1144;
    MEMBER_LABELS_ANY_FINITE there: UMAP's categorical target): a fraction is a label too."""
    var words = List[UInt64]()
    var codes = member_handoff_label_codes(route, y, words, any_finite)
    if not codes.given():
        var home = member_handoff_home(route, y)
        var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
        var none = List[Int32]()
        # (raises: it holds a NaN, an infinity or, where no class, a fraction)
        var said = member_labels_encode(view, est, none, MEMBER_LABELS_ANY_FINITE if any_finite else MEMBER_LABELS_CLASSES)
        _ = len(home)  # read through its address above
        raise Error("RuntimeError: mojolearn core: the device refused labels the host encodes as " + String(said.count())
                    + " classes")
    var view = codes.view()
    view.dtype = MEMBER_I32
    held.append(MemberLeft(codes^))
    var dtype = MEMBER_I64 if y.dtype == MEMBER_I32 else MEMBER_F64
    y = view
    return MemberLabels(dtype, words^)


def handed_labels_unlabeled(route: DeviceRoute, mut y: MemberMatrix, est: String,
                            mut held: List[MemberLeft], any_finite: Bool = False) raises -> MemberLabels:
    """`handed_labels` of a semi-supervised target (lane w1090i; core/member_labels.mojo `member_labels_encode_unlabeled`: the
    label -1 marks a row of no label): the classes without -1, and `y` the slot of their codes, -1 for such a row, written
    from the encoder's by one launch over a small table where y holds a -1."""
    var labels = handed_labels(route, y, est, held, any_finite)
    var none = meta_unlabelled_class(labels)
    if none < 0:
        return labels^
    var last = len(held) - 1  # (the slot `handed_labels` made)
    member_handoff_recoded(held[last].slot, meta_unlabelled_places(labels.count(), none))
    y = held[last].slot.view()
    y.dtype = MEMBER_I32
    return meta_labels_without(labels, none)


def handed_indicator(route: DeviceRoute, mut y: MemberMatrix, est: String, mut held: List[MemberLeft]) raises -> MemberLabels:
    """A multilabel classifier's target in the hand-off view `y` (float32 or int32, rows x labels; audit w1108a), which
    becomes the view of its float32 truth, 1 where the value is not 0, in a slot `held` owns (core/member_labels.mojo
    `member_labels_indicator`, whose answer and refusals these are). The library's one encoder run on the device finds the
    matrix's distinct whole values, two at most in an indicator; a launch over a table of them where they are not 0 and 1,
    and one that writes the codes as numbers. No row comes home."""
    var words = List[UInt64]()
    var codes = MemberLeft(member_handoff_label_codes(route, y, words))
    if not codes.slot.given() or len(words) > 2:
        var home = member_handoff_home(route, y)
        var view = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
        var none = List[Int32]()
        _ = member_labels_indicator(view, est, none)  # (raises: no indicator)
        _ = len(home)  # read through its address above
        raise Error("RuntimeError: mojolearn core: the device refused a label indicator the host takes")
    var place = List[Int32]()
    var moved = False
    for c in range(len(words)):  # small-loop(the matrix's distinct values: two at most)
        var zero = words[c] == 0 if y.dtype == MEMBER_I32 else bitcast[DType.float64](words[c]) == 0.0
        place.append(Int32(0) if zero else Int32(1))
        moved = moved or place[c] != Int32(c)
    if moved:
        member_handoff_recoded(codes.slot, place)
    var truth = codes.slot.view()
    truth.rows = y.rows
    truth.cols = y.cols
    truth.stride = y.cols
    truth.dtype = MEMBER_I32
    held.append(MemberLeft(member_y_floats(route, truth)))
    _ = codes.slot.given()  # read by the launch above
    y = held[len(held) - 1].slot.view()
    y.dtype = MEMBER_F32
    var columns = List[UInt64](capacity=y.cols)
    for c in range(y.cols):  # small-loop(the labels, once per fit)
        columns.append(UInt64(c))
    return MemberLabels(MEMBER_I64, columns^)


def handed_label_columns(route: DeviceRoute, mut y: MemberMatrix, est: String, mut held: List[MemberLeft],
                         mut classes: List[MemberLabels], mut counts: List[Int]) raises:
    """The classes of each column of the labels of the hand-off view `y` (float32 or int32, rows x outputs; lane w1090i), one
    item a column in `classes` and its count in `counts`, and `y` the view of their int32 codes, rows x outputs, in one
    slot `held` owns (core/member_labels.mojo `member_labels_encode_columns`, each output on its own). A column is taken
    out of the slot, coded by the library's one encoder run on the device (`handed_labels`) and laid in its place: a
    launch each beside the coding, once a column a fit. The first column that is refused is named by that encoder's
    words, as on the host. No row comes home."""
    var given = y
    var joined = member_handoff_new(route, given.rows, given.cols)
    held.append(MemberLeft(joined^))
    var at = len(held) - 1
    var into = held[at].slot.view()
    var first: List[Int32] = [Int32(0)]
    for j in range(given.cols):  # small-loop(the outputs)
        var column = MemberLeft(member_handoff_new(route, given.rows, 1))
        var one = column.slot.view()
        var which: List[Int32] = [Int32(j)]
        member_handoff_columns(route, given, which, one, 0, 1.0)
        one.dtype = given.dtype
        var coded = List[MemberLeft]()  # (this column's codes, freed with it)
        classes.append(handed_labels(route, one, est, coded))
        counts.append(classes[j].count())
        member_handoff_columns(route, one, first, into, j, 1.0)
        _ = column.slot.given()  # read by the coding above
        _ = len(coded)
    into.dtype = MEMBER_I32
    y = into


def handed_y_words(family: Int, est: String) -> String:
    """THE WORDS OF A NON-FINITE y, ONE RULE FOR BOTH PATHS (lane w1090e; audit w1090g): what the fit of this family says
    of a host y that holds a NaN or an infinity, for the door to say of a y in a slot. Empty: scikit-learn's words with
    the estimator's name, X named first when it is not finite either (LinearRegression and Ridge, the forests and trees,
    core/member_host_surface.mojo `member_host_admit`; QNRegressor and LinearSVR, glm/linear_models_admit.mojo
    `linear_models_host_admit`; the neighbours' regressors, cluster/member_admit_neighbors.mojo; SGD, Lasso and
    ElasticNet, the LinearExt kinds and PLS, whose entries' refusal `member_host_entry_refuse` maps to them; the boosting
    family, gbdt/gbdt_member.mojo `_fit_body`, which names y alone: `handed_targets`' `x_any`). The families that name y
    alone in words of their own, each read from its source: SVR and NuSVR (kernel_methods/kernel_family_admit.mojo
    `kernel_svm_admit_fit`, y before X); KernelRidge (`kernel_ridge_admit_fit`). Refusal path only.
    (audit w1090g: two more families stood here with words their host fits no longer say, QNRegressor's and the boosting
    kinds', the second with a clause chosen by y's width; both fits say the words below with the estimator's name.)"""
    if family == MEMBER_FAMILY_KERNEL_SVM:
        return "Input y contains NaN or infinity (" + est + ")."
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return String("ValueError: Input y contains NaN or infinity")
    if family == MEMBER_FAMILY_SURVIVAL or family == MEMBER_FAMILY_SURVX:  # (lane w1132c: survival_member.mojo `surv_durations`)
        return "ValueError: " + est + ": durations must be finite (NaN or infinity found)"
    if family == MEMBER_FAMILY_MANIFOLD:  # (lane w1144: x_ann/mani_umap_run.mojo `umap_continuous_target_dims`)
        return "UMAP continuous y must be finite with one row per sample"
    return String("")


def handed_targets(route: DeviceRoute, x: MemberMatrix, mut y: MemberMatrix, est: String,
                   mut held: List[MemberLeft], x_any: Bool = False, family: Int = -1, pairs: Bool = False) raises:
    """The targets of the hand-off view `y` (rows x targets words: one column, or several for a family that reads them so)
    as a regressor reads them: float32, finite. A y that is not is refused in scikit-learn's words, X first when it is not
    finite either, as the host door refuses them. `x_any` (lane w1090c, asked by lane w1090d): the kind takes missing
    values in X (the boosting family, whose host admission tests no X), so a NaN in X is never the refusal: y alone is
    named. `family`: the fit's, for the two whose host fit names y in words of its own (`handed_y_words`). `pairs`: y is a
    survival forest's (event, time) rows."""
    if family == MEMBER_FAMILY_NN_SEQUENTIAL:
        # (lane w1150) Sequential.fit reads its targets in their own type, class numbers or values, and the door tests no
        # host ones either
        return
    if family == MEMBER_FAMILY_PREP:
        # (lane w1179) TargetEncoder decides by y's own type and values, RegressOut reads int32 covariates as float32 itself
        return
    if pairs:
        # (lane w1179) RandomSurvivalForest's (event, time) rows: float32, as its host fit reads them, and tested by the fit
        # itself, whose refusals name the field and the sample (survx/survx_member.mojo `_rsf_grid_there`)
        if y.dtype == MEMBER_I32:
            var rows = member_y_floats(route, y)
            y = rows.view()
            held.append(MemberLeft(rows^))
        y.dtype = MEMBER_F32
        return
    if y.dtype == MEMBER_I32:
        if family == MEMBER_FAMILY_GRAPH:
            return  # (audit w1149: PAGA's groups, which its member reads as int32)
        # (lane w1150) a survival model's durations: float64, as its host fit reads them (float32 rounds above 2^24)
        # (a causal learner's outcome too: its host fit reads one in float64)
        var floats = member_y_floats(route, y, family == MEMBER_FAMILY_SURVIVAL or family == MEMBER_FAMILY_SURVX
                                     or family == MEMBER_FAMILY_CAUSAL)
        y = floats.view()
        held.append(MemberLeft(floats^))
        return  # (an int32 is finite)
    if (family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ or family == MEMBER_FAMILY_GRAPH
            or family == MEMBER_FAMILY_FORECAST_X  # (lane w1180: GARCH and Prophet test theirs, Croston reads it as it is)
            or family == MEMBER_FAMILY_NLME):  # (lane w1180c: the fit names a record whose DV it needs and has not)
        # (lane w1132d) a forecaster's series: the door tests no host one either; ARIMA takes a NaN as a gap and refuses an
        # infinity itself, naming the series. (lane w1144) Nor PAGA's groups, whose member refuses one in its own words
        y.dtype = MEMBER_F32
        return
    if not member_handoff_finite(route, y):
        # (lane w1090e: the words this family's fit says of a host y, `handed_y_words`; a family with its own names y alone)
        var own = handed_y_words(family, est)
        if (family == MEMBER_FAMILY_SURVIVAL or family == MEMBER_FAMILY_SURVX) and x.home == MEMBER_HOME_HANDOFF and not member_handoff_finite(route, x):  # (its host fit tests X first)
            raise Error("ValueError: " + est + ": X must be finite (NaN or infinity found)")
        if own.byte_length() > 0:
            raise Error(own)
        if not x_any and not member_handoff_finite(route, x):
            raise Error(member_value_error_finite(est, "X"))
        raise Error(member_value_error_finite(est, "y"))
    y.dtype = MEMBER_F64 if (y.dtype & 255) == MEMBER_F64 else MEMBER_F32  # (lane w1132c: a float64 answer, as it is)


def handed_weights(route: DeviceRoute, family: Int, weights: MemberMatrix, rows: Int) raises:
    """The sample weights of the hand-off view `weights` as the host door admits a host array of them
    (core/member_host_surface.mojo `member_host_admit_weights`; `rows`: X's rows), tested on the device in one pass:
    LinearRegression and Ridge a NaN or an infinity; the linear-model families (glm/linear_models_admit.mojo) their shape,
    then a NaN or an infinity, a negative weight, all zero; the kernel families (kernel_methods/kernel_family_admit.mojo)
    those three, their length being the member's; the forests, the extra-trees and the single trees (lane w1107;
    xtrees/trees_member_admit.mojo `trees_member_admit_weights`) a NaN or an infinity, then a negative weight, the length
    and an all-zero total being the fit's own. The same words in the same order. Only a kind that reads its weights
    in a slot (MEMBER_DEVICE_W_FIT) is given them there, so no other family comes here. Nothing for KMeans,
    MiniBatchKMeans, gradient boosting and DBSCAN (lane w1132b): the host door tests no weights of theirs either, the member
    does what it does to a host array of them, where they lie; nor for StandardScaler (lane w1132c), whose fit tests their
    shape and whose program tests them finite, nor for the dummies, whose fits test them there, nor for the multi-task and RANSAC
    regressors, whose fits test their length alone; nor for a meta-estimator (lane w1143): it hands its weights on, as
    scikit-learn's do, and what an estimator below does with a negative or an all-zero one is that estimator's, whichever
    way they came; nor for KBinsDiscretizer and SplineTransformer (lane w1145), whose member tests them in its own words
    (x_prep/prep_member.mojo `_weights_check`). OneClassSVM's length and sign
    (cluster/xneighbors_admit.mojo `ocsvm_check_weights`): a negative weight, not a NaN."""
    if (family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_GBDT
            or family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_DUMMY
            or family == MEMBER_FAMILY_LINEAR_EXT or family == MEMBER_FAMILY_ENSEMBLE or family == MEMBER_FAMILY_PREP):
        return
    if family == MEMBER_FAMILY_XNEIGHBORS:
        if weights.rows * weights.cols != rows:
            raise Error("sample_weight and X have different numbers of samples")
        var said = member_handoff_weight_marks(route, weights)
        var below = (said & HANDED_W_NEGATIVE) != 0
        if not below and (said & HANDED_W_NONFINITE) != 0:
            # (the pass does not say which: a -inf is below zero, a NaN is not; read by the host's own test, once)
            var words = member_handoff_home(route, weights)
            below = family_min_f32(rebind[MutPointer[Float32, MutUntrackedOrigin]](words.unsafe_ptr()), rows) < Float32(0.0)
            _ = len(words)  # read through its address above
        if below:
            raise Error("negative sample_weight is not supported")
        return
    var linear = family == MEMBER_FAMILY_LINEAR
    var forest = family == MEMBER_FAMILY_FOREST
    if forest or family == MEMBER_FAMILY_EXTRA_TREES or family == MEMBER_FAMILY_TREE:
        var held = member_handoff_weight_marks(route, weights)
        if (held & HANDED_W_NONFINITE) != 0:
            raise Error((String("ValueError: ") if forest else String("")) + String(WEIGHTS_WORDS_NONFINITE))
        if (held & HANDED_W_NEGATIVE) != 0:
            raise Error((String("ValueError: ") if forest else String("")) + String(WEIGHTS_WORDS_NEGATIVE))
        return
    if not linear and family != MEMBER_FAMILY_KERNEL_SVM and family != MEMBER_FAMILY_KERNEL_RIDGE:
        if weights.cols != 1:
            raise Error(WEIGHTS_WORDS_RANK)
        if weights.rows != rows:
            raise Error("sample_weight.shape == (" + String(weights.rows) + ",), expected (" + String(rows) + ",)!")
    # (lane w1132b) naive Bayes says the same three in the same order, each with its class word
    # (x_prep/classify_xprep_admit.mojo `naive_bayes_admit_weights`)
    var word = String("ValueError: ") if family == MEMBER_FAMILY_NAIVE_BAYES else String("")
    var marks = member_handoff_weight_marks(route, weights)
    if linear:
        if (marks & HANDED_W_NONFINITE) != 0:
            raise Error("ValueError: Input sample_weight contains NaN or infinity.")  # decision (n), as the host door
        return
    var status = admitted_weight_verdict((marks & HANDED_W_NONFINITE) != 0, (marks & HANDED_W_NEGATIVE) != 0,
                                         (marks & HANDED_W_POSITIVE) != 0, False)
    if status == WEIGHTS_NONFINITE:
        raise Error(word + String(WEIGHTS_WORDS_NONFINITE))
    if status == WEIGHTS_NEGATIVE:
        raise Error(word + String(WEIGHTS_WORDS_NEGATIVE))
    if status == WEIGHTS_ALL_ZERO:
        raise Error(word + String(WEIGHTS_WORDS_ZERO))
