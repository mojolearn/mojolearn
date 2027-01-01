# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.streaming behind the C interface: the table "mojolearn.streaming.functions.v1" (core/schema/functions/streaming.json), with River's names.

  1 make_detector   an empty ADWIN, DDM, EDDM, Page-Hinkley, KSWIN or quantile (I_KIND)     2 feed_detector   a batch into it
  3 make_model      a Hoeffding tree, a regressor, an adaptive tree, a forest, bagging or boosting that has learned nothing (I_KIND)
  4 learn           a batch into it, and with I_TELLS what it answered of each row before
  5 answer          the classes of rows, their probabilities, or a regressor's numbers (I_TELLS)
  6 nodes           what the trees look like
  7 bound           Hoeffding's bound
  8 answer_vjp      the gradient of 5 in the rows     9 adwin_update_vjp   that of a window's mean, total and variance in its values
 10 make_alma       an ALMA that has learned nothing: 4, 5 and 8 take its record too
 11 quantile_update_vjp   the gradient of a running quantile in its values     12 learn_vjp   that of what 4 answered of a regressor's rows
 13 make_micro      a CluStream or a DenStream without a micro-cluster (I_KIND); 5 answers the nearest one of each row
 14 cluster         a batch into it     15 micro_clusters   what it holds
 16 cluster_many_vjp   the gradient of what 14 leaves in the rows and in the record before them
 17 macro_clusters   the clusters of the stream, made of the micro-clusters     18 micro_clusters_vjp   the gradient of what 15 tells in the record

THE REQUEST: streaming/request.mojo names every word. The work is float64 on every column. A record is a float64 array that the caller holds, so the
library keeps nothing of a stream between two calls. Of a call that was lent an array on the device every answer stays there; what comes home is a
model's head (TH_HEAD numbers, the sizes its words are laid out by), one number of a batch's check and one a round of learning, each counted, and of 16
what streaming/macro.mojo says.
Python-free; no state; each function of this file once per call."""
from checks.numerics import identical_log64
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_ints, f5_lent, f5_shape_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.d64_words import dsqrt64, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.alma import alma_answered_on, alma_learned_on, alma_made_on, alma_pulled_on
from streaming.cells import StreamDevice, StreamHost
from streaming.drift import (
    DetectorAnswers, DetectorAsked, detector_fed_on, detector_made_on, detector_words, ks_critical, quantile_pulled_on, window_pulled_on,
)
from streaming.learn import TreeShape, tree_answered_on, tree_learned_back_on, tree_learned_on, tree_made_on, tree_pulled_on, tree_told_on
from streaming.macro import macro_told_on
from streaming.micro import MicroWaits, micro_answered_on, micro_learned_on, micro_made_on, micro_pulled_on, micro_told_back_on, micro_told_on
from streaming.micro_cells import (
    MICRO_MAGIC, MK_CLUSTREAM, MS_D, MS_EPSILON, MS_FACTOR, MS_FADE, MS_GAP, MS_GROUPS, MS_INIT, MS_KIND, MS_LEAST, MS_MU, MS_PERIOD, MS_Q, MS_ROWS,
    MS_ROWS_HIGH, MS_SEED_HIGH, MS_SEED_LOW, MS_SPEED, MS_WINDOW, micro_behind, micro_words,
)
from streaming.request import (
    A_ANSWERS, A_GRAD, A_GRAD_TOTAL, A_GRAD_VARIANCE, A_N, A_NOMINAL, A_STATE, A_W, A_X, A_Y, F_ALPHA, F_BRANCH, F_DECAY, F_DELTA, F_DRIFT, F_LAMBDA,
    F_RADIUS, F_RATE, F_SECOND, F_SHARE, F_SIZE, F_SWITCH, F_TAU, F_WARN, Given, I_ALTERNATES, I_BINARY, I_BUCKETS, I_CATEGORIES, I_CLASSES, I_CLOCK,
    I_CRITERION, I_DEPTH, I_FEATURES, I_GRACE, I_KIND, I_LEAST, I_LEAST_SPLIT, I_LEAVES, I_MEDIAN, I_MODE, I_MODELS, I_NB_LEAST, I_NOMINAL, I_POOR,
    I_PREDICTION, I_PREPRUNE, I_SAMPLING, I_SEED, I_SPEED, I_SPLITS, I_STAT, I_STREAMS, I_SUBSET, I_SUBSET_WAY, I_TELLS, I_UNWEIGHTED, I_VALUES, I_WINDOW,
    Rows, ST_ADDRESSES, ST_FLOATS, ST_INTS, StreamAnswers, st_beside, st_between, st_count, st_finite, st_given, st_numbers, st_required, st_rows,
    st_seed, st_shape,
)
from streaming.words import (
    ALMA_MAGIC, AL_B, AL_D, AL_HEAD, AL_SLACK, AL_STEP, AL_TURN, AD_BUCKETS, AD_CLOCK, AD_DELTA, AD_GRACE, AD_INNER, AD_LEAST, AD_LEVELS, AD_MOST,
    DD_DRIFT_AT, DD_WARM, DD_WARN_AT, DK_ADWIN, DK_DDM, DK_EDDM, DK_KSWIN, DK_PAGE_HINKLEY, DK_QUANTILE, DT_KIND, ED_ALPHA, ED_BETA, ED_WARM, KW_ALPHA,
    KW_CRITICAL, KW_RING, KW_SEED_HIGH, KW_SEED_LOW, KW_STAT, KW_WINDOW, LF_HEAD, ND_WORDS, PH_ALPHA, PH_DELTA, PH_LEAST, PH_MODE, PH_THRESHOLD, QO_SLOTS,
    QO_WORDS, QT_LEN, ROWS_PART, SC_BOUND, TH_BINARY, TH_BRANCH, TH_C, TH_CATEGORIES, TH_CRITERION, TH_D, TH_DECAY, TH_DELTA, TH_DEPTH, TH_DRIFT_DELTA, TH_GRACE,
    TH_HEAD, TH_KIND, TH_LAMBDA, TH_LEAST_SPLIT, TH_LEAVES, TH_MAGIC, TH_MEDIAN, TH_NB_LEAST, TH_NODES, TH_OBS, TH_POOR, TH_PREDICTION, TH_PREPRUNE,
    TH_RADIUS, TH_RATE, TH_ROUTES, TH_SEED_HIGH, TH_SEED_LOW, TH_SHARE, TH_SPLITS, TH_SUBSET, TH_SWITCH, TH_T, TH_TAU, TH_WARN_DELTA, TH_WEIGHTED,
    TH_WINDOW, TK_BAGGING, TK_BOOSTING, TK_REGRESSOR, TK_TREE, TREE_MAGIC, adwin_words, is_adaptive, is_forest, is_regressor,
)

comptime ST_FN_ABI = "mojolearn.streaming.functions.v1"
comptime ST_FN_MAKE_DETECTOR = 1
comptime ST_FN_FEED = 2
comptime ST_FN_MAKE_MODEL = 3
comptime ST_FN_LEARN = 4
comptime ST_FN_ANSWER = 5
comptime ST_FN_NODES = 6
comptime ST_FN_BOUND = 7
comptime ST_FN_ANSWER_VJP = 8
comptime ST_FN_WINDOW_VJP = 9
comptime ST_FN_MAKE_ALMA = 10
comptime ST_FN_QUANTILE_VJP = 11
comptime ST_FN_LEARN_VJP = 12
comptime ST_FN_MAKE_MICRO = 13
comptime ST_FN_CLUSTER = 14
comptime ST_FN_MICRO = 15
comptime ST_FN_CLUSTER_VJP = 16
comptime ST_FN_MACRO = 17
comptime ST_FN_MICRO_VJP = 18
comptime ST_FN_OPERATION_COUNT = 19  # one past the highest code
comptime ST_FN_OPERATIONS = "1 make_detector -;2 feed_detector -;3 make_model -;4 learn -;5 answer -;6 tree_nodes -;7 hoeffding_bound -;8 answer_vjp -;9 adwin_update_vjp -;10 make_alma -;11 quantile_update_vjp -;12 learn_vjp -;13 make_micro -;14 cluster_many -;15 micro_clusters -;16 cluster_many_vjp -;17 macro_clusters -;18 micro_clusters_vjp -"

comptime _where_root = "mojolearn.streaming."
comptime _MOST_DEPTH = 1000000000
comptime _MIB = 1048576.0


# ---------------------------------------------------------------- the detectors


def _detector_name(kind: Int) -> String:
    var names: List[String] = ["", "ADWIN", "DDM", "EDDM", "PageHinkley", "KSWIN", "Quantile"]
    return names[kind].copy()


def _make_detector[C: WordColumn](q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_where_root) + _detector_name(kind)
    var alone = q[unsafe_offset=I_STREAMS] == -1
    var streams = 1 if alone else st_count(q, I_STREAMS, "n_streams", 1, where)
    var most = st_count(q, I_BUCKETS, "max_buckets", 1, where, 1024) if kind == DK_ADWIN else 0
    var window = st_count(q, I_WINDOW, "window_size", 2, where, 65536) if kind == DK_KSWIN else 0
    var asked = DetectorAsked(kind, detector_words(kind, most, window))
    if kind == DK_ADWIN:
        asked.numbers[AD_DELTA] = st_between(f, F_DELTA, "delta", 0.0, 1.0, True, where)
        asked.numbers[AD_CLOCK] = Float64(st_count(q, I_CLOCK, "clock", 1, where))
        asked.numbers[AD_MOST] = Float64(most)
        asked.numbers[AD_LEAST] = Float64(st_count(q, I_LEAST, "min_window_length", 1, where))
        asked.numbers[AD_GRACE] = Float64(st_count(q, I_GRACE, "grace_period", 1, where))
    elif kind == DK_DDM:
        asked.numbers[DD_WARM] = Float64(st_count(q, I_LEAST, "warm_start", 1, where))
        asked.numbers[DD_WARN_AT] = st_between(f, F_DELTA, "warning_threshold", 0.0, 1.0e6, False, where)
        asked.numbers[DD_DRIFT_AT] = st_between(f, F_SECOND, "drift_threshold", 0.0, 1.0e6, False, where)
    elif kind == DK_EDDM:
        asked.numbers[ED_WARM] = Float64(st_count(q, I_LEAST, "warm_start", 1, where))
        asked.numbers[ED_ALPHA] = st_between(f, F_DELTA, "alpha", 0.0, 1.0, False, where)
        asked.numbers[ED_BETA] = st_between(f, F_SECOND, "beta", 0.0, 1.0, False, where)
    elif kind == DK_PAGE_HINKLEY:
        asked.numbers[PH_LEAST] = Float64(st_count(q, I_LEAST, "min_instances", 1, where))
        asked.numbers[PH_DELTA] = st_between(f, F_DELTA, "delta", 0.0, 1.0e300, False, where)
        asked.numbers[PH_THRESHOLD] = st_between(f, F_SECOND, "threshold", 0.0, 1.0e300, False, where)
        asked.numbers[PH_ALPHA] = st_between(f, F_ALPHA, "alpha", 0.0, 1.0, False, where)
        asked.numbers[PH_MODE] = Float64(q[unsafe_offset=I_MODE])
    elif kind == DK_KSWIN:
        var stat = st_count(q, I_STAT, "stat_size", 1, where, 4096)
        if 2 * stat > window:
            raise Error("ValueError: " + where + ": stat_size must be at most half of window_size, " + String(window // 2) + ", got " + String(stat))
        var alpha = st_between(f, F_DELTA, "alpha", 0.0, 1.0, False, where)
        var seed = st_seed(q, where)
        asked.numbers[KW_ALPHA] = alpha
        asked.numbers[KW_WINDOW] = Float64(window)
        asked.numbers[KW_STAT] = Float64(stat)
        asked.numbers[KW_SEED_LOW] = Float64(seed & 65535)
        asked.numbers[KW_SEED_HIGH] = Float64(seed >> 16)
        asked.numbers[KW_CRITICAL] = Float64(ks_critical(stat, alpha))
    else:
        asked.set_quantile(st_between(f, F_ALPHA, "q", 0.0, 1.0, False, where))
    var answers = StreamAnswers(False)
    var to = DetectorAnswers(answers, kind, streams, len(asked.numbers), alone)
    var none = List[Int](length=1, fill=0)  # (no row was seen)
    if not alone:
        none.append(streams)
    if kind != DK_QUANTILE:
        _ = answers.add("changes", none, MEMBER_I64)
    if kind == DK_DDM or kind == DK_EDDM:
        _ = answers.add("warnings", none, MEMBER_I64)
    detector_made_on[C](asked, streams, to)
    answers.mint(result)


def _feed_detector[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_where_root) + _detector_name(kind) + ".update"
    st_required(a, A_STATE, "state", where)
    st_required(a, A_X, "x", where)
    var held = st_shape(q, A_STATE)
    var fine = len(held) == 2 and held[0] >= 1
    var words = held[1] if fine else 0
    if fine and kind == DK_ADWIN:
        fine = words > AD_BUCKETS and (words - AD_BUCKETS) % (2 * AD_LEVELS) == 0
    elif fine and kind == DK_KSWIN:
        fine = words >= KW_RING + 2
    elif fine:
        fine = words == detector_words(kind, 0, 0)
    var state = st_given(a, q, A_STATE)
    if fine and not state.there:
        fine = st_numbers(state, 1)[DT_KIND] == Float64(kind)
    if not fine:
        raise Error("TypeError: " + where + ": state must be the record of a streaming." + _detector_name(kind) + ", got shape " + f5_shape_text(held))
    var streams = held[0]
    var shape = st_shape(q, A_X)
    var alone = len(shape) < 2
    if len(shape) > 2 or (streams if not alone else 1) != (shape[len(shape) - 1] if not alone else 1) or (alone and streams != 1):
        raise Error("ValueError: " + where + ": x must hold a value of each of the " + String(streams) + " streams a row, (n, " + String(streams)
                    + "), or of one stream (n,) or one number, got shape " + f5_shape_text(shape))
    var n = f5_count(shape) // streams
    if n < 1:
        raise Error("ValueError: " + where + ": x holds no value")
    var x = st_given(a, q, A_X)
    st_finite(x, n * streams, "x", where)
    var answers = StreamAnswers(state.there or x.there)
    var to = DetectorAnswers(answers, kind, streams, words, alone)
    var changes = Given()
    var warnings = Given()
    var rows = List[Int](length=1, fill=n)
    if not alone:
        rows.append(streams)
    if kind != DK_QUANTILE:
        changes = answers.add("changes", rows, MEMBER_I64)
    if kind == DK_DDM or kind == DK_EDDM:
        warnings = answers.add("warnings", rows, MEMBER_I64)
    if kind == DK_ADWIN:
        detector_fed_on[C, DK_ADWIN](state, streams, words, x, n, 256, changes, warnings, to)
    elif kind == DK_DDM:
        detector_fed_on[C, DK_DDM](state, streams, words, x, n, 32, changes, warnings, to)
    elif kind == DK_EDDM:
        detector_fed_on[C, DK_EDDM](state, streams, words, x, n, 32, changes, warnings, to)
    elif kind == DK_PAGE_HINKLEY:
        detector_fed_on[C, DK_PAGE_HINKLEY](state, streams, words, x, n, 32, changes, warnings, to)
    elif kind == DK_KSWIN:
        # (the work of a value is four comparisons for each two of a window's halves, by the most a window has)
        var half = (words - KW_RING) // 2
        detector_fed_on[C, DK_KSWIN](state, streams, words, x, n, 32 + 4 * half * half, changes, warnings, to)
    else:
        detector_fed_on[C, DK_QUANTILE](state, streams, words, x, n, 64, changes, warnings, to)
    answers.mint(result)


# ---------------------------------------------------------------- the models


def _model_name(kind: Int) -> String:
    var names: List[String] = ["", "HoeffdingTreeClassifier", "HoeffdingTreeRegressor", "HoeffdingAdaptiveTreeClassifier", "ARFClassifier",
                               "OzaBaggingClassifier", "OzaBoostingClassifier", "HoeffdingAdaptiveTreeRegressor", "ARFRegressor"]
    return names[kind].copy()


def _subset_of(way: Int, asked: Int, d: Int, where: String) raises -> Int:
    """How many features a leaf of a forest looks at; 0: every one."""
    if way == 0:
        return 0
    if way == 1:
        return max(Int(dsqrt64(Float64(d)) + 0.5), 1)
    if way == 2:
        return max(Int(identical_log64(Float64(d)) / 0.6931471805599453 + 0.5), 1)
    if asked < 1 or asked > d:
        raise Error("ValueError: " + where + ": max_features must be 'sqrt', 'log2', None or from 1 to the " + String(d) + " features, got "
                    + String(asked))
    return asked


def _make_model[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_where_root) + _model_name(kind)
    var d = st_count(q, I_FEATURES, "n_features", 1, where)
    var c = 0 if is_regressor(kind) else st_count(q, I_CLASSES, "n_classes", 2, where)
    var t = st_count(q, I_MODELS, "n_models", 1, where, 65536) if is_forest(kind) or kind == TK_BAGGING or kind == TK_BOOSTING else 1
    # the features that hold categories
    var nominal = List[Int](length=d, fill=0)
    var count = q[unsafe_offset=I_NOMINAL] if a[unsafe_offset=A_NOMINAL] != 0 else 0
    var categories = 0
    if count > 0:
        categories = st_count(q, I_CATEGORIES, "max_categories", 2, where, 65536)
        var places = f5_lent[DType.float64](a[unsafe_offset=A_NOMINAL], count)
        for k in range(count):  # small-loop(the nominal features)
            var p = places[k]
            if not (p >= 0.0 and p < Float64(d)) or Float64(Int(p)) != p:
                raise Error("ValueError: " + where + ": nominal_attributes must hold places of features, 0 to " + String(d - 1) + ", got " + String(p))
            nominal[Int(p)] = categories
    var numeric = False
    for k in range(d):  # small-loop(the features)
        numeric = numeric or nominal[k] == 0
    var head = List[Float64](length=TH_HEAD, fill=0.0)
    head[TH_MAGIC] = Float64(TREE_MAGIC)
    head[TH_KIND] = Float64(kind)
    head[TH_D] = Float64(d)
    head[TH_C] = Float64(c)
    head[TH_T] = Float64(t)
    head[TH_CATEGORIES] = Float64(categories)
    var obs = (5 * c if c > 0 else 1 + QO_SLOTS * QO_WORDS) if numeric else 0
    if count > 0:
        obs = max(obs, categories * (c if c > 0 else 3))
    head[TH_OBS] = Float64(obs)
    var routes = 1
    if is_forest(kind):
        routes = 2
    elif is_adaptive(kind):
        routes = 1 + st_count(q, I_ALTERNATES, "max_alternates", 1, where, 64)
    head[TH_ROUTES] = Float64(routes)
    # as many leaves as max_leaves and max_size leave room for
    var leaves = st_count(q, I_LEAVES, "max_leaves", 1, where)
    var size = f[unsafe_offset=F_SIZE]
    if not (size > 0.0) or size - size != 0.0:
        raise Error("ValueError: " + where + ": max_size must be a positive number of MiB, got " + String(size))
    var each = LF_HEAD + (c if c > 0 else 4 + d) + d + d * obs + 2 * ND_WORDS + (2 * adwin_words(AD_INNER) if is_adaptive(kind) else 0)
    var room = size * _MIB / (8.0 * Float64(t) * Float64(each))
    if Float64(leaves) > room:
        leaves = Int(room)
    var least = 4 if is_forest(kind) or is_adaptive(kind) else 3
    if leaves < least:
        raise Error("ValueError: " + where + ": max_leaves and max_size leave room for " + String(leaves) + " leaves a tree; a split needs "
                    + String(least) + ": raise them (a leaf here takes " + String(8 * each) + " bytes)")
    head[TH_LEAVES] = Float64(leaves)
    head[TH_NODES] = Float64(2 * leaves + routes)
    head[TH_GRACE] = Float64(st_count(q, I_GRACE, "grace_period", 1, where))
    head[TH_DEPTH] = Float64(_MOST_DEPTH if q[unsafe_offset=I_DEPTH] == -1 else st_count(q, I_DEPTH, "max_depth", 0, where))
    head[TH_CRITERION] = Float64(q[unsafe_offset=I_CRITERION])
    head[TH_DELTA] = st_between(f, F_DELTA, "delta", 0.0, 1.0, True, where)
    head[TH_TAU] = st_between(f, F_TAU, "tau", 0.0, 1.0e300, False, where)
    head[TH_PREDICTION] = Float64(q[unsafe_offset=I_PREDICTION])
    head[TH_BINARY] = Float64(q[unsafe_offset=I_BINARY])
    head[TH_PREPRUNE] = Float64(q[unsafe_offset=I_PREPRUNE])
    head[TH_POOR] = Float64(q[unsafe_offset=I_POOR])
    if c > 0:
        head[TH_NB_LEAST] = Float64(st_count(q, I_NB_LEAST, "nb_threshold", 0, where))
        head[TH_SPLITS] = Float64(st_count(q, I_SPLITS, "n_splits", 1, where, 65536))
        head[TH_SHARE] = st_between(f, F_SHARE, "max_share_to_split", 0.0, 1.0, False, where)
        head[TH_BRANCH] = st_between(f, F_BRANCH, "min_branch_fraction", 0.0, 1.0, False, where)
    else:
        head[TH_LEAST_SPLIT] = Float64(st_count(q, I_LEAST_SPLIT, "min_samples_split", 1, where))
        head[TH_RADIUS] = st_between(f, F_RADIUS, "radius", 0.0, 1.0e300, True, where)
        head[TH_DECAY] = st_between(f, F_DECAY, "model_selector_decay", 0.0, 1.0, False, where)
        head[TH_RATE] = st_between(f, F_RATE, "leaf_learning_rate", 0.0, 1.0e300, False, where)
    if kind != TK_TREE and kind != TK_REGRESSOR:
        var seed = st_seed(q, where)
        head[TH_SEED_LOW] = Float64(seed & 65535)  # (streaming/words.mojo `seed_of`)
        head[TH_SEED_HIGH] = Float64(seed >> 16)
    if is_forest(kind):
        head[TH_LAMBDA] = st_between(f, F_LAMBDA, "lambda_value", 0.0, 16777216.0, True, where)
        head[TH_SUBSET] = Float64(_subset_of(q[unsafe_offset=I_SUBSET_WAY], q[unsafe_offset=I_SUBSET], d, where))
        head[TH_WEIGHTED] = 0.0 if q[unsafe_offset=I_UNWEIGHTED] != 0 else 1.0
        head[TH_WARN_DELTA] = st_between(f, F_WARN, "warning_delta", 0.0, 1.0, False, where)
        head[TH_DRIFT_DELTA] = st_between(f, F_DRIFT, "drift_delta", 0.0, 1.0, False, where)
        if c == 0:
            head[TH_MEDIAN] = Float64(q[unsafe_offset=I_MEDIAN])
    elif kind == TK_BAGGING:
        head[TH_LAMBDA] = 1.0
    elif is_adaptive(kind):
        head[TH_LAMBDA] = 1.0 if q[unsafe_offset=I_SAMPLING] != 0 else 0.0
        head[TH_WINDOW] = Float64(st_count(q, I_WINDOW, "drift_window_threshold", 1, where))
        head[TH_SWITCH] = st_between(f, F_SWITCH, "switch_significance", 0.0, 1.0, True, where)
    var shape = TreeShape(head)
    if shape.words() > 2147483647:
        raise Error("ValueError: " + where + ": the model would hold more than 2147483647 numbers; lower max_leaves or max_size")
    var answers = StreamAnswers(False)
    var to = answers.add("model", List[Int](length=1, fill=shape.words()), MEMBER_F64)
    _ = answers.add("y_pred", List[Int](length=1, fill=0), MEMBER_F32 if c == 0 else MEMBER_I64)  # (no row was seen)
    tree_made_on[C](shape, nominal, to)
    answers.mint(result)


def _make_alma[C: WordColumn](q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "ALMAClassifier"
    var d = st_count(q, I_FEATURES, "n_features", 1, where)
    var head = List[Float64](length=TH_HEAD, fill=0.0)
    head[TH_MAGIC] = Float64(ALMA_MAGIC)
    head[AL_D] = Float64(d)
    head[AL_SLACK] = 1.0 - st_between(f, F_ALPHA, "alpha", 0.0, 1.0, False, where)
    head[AL_B] = st_between(f, F_SECOND, "B", 0.0, 1.0e300, False, where)
    head[AL_STEP] = st_between(f, F_DELTA, "C", 0.0, 1.0e300, True, where)
    head[AL_TURN] = 1.0
    var answers = StreamAnswers(False)
    var to = answers.add("model", List[Int](length=1, fill=AL_HEAD + d), MEMBER_F64)
    _ = answers.add("y_pred", List[Int](length=1, fill=0), MEMBER_I64)  # (no row was seen)
    alma_made_on[C](head, d, to)
    answers.mint(result)


def _make_micro[C: WordColumn](q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_where_root) + ("CluStream" if kind == MK_CLUSTREAM else "DenStream")
    var d = st_count(q, I_FEATURES, "n_features", 1, where)
    var most = st_count(q, I_LEAVES, "max_micro_clusters", 2, where, 65536)
    var head = List[Float64](length=TH_HEAD, fill=0.0)
    head[TH_MAGIC] = Float64(MICRO_MAGIC)
    head[MS_KIND] = Float64(kind)
    head[MS_D] = Float64(d)
    head[MS_Q] = Float64(most)
    if kind == MK_CLUSTREAM:
        head[MS_FACTOR] = st_between(f, F_DELTA, "micro_cluster_r_factor", 0.0, 1.0e150, True, where)
        head[MS_WINDOW] = Float64(st_count(q, I_WINDOW, "time_window", 1, where))
        head[MS_GROUPS] = Float64(st_count(q, I_MODELS, "n_macro_clusters", 1, where, 65536))
        if q[unsafe_offset=I_CLOCK] != -1:
            head[MS_GAP] = Float64(st_count(q, I_CLOCK, "time_gap", 1, where))
        var seed = st_seed(q, where)
        head[MS_SEED_LOW] = Float64(seed & 65535)  # (streaming/words.mojo `seed_of`)
        head[MS_SEED_HIGH] = Float64(seed >> 16)
    else:
        var fade = st_between(f, F_LAMBDA, "decaying_factor", 0.0, 1024.0, True, where)
        var beta = st_between(f, F_SECOND, "beta", 0.0, 1.0, False, where)
        var mu = st_between(f, F_ALPHA, "mu", 0.0, 1.0e300, True, where)
        var least = beta * mu
        if not (least > 1.0):
            raise Error("ValueError: " + where + ": beta times mu must be above 1, the weight of one row, got " + String(least))
        head[MS_FADE] = fade * 0.6931471805599453
        head[MS_LEAST] = least
        head[MS_MU] = mu
        if q[unsafe_offset=I_LEAST] != -1:
            # (each of the rows that wait holds a bit of every one: 16 MiB of words for 8192)
            head[MS_INIT] = Float64(st_count(q, I_LEAST, "n_samples_init", 1, where, 8192))
        head[MS_EPSILON] = st_between(f, F_RADIUS, "epsilon", 0.0, 1.0e150, True, where)
        head[MS_SPEED] = Float64(st_count(q, I_SPEED, "stream_speed", 1, where))
        # T: the time in which the weight beta mu fades to beta mu - 1, a whole number of units
        var period = identical_log64(least / (least - 1.0)) / head[MS_FADE]
        if not (period < 1.0e9):
            raise Error("ValueError: " + where + ": decaying_factor, beta and mu would let a micro-cluster stand for " + String(period) + " units of time")
        var whole_period = Int(period)
        head[MS_PERIOD] = Float64(whole_period if Float64(whole_period) >= period else whole_period + 1)
    var words = micro_words(d, most) + micro_behind(d, most, Int(head[MS_GAP]), Int(head[MS_INIT]))
    if d > 2147483647 // most or words > 2147483647:
        raise Error("ValueError: " + where + ": the model would hold more than 2147483647 numbers; lower max_micro_clusters"
                    + (" or n_samples_init" if head[MS_INIT] > 0.0 else ""))
    var answers = StreamAnswers(False)
    var to = answers.add("model", List[Int](length=1, fill=words), MEMBER_F64)
    _ = answers.add("labels", List[Int](length=1, fill=0), MEMBER_I64)  # (no row was seen)
    micro_made_on[C](head, words, to)
    answers.mint(result)


struct MicroShape(Movable):
    """The sizes of a record of micro-clusters; `most` is 0 where the record is another model's."""

    var d: Int
    var most: Int
    var words: Int         # the record's
    var init: Int          # n_samples_init
    var head: List[Float64]

    def __init__(out self, head: List[Float64], q: F5IntPtr, where: String) raises:
        self.d = 0
        self.most = 0
        self.words = f5_count(st_shape(q, A_STATE))
        self.init = 0
        self.head = List[Float64]()
        if head[TH_MAGIC] != Float64(MICRO_MAGIC):
            return
        var fine = head[MS_D] >= 1.0 and head[MS_D] <= 2147483647.0 and head[MS_Q] >= 2.0 and head[MS_Q] <= 65536.0
        fine = fine and head[MS_GAP] >= 0.0 and head[MS_GAP] <= 2147483647.0 and head[MS_INIT] >= 0.0 and head[MS_INIT] <= 8192.0
        if not fine:
            raise Error(_refused_model(where))
        self.d = Int(head[MS_D])
        self.most = Int(head[MS_Q])
        self.init = Int(head[MS_INIT])
        if micro_words(self.d, self.most) + micro_behind(self.d, self.most, Int(head[MS_GAP]), self.init) != self.words:
            raise Error(_refused_model(where))
        self.head = head.copy()

    def waits(self, n: Int) -> MicroWaits:
        """Which of the next n rows wait: those before the n_samples_init-th that the record learns."""
        var behind = Int(self.head[MS_ROWS]) + ROWS_PART * Int(self.head[MS_ROWS_HIGH])
        return MicroWaits(self.init, max(self.init - behind, 0), n)


def _micro_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> MicroShape:
    """The record of a CluStream or a DenStream, and no other."""
    var shape = MicroShape(_head_of(a, q, where), q, where)
    if shape.most == 0:
        raise Error("TypeError: " + where + ": model must be a CluStream or a DenStream of mojolearn.streaming, or the float64 array one holds")
    return shape^


def _cluster[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "cluster_many"
    var shape = _micro_of(a, q, where)
    var rows = st_rows(a, q, shape.d, where)
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there)
    var to = answers.add("model", List[Int](length=1, fill=shape.words), MEMBER_F64)
    var labels = answers.add("labels", rows.lead(), MEMBER_I64)
    micro_learned_on[C](shape.d, shape.most, shape.waits(rows.n), shape.words, state, x, rows.n, to, labels)
    answers.mint(result)


def _macro_clusters[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "macro_clusters"
    var shape = _micro_of(a, q, where)
    var state = st_given(a, q, A_STATE)
    var x = Given()
    var n = 0
    var lead = List[Int](length=1, fill=0)  # (no row is asked)
    if a[unsafe_offset=A_X] != 0:
        var rows = st_rows(a, q, shape.d, where)
        x = st_given(a, q, A_X)
        n = rows.n
        lead = rows.lead()
    var answers = StreamAnswers(state.there or x.there)
    macro_told_on[C](shape.head, shape.d, shape.most, shape.head[MS_GAP] > 0.0, shape.words, state, x, n, lead, answers)
    answers.mint(result)


def _cluster_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradients in the rows and in the record before them, of a number whose gradient in the record after them is given."""
    var where = String(_where_root) + "cluster_many_vjp"
    var shape = _micro_of(a, q, where)
    var rows = st_rows(a, q, shape.d, where)
    st_required(a, A_GRAD, "grad_model", where)
    var all = shape.words
    var given = st_shape(q, A_GRAD)
    if len(given) != 1 or given[0] != all:
        raise Error("ValueError: " + where + ": grad_model must have the model's shape, (" + String(all) + ",), got shape " + f5_shape_text(given))
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var bar = st_given(a, q, A_GRAD)
    st_finite(bar, all, "grad_model", where)
    var answers = StreamAnswers(state.there or x.there or bar.there)
    var to_x = answers.add("grad_X", st_shape(q, A_X), MEMBER_F32)
    var to_state = answers.add("grad_model", List[Int](length=1, fill=all), MEMBER_F32)
    micro_pulled_on[C](shape.d, shape.most, shape.waits(rows.n), all, state, x, rows.n, bar, to_x, to_state)
    answers.mint(result)


def _micro_clusters[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "micro_clusters"
    var shape = _micro_of(a, q, where)
    var state = st_given(a, q, A_STATE)
    var answers = StreamAnswers(state.there)
    var places = List[Int](length=1, fill=shape.most)
    var to = List[Given]()
    to.append(answers.add("centers", [shape.most, shape.d], MEMBER_F32))
    to.append(answers.add("weights", places, MEMBER_F32))
    to.append(answers.add("radii", places, MEMBER_F32))
    to.append(answers.add("kinds", places, MEMBER_I64))
    micro_told_on[C](shape.d, shape.most, state, to)
    answers.mint(result)


def _micro_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradient in the record of a number whose gradients in the centres, the weights and the radii are given."""
    var where = String(_where_root) + "micro_clusters_vjp"
    var shape = _micro_of(a, q, where)
    var state = st_given(a, q, A_STATE)
    var places: List[Int] = [A_GRAD, A_GRAD_TOTAL, A_GRAD_VARIANCE]
    var names: List[String] = ["grad_centers", "grad_weights", "grad_radii"]
    var bars = List[Given]()
    var there = state.there
    var given = False
    for k in range(3):  # small-loop(the three answers)
        if a[unsafe_offset=places[k]] == 0:
            bars.append(Given())
            continue
        var wanted = List[Int](length=1, fill=shape.most)
        if k == 0:
            wanted.append(shape.d)
        var found = f5_shape_text(st_shape(q, places[k]))
        if found != f5_shape_text(wanted):
            raise Error("ValueError: " + where + ": " + names[k] + " must have the answer's shape, " + f5_shape_text(wanted) + ", got " + found)
        given = True
        bars.append(st_given(a, q, places[k]))
        there = there or bars[k].there
    if not given:
        raise Error("TypeError: " + where + ": give grad_centers, grad_weights or grad_radii")
    var answers = StreamAnswers(there)
    var to = answers.add("grad_model", List[Int](length=1, fill=shape.words), MEMBER_F32)
    micro_told_back_on[C](shape.d, shape.most, shape.words, state, bars, to, where)
    answers.mint(result)


def _refused_model(where: String) -> String:
    return String("TypeError: ") + where + ": model must be a tree or an ensemble of mojolearn.streaming, or the float64 array one holds"


def _head_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Float64]:
    """The settings a model's record begins with: they come home from a record on the device."""
    st_required(a, A_STATE, "model", where)
    if f5_count(st_shape(q, A_STATE)) < TH_HEAD:
        raise Error(_refused_model(where))
    return st_numbers(st_given(a, q, A_STATE), TH_HEAD)


def _alma_features(head: List[Float64], q: F5IntPtr, where: String) raises -> Int:
    """The features of an ALMA's record, 0 where the record is another model's."""
    if head[TH_MAGIC] != Float64(ALMA_MAGIC):
        return 0
    var count = f5_count(st_shape(q, A_STATE)) - AL_HEAD
    if count < 1 or head[AL_D] != Float64(count):
        raise Error(_refused_model(where))
    return count


def _shape_of(head: List[Float64], q: F5IntPtr, where: String) raises -> TreeShape:
    """The trees a record holds."""
    var refusal = _refused_model(where)
    var count = f5_count(st_shape(q, A_STATE))
    if head[TH_MAGIC] != Float64(TREE_MAGIC):
        raise Error(refusal)
    var sizes: List[Int] = [TH_D, TH_T, TH_NODES, TH_LEAVES, TH_OBS, TH_ROUTES]
    for k in range(len(sizes)):  # small-loop(the sizes)
        if not (head[sizes[k]] >= 1.0 and head[sizes[k]] <= 2147483647.0):
            raise Error(refusal)
    var shape = TreeShape(head)
    if shape.words() != count:
        raise Error(refusal)
    return shape^


def _refused_classifier(where: String) -> String:
    return String("TypeError: ") + where + ": model must be a regressor; a classifier's answers are predict_many's"


def _kind_matches(g: TreeShape, values: Bool, where: String) raises:
    if values and g.c > 0:
        raise Error(_refused_classifier(where))
    if not values and g.c == 0:
        raise Error("TypeError: " + where + ": model must be a classifier; a regressor's answers are predict_values'")


def _alma_learn[C: WordColumn](a: F5IntPtr, q: F5IntPtr, d: Int, tells: Bool, where: String, result: Int) raises:
    """`_learn` of an ALMA's record."""
    var rows = st_rows(a, q, d, where)
    st_required(a, A_Y, "y", where)
    var y = st_beside(a, q, A_Y, "y", rows, where)
    if a[unsafe_offset=A_W] != 0:
        raise Error("TypeError: " + where + ": w must be None for an ALMAClassifier, which takes each row once")
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there or y.there)
    var to = answers.add("model", List[Int](length=1, fill=AL_HEAD + d), MEMBER_F64)
    var says = Given()
    if tells:
        says = answers.add("y_pred", rows.lead(), MEMBER_I64)
    alma_learned_on[C](d, state, x, y, rows.n, to, says, where)
    answers.mint(result)


def _learn[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var tells = q[unsafe_offset=I_TELLS] != 0
    var values = q[unsafe_offset=I_VALUES] != 0
    var where = String(_where_root) + (("test_then_learn_values" if values else "test_then_learn") if tells else "learn_many")
    var head = _head_of(a, q, where)
    var d = _alma_features(head, q, where)
    if d > 0:
        if values:
            raise Error(_refused_classifier(where))
        _alma_learn[C](a, q, d, tells, where, result)
        return
    var g = _shape_of(head, q, where)
    if tells:
        _kind_matches(g, values, where)
    var rows = st_rows(a, q, g.d, where)
    st_required(a, A_Y, "y", where)
    var y = st_beside(a, q, A_Y, "y", rows, where)
    var weights = st_beside(a, q, A_W, "w", rows, where) if a[unsafe_offset=A_W] != 0 else Given()
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there or y.there or weights.there)
    var to = answers.add("model", List[Int](length=1, fill=g.words()), MEMBER_F64)
    var says = Given()
    if tells:
        says = answers.add("y_pred", rows.lead(), MEMBER_F32 if values else MEMBER_I64)
    tree_learned_on[C](g, state, x, y, weights, rows.n, to, says, where)
    answers.mint(result)


def _alma_answer[C: WordColumn](a: F5IntPtr, q: F5IntPtr, d: Int, shares: Bool, where: String, result: Int) raises:
    """`_answer` of an ALMA's record."""
    var rows = st_rows(a, q, d, where)
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there)
    var lead = rows.lead()
    if shares:
        lead.append(2)
        var to = answers.add("y_proba", lead, MEMBER_F32)
        alma_answered_on[C](d, state, x, rows.n, Given(), to)
    else:
        var to = answers.add("y_pred", lead, MEMBER_I64)
        alma_answered_on[C](d, state, x, rows.n, to, Given())
    answers.mint(result)


def _micro_answer[C: WordColumn](a: F5IntPtr, q: F5IntPtr, shape: MicroShape, where: String, result: Int) raises:
    """`_answer` of a record of micro-clusters: the nearest one of each row."""
    var rows = st_rows(a, q, shape.d, where)
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there)
    var to = answers.add("y_pred", rows.lead(), MEMBER_I64)
    micro_answered_on[C](shape.d, shape.most, state, x, rows.n, to)
    answers.mint(result)


def _answer[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var shares = q[unsafe_offset=I_TELLS] != 0
    var values = q[unsafe_offset=I_VALUES] != 0
    var where = String(_where_root) + ("predict_values" if values else ("predict_proba_many" if shares else "predict_many"))
    var head = _head_of(a, q, where)
    var d = _alma_features(head, q, where)
    if d > 0 and not values:
        _alma_answer[C](a, q, d, shares, where, result)
        return
    if d > 0:
        raise Error(_refused_classifier(where))
    var micro = MicroShape(head, q, where)
    if micro.most > 0:
        if shares or values:
            raise Error("TypeError: " + where + ": a CluStream's and a DenStream's answers are predict_many's: the nearest micro-cluster of each row")
        _micro_answer[C](a, q, micro, where, result)
        return
    var g = _shape_of(head, q, where)
    _kind_matches(g, values, where)
    var rows = st_rows(a, q, g.d, where)
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there)
    var lead = rows.lead()
    if shares and not values:
        lead.append(g.c)
        var to = answers.add("y_proba", lead, MEMBER_F32)
        tree_answered_on[C](g, state, x, rows.n, Given(), to, where)
    elif values:
        var to = answers.add("y_pred", lead, MEMBER_F32)
        tree_answered_on[C](g, state, x, rows.n, Given(), to, where)
    else:
        var to = answers.add("y_pred", lead, MEMBER_I64)
        tree_answered_on[C](g, state, x, rows.n, to, Given(), where)
    answers.mint(result)


def _answer_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradient in the rows, of the probabilities or of a regressor's numbers."""
    var values = q[unsafe_offset=I_VALUES] != 0
    var where = String(_where_root) + ("predict_values_vjp" if values else "predict_proba_many_vjp")
    var head = _head_of(a, q, where)
    var is_alma = _alma_features(head, q, where) > 0
    if is_alma and values:
        raise Error(_refused_classifier(where))
    if not is_alma:
        _kind_matches(_shape_of(head, q, where), values, where)
    var d = Int(head[TH_D])  # (of either record)
    var classes = 2 if is_alma else Int(head[TH_C])
    var rows = st_rows(a, q, d, where)
    st_required(a, A_GRAD, "grad_y_pred" if values else "grad_y_proba", where)
    var shape = rows.lead()
    if not values:
        shape.append(classes)
    if f5_shape_text(st_shape(q, A_GRAD)) != f5_shape_text(shape):
        raise Error("ValueError: " + where + ": the gradient must have the answer's shape, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(st_shape(q, A_GRAD)))
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var bar = st_given(a, q, A_GRAD)
    var answers = StreamAnswers(state.there or x.there or bar.there)
    var to = answers.add("grad_X", st_shape(q, A_X), MEMBER_F32)
    if is_alma:
        alma_pulled_on[C](d, state, x, rows.n, bar, to)
    else:
        tree_pulled_on[C](TreeShape(head), state, x, rows.n, bar, to, where)
    answers.mint(result)


def _window_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradient in the values an ADWIN was given last, of its window's mean, total and variance."""
    var where = String(_where_root) + "adwin_update_vjp"
    st_required(a, A_STATE, "state", where)
    st_required(a, A_X, "x", where)
    var held = st_shape(q, A_STATE)
    if len(held) != 2 or held[0] < 1 or held[1] <= AD_BUCKETS or (held[1] - AD_BUCKETS) % (2 * AD_LEVELS) != 0:
        raise Error("TypeError: " + where + ": state must be the record adwin_update answered, got shape " + f5_shape_text(held))
    var streams = held[0]
    var shape = st_shape(q, A_X)
    var alone = len(shape) < 2
    if len(shape) > 2 or (alone and streams != 1) or (not alone and shape[1] != streams) or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": x must be what adwin_update was given, got shape " + f5_shape_text(shape))
    var places: List[Int] = [A_GRAD, A_GRAD_TOTAL, A_GRAD_VARIANCE]
    var bars = List[Given]()
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var there = state.there or x.there
    var given = False
    for k in range(3):  # small-loop(the three answers)
        var at = a[unsafe_offset=places[k]]
        if at != 0 and f5_count(st_shape(q, places[k])) != streams:
            raise Error("ValueError: " + where + ": a gradient must hold one number a stream, " + String(streams) + ", got shape "
                        + f5_shape_text(st_shape(q, places[k])))
        given = given or at != 0
        bars.append(st_given(a, q, places[k]) if at != 0 else Given())
        there = there or bars[k].there
    if not given:
        raise Error("TypeError: " + where + ": give grad_estimation, grad_total or grad_variance")
    var answers = StreamAnswers(there)
    var to = answers.add("grad_x", shape, MEMBER_F32)
    window_pulled_on[C](state, streams, held[1], x, f5_count(shape) // streams, bars, to)
    answers.mint(result)


def _quantile_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradient in the values a running quantile is given, of the estimate after them."""
    var where = String(_where_root) + "quantile_update_vjp"
    st_required(a, A_STATE, "state", where)
    st_required(a, A_X, "x", where)
    st_required(a, A_GRAD, "grad_value", where)
    var held = st_shape(q, A_STATE)
    var state = st_given(a, q, A_STATE)
    var fine = len(held) == 2 and held[0] >= 1 and held[1] == QT_LEN
    if fine and not state.there:
        fine = st_numbers(state, 1)[DT_KIND] == Float64(DK_QUANTILE)
    if not fine:
        raise Error("TypeError: " + where + ": state must be the record quantile_update was given, got shape " + f5_shape_text(held))
    var streams = held[0]
    var shape = st_shape(q, A_X)
    var alone = len(shape) < 2
    if len(shape) > 2 or (alone and streams != 1) or (not alone and shape[1] != streams) or f5_count(shape) < 1:
        raise Error("ValueError: " + where + ": x must be what quantile_update was given, got shape " + f5_shape_text(shape))
    if f5_count(st_shape(q, A_GRAD)) != streams:
        raise Error("ValueError: " + where + ": grad_value must hold one number a stream, " + String(streams) + ", got shape "
                    + f5_shape_text(st_shape(q, A_GRAD)))
    var x = st_given(a, q, A_X)
    st_finite(x, f5_count(shape), "x", where)
    var bar = st_given(a, q, A_GRAD)
    var answers = StreamAnswers(state.there or x.there or bar.there)
    var to = answers.add("grad_x", shape, MEMBER_F32)
    quantile_pulled_on[C](state, streams, x, f5_count(shape) // streams, bar, to)
    answers.mint(result)


def _learn_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradients in the rows, the targets and the weights of what a regressor answered of each row before it learned it."""
    var where = String(_where_root) + "test_then_learn_values_vjp"
    var head = _head_of(a, q, where)
    if _alma_features(head, q, where) > 0:
        raise Error(_refused_classifier(where))
    var g = _shape_of(head, q, where)
    _kind_matches(g, True, where)
    var rows = st_rows(a, q, g.d, where)
    st_required(a, A_Y, "y", where)
    var y = st_beside(a, q, A_Y, "y", rows, where)
    var weights = st_beside(a, q, A_W, "w", rows, where) if a[unsafe_offset=A_W] != 0 else Given()
    st_required(a, A_ANSWERS, "grad_y_pred", where)
    var bar = st_beside(a, q, A_ANSWERS, "grad_y_pred", rows, where)
    var state = st_given(a, q, A_STATE)
    var x = st_given(a, q, A_X)
    var answers = StreamAnswers(state.there or x.there or y.there or weights.there or bar.there)
    var to = List[Given]()
    to.append(answers.add("grad_X", st_shape(q, A_X), MEMBER_F32))
    to.append(answers.add("grad_y", st_shape(q, A_Y), MEMBER_F32))
    to.append(answers.add("grad_w", rows.lead(), MEMBER_F32))
    tree_learned_back_on[C](g, state, x, y, weights, rows.n, bar, to, where)
    answers.mint(result)


def _nodes[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "tree_nodes"
    var g = _shape_of(_head_of(a, q, where), q, where)
    var state = st_given(a, q, A_STATE)
    var answers = StreamAnswers(state.there)
    var names: List[String] = ["node", "parent", "feature", "threshold", "first_child", "depth", "weight"]
    var to = List[Given]()
    for k in range(7):  # small-loop(the numbers of a node)
        to.append(answers.add(names[k], [g.t, g.nodes], MEMBER_F64 if k == 3 or k == 6 else MEMBER_I64))
    var counts = List[Given]()
    var counted: List[String] = ["n_warnings", "n_drifts", "n_alternates"]
    for k in range(3):  # small-loop(the numbers of a member)
        counts.append(answers.add(counted[k], List[Int](length=1, fill=g.t), MEMBER_I64))
    tree_told_on[C](g, state, to, counts)
    answers.mint(result)


# ---------------------------------------------------------------- the bound


def _bound[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "hoeffding_bound"
    st_required(a, A_N, "n", where)
    var span = st_between(f, F_SECOND, "range_val", 0.0, 1.0e300, False, where)
    var delta = st_between(f, F_DELTA, "delta", 0.0, 1.0, True, where)
    var shape = st_shape(q, A_N)
    var n = f5_count(shape)
    var x = st_given(a, q, A_N)
    st_finite(x, n, "n", where)
    var answers = StreamAnswers(x.there)
    var to = answers.add("bound", shape, MEMBER_F32)
    var c = C(2 * n + 2, 1)
    c.load(0, x.address, n, x.wide, x.there)
    var settings: List[UInt64] = [dw(span), dw(delta)]
    c.put(2 * n, settings^)
    c.run[SC_BOUND](n, 0, 0, 64, QuadArgs(0, n, 2 * n, 2 * n + 1))
    c.give(n, n, to.address, to.wide, to.there)
    c.finish()
    answers.mint(result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == ST_FN_MAKE_DETECTOR:
        _make_detector[C](q, f, result)
    elif operation == ST_FN_FEED:
        _feed_detector[C](a, q, result)
    elif operation == ST_FN_MAKE_MODEL:
        _make_model[C](a, q, f, result)
    elif operation == ST_FN_LEARN:
        _learn[C](a, q, result)
    elif operation == ST_FN_ANSWER:
        _answer[C](a, q, result)
    elif operation == ST_FN_NODES:
        _nodes[C](a, q, result)
    elif operation == ST_FN_BOUND:
        _bound[C](a, q, f, result)
    elif operation == ST_FN_ANSWER_VJP:
        _answer_vjp[C](a, q, result)
    elif operation == ST_FN_WINDOW_VJP:
        _window_vjp[C](a, q, result)
    elif operation == ST_FN_MAKE_ALMA:
        _make_alma[C](q, f, result)
    elif operation == ST_FN_QUANTILE_VJP:
        _quantile_vjp[C](a, q, result)
    elif operation == ST_FN_LEARN_VJP:
        _learn_vjp[C](a, q, result)
    elif operation == ST_FN_MAKE_MICRO:
        _make_micro[C](q, f, result)
    elif operation == ST_FN_CLUSTER:
        _cluster[C](a, q, result)
    elif operation == ST_FN_MICRO:
        _micro_clusters[C](a, q, result)
    elif operation == ST_FN_MACRO:
        _macro_clusters[C](a, q, result)
    elif operation == ST_FN_CLUSTER_VJP:
        _cluster_vjp[C](a, q, result)
    elif operation == ST_FN_MICRO_VJP:
        _micro_vjp[C](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn streaming entry: unknown operation " + String(operation))


def streaming_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                          sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.streaming.functions.v1" (module note)."""
    try:
        if na != ST_ADDRESSES or np != ST_INTS or nf != ST_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn streaming entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[StreamHost](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            _run[StreamDevice](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
