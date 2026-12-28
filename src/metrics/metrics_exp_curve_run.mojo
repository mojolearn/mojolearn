# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN of the curve metrics (bindings/metrics_exp_curve_door.mojo): the typed
# program pieces of the curve and its fold. No Python import
# (tools/python_free_dirs.sh).
#
# Lane door-run-split (2026-11-14): `_fold_stages` built these stages on the
# door's Python-holding `MetricDoorProg`; it takes the typed plan here and the
# door passes `prog.plan`. Same scratch, allocations, outputs and stage words
# in the same order: the bits do not move.
from std.memory import bitcast
from core.metrics_program_plan import (
    MetricProgramPlan, metric_f64_words, METRIC_FOLD_S, METRIC_FOLD_T, METRIC_FOLD_K, METRIC_FOLD_C, METRIC_FOLD_WORDS,
)
from core.family_cast_impl import family_min_f32, family_max_f32
from metrics.metric_side_run import side_all_finite, side_on_device  # lane w708c: host scores, or a device slot's
from metrics.metrics_exp_common_run import MX_NONE
from metrics.metric_lent import CurveLent
from core.arena_prog_run import (
    MetricArenaOwner, MetricRoute, metric_inputs_run, metric_slots_run, metric_slots_run_words,
)
from std.memory import unsafe_memcpy

# `curve_fold`'s rows per chunk.
comptime CURVE_CF_CHUNK = 1024


def curve_f32_bits(x: Float32) -> Int:
    return Int(bitcast[DType.int32](x))


def curve_fold_stages(mut plan: MetricProgramPlan, S: Int, stride: Int, POS: Int, W: Int, n: Int, problems: Int,
                      auc: Bool, has_max_fpr: Bool, max_fpr: Float64, out_in: Int) raises -> Int:
    """THE curve and its fold, of every ROC AUC and average precision (the direct functions, the scorers, the multilabel
    averages): the scores at S (`stride` words apart), the positive flags at POS, the weights at W (MX_NONE: none),
    `problems` curves of n rows. `auc`: the area over the curve without its collinear points (up to max_fpr when
    `has_max_fpr`), else the average precision's sum. The fold's METRIC_FOLD_WORDS words a problem, at `out_in` (below 0:
    allocated here and brought home). A point's counts are binary64, two words each."""
    var N = n * problems
    var order = plan.scratch(N)
    var cnt = plan.scratch(problems)
    var fps = plan.scratch(2 * N)
    var tps = plan.scratch(2 * N)
    var thr = plan.scratch(N)
    var keep = MX_NONE
    var CF = 0
    var CM = 0
    if auc:
        keep = plan.scratch(N)
        CF = plan.scratch(5 * N)
        CM = plan.scratch(problems)
    plan.stage_op("bin_curve", problems, [S, stride, POS, W, n, order, fps, tps, thr, cnt, keep, 1 if auc else 0, CF, CM])
    var out = out_in
    if out < 0:
        out = plan.want(plan.alloc(METRIC_FOLD_WORDS * problems), METRIC_FOLD_WORDS * problems, -1, 1)
    if auc:
        var bound = metric_f64_words(max_fpr if has_max_fpr else 0.0)
        plan.stage_op("curve_fold", problems, [n, CF, CF + 2 * N, CM, out, 2 if has_max_fpr else 0, bound[0], bound[1],
                                               CURVE_CF_CHUNK])
    else:
        plan.stage_op("curve_fold", problems, [n, fps, tps, cnt, out, 1, 0, 0, CURVE_CF_CHUNK])
    return out


# ---------------------------------------------------------------- the typed builders of the search scorers
# Lane mf-score5 (2026-11-23): average_precision_score and
# top_k_accuracy_score were assembled inside bindings/metrics_exp_curve_door.mojo
# over pins. Their programs are typed builders here (typed words in, program
# out): the door calls them with its pins in the builder's input order, and
# the search scorers' RUN (core/msel_scorer_run.mojo) calls the same builders
# over its typed buffers. The same stages in the same order: the bits do not
# move.

comptime _RANK_CURVE_SCORE = 6
comptime _RANK_AVERAGE = 7
comptime _ROW_TOPK = 0
comptime _CRF32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _CRI32P = MutPointer[Int32, MutUntrackedOrigin]


def ap_fold_value(arena: MetricArenaOwner, off: Int, mut zero_division: Bool) -> Float64:
    """`_FoldCurve.ap`: the average precision of one fold; `zero_division`
    True where the door raises ZeroDivisionError("float division by zero")."""
    zero_division = False
    var positives = arena.f64(off + METRIC_FOLD_T)
    if arena.i32(off + METRIC_FOLD_C) <= 0 or positives == 0:
        return 0.0
    if arena.i32(off + METRIC_FOLD_K) > 0:
        zero_division = True
        return 0.0
    var q = arena.f64(off + METRIC_FOLD_S) / positives
    return q if q > 0.0 else 0.0


def ap_fold_unheld(arena: MetricArenaOwner, off: Int) -> Int:
    """1 when the fold's curve has no positive row (scikit-learn warns, and its average precision is 0), else 0."""
    return 1 if arena.f64(off + METRIC_FOLD_T) == 0 else 0


def ap_binary_stages(mut plan: MetricProgramPlan, n: Int, weighted: Bool) raises -> Int:
    """The binary average precision's program over its inputs S (n float32
    scores), POS (n int32 positive flags) and, weighted, W (n), in that
    order: one curve and its fold; the fold's words."""
    var S = plan.input(n)
    var POS = plan.input(n)
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    return curve_fold_stages(plan, S, 1, POS, W, n, 1, False, False, 0.0, -1)


@fieldwise_init
struct ApOvr(ImplicitlyCopyable, Movable):
    """The one-vs-rest average precision's slots: the folds, the per-class
    scores, flags and supports, the average's result (MX_NONE: average None)."""
    var out: Int
    var sc: Int
    var fl: Int
    var sup: Int
    var res: Int


def ap_average_stages(mut plan: MetricProgramPlan, SC: Int, SUP: Int, m: Int, weighted: Bool) raises -> Int:
    """`_stage_average`: the macro (or weighted) mean of m class scores."""
    var res = plan.want(plan.alloc(2), 2, -1, 1)
    plan.stage_op("rank_epi", 1, [_RANK_AVERAGE, SC, SUP, m, 1 if weighted else 0, res])
    return res


def ap_ovr_stages(mut plan: MetricProgramPlan, n: Int, k: Int, weighted: Bool, average: Bool,
                  average_weighted: Bool) raises -> ApOvr:
    """The one-vs-rest average precision's program over its inputs S (n x k
    float32 scores), C (n int32 class codes among the k classes) and,
    weighted, W (n), in that order: the class-major one-hot flags, the folds
    and `_OvrTail("ap", False, average)`."""
    var S = plan.input(n * k)
    var C = plan.input(n)
    var POS = plan.scratch(n * k)
    plan.stage_op("onehot", n * k, [C, POS, n, k, 0])
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    var out = curve_fold_stages(plan, S, k, POS, W, n, k, False, False, 0.0, -1)
    var g = plan.group64(C, n, k, MX_NONE, W)
    var sc = plan.want(plan.alloc(2 * k), 2 * k, -1, 1)
    var fl = plan.want(plan.alloc(k), k, -1, 1)
    var sup = plan.want(plan.alloc(2 * k), 2 * k, -1, 1)
    plan.stage_op("rank_epi", k, [_RANK_CURVE_SCORE, out, k, 1, sc, fl, g[1] if weighted else g[0],
                                  1 if weighted else 0, sup])
    var res = MX_NONE
    if average:
        res = ap_average_stages(plan, sc, sup, k, average_weighted)
    return ApOvr(out, sc, fl, sup, res)


def ap_ovr_unheld(arena: MetricArenaOwner, o: ApOvr, k: Int) -> Int:
    """How many of the k classes' curves have no positive row (x_metrics/rank_epi.mojo CURVE_SCORE's flag 3)."""
    var count = 0
    for c in range(k):  # driver-loop: over the classes' fold flags
        if arena.i32(o.fl + c) == 3:
            count += 1
    return count


def ap_ovr_edge(arena: MetricArenaOwner, o: ApOvr, k: Int) -> Bool:
    """True when a class's AP needs the fold's own rule (its flag 2)."""
    for c in range(k):  # driver-loop: over the classes' fold flags
        if arena.i32(o.fl + c) == 2:
            return True
    return False


def ap_ovr_scores(arena: MetricArenaOwner, o: ApOvr, k: Int, mut zero_division: Bool) -> List[Float64]:
    """The per-class scores of an edge run: the fold's rule for a class of
    flag 2, the program's score for the others."""
    zero_division = False
    var scores = List[Float64](capacity=k)
    for c in range(k):  # driver-loop: over the classes' scores
        if arena.i32(o.fl + c) == 2:
            var zero = False
            scores.append(ap_fold_value(arena, o.out + METRIC_FOLD_WORDS * c, zero))
            zero_division = zero_division or zero
        else:
            scores.append(arena.f64(o.sc + 2 * c))
    return scores^


def ap_edge_average_plan(scores: List[Float64], sup_words: List[Int32], k: Int, weighted: Bool,
                         mut res: Int) raises -> MetricProgramPlan:
    """The second program of an edge run: the scores and the supports as
    program-owned words, then their average (`res`)."""
    var plan = MetricProgramPlan()
    var SC = plan.input_f64s(scores)
    var SUP = plan.input_words(sup_words.copy())
    res = ap_average_stages(plan, SC, SUP, k, weighted)
    return plan^


def _present(truth: Int, n: Int, k: Int, mut rank: List[Int32]) raises -> Int:
    """The class codes y_true holds, each mapped to its rank among them
    (`rank[c]` -1 for an absent code); the count."""
    var t = _CRI32P(unsafe_from_address=truth)
    rank = List[Int32](length=max(k, 1), fill=Int32(-1))
    for i in range(n):  # driver-loop: over the rows (the classes y_true holds)
        var c = Int(t[unsafe_offset=i])
        if c < 0 or c >= k:
            raise Error("ValueError: y codes outside [0, n_classes)")
        rank[c] = 0
    var count = 0
    for c in range(k):  # driver-loop: over the class codes (their ranks)
        if rank[c] == 0:
            rank[c] = Int32(count)
            count += 1
    return count


def average_precision_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, k: Int,
                          positive: Int) raises -> Float64:
    """`average_precision_run` unweighted."""
    return average_precision_run(route, truth, scores, n, cols, k, positive, 0)


#: Lane mf-score8: average_precision_score's multiclass `average` words.
comptime AP_MACRO = 0
comptime AP_WEIGHTED = 1
comptime AP_MICRO = 2
comptime AP_NONE = 3
comptime AP_SAMPLES = 4


def ap_micro_stages(mut plan: MetricProgramPlan, n: Int, k: Int, weighted: Bool) raises -> Int:
    """Lane mf-score8: the micro average's program (moved from
    bindings/metrics_exp_curve_door.mojo `_average_precision`, which calls
    it): `_micro_inputs` (the row-major one-hot flags, the weights repeated
    per class) and one curve fold over n * k scores, over its inputs S (n x
    k float32), C (n int32 codes) and, weighted, W (n), in that order; the
    fold's words (`ap_fold_value`)."""
    var S = plan.input(n * k)
    var C = plan.input(n)
    var POS = plan.scratch(n * k)
    plan.stage_op("onehot", n * k, [C, POS, n, k, 1])
    var W = MX_NONE
    if weighted:
        var W0 = plan.input(n)
        W = plan.scratch(n * k)
        plan.stage_op("rep_rows", n * k, [W0, W, k])
    return curve_fold_stages(plan, S, 1, POS, W, n * k, 1, False, False, 0.0, -1)


def average_precision_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, k: Int,
                          positive: Int, w: Int) raises -> Float64:
    """`average_precision_run` with average 'macro'."""
    var per_class = List[Float64]()
    var unheld = 0
    return average_precision_run(route, truth, scores, n, cols, k, positive, w, AP_MACRO, False, per_class, unheld)


def average_precision_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, k: Int,
                          positive: Int, w: Int, avg: Int, pos_not_one: Bool,
                          mut per_class: List[Float64], mut unheld: Int) raises -> Float64:
    """`unheld`: how many curves had no positive row (each scores 0; the caller warns once for each).
    `pos_not_one` (lane mf-score8): a given pos_label that is not 1; a
    side of more than two classes then refuses in the door's words ("fixed
    to 1 for multiclass"), before its average.
    `avg` (lane mf-score8): the multiclass average (AP_*; a side of at
    most two classes takes the binary curve whatever it is, as the door
    does): 'weighted' the support-weighted mean, 'micro' the door's micro
    program (`ap_micro_stages`), None the per-class values in `per_class`
    (answering the first).
    `w` (lane mf-score6): n float32 sample weights (0: none), the
    builders' W input as the door pins it (`ap_binary_stages` /
    `ap_ovr_stages(weighted)`).
    THE TYPED RUN of `average_precision_score(y_true, y_score)` with its
    defaults (average 'macro', pos_label 1) over n int32 class codes in
    0 .. k-1 and the member's float32 scores (n x cols; cols 1: the one
    column the scorer hands a binary member), `positive` the class code of
    pos_label=1 (-1: 1 is not a label). The door's order and words
    (bindings/metrics_exp_curve_door.mojo `_average_precision`): at most two
    classes in y_true take the binary curve over y_true == pos_label, more
    take the one-vs-rest curves over the classes y_true holds. No Python."""
    unheld = 0
    var caller = String("average_precision_score")
    var rank = List[Int32]()
    var present = _present(truth, n, k, rank)
    var t = _CRI32P(unsafe_from_address=truth)
    var plan = MetricProgramPlan()
    if present <= 2:
        if present == 2 and (positive < 0 or positive >= k or rank[positive] < 0):
            raise Error("ValueError: pos_label=1 is not a valid label. It should be one of the labels y_true holds")
        if cols != 1:
            raise Error("ValueError: mojolearn " + caller + ": y_score must be 1-D, got shape (" + String(n) + ", "
                        + String(cols) + ")")
        if not side_all_finite(route, scores, n):
            raise Error("ValueError: mojolearn " + caller + ": y_score must be finite")
        var flags = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # driver-loop: over the rows (y_true == pos_label)
            flags[i] = Int32(1) if Int(t[unsafe_offset=i]) == positive else Int32(0)
        var out = ap_binary_stages(plan, n, w != 0)
        var addresses: List[Int] = [scores, Int(flags.unsafe_ptr())]
        var sizes: List[Int] = [n, n]
        if w != 0:
            addresses.append(w)
            sizes.append(n)
        var arena = metric_inputs_run(route, plan, addresses, sizes)
        _ = len(flags)  # copied into the program's arena above
        var zero = False
        var value = ap_fold_value(arena, out, zero)
        if zero:
            raise Error("ZeroDivisionError: float division by zero")
        unheld = ap_fold_unheld(arena, out)
        return value
    if pos_not_one:
        raise Error("ValueError: Parameter pos_label is fixed to 1 for multiclass y_true. Do not set pos_label "
                    + "or set pos_label to 1.")
    if avg == AP_SAMPLES:
        # Not reached: the one caller scores this case with metrics/mcls_multilabel_run.mojo `ml_rank_run` before it calls
        # here (metrics/msel_scorer_run.mojo `_classes_by_sample`); kept so that it can never be answered as 'macro'.
        raise Error("ValueError: mojolearn " + caller + ": this scorer does not average more than two classes by "
                    + "'samples'; call average_precision_score(y_true, y_score, average='samples')")
    if cols < 2:
        raise Error("ValueError: mojolearn " + caller + ": y_score must be 2-D, got shape (" + String(n) + ",)")
    if not side_all_finite(route, scores, n * cols):
        raise Error("ValueError: mojolearn " + caller + ": y_score must be finite")
    if present != cols:
        raise Error("ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'")
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    for i in range(n):  # driver-loop: over the rows (the codes among the classes y_true holds)
        codes[i] = rank[Int(t[unsafe_offset=i])]
    if avg == AP_MICRO:
        var mout = ap_micro_stages(plan, n, cols, w != 0)
        var maddr: List[Int] = [scores, Int(codes.unsafe_ptr())]
        var msizes: List[Int] = [n * cols, n]
        if w != 0:
            maddr.append(w)
            msizes.append(n)
        var marena = metric_inputs_run(route, plan, maddr, msizes)
        _ = len(codes)  # copied into the program's arena above
        var mzero = False
        var mvalue = ap_fold_value(marena, mout, mzero)
        if mzero:
            raise Error("ZeroDivisionError: float division by zero")
        unheld = ap_fold_unheld(marena, mout)
        return mvalue
    var o = ap_ovr_stages(plan, n, cols, w != 0, avg != AP_NONE, avg == AP_WEIGHTED)
    var addresses: List[Int] = [scores, Int(codes.unsafe_ptr())]
    var sizes: List[Int] = [n * cols, n]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    unheld = ap_ovr_unheld(arena, o, cols)
    if not ap_ovr_edge(arena, o, cols):
        if avg == AP_NONE:
            per_class = List[Float64](capacity=cols)
            for c in range(cols):  # small-loop(the classes: their scores)
                per_class.append(arena.f64(o.sc + 2 * c))
            return per_class[0]
        return arena.f64(o.res)
    var zero = False
    var per = ap_ovr_scores(arena, o, cols, zero)
    if zero:
        raise Error("ZeroDivisionError: float division by zero")
    if avg == AP_NONE:
        per_class = per.copy()
        return per[0]
    var res = MX_NONE
    var p2 = ap_edge_average_plan(per, arena.i32_words(o.sup, 2 * cols), cols, avg == AP_WEIGHTED, res)
    var a2 = metric_inputs_run(route, p2, List[Int](), List[Int]())
    return a2.f64(res)


# ---------------------------------------------------------------- top_k_accuracy_score


def top_k_threshold(p: Int, n: Int) -> Float32:
    """The binary k=1 threshold: 0.5 for scores in [0, 1], else 0.0."""
    var s = _CRF32P(unsafe_from_address=p)
    return Float32(0.5) if (family_min_f32(s, n) >= 0 and family_max_f32(s, n) <= 1) else Float32(0.0)


def top_k_stages(mut plan: MetricProgramPlan, n: Int, binary: Bool, k: Int, cols: Int, threshold: Float32,
                 weighted: Bool) raises -> Tuple[Int, Int]:
    """The top-k program over its inputs: the scores (n x cols float32;
    binary only with k == 1, n words), the codes (n int32) and, weighted,
    the weights (n), in that order. (the hit total's slot, the weight
    total's or MX_NONE)."""
    var S: Int
    var kk: Int
    var c: Int
    if binary:
        if k == 1:
            var S1 = plan.input(n)
            S = plan.scratch(2 * n)
            plan.stage_op("pair_cols", n, [S1, S, curve_f32_bits(threshold)])
            kk = 1
            c = 2
        else:
            S = plan.scratch(2 * n)
            kk = 2
            c = 2
    else:
        S = plan.input(n * cols)
        kk = k
        c = cols
    var Y = plan.input(n)
    var hit = plan.scratch(n)
    plan.stage_op("row_metric", n, [S, c, Y, hit, _ROW_TOPK, kk, 0])
    var zero = plan.scratch(n)
    plan.stage_op("pair_key", n, [0, 0, zero, 1, 2])
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    var tot = plan.group64(zero, n, 1, hit, W)[1]
    var sw = MX_NONE
    if weighted:
        sw = plan.group64(zero, n, 1, MX_NONE, W)[1]
    return (tot, sw)


def top_k_reads_scores(binary: Bool, k: Int) -> Bool:
    """True when the top-k program takes the scores as an input."""
    return not binary or k == 1


def top_k_value(arena: MetricArenaOwner, tot: Int, sw: Int, n: Int, normalize: Bool) -> Float64:
    """The hits, or their fraction of the rows (of the weight total)."""
    var hits = arena.f64(tot)
    if not normalize:
        return hits
    if sw == MX_NONE:
        return hits / Float64(n)
    return hits / arena.f64(sw)


def top_k_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, classes: Int, k: Int,
              mut warn: Int) raises -> Float64:
    """`top_k_run` unweighted."""
    return top_k_run(route, truth, scores, n, cols, classes, k, 0, warn)


def top_k_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, classes: Int, k: Int, w: Int,
              mut warn: Int) raises -> Float64:
    """`top_k_options_run` with normalize=True."""
    return top_k_options_run(route, truth, scores, n, cols, classes, k, w, True, warn)


def top_k_options_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, classes: Int, k: Int, w: Int,
                      normalize: Bool, mut warn: Int) raises -> Float64:
    """`top_k_options_run` with labels None."""
    return top_k_options_run(route, truth, scores, n, cols, classes, k, w, normalize, 0, 0, warn)


def top_k_options_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, classes: Int, k: Int, w: Int,
                      normalize: Bool, sel_at: Int, sel_n: Int, mut warn: Int) raises -> Float64:
    """`sel_at` / `sel_n` (lane mf-score8): top_k_accuracy_score's `labels`
    as int32 class codes in their given order (the UNPACK refuses an
    unordered list in the door's words; a code >= classes is a label no row
    holds): the door's binary rule, its subset check and its strict codes.
    `normalize` (lane mf-score8): top_k_accuracy_score's `normalize`
    (False: the hit count, or their weight sum; the door's `top_k_value`).
    `w` (lane mf-score6): n float32 sample weights (0: none), the
    program's last input as the door pins it (`top_k_stages(weighted)`).
    THE TYPED RUN of `top_k_accuracy_score(y_true, y_score, k=k)` with
    its other defaults (normalize, labels None) over n int32 class codes in
    0 .. classes-1 and the member's float32 scores (n x cols; cols 1: the
    one column the scorer hands a binary member). The door's refusals in its
    order and words (bindings/metrics_exp_curve_door.mojo `_top_k`); `warn`
    1 where the door warns that k >= n_classes. No Python."""
    warn = 0
    if k < 1:
        raise Error("ValueError: k must be a positive integer")
    var caller = String("top_k_accuracy_score")
    var rank = List[Int32]()
    var nc = _present(truth, n, classes, rank)
    if not side_all_finite(route, scores, n * max(cols, 1)):
        raise Error("ValueError: mojolearn " + caller + ": y_score must be finite")
    var binary = nc <= 2 and not (sel_n > 2)
    if sel_n > 0:
        # the labels' places (the door's `mx_codes(true, classes, True)`)
        var sel = _CRI32P(unsafe_from_address=sel_at)
        var span = classes
        for j in range(sel_n):  # small-loop(the caller's labels)
            span = max(span, Int(sel[unsafe_offset=j]) + 1)
        var at = List[Int32](length=max(span, 1), fill=Int32(-1))
        for j in range(sel_n):  # small-loop(the caller's labels: their places)
            at[Int(sel[unsafe_offset=j])] = Int32(j)
        for c in range(classes):  # small-loop(the classes y_true holds: each among the labels)
            if rank[c] >= 0:
                if at[c] < 0:
                    raise Error("ValueError: 'y_true' contains labels not in parameter 'labels'.")
                rank[c] = at[c]
        nc = sel_n
    var two_d = cols > 1
    var n_score = cols if two_d else 2
    if binary and two_d:
        raise Error("ValueError: `y_true` is binary while y_score is 2d with " + String(cols) + " classes. If `y_true` "
                    + "does not contain all the labels, `labels` must be provided.")
    if nc != n_score:
        raise Error("ValueError: Number of classes in 'y_true' (" + String(nc) + ") not equal to the number of "
                    + "classes in 'y_score' (" + String(n_score) + ").")
    if k >= nc:
        warn = 1
    var t = _CRI32P(unsafe_from_address=truth)
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    for i in range(n):  # driver-loop: over the rows (the codes among the classes y_true holds)
        codes[i] = rank[Int(t[unsafe_offset=i])]
    var threshold = Float32(0.0)
    if binary and k == 1:
        if side_on_device(scores):
            raise Error("RuntimeError: top_k_accuracy_score with k=1 on two classes reads host scores")
        threshold = top_k_threshold(scores, n)
    var plan = MetricProgramPlan()
    var got = top_k_stages(plan, n, binary, k, cols, threshold, w != 0)
    var addresses = List[Int]()
    var sizes = List[Int]()
    if top_k_reads_scores(binary, k):
        addresses.append(scores)
        sizes.append(n * cols)
    addresses.append(Int(codes.unsafe_ptr()))
    sizes.append(n)
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    return top_k_value(arena, got[0], got[1], n, normalize)


# ---------------------------------------------------------------- the family entry's RUN
# Lane typed-core-L8, wave 4c (2026-12-04): the programs the door
# bindings/metrics_exp_curve_door.mojo built around `metric_door_run` for
# auc, average_precision_score and top_k_accuracy_score (the same builders,
# the same stages in the same order, the same post-run reads), run here for
# core/metrics_curve_entry.mojo. No Python.

comptime CV_AUC = 0
comptime CV_AP_BINARY = 1
comptime CV_AP_MICRO = 2
comptime CV_AP_OVR = 3
comptime CV_TOP_K = 4
#: The sized curves (lane typed-core-L8, wave 4d): outputs whose length is
#: known only after the run, written into caller buffers at the bound n + 1
#: (the old door's arena rows), with their counts.
comptime CV_ROC = 5
comptime CV_DET = 6
comptime CV_REPORT = 7
comptime CV_PROGRAMS = 8
#: Result words: auc's x is neither increasing nor decreasing (the score is
#: not written); an average precision's fold divides by zero (the door
#: raises ZeroDivisionError("float division by zero")).
comptime CV_RESULT_NOT_MONOTONIC = 1
comptime CV_RESULT_ZERO_DIVISION = 2
#: CV_ROC / CV_DET: one class has zero total (no curve written; the door's
#: det_curve raises ZeroDivisionError, roc_curve returns None).
comptime CV_RESULT_ZERO_CLASS = 3
#: CV_REPORT result bits: ROC one class (the door warns), the AP fold divides
#: by zero (the door raises), no positive class (the door warns).
comptime CV_REPORT_ONE_CLASS = 1
comptime CV_REPORT_ZERO_DIVISION = 2
comptime CV_REPORT_NO_POSITIVE = 4
#: `curve_out`'s kinds and statuses (the door's `_CO_*`), `rank_epi`'s curve score op.
comptime CV_CO_ROC = 0
comptime CV_CO_PR = 1
comptime CV_CO_DET = 2
comptime CV_CO_EMPTY = 1
comptime CV_CO_ZERO_CLASS = 2
comptime CV_RANK_CURVE_SCORE = 6
#: `auc_xy`'s chunk and its direction flags.
comptime CV_AX_CHUNK = 1024
comptime CV_AX_NEG = 1
comptime CV_AX_POS = 2


def _cv_words(address: Int, n: Int) -> List[Int32]:
    """n float64 values at `address` as program-owned Int32 words (the
    door's `_f64_word_list`: one read of the buffer)."""
    var words = List[Int32](length=2 * n, fill=0)
    if n > 0:
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address), count=n)
    return words^


def curve_request_run(route: MetricRoute, program: Int, a0: Int, a1: Int, w: Int, n: Int, k: Int, form: Int,
                      topk: Int, normalize: Bool, threshold: Float32, slots: List[Int], value: Int,
                      per_class: Int, mut unheld: Int) raises -> Int:
    """One of auc / average_precision_score / top_k_accuracy_score over its
    buffer inputs (each ignored where `slots` names a resident slot):
    CV_AUC `a0`, `a1` the n float64 x and y (`form` 1: caller buffers read
    as 2n words each; 0: copied into program words); CV_AP_* `a0` the scores
    (n, or n x k), `a1` the positive flags or the class codes (n int32);
    CV_TOP_K `a0` the scores (read only where `top_k_reads_scores`), `a1`
    the codes, `form` 1 binary, `topk`, `normalize`, `threshold`. `w` the
    weights (n float32, 0: none). CV_AP_OVR `form`: 0 average None (the k
    per-class binary64 scores at `per_class`), 1 macro, 2 weighted. The
    binary64 score at `value`; the result word (CV_RESULT_*, else 0).
    `unheld`: how many average precision curves had no positive row."""
    unheld = 0
    var plan = MetricProgramPlan()
    var weighted = w != 0
    # The input words on the stack, `inputs` of them (lane R1-FUN, wave 7:
    # two Lists per call before; the old door's run took the UNPACK's own Lists).
    var addresses: Array[Int, 3] = [0, 0, 0]
    var sizes: Array[Int, 3] = [0, 0, 0]
    var inputs = 0
    if program == CV_AUC:
        var X: Int
        var Y: Int
        if form != 0:
            X = plan.input(2 * n)
            Y = plan.input(2 * n)
            addresses[0] = a0
            addresses[1] = a1
            sizes[0] = 2 * n
            sizes[1] = 2 * n
            inputs = 2
        else:
            X = plan.input_words(_cv_words(a0, n))
            Y = plan.input_words(_cv_words(a1, n))
        var OUT = plan.want(plan.alloc(3), 3, -1, 1)
        plan.stage_op("auc_xy", 1, [n, X, Y, OUT, CV_AX_CHUNK])
        var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs,
                                           slots)
        _ = addresses
        _ = sizes
        var flags = arena.i32(OUT + 2)
        if (flags & CV_AX_NEG) and (flags & CV_AX_POS):
            return CV_RESULT_NOT_MONOTONIC
        _cv_set(value, arena.f64(OUT))
        return 0
    if program == CV_TOP_K:
        var binary = form != 0
        var got = top_k_stages(plan, n, binary, topk, k, threshold, weighted)
        if top_k_reads_scores(binary, topk):
            addresses[inputs] = a0
            sizes[inputs] = n if binary else n * k
            inputs += 1
        addresses[inputs] = a1
        sizes[inputs] = n
        inputs += 1
        if weighted:
            addresses[inputs] = w
            sizes[inputs] = n
            inputs += 1
        var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs,
                                           slots)
        _ = addresses
        _ = sizes
        _cv_set(value, top_k_value(arena, got[0], got[1], n, normalize))
        return 0
    # the average precisions: the scores, the flags or codes, the weights
    addresses[0] = a0
    sizes[0] = n if program == CV_AP_BINARY else n * k
    addresses[1] = a1
    sizes[1] = n
    inputs = 2
    if weighted:
        addresses[2] = w
        sizes[2] = n
        inputs = 3
    if program == CV_AP_BINARY or program == CV_AP_MICRO:
        var fold: Int
        if program == CV_AP_BINARY:
            fold = ap_binary_stages(plan, n, weighted)
        else:
            fold = ap_micro_stages(plan, n, k, weighted)
        var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs,
                                           slots)
        _ = addresses
        _ = sizes
        var zero = False
        var score = ap_fold_value(arena, fold, zero)
        if zero:
            return CV_RESULT_ZERO_DIVISION
        unheld = ap_fold_unheld(arena, fold)
        _cv_set(value, score)
        return 0
    var o = ap_ovr_stages(plan, n, k, weighted, form != 0, form == 2)
    var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs, slots)
    _ = addresses
    _ = sizes
    unheld = ap_ovr_unheld(arena, o, k)
    var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=per_class)
    if not ap_ovr_edge(arena, o, k):
        if form == 0:
            # the per-class scores' 2k arena words, one copy (was `metric_arena_array`'s)
            unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=per_class),
                          src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * o.sc),
                          count=2 * k)
            _ = arena  # the copy above reads arena's words through arena.base(): freed only after it
            return 0
        _cv_set(value, arena.f64(o.res))
        return 0
    # a class whose AP needs the curve rule takes the fold's own rule
    var zero = False
    var scores = ap_ovr_scores(arena, o, k, zero)
    if zero:
        return CV_RESULT_ZERO_DIVISION
    if form == 0:
        # one copy of the k scores (was `metric_f64_array`'s)
        unsafe_memcpy(dest=dst, src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(scores.unsafe_ptr())),
                      count=k)
        _ = len(scores)  # alive through the copy above
        return 0
    # the second program reads the scores and the support as its own words
    var res2 = MX_NONE
    var p2 = ap_edge_average_plan(scores, arena.i32_words(o.sup, 2 * k), k, form == 2, res2)
    var a2 = metric_slots_run(route, p2, List[Int](), List[Int](), List[Int]())
    _cv_set(value, a2.f64(res2))
    return 0


def _cv_curve_copy(arena: MetricArenaOwner, rows: Int, n: Int, m: Int, kind: Int, outs: Int, first: Int) raises:
    """The curve's three binary64 rows (2 (n + 1) arena words each, the
    first `m`; PR's thresholds `m - 1`) into the caller's three buffers at
    `outs` words `first` .. `first + 2`: one copy each (was
    `metric_arena_array`'s copy into a new exact-size Array)."""
    if m < 0 or m > n + 1:
        raise Error("RuntimeError: x_metrics: a curve's length exceeds its bound")
    var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=outs)
    for b in range(3):  # small-loop(3: the three output arrays): fixed
        var length = m - 1 if (kind == CV_CO_PR and b == 2) else m
        if length > 0 and dst[unsafe_offset=first + b] != 0:  # (0: the row stays on the device, metrics/metric_lent.mojo `CurveLent`)
            unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst[unsafe_offset=first + b]),
                          src=MutPointer[UInt32, MutUntrackedOrigin](
                              unsafe_from_address=arena.base() + 4 * (rows + 2 * b * (n + 1))),
                          count=2 * length)


def curve_sized_run(route: MetricRoute, program: Int, a0: Int, a1: Int, w: Int, n: Int, form: Int,
                    slots: List[Int], value: Int, counts: Int, outs: Int, mut curves: CurveLent) raises -> Int:
    """roc_curve / det_curve (CV_ROC, CV_DET; `form` 1: drop_intermediate)
    and ranking_report (CV_REPORT; `form` 1: include the curves) over the
    scores `a0` (n float32), the positive flags `a1` (n int32) and the
    weights `w` (n float32, 0: none), each ignored where `slots` names a
    resident slot. The door's programs (bindings/metrics_exp_curve_door.mojo
    `_curve_out`, `_ranking_report`, lane typed-core-L8 wave 4d): the same
    stages in the same order. `value`: two binary64 out (CV_ROC / CV_DET the
    negative and positive totals F, T; CV_REPORT roc_auc and the average
    precision). `counts`: Int words out (the curve's length; CV_REPORT the
    ROC and the PR lengths, 0 without curves). `outs`: six buffer addresses,
    each n + 1 binary64 (the first curve's fpr / tpr / thresholds or
    precision / recall / thresholds; CV_REPORT's PR curve in words 3 .. 5).
    `curves` (lane w928): given an array on the device, each row whose address
    is 0 stays there and the caller lands it; otherwise nothing.
    The result word: CV_RESULT_ZERO_CLASS, the CV_REPORT_* bits, else 0."""
    var plan = MetricProgramPlan()
    var S = plan.input(n)
    var POS = plan.input(n)
    var W = MX_NONE
    # The input words on the stack (lane R1-FUN, wave 7: two Lists per call
    # before; the old door's run took the UNPACK's own Lists).
    var addresses: Array[Int, 3] = [a0, a1, w]
    var sizes: Array[Int, 3] = [n, n, n]
    var inputs = 2
    if w != 0:
        W = plan.input(n)
        inputs = 3
    var score = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)
    var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts)
    if program == CV_REPORT:
        var word = _cv_report(route, plan, S, POS, W, n, form != 0, Int(addresses.unsafe_ptr()),
                              Int(sizes.unsafe_ptr()), inputs, slots, score, count, outs, curves)
        _ = addresses
        _ = sizes
        return word
    var kind = CV_CO_ROC if program == CV_ROC else CV_CO_DET
    var order = plan.scratch(n)
    var cnt = plan.scratch(1)
    var fps = plan.scratch(2 * n)
    var tps = plan.scratch(2 * n)
    var thr = plan.scratch(n)
    var roc_drop = kind == CV_CO_ROC and form != 0
    var keep = MX_NONE
    var CF = 0
    var CM = 0
    if roc_drop:
        keep = plan.scratch(n)
        CF = plan.scratch(5 * n)
        CM = plan.scratch(1)
    plan.stage_op("bin_curve", 1, [S, 1, POS, W, n, order, fps, tps, thr, cnt, keep, 1 if roc_drop else 0, CF, CM])
    var LEN = plan.want(plan.alloc(6), 6, -1, 1)
    var OUT = plan.alloc(6 * (n + 1))
    var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=outs)
    for b in range(3):  # small-loop(3: the three output arrays): fixed
        curves.want(plan, OUT + 2 * b * (n + 1), 2 * (n + 1), LEN, given[unsafe_offset=b] != 0)
    var drop_flag = 1 if (form != 0 and kind != CV_CO_ROC) else 0
    if roc_drop:
        plan.stage_op("curve_out", 1, [kind, n, CF, CF + 2 * n, CF + 4 * n, CM, drop_flag, OUT, LEN])
    else:
        plan.stage_op("curve_out", 1, [kind, n, fps, tps, thr, cnt, drop_flag, OUT, LEN])
    var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs, slots)
    _ = addresses
    _ = sizes
    var m = arena.i32(LEN)
    var status = arena.i32(LEN + 1)
    if status == CV_CO_EMPTY:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    score[unsafe_offset=0] = arena.f64(LEN + 2)
    score[unsafe_offset=1] = arena.f64(LEN + 4)
    count[unsafe_offset=0] = 0
    if status == CV_CO_ZERO_CLASS:
        return CV_RESULT_ZERO_CLASS
    _cv_curve_copy(arena, OUT, n, m, kind, outs, 0)
    count[unsafe_offset=0] = m
    return 0


def _cv_report(route: MetricRoute, mut plan: MetricProgramPlan, S: Int, POS: Int, W: Int, n: Int, curves: Bool,
               addresses: Int, sizes: Int, inputs: Int, slots: List[Int],
               score: MutPointer[Float64, MutUntrackedOrigin], count: MutPointer[Int, MutUntrackedOrigin],
               outs: Int, mut lent: CurveLent) raises -> Int:
    """`curve_sized_run`'s CV_REPORT: the door's two curves (ROC, AP), their
    folds and scores and, with `curves`, their sized outputs (`lent`: its
    `curves`). `addresses` /
    `sizes`: the caller's `inputs` input words (`metric_slots_run_words`)."""
    var made = List[Int](capacity=8)
    for _ in range(2):  # driver-loop: the report's fixed ROC/AP pair
        var order = plan.scratch(n)
        var fps = plan.scratch(2 * n)
        var tps = plan.scratch(2 * n)
        var thr = plan.scratch(n)
        var cnt = plan.scratch(1)
        made.append(fps)
        made.append(tps)
        made.append(thr)
        made.append(cnt)
        plan.stage_op("bin_curve", 1, [S, 1, POS, W, n, order, fps, tps, thr, cnt, MX_NONE, 0, 0, 0])
    var results = List[Int](capacity=4)
    var totals = List[Int](capacity=2)
    var curve_out = List[Int](capacity=4)
    for fold in range(2):  # driver-loop: fixed ROC/AP scalar and optional curve outputs
        var fps = made[4 * fold]
        var tps = made[4 * fold + 1]
        var thr = made[4 * fold + 2]
        var cnt = made[4 * fold + 3]
        var folded = plan.alloc(METRIC_FOLD_WORDS)
        totals.append(plan.want(folded + METRIC_FOLD_T, 2, -1, 1))
        var result = plan.want(plan.alloc(2), 2, -1, 1)
        var status = plan.want(plan.alloc(1), 1, -1, 1)
        plan.stage_op("curve_fold", 1, [n, fps, tps, cnt, folded, fold, 0, 0, CURVE_CF_CHUNK])
        plan.stage_op("rank_epi", 1, [CV_RANK_CURVE_SCORE, folded, 1, fold, result, status, MX_NONE, 0, 0])
        results.append(result)
        results.append(status)
        if curves:
            var lengths = plan.want(plan.alloc(6), 6, -1, 1)
            var output = plan.alloc(6 * (n + 1))
            for channel in range(3):  # driver-loop: three curve output channels
                lent.want(plan, output + 2 * channel * (n + 1), 2 * (n + 1), lengths)
            plan.stage_op("curve_out", 1, [CV_CO_ROC if fold == 0 else CV_CO_PR, n, fps, tps, thr, cnt, 0, output,
                                           lengths])
            curve_out.append(output)
            curve_out.append(lengths)
    var arena = metric_slots_run_words(route, plan, addresses, sizes, inputs, slots)
    var word = 0
    if arena.i32(results[1]) == 1:
        word |= CV_REPORT_ONE_CLASS
    if arena.i32(results[3]) == 2:
        word |= CV_REPORT_ZERO_DIVISION
    if arena.f64(totals[1]) == 0:
        word |= CV_REPORT_NO_POSITIVE
    score[unsafe_offset=0] = arena.f64(results[0])
    score[unsafe_offset=1] = arena.f64(results[2])
    count[unsafe_offset=0] = 0
    count[unsafe_offset=1] = 0
    if curves:
        for kind in range(2):  # driver-loop: fixed ROC/PR outputs with their reported lengths
            var m = arena.i32(curve_out[2 * kind + 1])
            _cv_curve_copy(arena, curve_out[2 * kind], n, m, CV_CO_ROC if kind == 0 else CV_CO_PR, outs, 3 * kind)
            count[unsafe_offset=kind] = m
    return word


def _cv_set(address: Int, value: Float64):
    """The caller-owned binary64 score word."""
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[] = value
