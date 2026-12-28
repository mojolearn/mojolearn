# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# RUN of the probability, hinge and ranking metrics
# (bindings/metrics_exp_rank_door.mojo): the typed program pieces and the
# post-run checks. No Python import (tools/python_free_dirs.sh).
#
# Lane metric-programs-2 (2026-11-12): `_Proba` held the codes and the
# probabilities as Python objects next to its shape; the shape is the typed
# `ProbaShape` here, the two arrays are the door's pins. `_row_fold`,
# `_row_mean_stage` and `_put_proba`'s stages build on the typed plan; a
# weighted fold declares the weights as the plan's next input and the door
# pins them in that order. Same layout, same records: the bits do not move.
from core.metrics_program_plan import MetricProgramPlan
from core.arena_prog_run import MetricArenaOwner, MetricRoute, metric_inputs_run, metric_slots_run_words
from std.memory import bitcast
from metrics.metrics_exp_common_run import MX_NONE
from metrics.mcls_common_run import BRIER_MARK_ZERO, BRIER_MARK_ONE, BRIER_MARK_MINUS_ONE  # audit layer-ens: moved there

# row_metric kinds (`_ROW`)
comptime _ROW_BRIER = 1
comptime _ROW_LOGLOSS = 2
comptime _ROW_HINGE_BIN = 3
comptime _ROW_HINGE_MC = 4
comptime _ROW_DCG = 5
comptime _ROW_COVERAGE = 6
comptime _ROW_LRAP = 7
comptime _ROW_RANKLOSS = 8
comptime _ROW_DCG_IGNORE_TIES = 9
#: Probabilities whose rows do not sum to one, for a caller with no channel to warn on.
comptime PROBA_UNSUMMED_WORDS = "ValueError: The y_prob values do not sum to one. Make sure to pass probabilities."
# rank_epi kinds (x_metrics/rank_epi.mojo)
comptime _RANK_MEAN = 0
comptime _RANK_NDCG_ROW = 1
comptime _RANK_D2_LOG = 2
comptime _RANK_D2_BRIER = 3
comptime _RANK_DCG_DISC = 4
# flag_scan tests (x_metrics/tail.mojo)
comptime _SCAN_INDICATOR = 1
comptime _SCAN_NEGATIVE = 2


def row_fold(mut plan: MetricProgramPlan, S: Int, cols: Int, Y: Int, n: Int, kind: Int, weighted: Bool,
             K: Int, Dt: Int) raises -> Tuple[Int, Int, Int]:
    """`_row_fold`: (TOT, SW, W), the two sums binary64. `weighted`: the
    weights (n words) are the plan's next input, which the door pins right
    after this call."""
    var out = plan.scratch(n)
    plan.stage_op("row_metric", n, [S, cols, Y, out, kind, K, Dt])
    var zero = plan.scratch(n)
    plan.stage_op("pair_key", n, [0, 0, zero, 1, 2])
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    var tot = plan.group64(zero, n, 1, out, W)[1]
    var sw = MX_NONE
    if weighted:
        sw = plan.group64(zero, n, 1, MX_NONE, W)[1]
    return (tot, sw, W)


def row_mean_stage(mut plan: MetricProgramPlan, S: Int, cols: Int, Y: Int, n: Int, kind: Int, weighted: Bool,
                   K: Int, Dt: Int, normalize: Bool, half: Bool) raises -> Int:
    """`_row_mean` up to the run: the folds and the MEAN unit; the result slot."""
    var f = row_fold(plan, S, cols, Y, n, kind, weighted, K, Dt)
    var res = plan.alloc(2)
    plan.stage_op("rank_epi", 1, [_RANK_MEAN, f[0], n, f[1], 1 if normalize else 0, 1 if half else 0, res])
    return res


@fieldwise_init
struct ProbaShape(ImplicitlyCopyable, Movable):
    """`_proba`'s typed part: rows, classes, and the one-column form."""
    var n: Int
    var k: Int
    var binary: Bool


def proba_stages(mut plan: MetricProgramPlan, A: Int, p: ProbaShape) raises -> Tuple[Int, Int]:
    """`_put_proba` after the probabilities' input A: (S, FLAGS)."""
    var flags = plan.alloc(3)
    var S = A
    if p.binary:
        S = plan.scratch(2 * p.n)
    if p.n:
        plan.stage_op("proba_rows", p.n, [A, p.n, 1 if p.binary else p.k, 1 if p.binary else 0, S, flags])
    return (S, flags)


def proba_check(arena: MetricArenaOwner, flags: Int, caller: String) raises:
    var reason = String("")
    if arena.i32(flags) != 0:
        reason = "must be finite"
    elif arena.i32(flags + 1) != 0:
        reason = "must lie in [0, 1]"
    if reason.byte_length() > 0:
        raise Error("ValueError: mojolearn " + caller + ": y_proba " + reason)


def proba_unsummed(arena: MetricArenaOwner, flags: Int) -> Bool:
    """A row of the probabilities does not sum to one (within sqrt(float32 eps)): scikit-learn warns of it and goes on
    (metrics/_classification.py `_validate_multiclass_probabilistic_prediction`), and so does each caller, on its own
    channel. Never of a one-column form, whose rows are made (1 - p, p)."""
    return arena.i32(flags + 2) != 0


def dcg_table(mut plan: MetricProgramPlan, c: Int, b: Float64) raises -> Int:
    """`_dcg_table` after the log base's refusals: the discount table's slot."""
    var B = plan.input_f64(b)
    var D = plan.scratch(c)
    if c:
        plan.stage_op("rank_epi", c, [_RANK_DCG_DISC, c, B, D])
    return D


# ---------------------------------------------------------------- brier_score_loss, typed
# Lane mf-score5 (2026-11-23): `_brier`'s program as one builder (the door
# pins its inputs in the builder's order; the search scorers' RUN calls it
# over typed buffers). The same stages in the same order: the bits do not
# move.

comptime _RKF32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _RKI32P = MutPointer[Int32, MutUntrackedOrigin]


def brier_stages(mut plan: MetricProgramPlan, shape: ProbaShape, weighted: Bool,
                 half: Bool) raises -> Tuple[Int, Int]:
    """`_brier`'s program over its inputs: the probabilities (n words for
    the one-column form, else n x k), the codes (n int32) and, weighted, the
    weights (n), in that order. (the proba FLAGS slot, the result offset)."""
    var A = plan.input(shape.n if shape.binary else shape.n * shape.k)
    var put = proba_stages(plan, A, shape)
    var Y = plan.input(shape.n)
    var res = row_mean_stage(plan, put[0], shape.k, Y, shape.n, _ROW_BRIER, weighted, 0, MX_NONE, True, half)
    return (put[1], res)


#: `brier_run`'s label marks BRIER_MARK_ZERO / _ONE / _MINUS_ONE live in the words
#: leaf metrics/mcls_common_run.mojo (audit layer-ens, 2026-12-10: moved unchanged,
#: so a search's admission names them without importing this run; imported at the
#: top of this file)


def brier_marks_positive(marks: Int, rank: List[Int32], k: Int) -> Int:
    """`_pos_label(None, kind, present)` over class codes: when the labels
    y_true holds are {0}, {1}, {-1}, {0, 1} or {-1, 1} (integers), the code
    of the label 1 (-1: 1 is not a label: no row is positive); else the
    code of the largest label y_true holds. Negative `marks`: none marked."""
    var m = marks if marks > 0 else 0
    var seen = List[Int]()
    var last = -1
    for c in range(k):  # small-loop(the class codes y_true holds, in label order)
        if rank[c] >= 0:
            seen.append((m >> (2 * c)) & 3)
            last = c
    var ok = False
    if len(seen) == 1:
        ok = seen[0] != 0
    elif len(seen) == 2:
        ok = (seen[0] == BRIER_MARK_ZERO or seen[0] == BRIER_MARK_MINUS_ONE) and seen[1] == BRIER_MARK_ONE
    if not ok:
        return last
    for c in range(k):  # small-loop(the class codes: the label 1's)
        if ((m >> (2 * c)) & 3) == BRIER_MARK_ONE:
            return c
    return -1


def brier_run(route: MetricRoute, truth: Int, proba: Int, n: Int, k: Int, cols: Int, marks: Int) raises -> Float64:
    """`brier_options_run` with the metric's defaults, for a caller that has nowhere to warn: rows that do not sum to one
    are refused."""
    var unsummed = False
    var value = brier_options_run(route, truth, proba, n, k, cols, marks, -1, 0, -1, 0, 0, unsummed)
    if unsummed:
        raise Error(PROBA_UNSUMMED_WORDS)
    return value


def brier_options_run(route: MetricRoute, truth: Int, proba: Int, n: Int, k: Int, cols: Int, marks: Int,
                      given: Int, w: Int, half_word: Int, sel_at: Int, sel_n: Int, mut unsummed: Bool) raises -> Float64:
    """`unsummed`: `proba_unsummed`, the caller's warning. `sel_at` / `sel_n` (lane mf-score8): the caller's `labels` as int32
    class codes in their SORTED order (the door's `mx_sorted(mx_selected(...))`;
    a code >= k is a label no row holds), read by the k-column form only.
    `half_word` (lane mf-score8): brier_score_loss's `scale_by_half`,
    -1 'auto' (the door's `binary or k < 3`), else 0 / 1 (`mx_truthy`).
    `w` (lane mf-score6): n float32 sample weights (0: none), the
    program's third input as the door pins it (`brier_stages(weighted)`).
    `given` (lane mf-tail5b): a caller's pos_label as its class code (the
    door's `mx_pos_label` of a label of the targets' kind: y_true == it);
    -1: pos_label None, the marks decide.
    THE TYPED RUN of `brier_score_loss(y_true, y_proba)` with its
    defaults (pos_label None, labels None, scale_by_half 'auto') over n
    int32 class codes in 0 .. k-1 and the member's float32 probabilities
    (cols 1: the one column the scorer hands a binary member, `predict_proba[:, 1]`;
    else n x cols), `marks` the labels' marks (`brier_marks_positive`). The
    door's refusals in its order and words (bindings/metrics_exp_rank_door.mojo
    `_proba`, `_brier`). No Python."""
    var caller = String("brier_score_loss")
    var t = _RKI32P(unsafe_from_address=truth)
    var rank = List[Int32](length=max(k, 1), fill=Int32(-1))
    for i in range(n):  # driver-loop: over the rows (the classes y_true holds)
        var c = Int(t[unsafe_offset=i])
        if c < 0 or c >= k:
            raise Error("ValueError: y codes outside [0, n_classes)")
        rank[c] = 0
    var present = 0
    for c in range(k):  # small-loop(the class codes: their ranks among the present)
        if rank[c] == 0:
            rank[c] = Int32(present)
            present += 1
    var binary = cols == 1
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var width = 2
    if binary:
        if present > 2:
            raise Error("ValueError: The type of the target inferred from y_true is multiclass but should be binary "
                        + "according to the shape of y_prob.")
        var positive = given if given >= 0 else brier_marks_positive(marks, rank, k)
        for i in range(n):  # driver-loop: over the rows (y_true == pos_label)
            codes[i] = Int32(1) if Int(t[unsafe_offset=i]) == positive else Int32(0)
    elif sel_n > 0:
        # lane mf-score8: `_proba`'s labels branch
        width = cols
        _ = labels_rank(truth, n, k, sel_at, sel_n, codes, "ValueError: y_true contains values not belonging to the passed labels")
        if sel_n != cols:
            raise Error("ValueError: y_true and y_proba contain different number of classes: " + String(sel_n)
                        + " vs " + String(cols))
    else:
        if present != cols:
            raise Error("ValueError: y_true and y_proba contain different number of classes: " + String(present)
                        + " vs " + String(cols))
        width = cols
        for i in range(n):  # driver-loop: over the rows (the codes among the classes y_true holds)
            codes[i] = rank[Int(t[unsafe_offset=i])]
    var shape = ProbaShape(n, width, binary)
    var plan = MetricProgramPlan()
    var got = brier_stages(plan, shape, w != 0, (binary or width < 3) if half_word < 0 else half_word == 1)
    var addresses: List[Int] = [proba, Int(codes.unsafe_ptr())]
    var sizes: List[Int] = [n if binary else n * width, n]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    proba_check(arena, got[0], caller)
    unsummed = proba_unsummed(arena, got[0])
    return arena.f64(got[1])


# ---------------------------------------------------------------- the labels kwarg over class codes
# Lane mf-score8 (2026-11-23).


def labels_rank(truth: Int, n: Int, k: Int, sel_at: Int, sel_n: Int, mut codes: List[Int32],
                missing_words: String) raises -> Int:
    """The rows' class codes ranked among the caller's `labels` (`sel_n`
    int32 class codes at `sel_at`, in the order the metric's door takes
    them; a code >= k is a label no row holds), as the doors' `mx_codes(...,
    strict)` / `mc_map_order` code them: `codes` gets each row's rank. A row
    whose label is not among them raises `missing_words` (the door's check
    that y_true's labels are a subset). Answers the number of labels."""
    var sel = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=sel_at)
    var span = k
    for j in range(sel_n):  # small-loop(the caller's labels)
        span = max(span, Int(sel[unsafe_offset=j]) + 1)
    var rank = List[Int32](length=max(span, 1), fill=Int32(-1))
    for j in range(sel_n):  # small-loop(the caller's labels: their ranks)
        var c = Int(sel[unsafe_offset=j])
        if c < 0 or rank[c] >= 0:
            raise Error("ValueError: labels must be unique")
        rank[c] = Int32(j)
    var t = _RKI32P(unsafe_from_address=truth)
    codes = List[Int32](length=max(n, 1), fill=Int32(0))
    for i in range(n):  # driver-loop: over the rows (their ranks among the labels)
        var c = Int(t[unsafe_offset=i])
        if c < 0 or c >= k:
            raise Error("ValueError: y codes outside [0, n_classes)")
        if rank[c] < 0:
            raise Error(missing_words)
        codes[i] = rank[c]
    return sel_n


# ---------------------------------------------------------------- hinge_loss, typed
# Lane mf-score8 (2026-11-23): `_hinge`'s program (bindings/
# metrics_exp_rank_door.mojo) as one builder for the door and the search
# scorers' typed RUN. The same stages in the same order: the bits do not move.


def hinge_stages(mut plan: MetricProgramPlan, n: Int, cols: Int, multiclass: Bool, zero_codes: Bool,
                 weighted: Bool) raises -> Int:
    """`_hinge`'s program over its inputs: the decision values (n x cols
    float32), the codes (n int32: the rows' ranks among the labels, or for a
    binary target `y_true == labels[-1]`; with `zero_codes` program-owned
    zero words, not an input) and, weighted, the weights, in that order. The
    binary64 result slot."""
    var S = plan.input(n * cols)
    var Y: Int
    if zero_codes:
        Y = plan.input_words(List[Int32](length=n, fill=0))
    else:
        Y = plan.input(n)
    return row_mean_stage(plan, S, cols, Y, n, _ROW_HINGE_MC if multiclass else _ROW_HINGE_BIN, weighted, 0,
                          MX_NONE, True, False)


def hinge_run(route: MetricRoute, truth: Int, scores: Int, n: Int, cols: Int, k: Int, sel_at: Int, sel_n: Int,
              w: Int, missing_words: String) raises -> Float64:
    """THE TYPED RUN of `hinge_loss(y_true, pred_decision, labels=...)` over
    n int32 class codes in 0 .. k-1 and the member's float32 decision values
    (n x cols; cols 1 for a binary member): the labels are the ones y_true
    holds (sorted), or the caller's (`sel_at` / `sel_n`, sorted at UNPACK; a
    row outside them raises `missing_words`, the door's KeyError); the door's
    refusals in its order and words. No Python."""
    var t = _RKI32P(unsafe_from_address=truth)
    var codes = List[Int32]()
    var nu: Int
    if sel_n > 2:
        nu = labels_rank(truth, n, k, sel_at, sel_n, codes, missing_words)
    elif sel_n > 0:
        # a binary or one-label `labels`: the door maps `y_true == labels[-1]`
        # (no strict coding), rank 1 for the last label
        var sel = _RKI32P(unsafe_from_address=sel_at)
        var last = Int(sel[unsafe_offset=sel_n - 1])
        nu = sel_n
        codes = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # driver-loop: over the rows (y_true == the last label)
            codes[i] = Int32(1) if Int(t[unsafe_offset=i]) == last else Int32(0)
    else:
        var rank = List[Int32](length=max(k, 1), fill=Int32(-1))
        for i in range(n):  # driver-loop: over the rows (the classes y_true holds)
            var c = Int(t[unsafe_offset=i])
            if c < 0 or c >= k:
                raise Error("ValueError: y codes outside [0, n_classes)")
            rank[c] = 0
        nu = 0
        for c in range(k):  # small-loop(the class codes: their ranks among the held ones)
            if rank[c] == 0:
                rank[c] = Int32(nu)
                nu += 1
        codes = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # driver-loop: over the rows (their ranks)
            codes[i] = rank[Int(t[unsafe_offset=i])]
    var plan = MetricProgramPlan()
    var addresses: List[Int] = [scores]
    var sizes: List[Int] = [n * cols]
    var res: Int
    if nu > 2:
        if cols == 1:
            raise Error("ValueError: The shape of pred_decision cannot be 1d array with a multiclass target.")
        if cols != nu:
            if sel_n == 0:
                raise Error("ValueError: Please include all labels in y_true or pass labels as third argument")
            raise Error("ValueError: The shape of pred_decision is not consistent with the number of classes.")
        res = hinge_stages(plan, n, cols, True, False, w != 0)
        addresses.append(Int(codes.unsafe_ptr()))
        sizes.append(n)
    else:
        if cols != 1:
            raise Error("ValueError: pred_decision must be 1-D for a binary target")
        if nu == 2:
            for i in range(n):  # driver-loop: over the rows (y_true == the last label)
                codes[i] = Int32(1) if codes[i] == Int32(1) else Int32(0)
            res = hinge_stages(plan, n, 1, False, False, w != 0)
            addresses.append(Int(codes.unsafe_ptr()))
            sizes.append(n)
        else:
            res = hinge_stages(plan, n, 1, False, True, w != 0)
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    return arena.f64(res)


# ---------------------------------------------------------------- d2_log_loss_score / d2_brier_score, typed
# Lane mf-score8 (2026-11-23): `_d2_proba`'s program (bindings/
# metrics_exp_rank_door.mojo) as one builder for the door and the scorers'
# 'd2_log_loss_score' / 'd2_brier_score' rows.


def d2_proba_stages(mut plan: MetricProgramPlan, shape: ProbaShape, weighted: Bool,
                    logloss: Bool) raises -> Tuple[Int, Int]:
    """`_d2_proba`'s program over its inputs: the probabilities (n words for
    the one-column form, else n x k), the codes (n int32) and, weighted, the
    weights, in that order. (the proba FLAGS slot, the binary64 result)."""
    var A = plan.input(shape.n if shape.binary else shape.n * shape.k)
    var put = proba_stages(plan, A, shape)
    var Y = plan.input(shape.n)
    var f = row_fold(plan, put[0], shape.k, Y, shape.n, _ROW_LOGLOSS if logloss else _ROW_BRIER, weighted, 0,
                     MX_NONE)
    var g = plan.group64(Y, shape.n, shape.k, MX_NONE, f[2])
    var per = g[1] if weighted else g[0]
    var wword = 1 if weighted else 0
    var res = plan.alloc(2)
    if logloss:
        plan.stage_op("rank_epi", 1, [_RANK_D2_LOG, f[0], per, wword, shape.k, res])
    else:
        plan.stage_op("rank_epi", 1, [_RANK_D2_BRIER, f[0], shape.n, f[1], per, wword, shape.k, res])
    return (put[1], res)


def d2_proba_run(route: MetricRoute, truth: Int, proba: Int, n: Int, k: Int, cols: Int, marks: Int, given: Int,
                 sel_at: Int, sel_n: Int, w: Int, logloss: Bool, mut few: Bool, mut unsummed: Bool) raises -> Float64:
    """THE TYPED RUN of `d2_log_loss_score` (`logloss`) or `d2_brier_score`
    over n int32 class codes in 0 .. k-1 and the member's full float32
    probabilities (n x cols; cols 1: the positive's column a binary member
    hands, `_get_response_values`): `_proba`'s branches (one column: y_true
    == the positive, `given` a caller's pos_label code or the label marks
    as `brier_options_run` reads them; k columns: the labels y_true holds,
    or the caller's sorted labels), its refusals in its words, then fewer
    than two samples answers NaN with `few` set (the door's D^2 warning).
    `unsummed`: `proba_unsummed`, the caller's other warning."""
    var caller = String("d2_log_loss_score") if logloss else String("d2_brier_score")
    unsummed = False
    few = False
    var codes = List[Int32]()
    var classes: Int
    if cols == 1:
        var t1 = _RKI32P(unsafe_from_address=truth)
        var rank1 = List[Int32](length=max(k, 1), fill=Int32(-1))
        for i in range(n):  # driver-loop: over the rows (the classes y_true holds)
            var c = Int(t1[unsafe_offset=i])
            if c < 0 or c >= k:
                raise Error("ValueError: y codes outside [0, n_classes)")
            rank1[c] = 0
        var held = 0
        for c in range(k):  # small-loop(the class codes: their ranks)
            if rank1[c] == 0:
                rank1[c] = Int32(held)
                held += 1
        if held > 2:
            raise Error("ValueError: The type of the target inferred from y_true is multiclass but should be binary "
                        + "according to the shape of y_prob.")
        var positive = given if given >= 0 else brier_marks_positive(marks, rank1, k)
        codes = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # driver-loop: over the rows (y_true == pos_label)
            codes[i] = Int32(1) if Int(t1[unsafe_offset=i]) == positive else Int32(0)
        if n < 2:
            few = True
            return bitcast[DType.float64](UInt64(0x7FF8000000000000))
        var plan1 = MetricProgramPlan()
        var got1 = d2_proba_stages(plan1, ProbaShape(n, 2, True), w != 0, logloss)
        var addresses1: List[Int] = [proba, Int(codes.unsafe_ptr())]
        var sizes1: List[Int] = [n, n]
        if w != 0:
            addresses1.append(w)
            sizes1.append(n)
        var arena1 = metric_inputs_run(route, plan1, addresses1, sizes1)
        _ = len(codes)  # copied into the program's arena above
        proba_check(arena1, got1[0], caller)
        return arena1.f64(got1[1])
    if sel_n > 0:
        classes = labels_rank(truth, n, k, sel_at, sel_n, codes,
                              "ValueError: y_true contains values not belonging to the passed labels")
    else:
        var t = _RKI32P(unsafe_from_address=truth)
        var rank = List[Int32](length=max(k, 1), fill=Int32(-1))
        for i in range(n):  # driver-loop: over the rows (the classes y_true holds)
            var c = Int(t[unsafe_offset=i])
            if c < 0 or c >= k:
                raise Error("ValueError: y codes outside [0, n_classes)")
            rank[c] = 0
        classes = 0
        for c in range(k):  # small-loop(the class codes: their ranks)
            if rank[c] == 0:
                rank[c] = Int32(classes)
                classes += 1
        codes = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # driver-loop: over the rows (their ranks)
            codes[i] = rank[Int(t[unsafe_offset=i])]
    if classes != cols:
        raise Error("ValueError: y_true and y_proba contain different number of classes: " + String(classes) + " vs "
                    + String(cols))
    if n < 2:
        few = True
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))
    var plan = MetricProgramPlan()
    var got = d2_proba_stages(plan, ProbaShape(n, cols, False), w != 0, logloss)
    var addresses: List[Int] = [proba, Int(codes.unsafe_ptr())]
    var sizes: List[Int] = [n * cols, n]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    proba_check(arena, got[0], caller)
    unsummed = proba_unsummed(arena, got[0])
    return arena.f64(got[1])


# ---------------------------------------------------------------- the family entry's RUN
# Lane typed-core-L8, wave 4c (2026-12-04): the programs the door
# bindings/metrics_exp_rank_door.mojo built around `metric_door_run` (the
# same builders, the same stages in the same order, the same post-run
# checks), run here for core/metrics_rank_entry.mojo. No Python.

comptime RK_BRIER = 0
comptime RK_D2_LOG = 1
comptime RK_D2_BRIER = 2
comptime RK_HINGE = 3
comptime RK_DCG = 4
comptime RK_NDCG = 5
comptime RK_COVERAGE = 6
comptime RK_LRAP = 7
comptime RK_RANKLOSS = 8
comptime RK_PROGRAMS = 9


def rank_caller(program: Int) -> String:
    """The public name a program's refusals carry."""
    if program == RK_BRIER:
        return "brier_score_loss"
    if program == RK_D2_LOG:
        return "d2_log_loss_score"
    if program == RK_D2_BRIER:
        return "d2_brier_score"
    if program == RK_HINGE:
        return "hinge_loss"
    if program == RK_DCG:
        return "dcg_score"
    if program == RK_NDCG:
        return "ndcg_score"
    if program == RK_COVERAGE:
        return "coverage_error"
    if program == RK_LRAP:
        return "label_ranking_average_precision_score"
    return "label_ranking_loss"


def _ndcg_stages(mut plan: MetricProgramPlan, n: Int, c: Int, weighted: Bool, kind: Int, K: Int) raises -> Tuple[Int, Int]:
    """`_ndcg`'s program over its inputs: the scores S, the relevance Y
    (n x c each) and, weighted, the weights (n), in that order (the door's
    `put_arg` order). (the negative-relevance flag, the binary64 result)."""
    var S = plan.input(n * c)
    var Y = plan.input(n * c)
    var neg = plan.scan_flag(Y, n * c, _SCAN_NEGATIVE)
    var Dt = dcg_table(plan, c, 2.0)
    var gain = plan.scratch(n)
    var ideal = plan.scratch(n)
    var ratio = plan.scratch(n)
    plan.stage_op("row_metric", n, [S, c, Y, gain, kind, K, Dt])
    plan.stage_op("row_metric", n, [Y, c, Y, ideal, _ROW_DCG, K, Dt])
    plan.stage_op("rank_epi", n, [_RANK_NDCG_ROW, gain, ideal, n, ratio])
    var zero = plan.scratch(n)
    plan.stage_op("pair_key", n, [0, 0, zero, 1, 2])
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    var tot = plan.group64(zero, n, 1, ratio, W)[1]
    var sw = MX_NONE
    if weighted:
        sw = plan.group64(zero, n, 1, MX_NONE, W)[1]
    var res = plan.alloc(2)
    plan.stage_op("rank_epi", 1, [_RANK_MEAN, tot, n, sw, 1, 0, res])
    return (neg, res)


def rank_request_run(route: MetricRoute, program: Int, s: Int, y: Int, w: Int, n: Int, k: Int, form: Int,
                     option: Int, K: Int, base: Float64, slots: List[Int], value: Int) raises -> Bool:
    """One probability, hinge or ranking metric over its buffer inputs (each
    ignored where `slots` names a resident slot): `s` the probabilities (n,
    or n x k), the decision values (n x k) or the scores (n x k); `y` the
    codes (n int32) or the relevance (n x k float32; 0 for hinge's zero
    codes, `option` 1); `w` the weights (n float32, 0: none). `form`: the
    one-column probabilities (RK_BRIER / RK_D2_*), multiclass (RK_HINGE).
    `option`: scale_by_half (RK_BRIER), zero codes (RK_HINGE), ignore_ties
    (RK_DCG / RK_NDCG). `K` top-k (0: all); `base` the log base (RK_DCG,
    after the caller's refusals). The binary64 answer at `value`; the
    post-run refusals in the door's words and order. Answers
    `proba_unsummed` (RK_BRIER, RK_D2_*), which the caller warns of."""
    var plan = MetricProgramPlan()
    var weighted = w != 0
    var caller = rank_caller(program)
    var flag = -1
    var res: Int
    var y_words = n
    var s_words = n * k
    var has_y = True
    if program == RK_BRIER or program == RK_D2_LOG or program == RK_D2_BRIER:
        var shape = ProbaShape(n, k, form != 0)
        var got: Tuple[Int, Int]
        if program == RK_BRIER:
            got = brier_stages(plan, shape, weighted, option != 0)
        else:
            got = d2_proba_stages(plan, shape, weighted, program == RK_D2_LOG)
        flag = got[0]
        res = got[1]
        s_words = n if form != 0 else n * k
    elif program == RK_HINGE:
        res = hinge_stages(plan, n, k, form != 0, option != 0, weighted)
        has_y = option == 0
    elif program == RK_NDCG:
        var got = _ndcg_stages(plan, n, k, weighted, _ROW_DCG_IGNORE_TIES if option != 0 else _ROW_DCG, K)
        flag = got[0]
        res = got[1]
        y_words = n * k
    else:
        var S = plan.input(n * k)
        var Y = plan.input(n * k)
        y_words = n * k
        if program == RK_DCG:
            var Dt = dcg_table(plan, k, base)
            res = row_mean_stage(plan, S, k, Y, n, _ROW_DCG_IGNORE_TIES if option != 0 else _ROW_DCG, weighted, K,
                                 Dt, True, False)
        else:
            flag = plan.scan_flag(Y, n * k, _SCAN_INDICATOR)
            var kind = _ROW_COVERAGE if program == RK_COVERAGE else (_ROW_LRAP if program == RK_LRAP else _ROW_RANKLOSS)
            res = row_mean_stage(plan, S, k, Y, n, kind, weighted, 0, MX_NONE, True, False)
    # The input words on the stack (lane R1-FUN, wave 7: two Lists per call
    # before; the old door's run took the UNPACK's own Lists).
    var addresses: Array[Int, 3] = [s, 0, 0]
    var sizes: Array[Int, 3] = [s_words, 0, 0]
    var inputs = 1
    if has_y:
        addresses[inputs] = y
        sizes[inputs] = y_words
        inputs += 1
    if weighted:
        addresses[inputs] = w
        sizes[inputs] = n
        inputs += 1
    var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()), inputs, slots)
    _ = addresses
    _ = sizes
    var unsummed = False
    if program == RK_BRIER or program == RK_D2_LOG or program == RK_D2_BRIER:
        proba_check(arena, flag, caller)
        unsummed = proba_unsummed(arena, flag)
    elif program == RK_NDCG:
        if arena.i32(flag) != 0:
            raise Error("ValueError: ndcg_score should not be used on negative y_true values.")
    elif program != RK_HINGE and program != RK_DCG:
        if arena.i32(flag) != 0:
            raise Error("ValueError: " + caller + " requires a binary label indicator y_true")
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=value)[] = arena.f64(res)
    return unsummed
