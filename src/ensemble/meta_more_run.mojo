# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MORE KINDS' BODIES (lane w550-a7, 2026-12-20): the arithmetic of scikit-learn 1.9.1's OneVsOneClassifier,
OutputCodeClassifier, ClassifierChain / RegressorChain, SelfTrainingClassifier, FixedThresholdClassifier and
TunedThresholdClassifierCV (core/meta_words.mojo META_OVO .. META_FROZEN) between the nested members' calls, which
ensemble/ensemble_member.mojo makes (THE UNIT KINDS' machinery: the base cloned per unit, the units fitted as ONE member
set on the host's workers or the device). No member call, no state, no Python: typed words in, words out.

THE SETTINGS WORDS (the plan entry's `words`, written by ensemble/meta_admit_more.mojo; checked by NEW with
`more_words_ok`):
  OneVsOne     [decision]                                           OVO_*
  OutputCode   [code_size, seed word, decision]                    ECOC_*
  Chains       [order kind, seed word, cv folds, chain method, t given, the given order...]   CHAIN_*
  SelfTraining [threshold, criterion, k_best, max_iter (-1: None)]  SELF_*
  Fixed        [threshold 'auto', threshold, pos_label given, response]                  FIX_*
  Tuned        [scorer code, response, thresholds, cv kind, cv, refit, store, seed word, positive, given count,
                the given thresholds...]                            TUN_*
  Frozen       []

ONE BODY: every sum below runs in a fixed order (row by row, pair by pair, fold by fold), every float64 product is
pinned (checks/numerics.mojo `identical_mul64`) and every division is IEEE's, so the host column and every GPU vendor's
host stage give the same words. The per-row stages (the one-vs-one vote, the nearest code, the threshold compare) split
their rows over the host's cores (`host_parallelize`); the candidate stages (thresholds, folds) are a few hundred words.
"""
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from randstreams.stream import (
    RandStream, rs_stream, rs_uniform_at, rs_permutation_half, rs_permutation_walk, RS_MAX_PERMUTATION,
)  # audit w550-a7a: RandomStream's one body of every draw (a declared leaf of tools/ops/layering.json)
from std.math import isnan, floor
from std.builtin.sort import sort

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]

# ---- the settings words
comptime OVO_DECISION = 0          # the base's class has decision_function (1.0): the pair confidences read it
comptime OVO_WORDS = 1
comptime ECOC_CODE_SIZE = 0
comptime ECOC_SEED = 1             # core/seed_u64.mojo `seed_word_of(random_state)` (None: 0)
comptime ECOC_DECISION = 2         # the base's class has decision_function: codes -1 / 1 and decision scores
comptime ECOC_WORDS = 3
comptime CHAIN_ORDER_KIND = 0      # CHAIN_ORDER_NONE, _RANDOM, _GIVEN
comptime CHAIN_SEED = 1
comptime CHAIN_CV = 2              # CHAIN_CV_NONE (the true targets are the later members' features), _FOLDS, _PREFIT
comptime CHAIN_CV_NONE = 0
comptime CHAIN_CV_FOLDS = 1
comptime CHAIN_CV_PREFIT = 2       # cv='prefit': added columns stay 0; cross_val_predict refuses it (member 2)
comptime CHAIN_METHOD = 3          # CHAIN_BY_* (the classifier chain's chain_method_; 0 for a regressor chain)
comptime CHAIN_ORDER_COUNT = 4     # the given order's length (0 unless CHAIN_ORDER_GIVEN)
comptime CHAIN_HEAD = 5
comptime CHAIN_ORDER_NONE = 0
comptime CHAIN_ORDER_RANDOM = 1
comptime CHAIN_ORDER_GIVEN = 2
comptime CHAIN_BY_PREDICT = 0
comptime CHAIN_BY_PROBA = 1
comptime CHAIN_BY_LOG_PROBA = 2
comptime CHAIN_BY_DECISION = 3
comptime SELF_THRESHOLD = 0
comptime SELF_CRITERION = 1        # 0 'threshold', 1 'k_best'
comptime SELF_K_BEST = 2
comptime SELF_MAX_ITER = 3         # -1: None (until every row is labelled or nothing changes)
comptime SELF_WORDS = 4
comptime FIX_AUTO = 0              # threshold='auto' (1.0): 0.5 over probabilities, 0.0 over decision values
comptime FIX_THRESHOLD = 1
comptime FIX_POS_GIVEN = 2         # pos_label given (its class code comes from the fit-time admission)
comptime FIX_RESPONSE = 3          # MORE_RESPONSE_PROBA or MORE_RESPONSE_DECISION (the admission resolved 'auto')
comptime FIX_WORDS = 4
comptime TUN_SCORER = 0            # core/msel_scorer_words.mojo `msel_scorer_code` of a label scorer
comptime TUN_RESPONSE = 1
comptime TUN_THRESHOLDS = 2        # the number of candidates; -1: the given list (TUN_GIVEN words follow the head)
comptime TUN_CV_KIND = 3           # TUN_CV_FOLDS, TUN_CV_SPLIT (a float: the one shuffled split's spec), TUN_CV_PREFIT
comptime TUN_CV_FOLDS = 0          # None, an int (stratified folds, TUN_CV of them) or a splitter's spec
comptime TUN_CV_SPLIT = 1          # a float in (0, 1): StratifiedShuffleSplit(n_splits=1, test_size=cv) as the spec
comptime TUN_CV_PREFIT = 2         # 'prefit': the adopted estimator scores every row (no fold is fitted)
comptime TUN_CV = 4
comptime TUN_REFIT = 5
comptime TUN_STORE = 6             # store_cv_results
comptime TUN_SEED = 7              # random_state's seed word (the one shuffled split of a float cv)
comptime TUN_POSITIVE = 8          # 1.0: the scorer reads pos_label=1 (its class code from the fit-time admission)
comptime TUN_GIVEN = 9
comptime TUN_HEAD = 10
comptime MORE_RESPONSE_PROBA = 0
comptime MORE_RESPONSE_DECISION = 1

# ---- the fitted words (`more_words` of the state; exported as META_BLOCK_MORE)
comptime SELF_DONE_MAX_ITER = 0
comptime SELF_DONE_NO_CHANGE = 1
comptime SELF_DONE_ALL_LABELED = 2


def more_words_ok(kind_ovo: Bool, kind_ecoc: Bool, kind_chain: Bool, kind_self: Bool, kind_fixed: Bool,
                  kind_tuned: Bool, words: List[Float64]) -> Bool:
    """The settings words of a kind (module note): their count, a given order's or thresholds' length. A few
    compares, once per NEW."""
    var n = len(words)
    if kind_ovo:
        return n == OVO_WORDS
    if kind_ecoc:
        return n == ECOC_WORDS and words[ECOC_CODE_SIZE] > 0.0
    if kind_chain:
        return n >= CHAIN_HEAD and n == CHAIN_HEAD + Int(words[CHAIN_ORDER_COUNT])
    if kind_self:
        return n == SELF_WORDS
    if kind_fixed:
        return n == FIX_WORDS
    if kind_tuned:
        return n >= TUN_HEAD and n == TUN_HEAD + Int(words[TUN_GIVEN])
    return n == 0  # FrozenEstimator


# ------------------------------------------------------------ OneVsOneClassifier


@always_inline
def ovo_pairs(k: Int) -> Int:
    """The number of class pairs (i, j), i < j, of k classes: one unit each, in scikit-learn's order."""
    return k * (k - 1) // 2


def ovo_vote(codes_at: List[Int], conf_at: List[Int], n: Int, k: Int, dst: Int):
    """scikit-learn's `_ovr_decision_function(predictions, confidences, n_classes)` (multiclass.py) into float64
    `dst` (n x k): for pair p = (i, j) in order, the unit's predicted code (0 for class i, 1 for class j; int32 words at
    `codes_at[p]`) adds one vote, its confidence (float32 words at `conf_at[p]`: its decision value, or its probability
    of code 1) is subtracted from class i and added to class j; then votes + conf / (3 (|conf| + 1)). Pair by pair in
    a fixed order per row, the rows split over the host's cores."""
    var pairs = ovo_pairs(k)
    var codes_list = Int(codes_at.unsafe_ptr())
    var conf_list = Int(conf_at.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * max(pairs, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm codes_list, imm conf_list, imm n, imm k, imm pairs, imm dst, imm chunk}:
        var codes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=codes_list)
        var confs = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=conf_list)
        var res = _F64P(unsafe_from_address=dst)
        var votes = List[Float64](length=max(k, 1), fill=0.0)
        var sums = List[Float64](length=max(k, 1), fill=0.0)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            for c in range(k):  # small-loop(one row's classes)
                votes[c] = 0.0
                sums[c] = 0.0
            var p = 0
            for i in range(k):  # small-loop(the pairs' first class)
                for j in range(i + 1, k):  # small-loop(the pairs' second class)
                    var conf = Float64(_F32P(unsafe_from_address=confs[p])[r])
                    sums[i] -= conf
                    sums[j] += conf
                    var code = Int(_I32P(unsafe_from_address=codes[p])[r])
                    if code == 0:
                        votes[i] += 1.0
                    elif code == 1:
                        votes[j] += 1.0
                    p += 1
            for c in range(k):  # small-loop(one row's classes)
                var s = sums[c]
                var a = s if s >= 0.0 else -s
                res[r * k + c] = votes[c] + s / identical_mul64(3.0, a + 1.0)
        _ = len(votes)
        _ = len(sums)

    host_parallelize(task, tasks)


def ovo_binary_codes(dec: Int, n: Int, threshold: Float64, dst: Int):
    """OneVsOne's predict for two classes: `classes_[(Y > thresh).astype(int)]` over the decision column Y (float64
    words, n x 2: column 1 read) with scikit-learn's `_threshold_for_binary_predict` (0.0 for a base with
    decision_function, 0.5 otherwise), int32 codes into `dst`."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm dec, imm n, imm threshold, imm dst, imm chunk}:
        var y = _F64P(unsafe_from_address=dec)
        var codes = _I32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            codes[r] = Int32(1) if y[r * 2 + 1] > threshold else Int32(0)

    host_parallelize(task, tasks)


def argmax_rows_f64(src: Int, n: Int, k: Int, dst: Int):
    """numpy's `argmax(axis=1)` (the first largest; a NaN is the largest, as numpy's) of float64 n x k rows into int32
    codes at `dst`, the rows split over the host's cores."""
    var tasks = host_predict_task_count_work(n, n * max(k, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm n, imm k, imm dst, imm chunk}:
        var y = _F64P(unsafe_from_address=src)
        var codes = _I32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var best = 0
            var top = y[r * k]
            if not isnan(top):
                for c in range(1, k):  # small-loop(one row's classes)
                    var v = y[r * k + c]
                    if isnan(v):
                        best = c
                        break
                    if v > top:
                        top = v
                        best = c
            codes[r] = Int32(best)

    host_parallelize(task, tasks)


# ------------------------------------------------------------ OutputCodeClassifier


#: THE STREAMS of the more kinds' random choices (audit w550-a7a): each is the random stream of RandomStream (the
#: counter stream of randstreams/stream.mojo `rs_stream(seed, stream)`, one body with RandomStream.random /
#: .permutation), keyed by the seed word of random_state; the stream number keeps one consumer's draws apart from
#: another's. Mojolearn's own stream, the same values on the CPU and every GPU for one seed; not NumPy's numbers.
comptime MORE_STREAM_CODE_BOOK = 0
comptime MORE_STREAM_CHAIN_ORDER = 1
comptime MORE_STREAM_ROWS = 2          # permutation_importance: max_samples' rows
comptime MORE_STREAM_REPEAT = 3        # permutation_importance: repeat r's shuffle is stream MORE_STREAM_REPEAT + r


def stream_permutation(seed: UInt64, stream: UInt64, n: Int) raises -> List[Int32]:
    """RandomStream(seed).permutation(n) of stream `stream`: element u is the one permutation body's
    (randstreams/stream.mojo `rs_permutation_walk`, what RandomStream.permutation runs on either column), the elements
    over the host's cores. n in [1, 2**32]."""
    if n < 1 or UInt64(n) > RS_MAX_PERMUTATION:
        raise Error("ValueError: randstreams: a permutation needs 1 <= n <= 2**32, got " + String(n))
    var s = rs_stream(seed, stream)
    var h = rs_permutation_half(UInt64(n))
    var nn = UInt64(n)
    var dst = List[Int32](length=n, fill=Int32(0))
    var dst_at = Int(dst.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(n, n * 16), 1)
    var chunk = host_predict_chunk(n, tasks)

    def task(t: Int) {imm s, imm h, imm nn, imm n, imm dst_at, imm chunk}:
        var p = _I32P(unsafe_from_address=dst_at)
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's elements)
            p[u] = Int32(Int(rs_permutation_walk(s, nn, h, UInt64(u))))

    host_parallelize(task, tasks)
    return dst^


def ecoc_code_book(seed: Int, k: Int, m: Int, decision: Bool) -> List[Float64]:
    """scikit-learn's code book (multiclass.py OutputCodeClassifier.fit: `random_state.uniform(size=(n_classes,
    code_size_))`, then `> 0.5`): k x m uniform draws in [0, 1), row-major, each above 0.5 the code 1, every other -1
    for a base with decision_function, else 0. The draws are RandomStream's (`rs_uniform_at` of stream
    MORE_STREAM_CODE_BOOK of the seed): Mojolearn's own stream, the same values on the CPU and every GPU for one seed;
    it does not reproduce NumPy's numbers, so the book differs from scikit-learn's for the same random_state."""
    var s = rs_stream(UInt64(seed), UInt64(MORE_STREAM_CODE_BOOK))
    var low = -1.0 if decision else 0.0
    var book = List[Float64](capacity=k * m)
    for i in range(k * m):  # small-loop(the book's words, once per fit: k * code_size of them)
        book.append(1.0 if rs_uniform_at(s, UInt64(i), Float32(0.0), Float32(1.0)) > Float32(0.5) else low)
    return book^


def ecoc_nearest(scores: Int, n: Int, m: Int, book: List[Float64], k: Int, dst: Int):
    """`pairwise_distances_argmin(Y, code_book_, metric='euclidean')` (OutputCodeClassifier.predict): for each row of
    the float64 scores (n x m), the class whose code row is nearest, the first on a tie; the squared distance summed
    column by column in order with pinned products (the argmin of the squares is the argmin of the distances).
    int32 codes into `dst`; rows split over the host's cores."""
    var book_at = Int(book.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * max(k * m, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm scores, imm n, imm m, imm book_at, imm k, imm dst, imm chunk}:
        var y = _F64P(unsafe_from_address=scores)
        var b = _F64P(unsafe_from_address=book_at)
        var codes = _I32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var best = 0
            var top = Float64(0.0)
            for c in range(k):  # small-loop(the classes' code rows)
                var d2 = Float64(0.0)
                for j in range(m):  # small-loop(one code row's bits)
                    var diff = y[r * m + j] - b[c * m + j]
                    d2 += identical_mul64(diff, diff)
                if c == 0 or d2 < top:
                    top = d2
                    best = c
            codes[r] = Int32(best)

    host_parallelize(task, tasks)
    _ = len(book)


# ------------------------------------------------------------ the chains


def chain_random_order(seed: Int, t: Int) raises -> List[Int]:
    """order='random' (`random_state.permutation(Y.shape[1])`): RandomStream's permutation of 0 .. t-1
    (`stream_permutation`, stream MORE_STREAM_CHAIN_ORDER of the seed): Mojolearn's own stream, the same values on the
    CPU and every GPU for one seed; it does not reproduce NumPy's numbers."""
    var drawn = stream_permutation(UInt64(seed), UInt64(MORE_STREAM_CHAIN_ORDER), t)
    var order = List[Int](capacity=t)
    for j in range(t):  # small-loop(the outputs, once per fit)
        order.append(Int(drawn[j]))
    return order^


def chain_order_valid(order: List[Int], t: Int) -> Bool:
    """`sorted(order) == list(range(t))`: every output once."""
    if len(order) != t:
        return False
    var seen = List[Bool](length=max(t, 1), fill=False)
    for j in range(t):  # small-loop(the given order)
        var o = order[j]
        if o < 0 or o >= t or seen[o]:
            return False
        seen[o] = True
    return True


def chain_columns_copy(src: Int, n: Int, d_src: Int, d_dst: Int, dst: Int):
    """The first `d_dst` columns of the float32 rows at `src` (n x d_src) as dense rows at `dst` (n x d_dst): the
    block a chain member reads (X and the earlier members' columns). Rows split over the host's cores."""
    var tasks = host_predict_task_count_work(n, n * max(d_dst, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm n, imm d_src, imm d_dst, imm dst, imm chunk}:
        var a = _F32P(unsafe_from_address=src)
        var b = _F32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            for c in range(d_dst):  # native data loop (one row's columns)
                b[r * d_dst + c] = a[r * d_src + c]

    host_parallelize(task, tasks)


def chain_rows_place(src: Int, n: Int, d: Int, dst: Int, width: Int):
    """The float32 rows at `src` (n x d) as the first d columns of the rows at `dst` (n x width): the augmented X of a
    chain, its later columns filled by the chain. Rows split over the host's cores."""
    var tasks = host_predict_task_count_work(n, n * max(d, 1))
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm n, imm d, imm dst, imm width, imm chunk}:
        var a = _F32P(unsafe_from_address=src)
        var b = _F32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            for c in range(d):  # native data loop (one row's columns)
                b[r * width + c] = a[r * d + c]

    host_parallelize(task, tasks)


def column_words(src: Int, n: Int, stride: Int, col: Int, dst: Int):
    """Column `col` of the 4-byte words at `src` (n x stride, row-major) as n dense words at `dst`, bit for bit (an
    output's int32 codes or float32 targets). Rows split over the host's cores."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm n, imm stride, imm col, imm dst, imm chunk}:
        var a = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
        var b = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            b[r] = a[r * stride + col]

    host_parallelize(task, tasks)


def chain_target_put(dst: Int, n: Int, width: Int, col: Int, y: Int, t: Int, which: Int):
    """cv=None: column `col` of the augmented float32 rows at `dst` (n x width) set to output `which` of the float32
    targets at `y` (n x t), as given (scikit-learn's `X_aug = hstack((X, Y[:, order]))`). Rows over the host's cores."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm dst, imm n, imm width, imm col, imm y, imm t, imm which, imm chunk}:
        var a = _F32P(unsafe_from_address=dst)
        var b = _F32P(unsafe_from_address=y)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            a[r * width + col] = b[r * t + which]

    host_parallelize(task, tasks)


def chain_column_put(dst: Int, n: Int, width: Int, col: Int, src: Int, stride: Int, at: Int):
    """Column `col` of the float32 rows at `dst` (n x width) set to column `at` of the float64 rows at `src`
    (n x stride), rounded once to float32 (the augmented X a later member reads). Rows split over the host's cores."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm dst, imm n, imm width, imm col, imm src, imm stride, imm at, imm chunk}:
        var a = _F32P(unsafe_from_address=dst)
        var b = _F64P(unsafe_from_address=src)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            a[r * width + col] = Float32(b[r * stride + at])

    host_parallelize(task, tasks)


# ------------------------------------------------------------ SelfTrainingClassifier


def self_select(proba: Int, n_u: Int, k: Int, criterion: Int, threshold: Float64, k_best: Int,
                mut chosen: List[Int], mut codes: List[Int32]):
    """One self-training round's selection (semi_supervised/_self_training.py fit): per unlabelled row (float64
    probabilities at `proba`, n_u x k) its predicted class (the first largest probability) and that probability;
    criterion 'threshold' (0): the rows whose probability is above `threshold`; 'k_best' (1): the k_best largest (every
    row when k_best >= n_u; scikit-learn's argpartition leaves ties to chance, here the earlier row wins). `chosen`
    gets the positions among the unlabelled rows in ascending order, `codes` their classes. Once per round."""
    var best = List[Int32](length=max(n_u, 1), fill=Int32(0))
    var top = List[Float64](length=max(n_u, 1), fill=0.0)
    var p = _F64P(unsafe_from_address=proba)
    for r in range(n_u):  # native data loop (one round's unlabelled rows: the argmax and the top probability)
        var b = 0
        var v = p[r * k]
        for c in range(1, k):  # small-loop(one row's classes)
            var w = p[r * k + c]
            if w > v:
                v = w
                b = c
        best[r] = Int32(b)
        top[r] = v
    var picked = List[Bool](length=max(n_u, 1), fill=False)
    if criterion == 0:
        for r in range(n_u):  # native data loop (the threshold test)
            picked[r] = top[r] > threshold
    elif k_best >= n_u:
        for r in range(n_u):  # native data loop (every row)
            picked[r] = True
    else:
        # the k_best largest probabilities: the rows ordered by (-probability, row), the first k_best taken
        var order = List[Int](capacity=n_u)
        for r in range(n_u):  # native data loop (the row numbers)
            order.append(r)
        var top_at = Int(top.unsafe_ptr())

        def larger_first(a: Int, b: Int) {imm top_at} -> Bool:
            var t = _F64P(unsafe_from_address=top_at)
            return t[a] > t[b] or (t[a] == t[b] and a < b)

        sort(Span(unsafe_ptr=order.unsafe_ptr(), length=n_u), larger_first)
        _ = len(top)  # read by the comparator through its address
        for i in range(k_best):  # small-loop(the k_best rows)
            picked[order[i]] = True
    for r in range(n_u):  # native data loop (the chosen rows in order)
        if picked[r]:
            chosen.append(r)
            codes.append(best[r])


# ------------------------------------------------------------ the threshold classifiers


def threshold_codes(scores: Int, wide: Bool, n: Int, threshold: Float64, neg: Int, pos: Int, dst: Int):
    """scikit-learn's `_threshold_scores_to_class_labels(y_score, threshold, classes, pos_label)` as codes: `pos` where
    the score is >= threshold, else `neg` (int32 into `dst`); the scores float64 (`wide`) or float32 words. Rows split
    over the host's cores."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm scores, imm wide, imm n, imm threshold, imm neg, imm pos, imm dst, imm chunk}:
        var codes = _I32P(unsafe_from_address=dst)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var s = _F64P(unsafe_from_address=scores)[r] if wide else Float64(_F32P(unsafe_from_address=scores)[r])
            codes[r] = Int32(pos) if s >= threshold else Int32(neg)

    host_parallelize(task, tasks)


def linspace(start: Float64, stop: Float64, num: Int) -> List[Float64]:
    """numpy's `linspace(start, stop, num)` (endpoint=True), in its operation order: step = (stop - start) / (num - 1),
    y[i] = i * step + start (a pinned product, then the add), the last word `stop`; one word `start` for num 1."""
    var out = List[Float64](capacity=max(num, 1))
    if num <= 1:
        out.append(start)
        return out^
    var div = Float64(num - 1)
    var delta = stop - start
    var step = delta / div
    for i in range(num):  # small-loop(the candidate thresholds: thresholds of them)
        if step == 0.0:
            out.append(identical_mul64(Float64(i) / div, delta) + start)
        else:
            out.append(identical_mul64(Float64(i), step) + start)
    out[num - 1] = stop
    return out^


def interp(x: Float64, xp: List[Float64], fp: List[Float64]) -> Float64:
    """numpy's `interp(x, xp, fp)` for increasing `xp` (numpy/_core/src/multiarray/compiled_base.c `arr_interp`): fp[0]
    left of xp[0], fp[-1] right of xp[-1] (and at it), else slope * (x - xp[j]) + fp[j] over the bracketing pair (a
    pinned product), the right end's form when that is NaN, fp[j] when both values are equal."""
    var m = len(xp)
    if m == 0:
        return 0.0
    if x < xp[0]:
        return fp[0]
    if x >= xp[m - 1]:
        return fp[m - 1]
    var lo = 0
    var hi = m - 1
    while hi - lo > 1:  # small-loop(a binary search over the candidates)
        var mid = (lo + hi) // 2
        if xp[mid] <= x:
            lo = mid
        else:
            hi = mid
    var slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])
    var value = identical_mul64(slope, x - xp[lo]) + fp[lo]
    if isnan(value):
        value = identical_mul64(slope, x - xp[lo + 1]) + fp[lo + 1]
        if isnan(value) and fp[lo] == fp[lo + 1]:
            value = fp[lo]
    return value


def mquantile(sorted_values: List[Float64], p: Float64) -> Float64:
    """scipy.stats.mstats.mquantiles(x, prob=p) with its defaults alphap = betap = 0.4 over the ascending values (the
    grid of `inspection.partial_dependence`), in scipy's operation order: m = alphap + p (1 - alphap - betap),
    aleph = n p + m, k = floor(clip(aleph, 1, n - 1)), gamma = clip(aleph - k, 0, 1), (1 - gamma) x[k - 1] + gamma x[k]
    (pinned products)."""
    var n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    var c = (1.0 - 0.4) - 0.4
    var mm = 0.4 + identical_mul64(p, c)
    var aleph = identical_mul64(Float64(n), p) + mm
    var clipped = min(max(aleph, 1.0), Float64(n - 1))
    var k = Int(floor(clipped))
    var gamma = min(max(aleph - Float64(k), 0.0), 1.0)
    return identical_mul64(1.0 - gamma, sorted_values[k - 1]) + identical_mul64(gamma, sorted_values[k])


@always_inline
def isclose(a: Float64, b: Float64) -> Bool:
    """numpy's `isclose(a, b)`: |a - b| <= 1e-8 + 1e-5 |b| (a pinned product)."""
    var diff = a - b if a >= b else b - a
    var size = b if b >= 0.0 else -b
    return diff <= 1e-8 + identical_mul64(1e-5, size)


def tuned_objective(decision: List[Float64], fold_thresholds: List[List[Float64]], fold_scores: List[List[Float64]],
                    mut objective: List[Float64]) -> Int:
    """`_mean_interpolated_score` (model_selection/_classification_threshold.py): per decision threshold the mean over
    the folds (fold by fold, then divided by the fold count) of each fold's scores interpolated at it; answers the
    index of the first largest mean (numpy's argmax). Once per fit, over a few hundred words."""
    var folds = len(fold_scores)
    var best = 0
    for i in range(len(decision)):  # small-loop(the decision thresholds)
        var total = Float64(0.0)
        for f in range(folds):  # small-loop(the folds, in order)
            total += interp(decision[i], fold_thresholds[f], fold_scores[f])
        var mean = total / Float64(max(folds, 1))
        objective.append(mean)
        if i > 0 and (mean > objective[best] or (isnan(mean) and not isnan(objective[best]))):
            best = i
    return best
