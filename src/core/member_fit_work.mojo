# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A MEMBER'S HOST FIT OR PREDICT COSTS, for a split over whole members (core/member_set_run.mojo; ensemble/): the
count the grain rule asks (core/host_predict_threads.mojo HOST_MIN_TASK_WORK), one scalar element operation of about
1 ns. It is the rows and columns times the passes, trees or epochs the member's own settings name, read from its plan's
parameter words (`MemberPlan.params`, the family's MEMBER_OP_NEW words) once per fit: no loop over rows or features, no
estimator state, no lookup.

It is the order of magnitude the split needs, never a promise of time: it decides how many members run at once, and a
member's answer is its own whichever thread fits it. So a word read here can never change an answer.

Two things a plan's words do not hold as numbers. A solver that stops by its tolerance: its iteration bound is not what
it runs (`_passes`). A composition (an ensemble, a search, a pipeline): its words name its nested plans by a handle, so
its admission, which holds them, writes their price into the words (`MemberNestedWork`, lane w969); one whose words hold none
is priced as work enough for one thread.

The word numbers are each family's own layout, in the note of the module named beside them. Words and arithmetic only: no
family module is imported, so no family's change reaches the units that split members."""
from std.math import exp2, log2
from std.memory import bitcast
from core.host_predict_threads import HOST_MIN_TASK_WORK
from core.member_families import (
    MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_KERNEL_SVM, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_KERNEL_APPROX,
    MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN, MEMBER_FAMILY_PLS,
    MEMBER_FAMILY_GP, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_DENSITY,
    MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_DECOMPOSITION,
    MEMBER_FAMILY_XDECOMP, MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE, MEMBER_FAMILY_COVARIANCE, MEMBER_FAMILY_LINEAR_EXT,
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_SEARCH, MEMBER_FAMILY_PIPELINE, MEMBER_FAMILY_SURVX,
)

#: The most work one member states: far past what fills HOST_PREDICT_MAX_TASKS threads, and small enough that a set's sum
#: stays an Int.
comptime MEMBER_WORK_MOST = 1 << 40
#: The most a setting is read as (a bound such as 2^31 - 1 means "no bound").
comptime _SETTING_MOST = 1 << 20


def member_work_times(a: Int, b: Int) -> Int:
    """`a` times `b` (each taken as at least one), held at MEMBER_WORK_MOST: no product of sizes and settings wraps."""
    var x = max(a, 1)
    var y = max(b, 1)
    if x >= MEMBER_WORK_MOST // y:
        return MEMBER_WORK_MOST
    return x * y


def _setting(params: List[Float64], at: Int, missing: Int) -> Int:
    """Parameter word `at` as a count of at least one; `missing` where the plan has no such word or the word says None
    (0, -1 or NaN)."""
    if at < 0 or at >= len(params):
        return missing
    var word = params[at]
    if not (word >= 1.0):
        return missing
    return Int(min(word, Float64(_SETTING_MOST)))


def _setting_bits(params: List[Float64], at: Int, missing: Int) -> Int:
    """`_setting` of a word that holds an integer's 64 bits."""
    if at < 0 or at >= len(params):
        return missing
    var word = Int(bitcast[DType.int64](params[at]))
    if word < 1:
        return missing
    return min(word, _SETTING_MOST)


def _passes(asked: Int, usual: Int, standard: Int) -> Int:
    """The passes of a solver that stops by its tolerance, from its iteration bound: the bound where it is below the
    `usual` count, the usual count up to the estimator's `standard` bound, and in proportion above it (a caller who
    raises the bound expects it to be needed)."""
    if asked <= usual:
        return max(asked, 1)
    if asked <= standard:
        return usual
    return usual * asked // standard


def _levels(rows: Int, most: Int) -> Int:
    """The depth a tree of `rows` rows reaches: the halvings of the rows, at least one, at most twenty and at most the
    `most` its settings allow."""
    var depth = 1
    while depth < 20 and depth < most and (1 << depth) < rows:  # small-loop(at most twenty halvings)
        depth += 1
    return depth


def _kind(params: List[Float64]) -> Int:
    return Int(params[0]) if len(params) > 0 else 0


# ---------------------------------------------------------------- the settings by family


def _forest_trees(params: List[Float64]) -> Int:
    # ensemble/forest_member_run.mojo: slot k's integer bits are word 13 + 3 k; slot 3 n_estimators, slot 4 max_depth
    return _setting_bits(params, 22, 100)


def _forest_depth(params: List[Float64]) -> Int:
    return _setting_bits(params, 25, 20)


def _gbdt_words(params: List[Float64]) -> Int:
    """The place of n_estimators in a GradientBoosting plan (gbdt/gbdt_config_run.mojo `gbdt_config_words`): after the
    kind, the loss name's length and its bytes. -1 when the plan has none."""
    if len(params) < 2 or not (params[1] >= 0.0 and params[1] <= 256.0):
        return -1
    return 2 + Int(params[1])


def _gbdt_ordered(params: List[Float64]) -> Int:
    """The place of OrderedRMSE's own five settings (gbdt/gbdt_member.mojo, kind 4: plain numbers before the feature
    lists and their two counts), -1 for another kind."""
    var count = len(params)
    if _kind(params) != 4 or count < 8:
        return -1
    var lists = params[count - 1] + params[count - 2]
    if not (lists >= 0.0 and lists <= Float64(count - 8)):
        return -1
    return count - 7 - Int(lists)


def _boosted_trees(family: Int, params: List[Float64]) -> Int:
    if family == MEMBER_FAMILY_DART:
        return _setting(params, 1, 100)  # gbdt/dart_member.mojo
    var own = _gbdt_ordered(params)
    if own >= 0:
        return _setting(params, own, 100)
    return _setting_bits(params, _gbdt_words(params), 100)


def _boosted_depth(family: Int, params: List[Float64]) -> Int:
    if family == MEMBER_FAMILY_DART:
        return 6
    var own = _gbdt_ordered(params)
    if own >= 0:
        return min(_setting(params, own + 1, 6), 20)
    var at = _gbdt_words(params)
    return min(_setting_bits(params, at + 2 if at >= 0 else -1, 6), 20)


def _mlp_weights(params: List[Float64], d: Int) -> Int:
    """The weights a row meets in an MLP (training/mlp_member.mojo: word 19 the hidden layer count, the widths last)."""
    var layers = _setting(params, 19, 0)
    if layers == 0 or layers > len(params):
        return 100 * (d + 1)
    var first = len(params) - layers
    var total = 0
    var before = d
    for l in range(layers):  # small-loop(the hidden layers: one width each)
        var width = _setting(params, first + l, 1)
        total = min(total + member_work_times(before, width), MEMBER_WORK_MOST)
        before = width
    return total + before


def _cnn_steps(params: List[Float64], d: Int) -> Int:
    """The multiply-adds a row meets in a CNNClassifier's convolutions (x_cnn/cnn_member.mojo: words 1 the channels, 4 the
    kernel, 5 the pool, 23 the block count, 24 .. each block's channels); a pool divides the plane."""
    var before = _setting(params, 1, 1)
    var kernel = _setting(params, 4, 3)
    var pool = _setting(params, 5, 2)
    var plane = max(d // before, 1)
    var blocks = min(_setting(params, 23, 1), 64)
    var total = 0
    for b in range(blocks):  # small-loop(the convolution blocks: one width each)
        var width = _setting(params, 24 + b, 8)
        total = min(total + member_work_times(member_work_times(plane, before * width), kernel * kernel), MEMBER_WORK_MOST)
        before = width
        plane = max(plane // (pool * pool), 1)
    return total


# ---------------------------------------------------------------- a fit


def _solve_work(n: Int, d: Int) -> Int:
    """The d x d products over the rows, the solve or the eigenvectors, and the passes over X."""
    return member_work_times(d, 2 * n * d + 8 * d * d + 32 * n)


def _pass_work(n: Int, d: Int) -> Int:
    """One pass of a linear model: a row's product, its link, its gradient."""
    return n * (4 * d + 32)


def _pair_work(n: Int, d: Int) -> Int:
    """Every pair of rows once."""
    return member_work_times(n, n * (2 * d + 32))


def _xlinear_work(params: List[Float64], n: Int, d: Int) -> Int:
    """x_linear/xlinear_member.mojo's kinds."""
    var kind = _kind(params)
    var one = _pass_work(n, d)
    if kind <= 3:  # Poisson, Gamma, Tweedie, Huber
        return member_work_times(one, _passes(_setting(params, 2, 100), 50, 100))
    if kind == 4 or kind == 5:  # BayesianRidge, ARDRegression: the products once, then a pass and a solve an iteration
        return member_work_times(one + d * d, _passes(_setting(params, 2, 300), 50, 300)) + _solve_work(n, d)
    if kind == 6 or kind == 7 or kind == 17:  # Lars, LassoLars, LassoLarsIC: a step a feature
        return member_work_times(one, min(_setting(params, 2, 500), min(n, d)))
    if kind == 8:  # QuantileRegressor
        return member_work_times(one, _passes(_setting(params, 2, 5000), 500, 5000))
    if kind == 10 or kind == 18:  # RidgeCV, RidgeClassifierCV: one fit over the alphas, or with folds one a fold and alpha
        var folds = _setting(params, 3, 1)
        return member_work_times(_solve_work(n, d), folds * _setting(params, 4, 3) if folds > 1 else 1)
    if kind == 11 or kind == 12:  # LassoCV, ElasticNetCV: folds x alphas x ratios, a few sweeps each from the last
        var paths = member_work_times(_setting(params, 6, 5), _setting(params, 9, 1))
        return member_work_times(one, member_work_times(paths, 4 * _setting(params, 7, 100)))
    if kind == 13:  # LogisticRegressionCV: folds x Cs, then the fit
        var paths = _setting(params, 7 + _setting(params, 6, 10), 1)  # its l1_ratios: a path of Cs each
        var fits = member_work_times(member_work_times(_setting(params, 4, 5), _setting(params, 6, 10)), paths) + 1
        return member_work_times(one, member_work_times(fits, _passes(_setting(params, 2, 100), 50, 100)))
    if kind == 14:  # IsotonicRegression: a sort
        return 64 * n * d
    if kind == 15 or kind == 16:  # LarsCV, LassoLarsCV
        return member_work_times(one, (_setting(params, 3, 5) + 1) * min(_setting(params, 2, 500), min(n, d)))
    return _solve_work(n, d)  # RidgeClassifier


def _linear_ext_work(params: List[Float64], n: Int, d: Int) -> Int:
    """x_linear/linext_words.mojo's kinds."""
    var kind = _kind(params)
    var one = _pass_work(n, d)
    if kind == 0:  # OrthogonalMatchingPursuit: a pass an atom
        return member_work_times(one, min(_setting(params, 1, max(d // 10, 1)), d))
    if kind == 1:  # its cross-validated form
        return member_work_times(one, (_setting(params, 3, 5) + 1) * min(_setting(params, 2, max(d // 10, 5)), d))
    if kind == 2 or kind == 3:  # MultiTaskElasticNet, MultiTaskLasso
        return member_work_times(one, _passes(_setting(params, 4, 1000), 50, 1000))
    if kind == 4 or kind == 5:  # their cross-validated forms: folds x alphas x ratios
        var paths = member_work_times(_setting(params, 5, 5), _setting(params, 6, 1))
        return member_work_times(one, member_work_times(paths, 4 * _setting(params, 8, 100)))
    if kind == 6:  # RANSACRegressor: a trial's small solve and its residuals
        return member_work_times(one + member_work_times(8 * d * d, d), _setting(params, 5, 100))
    # TheilSenRegressor: a solve a subset, then the spatial median's passes over the solutions
    var subsets = _setting(params, 2, 10000)
    var rounds = _passes(_setting(params, 5, 300), 50, 300)
    return member_work_times(subsets, member_work_times(8 * d * d, d) + 64 + 8 * d * rounds)


def _xdecomp_work(params: List[Float64], n: Int, d: Int) -> Int:
    """decomposition/xdecomp_member.mojo's kinds: the iterated ones by their iterations, the ones over pairs of rows, the
    others one decomposition."""
    var kind = _kind(params)
    var turns = 0
    var held = 1  # the word of the component count
    if kind == 3 or kind == 21:  # NMF, MiniBatchNMF
        turns = _passes(_setting(params, 5, 200), 100, 200)
    elif kind == 7:  # FastICA
        turns = _passes(_setting(params, 6, 200), 50, 200)
    elif kind == 8:  # FactorAnalysis
        turns = _passes(_setting(params, 2, 1000), 50, 1000)
    elif kind == 9:  # DictionaryLearning
        turns = _passes(_setting(params, 10, 1000), 100, 1000)
        held = 8
    elif kind == 10:  # MiniBatchDictionaryLearning
        turns = _passes(_setting(params, 12, 1000), 100, 1000)
        held = 8
    elif kind == 12:  # SparsePCA
        turns = _passes(_setting(params, 3, 1000), 100, 1000)
    elif kind == 13:  # MiniBatchSparsePCA
        turns = _passes(_setting(params, 6, 1000), 100, 1000)
    elif kind == 15:  # LatentDirichletAllocation
        turns = 10 * _setting(params, 6, 10)
    elif kind == 20:  # alternating least squares
        turns = _setting(params, 7, 15)
        held = 4
    elif kind == 22:  # BernoulliRBM
        turns = _setting(params, 4, 10)
    if turns > 0:
        # an iteration: X against its components (some sixteen where the count is the data's), there and back
        return member_work_times(member_work_times(n * d, 4 * _setting(params, held, min(d, 16))), turns)
    if kind == 18:  # MDS: starts x iterations over the pairs
        return member_work_times(_pair_work(n, d), _setting(params, 10, 1) * _passes(_setting(params, 12, 300), 100, 300))
    if kind == 16 or kind == 17 or kind == 19:  # Isomap, LocallyLinearEmbedding, ClassicalMDS
        return _pair_work(n, d)
    return _solve_work(n, d)


def _mixture_pass(n: Int, d: Int, k: Int, square: Bool) -> Int:
    """One step of a Gaussian mixture: a row against each component's covariance (`square`: full or tied), its densities."""
    return member_work_times(n * k, d * (2 * d if square else 8) + 32)


def _xcluster_work(params: List[Float64], n: Int, d: Int) -> Int:
    """x_cluster/xcluster_member.mojo's kinds."""
    var kind = _kind(params)
    if kind == 0 or kind == 1:  # MiniBatchKMeans, BisectingKMeans: starts x passes against the centres
        var turns = _passes(_setting(params, 4, 100), 32, 100 if kind == 0 else 300)
        return member_work_times(n * d, member_work_times(2 * _setting(params, 1, 8), turns * _setting(params, 3, 1)))
    if kind == 2:  # MeanShift: every seed over the rows, some twenty steps
        return member_work_times(_pair_work(n, d), min(_setting(params, 3, 300), 20))
    if kind == 3:  # OPTICS
        return _pair_work(n, d)
    if kind == 4:  # AffinityPropagation: the similarities, then two messages a pair and iteration
        return _pair_work(n, d) + member_work_times(member_work_times(n, 8 * n), _passes(_setting(params, 2, 200), 100, 200))
    if kind == 5:  # BayesianGaussianMixture
        var square = len(params) < 3 or params[2] < 2.0
        var steps = _passes(_setting(params, 10, 100), 50, 100) * _setting(params, 11, 1)
        return member_work_times(_mixture_pass(n, d, _setting(params, 1, 1), square), steps)
    return 512 * n * d  # Harmony, SelfOrganizingMap, FlowSOM: some thirty passes against eight centres


def _gp_work(params: List[Float64], n: Int, d: Int) -> Int:
    """gaussian_process/gp_member.mojo: an evaluation is the kernel, its factor and its gradient; some twenty of them a
    start where the hyperparameters are fitted. A classifier's holds Newton steps, a factor each."""
    var fitted = len(params) < 4 or params[3] != 0.0
    var turns = 20 * (_setting(params, 4, 0) + 1) if fitted else 1
    if _kind(params) == 1:
        turns *= _passes(_setting(params, 1, 100), 10, 100)
    return member_work_times(member_work_times(n, n * (2 * d + 32)) + member_work_times(member_work_times(n, n), n), turns)


# ---------------------------------------------------------------- a composition: its nested fits, priced at admission


#: Where a composition's plan words (MEMBER_FAMILY_ENSEMBLE, _SEARCH, _PIPELINE) hold what its nested members cost, behind its own six
#: (core/meta_words.mojo META_PARAM_COUNT is both together), and how many words that is: `MemberNestedWork.put`.
comptime MEMBER_NESTED_AT = 6
comptime MEMBER_NESTED_WORDS = 7
#: WHAT A COMPOSITION CLONES ITS ESTIMATOR FOR, which its admission cannot count (`MemberNestedWork.rule`): nothing more; every
#: class of y (one of two classes); every pair of them, on their rows; every column of a code book, whose share of the class
#: count is in the price; every output of y. The seventh word is twice this and the part (0 to 1) of its nested fits'
#: price that is cloned by class further down: the fit, which knows both counts, multiplies (`member_nested_clones`).
comptime MEMBER_CLONES_NONE = 0
comptime MEMBER_CLONES_CLASSES = 1
comptime MEMBER_CLONES_PAIRS = 2
comptime MEMBER_CLONES_CODES = 3
comptime MEMBER_CLONES_OUTPUTS = 4
#: the sizes a nested member is priced at, by their base-2 logarithms: 256 and 65,536 rows, 4 and 256 columns
comptime _ROWS_LOW = 8
comptime _ROWS_HIGH = 16
comptime _COLS_LOW = 2
comptime _COLS_HIGH = 8


struct MemberNestedWork(Copyable, Movable):
    """WHAT A COMPOSITION'S NESTED MEMBERS COST (lane w969), counted once where the handle that names them resolves: at its
    admission, which holds their plans. Its own words keep seven numbers, the nested fits together at the four corners of a square
    of sizes, the nested answers at two widths and what a fit multiplies them by (MEMBER_CLONES_*), and a fit reads them once
    (`member_fit_work`): no handle is looked up, no plan copied, and a composition nested in another is priced by the same words
    of its own."""
    var fits: SIMD[DType.float64, 4]  # (few rows, few columns), (many, few), (few, many), (many, many)
    var answers: SIMD[DType.float64, 2]  # few rows: few columns, many columns
    var rule: Int  # MEMBER_CLONES_*: the composition's own, set by its admission
    var by_class: Float64  # of `fits[0]`, what is cloned by class below

    def __init__(out self):
        self.fits = SIMD[DType.float64, 4](0.0)
        self.answers = SIMD[DType.float64, 2](0.0)
        self.rule = MEMBER_CLONES_NONE
        self.by_class = 0.0

    def add(mut self, family: Int, params: List[Float64], times: Int, asked: Int):
        """One nested plan, fitted `times` times by a fit of the composition (0: used as it was fitted, a frozen estimator's or a
        prefit form's), `asked` of its fits in each answer."""
        for k in range(4 if times > 0 else 0):  # small-loop(the four corners)
            var one = member_fit_work(family, params, 1 << (_ROWS_HIGH if k % 2 == 1 else _ROWS_LOW),
                                      1 << (_COLS_HIGH if k >= 2 else _COLS_LOW))
            self.fits[k] += Float64(member_work_times(one, times))
            if k == 0 and family == MEMBER_FAMILY_ENSEMBLE:
                self.by_class += Float64(member_work_times(one, times)) * _class_part(params)
        for k in range(2):  # small-loop(the two widths)
            var one = member_answer_work(family, params, 1 << _ROWS_LOW, 1 << (_COLS_HIGH if k == 1 else _COLS_LOW))
            self.answers[k] += Float64(member_work_times(one, asked))
        if family == MEMBER_FAMILY_ENSEMBLE and self.rule == MEMBER_CLONES_NONE and _clone_rule(params) == MEMBER_CLONES_OUTPUTS:
            self.rule = MEMBER_CLONES_OUTPUTS  # (a search, a Pipeline over one estimator an output: nearly all of its work)

    def put(self, mut params: List[Float64]):
        """The seven words behind the composition's own (ensemble/meta_admit.mojo `meta_admit_plan`)."""
        for k in range(4):  # small-loop(the seven words)
            params.append(self.fits[k])
        for k in range(2):
            params.append(self.answers[k])
        # (an estimator a class, a pair or a code column hands on two classes, for which nothing below is cloned)
        var part = 0.0
        if (self.rule == MEMBER_CLONES_NONE or self.rule == MEMBER_CLONES_OUTPUTS) and self.fits[0] > 0.0:
            part = min(self.by_class / self.fits[0], 1.0)
        params.append(Float64(2 * self.rule) + part)


def _clone_rule(params: List[Float64]) -> Int:
    """The composition's MEMBER_CLONES_*; MEMBER_CLONES_NONE where its words hold no price."""
    return Int(params[MEMBER_NESTED_AT + 6]) // 2 if len(params) >= MEMBER_NESTED_AT + MEMBER_NESTED_WORDS else MEMBER_CLONES_NONE


def _class_part(params: List[Float64]) -> Float64:
    """The part of the composition's price that is multiplied by the class count, wherever below it the clones are made."""
    var rule = _clone_rule(params)
    if rule == MEMBER_CLONES_CLASSES or rule == MEMBER_CLONES_PAIRS or rule == MEMBER_CLONES_CODES:
        return 1.0
    return params[MEMBER_NESTED_AT + 6] - Float64(2 * rule) if len(params) >= MEMBER_NESTED_AT + MEMBER_NESTED_WORDS else 0.0


def member_nested_clones(params: List[Float64], classes: Int, outputs: Int, answers: Bool) -> Int:
    """What a fit (or an answer) of the composition of words `params` on a y of `classes` classes (0: a regressor's) and
    `outputs` outputs is worth of the price in them, which counts one clone (MEMBER_CLONES_*): `classes` clones, but one for
    two classes; a pair of k classes has 2 / k of the rows, so the k (k - 1) / 2 fits together are worth k - 1 on all of
    them, while each of them answers every row."""
    var rule = _clone_rule(params)
    var k = max(classes, 2)
    var each = 1 if k == 2 else k
    if rule == MEMBER_CLONES_CLASSES:
        return each
    if rule == MEMBER_CLONES_PAIRS:
        return k * (k - 1) // 2 if answers else k - 1
    if rule == MEMBER_CLONES_CODES:
        return k
    var below = 1.0 + _class_part(params) * Float64(each - 1)
    return max(Int(below * Float64(max(outputs, 1) if rule == MEMBER_CLONES_OUTPUTS else 1)), 1)


def _between(low: Float64, high: Float64, share: Float64) -> Float64:
    """The logarithm `share` of the way from log2(low) to log2(high): exact for a product of powers of the sizes, and of the
    size's magnitude for a sum of them, inside the square and past it."""
    var from_ = log2(low)
    return from_ + share * (log2(high) - from_)


def _held(level: Float64) -> Int:
    """2 to the `level`, at least one and at most MEMBER_WORK_MOST."""
    if not (level > 0.0):
        return 1
    if level >= 40.0:
        return MEMBER_WORK_MOST
    return Int(exp2(level))


def _nested_priced(params: List[Float64]) -> Bool:
    """The composition's words hold a price (none: a plan with no nested member, or words made without an admission): every
    nested member is asked, so its answers are counted, whether or not a fit fits it."""
    return len(params) >= MEMBER_NESTED_AT + MEMBER_NESTED_WORDS and params[MEMBER_NESTED_AT + 4] >= 1.0


def _nested_fit_work(params: List[Float64], n: Int, d: Int) -> Int:
    """The nested fits together at n x d, from the four numbers of the composition's words; one operation where every nested
    member is used as it was fitted (the four numbers are 0)."""
    if not (params[MEMBER_NESTED_AT] >= 1.0):
        return 1
    var across = Float64(_ROWS_HIGH - _ROWS_LOW)
    var along = (log2(Float64(n)) - Float64(_ROWS_LOW)) / across
    var few = _between(params[MEMBER_NESTED_AT], params[MEMBER_NESTED_AT + 1], along)
    var many = _between(params[MEMBER_NESTED_AT + 2], params[MEMBER_NESTED_AT + 3], along)
    var wide = (log2(Float64(d)) - Float64(_COLS_LOW)) / Float64(_COLS_HIGH - _COLS_LOW)
    return _held(few + wide * (many - few))


def member_fit_work(family: Int, params: List[Float64], rows: Int, cols: Int, steps: Int = 0, classes: Int = 0,
                    outputs: Int = 1) -> Int:
    """One host fit of a member of `family` with the plan words `params` on `rows` x `cols` (each row `steps` steps of a
    sequence; 0: a plain matrix), in scalar element operations, at most MEMBER_WORK_MOST (module note). `classes` and
    `outputs`: y's, which a composition that clones its estimator for each multiplies by; no other family reads them."""
    var n = max(rows, 1)
    var d = max(cols, 1)
    var cells = n * d
    if (family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_DISCRIMINANT or family == MEMBER_FAMILY_COVARIANCE
            or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_CHOLESKY):
        return _solve_work(n, d)
    if family == MEMBER_FAMILY_XDECOMP:
        return _xdecomp_work(params, n, d)
    if family == MEMBER_FAMILY_LOGISTIC:
        # glm/logistic_member.mojo: LogisticRegression's max_iter is word 4, QNRegressor's (kind 1) word 2
        var asked = _setting(params, 2, 1000) // 10 if _kind(params) == 1 else _setting(params, 4, 100)
        return member_work_times(_pass_work(n, d), _passes(asked, 50, 100))
    if family == MEMBER_FAMILY_LINEAR_SVM or family == MEMBER_FAMILY_CD:  # glm/linear_svm_member.mojo, x_linear/cd_member.mojo
        return member_work_times(_pass_work(n, d), _passes(_setting(params, 2, 1000), 50, 1000))
    if family == MEMBER_FAMILY_SGD:  # x_linear/sgd_member.mojo
        return member_work_times(_pass_work(n, d), _passes(_setting(params, 5, 1000), 50, 1000))
    if family == MEMBER_FAMILY_XLINEAR:
        return _xlinear_work(params, n, d)
    if family == MEMBER_FAMILY_LINEAR_EXT:
        return _linear_ext_work(params, n, d)
    if family == MEMBER_FAMILY_PLS:  # decomposition/pls_member.mojo: a component's power iterations
        return member_work_times(_pass_work(n, d), _setting(params, 1, 2) * _passes(_setting(params, 2, 500), 50, 500))
    if family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_NEIGHBORS:
        return 16 * cells  # a few passes over X, or X kept
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT or family == MEMBER_FAMILY_KERNEL_APPROX:
        return 128 * cells  # a column's sort or test; a row's hundred features
    if family == MEMBER_FAMILY_TREE:
        return 16 * cells * _levels(n, _forest_depth(params))  # a level: every cell binned, counted or ordered
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES:
        # a tree's level reads a part of the columns
        return member_work_times(4 * cells * _levels(n, _forest_depth(params)), _forest_trees(params))
    if family == MEMBER_FAMILY_GBDT or family == MEMBER_FAMILY_DART:
        return member_work_times(4 * cells * _boosted_depth(family, params), _boosted_trees(family, params))
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        # isolation_forest/isolation_forest_member.mojo: word 1 the trees, words 2 to 4 the rows of one
        var sample = min(n, 256)
        if len(params) > 4 and params[2] == 1.0:
            sample = min(n, _setting(params, 3, 256))
        elif len(params) > 4 and params[2] == 2.0:
            sample = max(Int(min(params[4], 1.0) * Float64(n)), 1)
        return 8 * cells + member_work_times(64 * sample, _setting(params, 1, 100))
    if family == MEMBER_FAMILY_SURVX and _kind(params) == 7:  # survx/survx_member.mojo: RandomSurvivalForest
        return member_work_times(4 * cells * _levels(n, 20), _setting(params, 1, 100))
    if family == MEMBER_FAMILY_KERNEL_SVM:
        # svm/kernel_svm_member.mojo word 12, probability: five more fits, on four fifths of the rows
        var fits = 4 if len(params) > 12 and params[12] == 1.0 else 1
        return member_work_times(_pair_work(n, d), fits)
    if family == MEMBER_FAMILY_KERNEL_RIDGE:
        return _pair_work(n, d) + member_work_times(member_work_times(n, n), n)  # the kernel, then its factor
    if (family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN
            or family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_SPECTRAL):
        return _pair_work(n, d)
    if family == MEMBER_FAMILY_MANIFOLD:
        # umap/manifold_member.mojo: words 1 n_neighbors, 3 n_epochs, 11 negative_sample_rate. The neighbours, then an
        # epoch's edges, a quarter of them due, each a power in integer arithmetic a sample
        var epochs = _setting(params, 3, 500 if n <= 10000 else 200)
        var edge = 160 + 700 * (_setting(params, 11, 5) + 1)
        return _pair_work(n, d) + member_work_times(member_work_times(n * min(_setting(params, 1, 15), n), edge), epochs)
    if family == MEMBER_FAMILY_GP:
        return _gp_work(params, n, d)
    if family == MEMBER_FAMILY_TSNE:  # umap/tsne_member.mojo word 2: eight operations a pair and step
        return _pair_work(n, d) + member_work_times(member_work_times(n, 8 * n), _setting_bits(params, 2, 1000))
    if family == MEMBER_FAMILY_KMEANS:  # cluster/kmeans_member.mojo: words 0 n_clusters, 2 n_init, 3 max_iter
        var turns = _passes(_setting(params, 3, 300), 32, 300) * _setting(params, 2, 1)
        return member_work_times(cells, member_work_times(2 * _setting(params, 0, 8), turns))
    if family == MEMBER_FAMILY_XCLUSTER:
        return _xcluster_work(params, n, d)
    if family == MEMBER_FAMILY_MIXTURE:
        # mixture/mixture_member.mojo: words 0 n_components, 1 max_iter; the schema's form (18 words or more) also
        # holds 6 covariance_type and 7 n_init
        var schema = len(params) >= 18
        var square = not schema or params[6] < 2.0
        var turns = _passes(_setting(params, 1, 100), 50, 100) * (_setting(params, 7, 1) if schema else 1)
        return member_work_times(_mixture_pass(n, d, _setting(params, 0, 1), square), turns)
    if family == MEMBER_FAMILY_MLP:
        # an epoch meets every weight once a row forward and twice back, on vectors: about one operation
        return member_work_times(member_work_times(n, _mlp_weights(params, d)), _setting(params, 15, 200))
    if family == MEMBER_FAMILY_CNN:
        return member_work_times(member_work_times(n, _cnn_steps(params, d)), _setting(params, 7, 10))
    if family == MEMBER_FAMILY_SEQUENCE:
        # sequence/sequence_member.mojo: words 2 hidden_size, 3 num_layers, 5 max_epochs. A step's gates read the state
        # and the step's features
        var turns = max(steps, 1)
        var hidden = _setting(params, 2, 16)
        var step = member_work_times(2 * hidden, hidden + d // turns)
        return member_work_times(member_work_times(n * turns, step), _setting(params, 3, 1) * _setting(params, 5, 10))
    if family == MEMBER_FAMILY_ENSEMBLE or family == MEMBER_FAMILY_SEARCH or family == MEMBER_FAMILY_PIPELINE:
        if _nested_priced(params):
            return member_work_times(_nested_fit_work(params, n, d), member_nested_clones(params, classes, outputs, False))
        # its fits are its nested plans', which its words name by a handle: a thread's worth at least
        return max(1024 * cells, HOST_MIN_TASK_WORK)
    return 1024 * cells  # a series or a survival model: some hundreds of passes


def member_answer_work(family: Int, params: List[Float64], rows: Int, cols: Int, classes: Int = 0) -> Int:
    """One host predict of a member of `family` with the plan words `params` over `rows` x `cols`, in the same unit and to
    the same magnitude as `member_fit_work`, for a split over several members' answers (of one output, `classes` its
    classes)."""
    var n = max(rows, 1)
    var d = max(cols, 1)
    if family == MEMBER_FAMILY_TREE:
        return 64 * n  # a walk (ensemble/forest_host_predict.mojo's count of one tree)
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES:
        return member_work_times(64 * n, _forest_trees(params))
    if family == MEMBER_FAMILY_GBDT or family == MEMBER_FAMILY_DART:
        return member_work_times(64 * n, _boosted_trees(family, params))
    if family == MEMBER_FAMILY_ISOLATION_FOREST:
        return member_work_times(64 * n, _setting(params, 1, 100))
    if (family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE or family == MEMBER_FAMILY_NEIGHBORS
            or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_GP):
        return 1024 * n * (2 * d + 32)  # against the fitted rows, some thousand of them
    if family == MEMBER_FAMILY_MLP:
        return member_work_times(n, _mlp_weights(params, d))
    if family == MEMBER_FAMILY_CNN:
        return member_work_times(n, _cnn_steps(params, d))
    if family == MEMBER_FAMILY_SEQUENCE:
        return 64 * n * d
    if family == MEMBER_FAMILY_ENSEMBLE or family == MEMBER_FAMILY_SEARCH or family == MEMBER_FAMILY_PIPELINE:
        if _nested_priced(params):
            # (every member's answer is a count of rows times a word of its settings and its columns)
            var wide = (log2(Float64(d)) - Float64(_COLS_LOW)) / Float64(_COLS_HIGH - _COLS_LOW)
            var few_rows = _between(params[MEMBER_NESTED_AT + 4], params[MEMBER_NESTED_AT + 5], wide)
            return member_work_times(_held(few_rows + log2(Float64(n)) - Float64(_ROWS_LOW)),
                                     member_nested_clones(params, classes, 1, True))
        return 100 * 64 * n  # its members' answers, some hundred walks
    return n * (4 * d + 32)  # a product a row and its link
