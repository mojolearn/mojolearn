# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCIKIT-LEARN BOOSTING CLASSES' OPTIONS THE LEARNER HAS NO SLOT FOR (lane w707): `ccp_alpha`,
`min_impurity_decrease` and `min_weight_fraction_leaf` over a bootstrapped tree's own weight, one tree per class per stage, and `warm_start`'s kept
model, and `min_samples_split` over a bootstrapped tree's drawn rows. They travel as the fit request's optional TENTH option string (gbdt/fit_request.mojo `GbdtFitArgs.strs`; the
nine before it are sent in full, the ninth empty for a fit without split constraints), written once by
gbdt/gbdt_member.mojo `_fit_body` and read once by each image's fit (gbdt/mojolearn_gbdt_run.mojo,
gbdt/mojolearn_gbdt_host_run.mojo): sixteen decimal words with one space between them,

    [ccp_alpha's float64 bits, bag gain, class trees (0 no, 1 at (K - 1) / K of the Newton step, 2 at the whole step),
     kept text address, kept text bytes, kept stages, kept held-out losses' address, their count,
     the leaf fraction's float64 bits, drawn rows (0 no, 1 min_data_in_leaf counts them),
     the held-out rows' float32 weights' address (0 none), their sum's float64 bits,
     the Huber level's float64 bits (0: none; lane w1049),
     bag leaves (0 no, 1 a scikit-learn class's fit with subsample < 1; lane w1067),
     the training rows' own starting scores' address and the held-out rows' (0: none; lane w1072)]

and, only for a fit whose early stopping reads a scorer (lane w1068), behind them

    [the scorer's code + 1, the class count (0 a regressor), held-out rows (0: the training rows decide), the
     exponential link (0 or 1), the addresses of the training targets, the training weights (0 none) and the held-out
     targets, the count of the label words, the scorer's options' float64 bits (gbdt/gbdt_sk_words.mojo
     GBDT_SK_SCORER_WORDS of them, lane w1089b), each label word's float64 bits]

The addresses are the caller's, of the same process, alive through the synchronous fit (as the request's other
addresses are). A fit that sets none of them sends no tenth string and pays one length test. GPU-free."""
from std.memory import bitcast
from gbdt.gbdt_sk_words import GBDT_SK_SCORER_WORDS

#: a `min_split_gain` no gain exceeds: a tree under it is its root (a finite float32, as the learner's checks ask)
comptime GBDT_NO_SPLIT_GAIN = 3.0e38


struct GbdtStageOptions(Copyable, Movable):
    #: scikit-learn's ccp_alpha in the learner's gradient units; 0.0 prunes nothing
    var ccp_alpha: Float64
    #: min_split_gain is a bound PER UNIT OF WEIGHT: each tree's bound is it times the summed weights of that tree's
    #: own (bootstrapped) rows, scikit-learn's N of `improvement` under subsample < 1
    var bag_gain: Bool
    #: (audit w707a) above 0: min_weight_fraction_leaf under subsample < 1, a child's least weight as a fraction of the
    #: tree's own drawn weight (scikit-learn's `min_weight_fraction_leaf * np.sum(sample_weight)` over the masked
    #: weights), beside min_child_hessian
    var leaf_fraction: Float64
    #: (lane w707b) min_data_in_leaf counts a node's rows of the tree's own draw (nonzero weight), the root's too:
    #: min_samples_split above 2 under subsample < 1 or with a sample weight of 0, scikit-learn's n_node_samples over its
    #: positively weighted samples
    var drawn_rows: Bool
    #: a MultiClass fit grows one tree per class per stage, each on its class's gradient, as scikit-learn does
    var class_trees: Bool
    #: (audit w707a) with `class_trees`: a class tree's leaf is learning_rate times its whole Newton step, as
    #: scikit-learn's HistGradientBoosting (its GradientBoosting multiplies by (K - 1) / K too: `stage_class_rate`)
    var whole_step: Bool
    #: warm_start: the kept model's text, its bytes, its stages, and the held-out loss of each kept stage (0 values:
    #: the stopping rule starts afresh)
    var kept_text: Int
    var kept_bytes: Int
    var kept_stages: Int
    var kept_test: Int
    var kept_tests: Int
    #: the weights of the rows a weighted fit sets aside to decide when to stop, one float32 a held-out row, and their
    #: sum in row order: the held-out loss is then their weighted average, as scikit-learn's. 0: unit weight
    var eval_weights: Int
    var eval_weight_sum: Float64
    #: (lane w1049) above 0: GradientBoostingRegressor(loss='huber') at this level (its `alpha`), over a fit whose
    #: learner loss is the absolute error (its start, the median, and its leaf medians are the Huber loss's own first
    #: halves): each stage's threshold is this quantile of the absolute residuals over every row, taken on the stage's
    #: scores; the tree is grown on the residuals clipped at it; a leaf's value is the median of its residuals plus the
    #: weighted mean of their differences from it clipped at the threshold (sklearn/ensemble/_gb.py `set_huber_delta`,
    #: _loss/loss.py HuberLoss `fit_intercept_only`)
    var huber_level: Float64
    #: (lane w1072) GradientBoosting*(init=<an estimator>): each training row's own starting score, float32 planes of the
    #: rows, one plane an output column (the model's own starting point is then 0), and the held-out rows'; each a host
    #: address or, on a device image, a hand-off slot's negative word (core/fold_x_word.mojo), alive through the fit.
    #: 0: the rows start at the model's one starting point
    var start: Int
    var start_held: Int
    #: (lane w1067) a scikit-learn GradientBoosting fit with subsample < 1: each tree's leaves are estimated from the
    #: rows of its own sample and given to every row, as scikit-learn's `_update_terminal_regions` masks them
    #: (sklearn/ensemble/_gb.py); the learner's ordinary loop estimates a leaf from all its rows (CatBoost's rule,
    #: GradientBoosting's). The stage driver does so for every fit with a draw; this word is what sends such a fit to
    #: it when no other option does. (audit w1067a) Its loss curve is over the drawn rows too, already divided by their
    #: weights (gbdt/methods/stage_tree_body.mojo `stage_bag_losses`)
    var bag_leaves: Bool
    #: (lane w1068) HistGradientBoosting's `scoring` given as a scorer's name in a fit that stops early
    #: (gbdt/stage_scorer.mojo): the scorers' code + 1 (core/msel_scorer_words.mojo; 0: the loss decides), the fit's
    #: class count (0: a regressor), whether held-out rows decide (else the training rows do), whether predict answers
    #: the exponential of the raw score, the caller's targets and weights the scorer reads (int32 class codes or float32
    #: targets of the training and the held-out rows, float32 training weights; addresses alive through the fit; the
    #: held-out weights are `eval_weights`), and the label words of a classifier (core/member_label_one.mojo)
    var score_code: Int
    var score_classes: Int
    var score_held: Bool
    var score_exponential: Bool
    var score_y: Int
    var score_weights: Int
    var score_held_y: Int
    var score_told: List[Float64]
    #: (lane w1089b) a make_scorer's options (gbdt/gbdt_sk_words.mojo GBDT_SK_W_SCORER_OPTS, in its order)
    var score_opts: List[Float64]

    def __init__(out self):
        self.ccp_alpha = 0.0
        self.bag_gain = False
        self.leaf_fraction = 0.0
        self.drawn_rows = False
        self.class_trees = False
        self.whole_step = False
        self.kept_text = 0
        self.kept_bytes = 0
        self.kept_stages = 0
        self.kept_test = 0
        self.kept_tests = 0
        self.eval_weights = 0
        self.eval_weight_sum = 0.0
        self.huber_level = 0.0
        self.start = 0
        self.start_held = 0
        self.bag_leaves = False
        self.score_code = 0
        self.score_classes = 0
        self.score_held = False
        self.score_exponential = False
        self.score_y = 0
        self.score_weights = 0
        self.score_held_y = 0
        self.score_told = List[Float64]()
        self.score_opts = List[Float64]()

    def staged(self) -> Bool:
        """Whether the fit runs the stage driver (gbdt/methods/stage_boosting.mojo, gbdt/host/gbdt_oracle_stages.mojo)
        in place of the learner's ordinary loop."""
        return (self.ccp_alpha > 0.0 or self.bag_weight() or self.class_trees or self.huber_level > 0.0
            or self.bag_leaves or self.scored() or self.start != 0)

    def scored(self) -> Bool:
        """Whether a scorer, not the loss, decides when the fit stops."""
        return self.score_code != 0

    def bag_weight(self) -> Bool:
        """Whether a bound of the search reads each tree's own draw: its weight, or its rows."""
        return self.bag_gain or self.leaf_fraction > 0.0 or self.drawn_rows

    def warm(self) -> Bool:
        """Whether the fit continues a kept model."""
        return self.kept_stages > 0

    def eval_weighted(self) -> Bool:
        """Whether the held-out rows carry weights."""
        return self.eval_weights != 0

    def active(self) -> Bool:
        return self.staged() or self.warm() or self.eval_weighted()

    def eval_row_weights(self, rows: Int) -> List[Float32]:
        """The held-out rows' weights, copied once per fit that has them."""
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.eval_weights)
        var weights = List[Float32](capacity=rows)
        for i in range(rows):  # native data loop (the held-out rows, once per fit)
            weights.append(src[unsafe_offset=i])
        return weights^

    def kept_test_losses(self) raises -> List[Float64]:
        """The kept stages' held-out losses, copied once per warm fit."""
        var losses = List[Float64](capacity=self.kept_tests)
        if self.kept_tests > 0:
            var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.kept_test)
            for i in range(self.kept_tests):  # small-loop(the kept stages, once per warm fit)
                losses.append(src[unsafe_offset=i])
        return losses^


def stage_options_admission(
    options: GbdtStageOptions, symmetric: Bool, multiclass: Bool, class_weights: Int, categorical: Bool,
    constrained: Bool, other_learner: Bool, best_model: Bool,
) raises:
    """What a fit with stage options is refused, in the same words on every column (gbdt/train.mojo,
    gbdt/mojolearn_gbdt_host_run.mojo), before any row is read: no arm takes the options and drops them.
    `other_learner`: Ordered boosting, the pointwise searcher or random_strength; `best_model`: use_best_model could cut
    trees off."""
    if categorical or other_learner or best_model:
        raise Error("ccp_alpha, min_impurity_decrease, min_weight_fraction_leaf and min_samples_split with subsample, one tree per class and "
            + "warm_start run in Plain boosting over numeric columns, without random_strength and use_best_model")
    if constrained and (options.ccp_alpha > 0.0 or options.bag_weight()):
        raise Error("ccp_alpha, and min_impurity_decrease, min_weight_fraction_leaf and min_samples_split with subsample, run without split "
            + "constraints")
    if options.staged() and symmetric:
        raise Error("ccp_alpha, min_impurity_decrease, min_weight_fraction_leaf, min_samples_split and one tree per class require "
            + "grow_policy Depthwise or Lossguide")
    if options.staged() and options.class_trees != multiclass:
        raise Error("one tree per class per stage is the MultiClass loss's")
    if options.class_trees and class_weights != 0:
        raise Error("class_weights do not apply to one tree per class per stage; pass sample weights")


#: the count of the module note's words: `stage_options_text` writes them and `stage_options_of_text` reads them, and
#: nothing else holds the count. A new word goes at the end of both and one here
comptime GBDT_STAGE_WORDS = 16
#: the scorer's words behind them, before its label words (the module note)
comptime GBDT_STAGE_SCORE_WORDS = 8 + GBDT_SK_SCORER_WORDS


def stage_options_text(options: GbdtStageOptions) -> String:
    """The tenth option string (the module note's words, `GBDT_STAGE_WORDS` of them)."""
    var trees = 0
    if options.class_trees:
        trees = 2 if options.whole_step else 1
    var score = String("")
    if options.scored():
        score = (" " + String(options.score_code) + " " + String(options.score_classes) + " "
            + String(1 if options.score_held else 0) + " " + String(1 if options.score_exponential else 0) + " "
            + String(options.score_y) + " " + String(options.score_weights) + " " + String(options.score_held_y) + " "
            + String(len(options.score_told)))
        for i in range(GBDT_SK_SCORER_WORDS):  # small-loop(the scorer's options, once per such fit)
            score += " " + String(Int(bitcast[DType.int64](options.score_opts[i])))
        for i in range(len(options.score_told)):  # small-loop(the label words, once per such fit)
            score += " " + String(Int(bitcast[DType.int64](options.score_told[i])))
    return (String(Int(bitcast[DType.uint64](options.ccp_alpha))) + " " + String(1 if options.bag_gain else 0) + " "
        + String(trees) + " " + String(options.kept_text) + " " + String(options.kept_bytes)
        + " " + String(options.kept_stages) + " " + String(options.kept_test) + " " + String(options.kept_tests)
        + " " + String(Int(bitcast[DType.uint64](options.leaf_fraction))) + " "
        + String(1 if options.drawn_rows else 0) + " " + String(options.eval_weights) + " "
        + String(Int(bitcast[DType.uint64](options.eval_weight_sum))) + " "
        + String(Int(bitcast[DType.uint64](options.huber_level))) + " "
        + String(1 if options.bag_leaves else 0) + " " + String(options.start) + " " + String(options.start_held)
        + score)


def stage_options_of_text(text: String) raises -> GbdtStageOptions:
    """`stage_options_text` read back; anything but its `GBDT_STAGE_WORDS` words in range is refused."""
    var words = List[Int](capacity=GBDT_STAGE_WORDS)
    for part in text.split(" "):  # small-loop(the option words, once per fit)
        words.append(Int(String(part)))
    var o = GbdtStageOptions()
    if len(words) >= GBDT_STAGE_WORDS + GBDT_STAGE_SCORE_WORDS:
        # a scorer's words behind the fixed ones (the module note)
        var at = GBDT_STAGE_WORDS
        var told = words[at + 7]
        if told < 0 or len(words) != at + GBDT_STAGE_SCORE_WORDS + told:
            raise Error("gbdt_fit: the stage options' scorer names " + String(told) + " label words in "
                + String(len(words)) + " words")
        o.score_code = words[at]
        o.score_classes = words[at + 1]
        o.score_held = words[at + 2] != 0
        o.score_exponential = words[at + 3] != 0
        o.score_y = words[at + 4]
        o.score_weights = words[at + 5]
        o.score_held_y = words[at + 6]
        for i in range(GBDT_SK_SCORER_WORDS):  # small-loop(the scorer's options, once per such fit)
            o.score_opts.append(bitcast[DType.float64](Int64(words[at + 8 + i])))
        for i in range(told):  # small-loop(the label words, once per such fit)
            o.score_told.append(bitcast[DType.float64](Int64(words[at + GBDT_STAGE_SCORE_WORDS + i])))
        if o.score_code < 1 or o.score_classes < 0 or o.score_y == 0 or (o.score_held and o.score_held_y == 0):
            raise Error("gbdt_fit: the stage options' scorer names no targets")
    elif len(words) != GBDT_STAGE_WORDS:
        raise Error("gbdt_fit: the stage options hold " + String(GBDT_STAGE_WORDS) + " words, got " + String(len(words)))
    o.ccp_alpha = bitcast[DType.float64](UInt64(words[0]))
    o.bag_gain = words[1] != 0
    o.class_trees = words[2] != 0
    o.whole_step = words[2] == 2
    o.kept_text = words[3]
    o.kept_bytes = words[4]
    o.kept_stages = words[5]
    o.kept_test = words[6]
    o.kept_tests = words[7]
    o.leaf_fraction = bitcast[DType.float64](UInt64(words[8]))
    o.drawn_rows = words[9] != 0
    o.eval_weights = words[10]
    o.eval_weight_sum = bitcast[DType.float64](UInt64(words[11]))
    o.huber_level = bitcast[DType.float64](UInt64(words[12]))
    o.bag_leaves = words[13] != 0
    o.start = words[14]
    o.start_held = words[15]
    if not (o.huber_level >= 0.0 and o.huber_level < 1.0):
        raise Error("gbdt_fit: the stage options' Huber level must be 0 (none) or in (0, 1)")
    if o.huber_level > 0.0 and o.class_trees:
        raise Error("gbdt_fit: the Huber loss is a regression loss; one tree per class does not take it")
    if o.eval_weights != 0 and not (o.eval_weight_sum > 0.0):
        raise Error("gbdt_fit: the stage options' held-out weights must have a positive sum")
    if not (o.ccp_alpha >= 0.0):
        raise Error("gbdt_fit: the stage options' ccp_alpha must be nonnegative")
    if not (o.leaf_fraction >= 0.0 and o.leaf_fraction <= 0.5):
        raise Error("gbdt_fit: the stage options' min_weight_fraction_leaf must be in [0, 0.5]")
    if o.kept_stages < 0 or o.kept_bytes < 0 or o.kept_tests < 0 or (
            o.kept_stages > 0 and (o.kept_text == 0 or o.kept_bytes == 0)) or (o.kept_tests > 0 and o.kept_test == 0):
        raise Error("gbdt_fit: the stage options name no kept model")
    return o^
