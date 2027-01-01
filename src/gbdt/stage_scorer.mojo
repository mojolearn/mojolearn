# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`scoring` OF HistGradientBoosting's EARLY STOPPING GIVEN AS A SCORER'S NAME (lane w1068; scikit-learn 1.9.1
sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py `fit`, `_check_early_stopping_scorer`,
`_get_small_trainset`, `_should_stop`): what the device and the host stage drivers (gbdt/methods/stage_boosting.mojo,
gbdt/host/gbdt_oracle_stages.mojo) share of it. GPU-free.

THE RULE. The scorer runs before the first tree and after every iteration: over the training rows (`train_score_`) and
over the held-out rows (`validation_score_`), each side with its own sample weights. The fit stops when none of the
last n_iter_no_change scores of the held-out rows (of the training rows with validation_fraction=None) is above the
score n_iter_no_change + 1 back plus tol: the drivers' one detector, handed the score's negative
(gbdt/overfitting_detector/overfitting_detector.mojo OD_SK_HGB, whose score is the negative of what it is handed).

THE TRAINING ROWS SCORED are all of them up to STAGE_SCORE_ROWS (the reference's 10,000); of more, a sample of that
many without replacement, stratified by class for a classifier (`_approximate_mode`'s share of each class). The
reference draws it from its random_state's NumPy generator; here it is the hold-out split's own draw of the fit's seed
(model_selection/holdout_split.mojo, `sample`), an integer function of the rows, the classes and the seed: the same rows on every
column and every run.

THE SCORE is the scorers' one body (core/seam_scorer.mojo `seam_msel_scorer_value`, through x_linear/ridge_scoring.mojo
`XlRidgeScorer` and `XlScoredSide`: what RidgeCV's and LogisticRegressionCV's `scoring` run) over the response its
metric reads: the predicted classes or values, the class probabilities (of two classes the second's) or the decision
values, made from the raw scores the iteration already has by the links predict, predict_proba and decision_function
take. On a GPU column the response is made on the device and stays there, in a slot the metric's program reads.

COST. Once per fit: the scorer resolved, the targets and weights of the two sides put where the metric reads them, their
responses' and work words made, the weights tested, and of more than STAGE_SCORE_ROWS training rows the sample (one
serial draw). Once per iteration and side: a link and one metric run, never inside a tree; the fit's own loss is not
computed beside it. A fit without a scorer reaches none of it: the drivers hold it in an instantiation of
their own."""
from core.entry_table import EntryRef, entry_ref_word
from core.device_route import DEVICE_CPU, DEVICE_GPU, VENDOR_CPU, DeviceRoute
from model_selection.holdout_split import holdout_mask
from model_selection.holdout_there import holdout_mask_there
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_rows
from core.io.io_core import member_word_view
from core.member_predict_dst import MemberLeft, member_left_keep
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_I32
from core.member_convert import member_convert
from core.member_notices import MEMBER_NOTICE_WORDS
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.metric_codes import CLUSTER_OPERATION_COUNT
from core.msel_scorer_words import MselScorerOptions, msel_scorer_row
from core.xmetrics_descriptor_schema import MP_OPERATION_COUNT
from gbdt.options.stage_options import GbdtStageOptions
from metrics.metrics_entry_table import MR_OP_COUNT
from x_linear.ridge_scoring import XlRidgeScorer, XlScoredSide
from x_prep.seam_prep import (
    seam_metrics_cluster_device, seam_metrics_cluster_host, seam_metrics_program_device, seam_metrics_program_host,
    seam_metrics_r2_device, seam_metrics_r2_host,
)

#: an alpha's or a power's place among a refusal's printed words: past every one, so none is printed
#: (model_selection/msel_scorer_spec.mojo MSEL_SCORER_PARAM_UNSHOWN)
comptime _PARAM_UNSHOWN = 1 << 30

#: the most training rows a scorer reads each iteration (the reference's `subsample_size`)
comptime STAGE_SCORE_ROWS = 10000

#: what a side's response holds
comptime STAGE_RESPONSE_VALUE = 0  # a regressor's prediction
comptime STAGE_RESPONSE_CODES = 1  # int32 class codes
comptime STAGE_RESPONSE_PROBA = 2  # class probabilities, or the second of two
comptime STAGE_RESPONSE_DECISION = 3  # decision values


def stage_scorer_route[host: Bool]() raises -> DeviceRoute:
    """This column's metric entries as an estimator's route carries them (glm/member_route_rows_fam2a.mojo
    `xlinear_route_row`): `third` the metric programs, `second` the clustering metrics, `fifth` the R^2 entry. Once
    per fit with a scorer; in a split build three seam questions."""
    comptime m = MEMBER_ROUTE_MODE
    comptime if host:
        var route = DeviceRoute(DEVICE_CPU)
        route.mode = m
        route.vendor = VENDOR_CPU
        route.third = EntryRef(seam_metrics_program_host(), entry_ref_word(m, VENDOR_CPU, MP_OPERATION_COUNT))
        route.second = EntryRef(seam_metrics_cluster_host(), entry_ref_word(m, VENDOR_CPU, CLUSTER_OPERATION_COUNT))
        route.fifth = EntryRef(seam_metrics_r2_host(), entry_ref_word(m, VENDOR_CPU, MR_OP_COUNT))
        route.has_third = True
        route.has_second = True
        route.has_fifth = True
        return route
    else:
        comptime v = MEMBER_ROUTE_VENDOR
        var route = DeviceRoute(DEVICE_GPU)
        route.mode = m
        route.vendor = v
        route.third = EntryRef(seam_metrics_program_device(), entry_ref_word(m, v, MP_OPERATION_COUNT))
        route.second = EntryRef(seam_metrics_cluster_device(), entry_ref_word(m, v, CLUSTER_OPERATION_COUNT))
        route.fifth = EntryRef(seam_metrics_r2_device(), entry_ref_word(m, v, MR_OP_COUNT))
        route.has_third = True
        route.has_second = True
        route.has_fifth = True
        return route


def stage_scorer_options(words: List[Float64]) -> MselScorerOptions:
    """(lane w1089b) The scorer's options from their words (gbdt/gbdt_sk_words.mojo GBDT_SK_W_SCORER_OPTS, in its
    order). Once per fit with a scorer."""
    var opts = MselScorerOptions()
    opts.flip = words[0] != 0.0
    opts.k = Int(words[1])
    opts.beta = words[2]
    opts.zd = Int(words[3])
    opts.mo = Int(words[4])
    opts.ff = Int(words[5])
    if words[6] != 0.0:
        opts.param = words[7]
        opts.param_word = _PARAM_UNSHOWN
    opts.flag = Int(words[8])
    opts.wmode = Int(words[9])
    return opts


def _row_words(address: Int, rows: Int, picked: List[UInt32]) raises -> List[UInt32]:
    """The four-byte words of the rows `picked` out of the `rows` words at `address`, in their order; the rows split
    over the host's workers. Once per fit and side of a scorer over a sample."""
    var every = List[UInt32](length=rows, fill=UInt32(0))
    member_convert(address, MEMBER_I32, 1, Int(every.unsafe_ptr()), MEMBER_I32, rows, 1, False)
    var count = len(picked)
    var words = List[UInt32](length=count, fill=UInt32(0))
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var ep = Pointer(to=every)
    var pp = Pointer(to=picked)
    var wp = Pointer(to=words)

    def take(unit: Int) {imm chunk, imm count, imm ep, imm pp, imm wp}:
        for i in range(unit * chunk, min(count, (unit + 1) * chunk)):  # native data loop (one task's rows)
            wp[][i] = ep[][Int(pp[][i])]

    host_parallelize(take, tasks)
    return words^


def _rows_there(route: DeviceRoute, word: Int, rows: Int, picked: List[UInt32], mut there: List[MemberLeft]) raises -> Int:
    """`_row_words` of the slot a negative `word` names (lane w1179): the rows gathered on the device into a slot of `there`;
    its word."""
    var numbers = List[Int64](capacity=len(picked))
    for i in range(len(picked)):  # small-loop(the sampled rows' numbers: STAGE_SCORE_ROWS, once per fit)
        numbers.append(Int64(picked[i]))
    return member_left_keep(there, member_handoff_rows(member_handoff_adopt(route, member_word_view(word, rows, 1)), numbers))


struct StageScorer(Movable):
    """One fit's scorer and its two sides (the module note). `picked`: the training rows it reads, ascending; empty:
    every one. The sides' slots are freed when this value ends, returned or raised."""
    var scorer: XlRidgeScorer
    var train: XlScoredSide
    var held: XlScoredSide
    var has_held: Bool
    var classes: Int
    var kind: Int  # STAGE_RESPONSE_*
    var exponential: Bool
    var picked: List[UInt32]
    var truth: List[UInt32]  # the sampled training rows' targets and weights, read by `train` through their addresses
    var weights: List[UInt32]
    var there: List[MemberLeft]  # (lane w1179) the same rows of targets or weights that lie in slots, gathered there
    var sign: Float32  # what the raw scores are multiplied by (`XlRidgeScorer.sign`; 1 but for a decision scorer)
    #: the CPU column's rows' scores side by side, where a link of three classes or more reads them (empty: no such link)
    var gathered: List[Float32]
    var notices: List[Float64]

    def __init__(out self, options: GbdtStageOptions, route: DeviceRoute, n_rows: Int, n_held: Int,
                 seed: UInt64) raises:
        var classes = options.score_classes
        var name = String("HistGradientBoostingRegressor") if classes == 0 else String("HistGradientBoostingClassifier")
        var scorer = XlRidgeScorer(options.score_code - 1, route, classes, options.score_told, name)
        # (lane w1089b) a make_scorer's sign and keywords over that row, once per fit; a name's words are the row's own
        var row = msel_scorer_row(options.score_code - 1, stage_scorer_options(options.score_opts), 0)
        row.kernel = scorer.row.kernel
        row.kernel_ok = scorer.row.kernel_ok
        scorer.row = row
        if classes > 0 and options.score_told[0] == options.score_told[0]:
            scorer.label_marks(Int(options.score_told[0]))
        if (options.score_weights != 0 or (options.score_held and options.eval_weights != 0)) and not scorer.weighs():
            raise Error("TypeError: " + name + ": scoring='" + String(scorer.row.name) + "' takes no sample_weight, "
                + "which early stopping hands the scorer of a weighted fit; fit without sample weights or use "
                + "scoring='loss'")
        var kind = STAGE_RESPONSE_VALUE
        if scorer.probabilities():
            kind = STAGE_RESPONSE_PROBA
        elif scorer.decision():
            kind = STAGE_RESPONSE_DECISION
        elif classes > 0:
            kind = STAGE_RESPONSE_CODES
        var cols = 1
        if classes > 2 and kind != STAGE_RESPONSE_CODES:
            cols = classes
        var picked = List[UInt32]()
        var truth = List[UInt32]()
        var weights = List[UInt32]()
        var there = List[MemberLeft]()
        var truth_at = options.score_y
        var weights_at = options.score_weights
        var scored = n_rows
        if n_rows > STAGE_SCORE_ROWS:
            var mask: List[UInt8]
            if classes > 0 and options.score_y < 0:  # (lane w1179: class codes in a slot, the same rows)
                mask = holdout_mask_there(route, options.score_y, n_rows, STAGE_SCORE_ROWS, classes, seed, sample=True)
            else:
                mask = holdout_mask(n_rows, STAGE_SCORE_ROWS, options.score_y if classes > 0 else 0, max(classes, 1),
                                    seed, sample=True)
            picked = List[UInt32](capacity=STAGE_SCORE_ROWS)
            for i in range(n_rows):  # native data loop (the sampled rows' numbers in order: a running count, once per fit)
                if mask[i] != 0:
                    picked.append(UInt32(i))
            scored = len(picked)
            if options.score_y < 0:
                truth_at = _rows_there(route, options.score_y, n_rows, picked, there)
            else:
                truth = _row_words(options.score_y, n_rows, picked)
                truth_at = Int(truth.unsafe_ptr())
            if options.score_weights < 0:
                weights_at = _rows_there(route, options.score_weights, n_rows, picked, there)
            elif options.score_weights != 0:
                weights = _row_words(options.score_weights, n_rows, picked)
                weights_at = Int(weights.unsafe_ptr())
        self.sign = scorer.sign() if kind == STAGE_RESPONSE_DECISION else Float32(1.0)
        self.gathered = List[Float32]()
        self.scorer = scorer^
        self.train = XlScoredSide(route, truth_at, 1, classes == 0, weights_at, scored, cols)
        self.held = XlScoredSide(route, options.score_held_y, 1, classes == 0, options.eval_weights,
                                 n_held if options.score_held else 0, cols)
        self.has_held = options.score_held
        self.classes = classes
        self.kind = kind
        self.exponential = options.score_exponential
        self.picked = picked^
        self.truth = truth^
        self.weights = weights^
        self.there = there^
        self.notices = List[Float64]()

    def __deinit__(deinit self):
        _ = self.train.close()  # (its words name a slot the store would not free; the fit's own answer stands)
        _ = self.held.close()
        _ = len(self.there)  # (the slots `train` read stand up to here)

    def open(mut self) raises:
        """Put the two sides where the metric reads them. Once per fit, after the construction, so that whatever raises
        later frees what was made here."""
        self.train.open()
        if self.has_held:
            self.held.open()
        if not self.train.device and self.classes > 2 and (
                self.kind == STAGE_RESPONSE_CODES or self.kind == STAGE_RESPONSE_PROBA):
            self.gathered = List[Float32](
                length=max(self.train.rows, self.held.rows, 1) * self.classes, fill=Float32(0.0))

    def rows(self, held: Bool) -> Int:
        """The rows of a side."""
        return self.held.rows if held else self.train.rows

    def value(mut self, held: Bool) raises -> Float64:
        """The scorer's value over a side whose response is written; higher is better, as scikit-learn signs it. The
        side's weights are tested by its first score alone (`XlScoredSide.weights_read`): no later one moves them."""
        var value: Float64
        if held:
            value = self.scorer.score(self.held, self.notices)
            self.held.weights_read = True
        else:
            value = self.scorer.score(self.train, self.notices)
            self.train.weights_read = True
        return value

    def fit_notices(self) -> List[Float64]:
        """What the metric warned of at any score (core/member_notices.mojo triples), each once, in the order first
        met: every iteration's score repeats the start's warnings. Once per fit, after its loop."""
        var once = List[Float64]()
        for at in range(0, len(self.notices), MEMBER_NOTICE_WORDS):  # small-loop(a warning a score, once per fit)
            var met = False
            for seen in range(0, len(once), MEMBER_NOTICE_WORDS):  # small-loop(the different warnings: a few)
                var same = True
                for k in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                    same = same and once[seen + k] == self.notices[at + k]
                met = met or same
            if not met:
                for k in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                    once.append(self.notices[at + k])
        return once^
