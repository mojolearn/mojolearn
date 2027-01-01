# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEARCH SCORERS' TABLE (lane seams, 2026-12-10): the scorer codes and words, `MselScorer` and
`MselScorerOptions`, the table and its lookups (`msel_scorer_row`, `msel_scorer_code`, `msel_scorer_metric_code`),
the scorer word group's one writer and one reader, the row predicates and a target block's `type_of_target` (audit
seams: accuracy's program run went back to the value, metrics/msel_scorer_run.mojo). Moved UNCHANGED out of model_selection/msel_scorer_run.mojo (layer-ens-audit.md 'Owed': the six
rule-b edges model_selection/msel_scorer_run.mojo -> metrics/*), whose other half, the scorer's VALUE over the metric
runs (`msel_scorer_value`), is metrics/msel_scorer_run.mojo, reached by the model-selection code through
core/seam_scorer.mojo. Shared by both groups (the search admission and RUN, the scorer function, the META member on
one side; the value on the other), so it is the floor's: it imports only core (the metric codes it names are
core/metric_codes.mojo's). The module note of metrics/msel_scorer_run.mojo is this table's too.

Everything here is resolved ONCE per RUN, admission or scorer call (the table rows, the options, the group words);
nothing is called per row or per element but `type_of_target`'s one scan of a refusal's block. No state.
"""
from core.entry_table import EntryRef, entry_ref_unresolved
from core.nan_canon import nan_f64 as _nan64  # a score that is NaN: the one word, never a processor's 0 / 0
from core.abi.abi_core import MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM
from core.member_dtypes import MEMBER_F64
from core.metric_codes import (
    reg_metric_takes_multioutput, reg_metric_takes_variance, REG_R2, REG_MSE, REG_MAE, REG_RMSE, REG_MSLE, REG_RMSLE,
    REG_MAPE, REG_MEDAE, REG_EXPLAINED_VARIANCE, REG_MAX_ERROR, REG_POISSON, REG_GAMMA, REG_D2_ABSOLUTE, REG_PINBALL,
    REG_TWEEDIE, REG_D2_TWEEDIE, REG_D2_PINBALL, REG_MO_UNIFORM,
    LBL_JACCARD, LBL_BALANCED, LBL_PRECISION, LBL_RECALL, LBL_F1, LBL_MCC, LBL_MICRO, LBL_MACRO, LBL_WEIGHTED,
    CNT_LOSS, CNT_COUNT, CNT_CORRECT,
    ROC_BINARY, ROC_OVR, ROC_OVR_WEIGHTED, ROC_OVO, ROC_OVO_WEIGHTED, ROC_OVR_MICRO, ROC_OVR_NONE,
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY, CLUSTER_OP_COMPLETENESS,
    CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS,
)

#: The scorer codes (`MselSearchPlan.scoring` / `.scorers`): 0 the member's
#: own score (scoring=None), 1 'accuracy', then `_TABLE` order from 2.
comptime SCORER_MEMBER = 0
comptime SCORER_ACCURACY = 1

#: The families of `_TABLE`.
comptime _F_ACCURACY = 0
comptime _F_REG = 1
comptime _F_LABEL = 2
comptime _F_LOG_LOSS = 3
comptime _F_ROC = 4
comptime _F_BINARY = 5
comptime _F_AP = 6
comptime _F_BRIER = 7
comptime _F_TOP_K = 8
comptime _F_CLUSTER = 9
#: lane mf-fitadm7: the COUNT tail's metrics (zero_one_loss, hamming_loss),
#: their metric word CNT_LOSS / CNT_COUNT or `_CNT_HAMMING`.
comptime _F_COUNT = 10
comptime _CNT_HAMMING = 2
#: lane mf-score8: accuracy_score normalize=False on the COUNT tail (its
#: metric word: core/mcls_classify_run.mojo CNT_CORRECT) and the
#: cohen_kappa_score family.
comptime _CNT_CORRECT = CNT_CORRECT
comptime _F_KAPPA = 11
#: lane mf-score8 round b: hinge_loss (decision values), the D^2 probability
#: scores (metric 1 d2_log_loss_score, 0 d2_brier_score: the full
#: predict_proba) and the likelihood-ratio scorers (metric 0 LR+, 1 LR-).
comptime _F_HINGE = 12
comptime _F_D2P = 13
comptime _F_CLR = 14
#: lane w1033: the label-ranking metrics of multilabel targets, over a column of scores a label (their metric word RANKS_*)
comptime _F_RANKS = 15
comptime RANKS_COVERAGE = 0
comptime RANKS_PRECISION = 1
comptime RANKS_LOSS = 2
#: lane w1073: ndcg_score and dcg_score, whose targets may be any numbers (`param`: their k, when one is given)
comptime RANKS_NDCG = 3
comptime RANKS_DCG = 4
#: `_F_CLUSTER` metrics.
comptime _CL_NMI = 0
comptime _CL_AMI = 1
#: lane mf-cluster5: the label-pair metrics of core/metrics_cluster_table.mojo,
#: their word = the table's operation + _CL_PAIR.
comptime _CL_PAIR = 2
#: THE SCORER WORD GROUP (lane mf-tail5b; module note): per scorer
#: [code, positive word, flip (1.0), pos_label given (1.0; lane mf-score6:
#: 2.0 for a FLOAT pos_label), the given label's index among the label words
#: (-1), k (0: the row's), beta (-1: the row's), zero_division (-1 'warn',
#: else the cls_epi code 0 / 1 / 2 for nan), the number of `labels` codes,
#: (lane mf-score6) average=None's scorer-words index (-1: the row's
#: average), average='samples' (1.0), the number of sample_weight words (0:
#: none; -1: the metric takes no sample_weight), the sample_weight refusal
#: word (SCORER_WEIGHTS_OK, SCORER_WEIGHTS_EMPTY, else the label word index
#: of the door's refusal words)], then the `labels` codes (a code >= the
#: fit's classes is a label no row holds), then the sample_weight words (each
#: float32's bits as an int32). Replaces the code bits SCORER_FLIP,
#: SCORER_POS_GIVEN and SCORER_K_UNIT of lanes mf-cluster5 / mf-msel5c.
#: Lane mf-score8 appends 8 words: the multioutput rule (REG_MO_*), force_finite
#: (-1 the row's, 0, 1), the metric's alpha / power / replace_undefined_by
#: (`param`), the label word printing it when given (-1: not given), the
#: refusal word (-1: none; else the label word raised per side), the
#: normalize / adjusted flag (-1 the row's, 0, 1), cohen_kappa_score's
#: weights word, the number of fit labels whose value words follow (0: none;
#: a regression scorer on a classifier). Those value words come after the
#: sample_weight words: two per label (the float32 bits as an int32, the
#: kind word SCORER_LABEL_*). Lane mf-r9c: then the scorer's own response
#: (0 the row's; else MEMBER_OP_PROBA / _DECISION: a regression row over a
#: make_scorer's non-predict response the class has). Lane mf-r9d: then the
#: numeric_mode tier (0 the process default's route, 1 the other tier's,
#: `MselOtherTier`), the tier's refusal word (-1: none; else the label word
#: each side raises: the other tier's image is not built), and the
#: predict_log_proba flag (1: the response is the log of predict_proba).
#: Lane mf-r9d round b: then the wrong-response flag (1: a metric row whose
#: response_method tuple resolved to another response than its metric reads,
#: `resp` that response; `_wrong_response_value`).
comptime SCORER_GROUP_WORDS = 26
#: Lane mf-r9d: the shared refusal of device='cpu' with the fast tier
#: (core/device_route.mojo `device_cpu_fast`, which the native scorer door's
#: prepare raises for a host estimator's fast-mode scorer), per side.
comptime SCORER_CPU_FAST_WORDS = "ValueError: device='cpu' runs in identical mode only; numeric_mode='fast' runs on a GPU whose wheel carries fast kernels"
#: Lane mf-score6: the sample_weight refusal word: none, or an empty weights
#: array (each side refuses its length in the door's words).
comptime SCORER_WEIGHTS_OK = -1
comptime SCORER_WEIGHTS_EMPTY = -2
#: Lane mf-score6: a FLOAT pos_label on the binary label rows and brier. The
#: metric doors read pos_label through `_classification_labels`
#: (bindings/mcls_common_unpack.mojo `mc_label_list`), which refuses a
#: floating label with these words; average_precision's door compares it by
#: value (bindings/metrics_exp_curve_door.mojo `_ap_binary`).
comptime SCORER_FLOAT_POS_WORDS = ("TypeError: pos_label must contain only strings or only integers; floating "
                                   + "labels, missing labels and mixed types are unsupported")
#: Lane mf-score6: the words that start scikit-learn's refusal of a scorer
#: that returns no number (model_selection/_validation.py `_score`: raised
#: after the scorer's try, so a numeric error_score never replaces it).
comptime SCORER_NUMBER_WORDS = "ValueError: scoring must return a number, got "
#: Lane mf-rows8a: the native scorer door's refusal of a metric answer that
#: is no real number (bindings/msel_scorer_native_door.mojo `_scorer_metric`):
#: cohen_kappa_score's replace_undefined_by object when kappa is undefined
#: (the kappa row's flag word 1).
comptime SCORER_REAL_WORDS = "TypeError: scoring must return a real scalar"
#: Lane mf-score8: a fit label's kind word (the label value words of a
#: regression scorer on a classifier): a number (an integer, a bool or a
#: real), a string `float()` converts, a string it does not.
comptime SCORER_LABEL_NUMBER = 1
comptime SCORER_LABEL_TEXT = 2
comptime SCORER_LABEL_UNREAD = 0
#: Lane mf-score8: scikit-learn's refusal of string targets in a metric that
#: checks them with dtype='numeric' (sklearn 1.9 utils/validation.py
#: `check_array`; metrics/_regression.py median_absolute_error and max_error
#: call `_check_reg_targets(..., dtype="numeric")`).
comptime SCORER_NUMERIC_WORDS = ("ValueError: dtype='numeric' is not compatible with arrays of bytes/strings."
                                 + "Convert your data to numeric values explicitly instead.")
#: The top_k scorer's k (`top_k_accuracy_score`'s default; the scorer passes none).
comptime _TOP_K = 2
#: `MselSearchPlan.positives` words a scorer reads (`msel_scorer_positive_kind`).
comptime SCORER_POSITIVE_NONE = 0
comptime SCORER_POSITIVE_LABEL_ONE = 1   # the class code of the label 1 (-1: not a label)
comptime SCORER_POSITIVE_MARKS = 2       # core/metrics_exp_rank_run.mojo `brier_marks_positive`'s marks
#: Lane mf-cluster5: the positive WORD a binary label scorer gets when its
#: pos_label=1 is not one of the labels: integer labels without 1, or labels
#: of another type than pos_label's (module note).
comptime SCORER_POSITIVE_ABSENT = -2
comptime SCORER_POSITIVE_KIND = -3
#: Lane mf-msel5b: labels of string AND integer kinds. The label scorers'
#: metric doors refuse such targets before any pos_label check
#: (bindings/classical_labels_door.mojo, `SCORER_MIXED_WORDS`); the RUN
#: raises the same words per side.
comptime SCORER_POSITIVE_MIXED = -4
comptime SCORER_MIXED_WORDS = ("TypeError: y_true must contain only strings or only integers; floating labels, "
                               + "missing labels and mixed types are unsupported")


struct SideLabels(Copyable, Movable):
    """The distinct numbers of one vector of a scored side (metrics/metric_side_labels.mojo `side_labels` lists them)."""
    var values: List[Float64]  # ascending; of a vector with a number that is not whole, none unless they were asked for
    var count: Int
    var whole: Bool
    var listed: Bool  # (False: not asked yet, `MselScorer.truth_at`)
    var finite: Int  # whether the vector holds only finite numbers: 1 yes, 0 no, -1 not asked yet

    def __init__(out self):
        self.finite = -1
        self.values = List[Float64]()
        self.count = 0
        self.whole = True
        self.listed = False

    def kind(self) -> Int:
        """scikit-learn's type_of_target: 0 'binary', 1 'multiclass', 2 'continuous'."""
        if not self.whole:
            return 2
        return 0 if self.count <= 2 else 1


struct MselScorer(ImplicitlyCopyable, Movable):
    """One served scorer: its name, metric family, metric and averaging
    words, sign and member response, and (lane mf-tail5b) the options a
    make_scorer gave: the F-score's mode and beta^2, zero_division's code
    and whether it silences the warnings, the `labels` selection (int32
    class codes at `sel_at`, held by the plan), a given pos_label and its
    label word's index. Resolved ONCE per RUN (`msel_scorer_row`), never per
    score."""
    var name: StaticString
    var family: Int
    var metric: Int
    var avg: Int
    var sign: Float64
    var op: Int
    var fmode: Int
    var b2: Float64
    var zd: Int
    var quiet: Bool
    var sel_at: Int
    var sel_n: Int
    var pos_given: Bool
    var pos_word: Int
    # lane mf-score6: average=None (`avg_none`, the scorer's words at label
    # word `repr_word`), average='samples', the sample_weight words (float32
    # at `w_at`, `w_n` of them; -1: the metric takes no sample_weight), their
    # refusal word (`w_word`) and a float pos_label (`pos_float`).
    var avg_none: Bool
    var repr_word: Int
    var samples: Bool
    var w_at: Int
    var w_n: Int
    # (audit w1068a) the words at `w_at` were tested by an earlier score of the same side (a boosting fit's every
    # iteration): set per score by such a caller, not a word of the group
    var w_read: Bool
    var w_word: Int
    var pos_float: Bool
    # lane mf-score8: the multioutput rule, force_finite, the metric's alpha
    # / power / replace_undefined_by (`param`, given when `param_given`, its
    # printed words at label word `param_word`), the refusal word, the
    # normalize / adjusted flag, kappa's weights, the fit labels' value
    # words (int32 pairs at `lv_at`, `lv_n` labels).
    var mo: Int
    var ff: Bool
    var param: Float64
    var param_given: Bool
    var param_word: Int
    var refuse_word: Int
    var flag: Int
    var wmode: Int
    var lv_at: Int
    var lv_n: Int
    # lane mf-score8 round b: the side's member answers integer ids (a
    # non-classifier's predict: a clusterer), set by the search RUN per
    # score; not a word of the group
    var ids: Bool
    # the classes of a classifier's fold that lacks some (int32 ensemble
    # codes, ascending, `held_n` of them at `held_at`; 0: it holds every
    # class), set by the search RUN per score like `ids`
    # (metrics/msel_scorer_other.mojo `msel_scorer_side_value` reads them)
    var held_at: Int
    var held_n: Int
    # the address of the side's `SideLabels` (0 none), the numbers its float32
    # targets hold, kept by the search RUN by side and listed at their first use
    var truth_at: Int
    # audit w1069a: the side is scored as the regressor's own `score` scores it (scoring=None), its predictions in a slot;
    # set by the search RUN per score like `ids`
    var own: Bool
    # lane mf-rows8b (rows :3777 / :3779): a multi-output target's side, set by
    # the search RUN per score like `ids`: `outs` its outputs (0: one), and
    # for a multi-output classifier `counts_at` its outputs' class counts
    # (Int words; 0 a regressor), the row's label value words (`lv_at`,
    # `lv_n`) then every output's labels in output order
    var outs: Int
    var counts_at: Int
    # lane mf-r9c: a multi-output classifier's probability row (set by the
    # search RUN per score like `outs`): the folds' held classes per output
    # (`mheld_at`, the address of the RUN's List[List[Int32]], fold-major,
    # one list per output, empty: every class; 0 when no fold lacks one)
    # and the side's fold, which `_multi_classes` reads as the fold
    # estimator's `classes_`
    var mheld_at: Int
    var fold: Int
    # lane mf-r9d: the numeric_mode tier (`MselScorerOptions.tier`), its
    # refusal word, the predict_log_proba response (`log`), and (set by the
    # search RUN per score like `ids`) the side's candidate takes its rows on
    # the host under the fast tier (`cpu_fast`: SCORER_CPU_FAST_WORDS)
    var tier: Int
    var tier_word: Int
    var log: Bool
    var cpu_fast: Bool
    # lane mf-r9d round b: the row reads another response than its metric's
    # (`MselScorerOptions.wrong`)
    var wrong: Bool
    # lane w3f2-cal (set by the search RUN per score like `ids`): THE GIVEN y
    # of a non-classifier search (`MselSearchPlan.given`: its words as the
    # caller gave them, `given_dtype` MEMBER_F64 / _I64 / _I32; 0: not given,
    # the float32 targets are the given y) and the side's int32 row numbers
    # (`side_rows`), which `_float_proba_value` reads ONLY to print y_true as
    # scikit-learn prints it (a refusal's words), never to score
    var given: Int
    var given_dtype: Int
    var side_rows: Int
    # THE PUBLIC METRIC'S DEFAULT-OPTION FORM (lane w3f3-c, 2026-11-24): a
    # named scorer is `sign * metric(y, response)` with the public metric
    # (scikit-learn's `_Scorer._score`; bindings/msel_scorer_native_door.mojo
    # `_scorer_metric`), and with its default options the public metric runs,
    # for the four regression rows, the metrics image's kernels
    # (core/regression_sums.mojo's sums; here `kernel`,
    # metrics/metrics_entry_table.mojo, `kernel_ok` when the candidate's image
    # publishes it, set per score by the search RUN), not the x_metrics program.
    var kernel: EntryRef
    var kernel_ok: Bool

    def __init__(out self, name: StaticString, family: Int, metric: Int, avg: Int, sign: Float64, op: Int):
        self.name = name
        self.family = family
        self.metric = metric
        self.avg = avg
        self.sign = sign
        self.op = op
        self.fmode = 2
        self.b2 = 1.0
        self.zd = 0
        self.quiet = False
        self.sel_at = 0
        self.sel_n = 0
        self.pos_given = False
        self.pos_word = -1
        self.avg_none = False
        self.repr_word = -1
        self.samples = False
        self.w_at = 0
        self.w_n = 0
        self.w_read = False
        self.w_word = SCORER_WEIGHTS_OK
        self.pos_float = False
        self.mo = REG_MO_UNIFORM
        self.ff = True
        self.param = _nan64()
        self.param_given = False
        self.param_word = -1
        self.refuse_word = -1
        self.flag = -1
        self.wmode = 0
        self.lv_at = 0
        self.lv_n = 0
        self.ids = False
        self.held_at = 0
        self.held_n = 0
        self.truth_at = 0
        self.own = False
        self.outs = 0
        self.counts_at = 0
        self.mheld_at = 0
        self.fold = 0
        self.tier = 0
        self.tier_word = -1
        self.log = False
        self.wrong = False
        self.cpu_fast = False
        self.given = 0
        self.given_dtype = MEMBER_F64
        self.side_rows = 0
        self.kernel = entry_ref_unresolved()
        self.kernel_ok = False


@always_inline
def _kernel_row(row: MselScorer, w: Int, cols: Int, count: Int) -> Bool:
    """A named regression row the public metric answers with its default
    kernel (`MselScorer.kernel`): r2 / MSE / MAE / RMSE of the default tier,
    unweighted, one output, uniform_average, force_finite (r2), and r2 over
    at least two rows (fewer: the program's NaN and warning).

    LANE w978: a class's `score` is the library's float64 R^2 now (lane w974,
    metricsfn/member_score.mojo), so the search scores a regressor's own row
    (scoring=None) by that body itself (model_selection/msel_search_run.mojo
    `own_r2`) and such a row reaches this kernel no more; a NAMED 'r2' is
    the public metric's and stays here."""
    if not row.kernel_ok or row.tier != 0 or w != 0 or cols > 1 or row.outs > 1:
        return False
    if row.mo != REG_MO_UNIFORM or row.param_given or row.ids or row.lv_n > 0 or row.op != MEMBER_OP_PREDICT:
        return False
    if row.metric == REG_R2:
        return row.ff and count >= 2
    return (row.metric == REG_MSE or row.metric == REG_MAE or row.metric == REG_RMSE) and count >= 1


struct MselScorerOptions(ImplicitlyCopyable, Movable):
    """A make_scorer's kwargs over a table row, read ONCE at UNPACK (lane
    mf-tail5b; module note). `sel_from` / `sel_n`: the `labels` codes'
    place among the plan's selection words. Lane mf-score6: `none_word`
    average=None's scorer-words index (-1: none), `samples`
    average='samples', `w_from` / `w_n` the sample_weight words' place among
    the selection words (`w_n` -1: the metric takes no sample_weight),
    `w_word` their refusal word (SCORER_WEIGHTS_OK / _EMPTY, else a label
    word index), `pos_float` a float pos_label (with `pos_given`)."""
    var flip: Bool
    var pos_given: Bool
    var pos_word: Int
    var k: Int
    var beta: Float64
    var zd: Int
    var sel_from: Int
    var sel_n: Int
    var none_word: Int
    var samples: Bool
    var w_from: Int
    var w_n: Int
    var w_word: Int
    var pos_float: Bool
    # lane mf-score8 (module note): `mo`, `ff` (-1 the row's), `param` with
    # `param_word` (-1: not given), `refuse_word`, `flag` (-1 the row's),
    # `wmode`, and the label value words' place (`lv_from`, `lv_n` labels).
    var mo: Int
    var ff: Int
    var param: Float64
    var param_word: Int
    var refuse_word: Int
    var flag: Int
    var wmode: Int
    var lv_from: Int
    var lv_n: Int
    # lane mf-r9c: the scorer's own response (0: the row's; module note)
    var resp: Int
    # lane mf-r9d: the numeric_mode tier (0 the default's route, 1 the other
    # tier's), its refusal word (-1: none) and the predict_log_proba response
    var tier: Int
    var tier_word: Int
    var log: Bool
    # lane mf-r9d round b: `resp` is another response than the metric reads
    var wrong: Bool

    def __init__(out self):
        self.flip = False
        self.pos_given = False
        self.pos_word = -1
        self.k = 0
        self.beta = -1.0
        self.zd = -1
        self.sel_from = 0
        self.sel_n = 0
        self.none_word = -1
        self.samples = False
        self.w_from = 0
        self.w_n = 0
        self.w_word = SCORER_WEIGHTS_OK
        self.pos_float = False
        self.mo = REG_MO_UNIFORM
        self.ff = -1
        self.param = 0.0
        self.param_word = -1
        self.refuse_word = -1
        self.flag = -1
        self.wmode = 0
        self.lv_from = 0
        self.lv_n = 0
        self.resp = 0
        self.tier = 0
        self.tier_word = -1
        self.log = False
        self.wrong = False


def _table() -> List[MselScorer]:
    """`_scorer_table`'s served rows, in a fixed order (code = index + 2)."""
    var t = List[MselScorer]()
    t.append(MselScorer("r2", _F_REG, REG_R2, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_squared_error", _F_REG, REG_MSE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_absolute_error", _F_REG, REG_MAE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_root_mean_squared_error", _F_REG, REG_RMSE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_squared_log_error", _F_REG, REG_MSLE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_root_mean_squared_log_error", _F_REG, REG_RMSLE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_absolute_percentage_error", _F_REG, REG_MAPE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_median_absolute_error", _F_REG, REG_MEDAE, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("explained_variance", _F_REG, REG_EXPLAINED_VARIANCE, 0, 1.0, MEMBER_OP_PREDICT))
    # scikit-learn 1.9's name (lane mf-score8: was 'max_error'; same code)
    t.append(MselScorer("neg_max_error", _F_REG, REG_MAX_ERROR, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_poisson_deviance", _F_REG, REG_POISSON, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_mean_gamma_deviance", _F_REG, REG_GAMMA, 0, -1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("d2_absolute_error_score", _F_REG, REG_D2_ABSOLUTE, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("balanced_accuracy", _F_LABEL, LBL_BALANCED, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("matthews_corrcoef", _F_LABEL, LBL_MCC, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("precision_micro", _F_LABEL, LBL_PRECISION, LBL_MICRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("precision_macro", _F_LABEL, LBL_PRECISION, LBL_MACRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("precision_weighted", _F_LABEL, LBL_PRECISION, LBL_WEIGHTED, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("recall_micro", _F_LABEL, LBL_RECALL, LBL_MICRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("recall_macro", _F_LABEL, LBL_RECALL, LBL_MACRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("recall_weighted", _F_LABEL, LBL_RECALL, LBL_WEIGHTED, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("f1_micro", _F_LABEL, LBL_F1, LBL_MICRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("f1_macro", _F_LABEL, LBL_F1, LBL_MACRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("f1_weighted", _F_LABEL, LBL_F1, LBL_WEIGHTED, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("jaccard_micro", _F_LABEL, LBL_JACCARD, LBL_MICRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("jaccard_macro", _F_LABEL, LBL_JACCARD, LBL_MACRO, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("jaccard_weighted", _F_LABEL, LBL_JACCARD, LBL_WEIGHTED, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_log_loss", _F_LOG_LOSS, 0, 0, -1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc", _F_ROC, ROC_BINARY, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc", _F_ROC, ROC_BINARY, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc_ovr", _F_ROC, ROC_OVR, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc_ovo", _F_ROC, ROC_OVO, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc_ovr_weighted", _F_ROC, ROC_OVR_WEIGHTED, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc_ovo_weighted", _F_ROC, ROC_OVO_WEIGHTED, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    # lane mf-search4b: average='binary', pos_label=1 (appended: earlier codes unchanged)
    t.append(MselScorer("precision", _F_BINARY, LBL_PRECISION, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("recall", _F_BINARY, LBL_RECALL, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("f1", _F_BINARY, LBL_F1, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("jaccard", _F_BINARY, LBL_JACCARD, 0, 1.0, MEMBER_OP_PREDICT))
    # lane mf-score5 (appended: earlier codes unchanged)
    t.append(MselScorer("average_precision", _F_AP, 0, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("average_precision", _F_AP, 0, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("neg_brier_score", _F_BRIER, 0, 0, -1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("top_k_accuracy", _F_TOP_K, _TOP_K, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("top_k_accuracy", _F_TOP_K, _TOP_K, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("normalized_mutual_info_score", _F_CLUSTER, _CL_NMI, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("adjusted_mutual_info_score", _F_CLUSTER, _CL_AMI, 0, 1.0, MEMBER_OP_PREDICT))
    # lane mf-cluster5 (appended: earlier codes unchanged)
    t.append(MselScorer("rand_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_RAND, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("adjusted_rand_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_ADJUSTED_RAND, 0, 1.0,
                        MEMBER_OP_PREDICT))
    t.append(MselScorer("mutual_info_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_MUTUAL_INFO, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("homogeneity_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_HOMOGENEITY, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("completeness_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_COMPLETENESS, 0, 1.0,
                        MEMBER_OP_PREDICT))
    t.append(MselScorer("v_measure_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_V_MEASURE, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("fowlkes_mallows_score", _F_CLUSTER, _CL_PAIR + CLUSTER_OP_FOWLKES_MALLOWS, 0, 1.0,
                        MEMBER_OP_PREDICT))
    # lane mf-fitadm7 (appended: earlier codes unchanged): METRIC ROWS, no
    # get_scorer name. A native make_scorer over zero_one_loss (normalize
    # True or False) or hamming_loss, response 'predict', is matched to these
    # by its metric (`msel_scorer_metric_code`); the row's sign is the
    # metric's value (+1), the make_scorer's greater_is_better=False the flip.
    t.append(MselScorer("zero_one_loss", _F_COUNT, CNT_LOSS, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("zero_one_loss(normalize=False)", _F_COUNT, CNT_COUNT, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("hamming_loss", _F_COUNT, _CNT_HAMMING, 0, 1.0, MEMBER_OP_PREDICT))
    # lane mf-score8 (appended: earlier codes unchanged): METRIC ROWS of the
    # regression metrics with an alpha or a power, accuracy_score's count and
    # cohen_kappa_score (`msel_scorer_metric_code`; their sign the metric's
    # value, a make_scorer's greater_is_better=False the flip).
    t.append(MselScorer("mean_pinball_loss", _F_REG, REG_PINBALL, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("mean_tweedie_deviance", _F_REG, REG_TWEEDIE, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("d2_tweedie_score", _F_REG, REG_D2_TWEEDIE, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("d2_pinball_score", _F_REG, REG_D2_PINBALL, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("accuracy_score(normalize=False)", _F_COUNT, _CNT_CORRECT, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("cohen_kappa_score", _F_KAPPA, 0, 0, 1.0, MEMBER_OP_PREDICT))
    # lane mf-score8 round b (appended): hinge_loss (a metric row), the
    # get_scorer rows 'd2_log_loss_score' / 'd2_brier_score' (the full
    # predict_proba) and 'positive_likelihood_ratio' /
    # 'neg_negative_likelihood_ratio' (scikit-learn 1.9 metrics/_scorer.py)
    t.append(MselScorer("hinge_loss", _F_HINGE, 0, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("d2_log_loss_score", _F_D2P, 1, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("d2_brier_score", _F_D2P, 0, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("positive_likelihood_ratio", _F_CLR, 0, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("neg_negative_likelihood_ratio", _F_CLR, 1, 0, -1.0, MEMBER_OP_PREDICT))
    # roc_auc_score's one-vs-rest averages no get_scorer name holds (a
    # make_scorer's multi_class='ovr' with average 'micro' or None)
    t.append(MselScorer("roc_auc(multi_class='ovr', average='micro')", _F_ROC, ROC_OVR_MICRO, 0, 1.0,
                        MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc(multi_class='ovr', average=None)", _F_ROC, ROC_OVR_NONE, 0, 1.0,
                        MEMBER_OP_PREDICT_PROBA))
    # lane mf-r9c (door :3670, appended: earlier codes unchanged): the DUAL
    # 'roc_auc' scorer (response ('decision_function', 'predict_proba')) with
    # a make_scorer's multi_class 'ovr' / 'ovo' and its average: the
    # one-vs-rest / one-vs-one programs over the response the class has
    # (`_dual`: decision first, as 'roc_auc''s pair). A decision side that
    # does not sum to one per row raises roc_auc_score's words in the
    # program (core/mcls_ranking_run.mojo `_ROC_ROWS_WORDS`), as
    # `_multiclass_roc_auc_score` does; a binary member's one column takes
    # the binary arm (scikit-learn ignores multi_class there).
    t.append(MselScorer("roc_auc(multi_class='ovr')", _F_ROC, ROC_OVR, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc(multi_class='ovr')", _F_ROC, ROC_OVR, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc(multi_class='ovo')", _F_ROC, ROC_OVO, 0, 1.0, MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc(multi_class='ovo')", _F_ROC, ROC_OVO, 0, 1.0, MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc(multi_class='ovr', average='weighted')", _F_ROC, ROC_OVR_WEIGHTED, 0, 1.0,
                        MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc(multi_class='ovr', average='weighted')", _F_ROC, ROC_OVR_WEIGHTED, 0, 1.0,
                        MEMBER_OP_PREDICT_PROBA))
    t.append(MselScorer("roc_auc(multi_class='ovo', average='weighted')", _F_ROC, ROC_OVO_WEIGHTED, 0, 1.0,
                        MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc(multi_class='ovo', average='weighted')", _F_ROC, ROC_OVO_WEIGHTED, 0, 1.0,
                        MEMBER_OP_PREDICT_PROBA))
    # the decision halves of the micro / None rows above (their proba rows
    # serve 'roc_auc_ovr' renamed by its average too)
    t.append(MselScorer("roc_auc(multi_class='ovr', average='micro')", _F_ROC, ROC_OVR_MICRO, 0, 1.0,
                        MEMBER_OP_DECISION))
    t.append(MselScorer("roc_auc(multi_class='ovr', average=None)", _F_ROC, ROC_OVR_NONE, 0, 1.0,
                        MEMBER_OP_DECISION))
    # lane w1033 (appended: earlier codes unchanged): METRIC ROWS of the label-ranking metrics; a make_scorer's own
    # response ('predict' its default) is another answer than the row's, as every metric row's is (`wrong`)
    t.append(MselScorer("coverage_error", _F_RANKS, RANKS_COVERAGE, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("label_ranking_average_precision_score", _F_RANKS, RANKS_PRECISION, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("label_ranking_loss", _F_RANKS, RANKS_LOSS, 0, 1.0, MEMBER_OP_PREDICT))
    # lane w1073 (appended likewise): the gains of a ranking, of several outputs' numbers
    t.append(MselScorer("ndcg_score", _F_RANKS, RANKS_NDCG, 0, 1.0, MEMBER_OP_PREDICT))
    t.append(MselScorer("dcg_score", _F_RANKS, RANKS_DCG, 0, 1.0, MEMBER_OP_PREDICT))
    return t^


def msel_scorer_row(code: Int, opts: MselScorerOptions, sel_base: Int) raises -> MselScorer:
    """The scorer of `code` with a make_scorer's options (once per RUN and
    scorer): the sign negated (`flip`), the caller's pos_label (a binary
    label row, 'average_precision' or 'neg_brier_score'), top_k's k, the F
    row's beta (`_fmode`: beta 0 is precision, an infinite beta recall),
    zero_division (a number silences the ill-defined warnings, as the doors'
    `_prf_warn` does) and the `labels` codes at `sel_base + 4 * sel_from`
    (an averaged label row)."""
    var row = msel_scorer_row(code)
    if opts.flip:
        row.sign = -row.sign
    if opts.pos_given:
        if row.family != _F_BINARY and row.family != _F_AP and row.family != _F_BRIER and row.family != _F_D2P:
            raise Error("RuntimeError: a given pos_label on a search scorer that reads none")
        row.pos_given = True
        row.pos_word = opts.pos_word
        row.pos_float = opts.pos_float
    if opts.k > 0:
        if row.family == _F_RANKS and row.metric >= RANKS_NDCG:
            row.param = Float64(opts.k)
            row.param_given = True
        elif row.family != _F_TOP_K:
            raise Error("RuntimeError: a given k on a search scorer other than top_k_accuracy")
        else:
            row.metric = opts.k
    if opts.beta >= 0.0:
        if (row.family != _F_LABEL and row.family != _F_BINARY) or row.metric != LBL_F1:
            raise Error("RuntimeError: a given beta on a search scorer other than an F row")
        var infinite = opts.beta - opts.beta != 0.0  # inf - inf is nan
        row.fmode = 0 if infinite else (1 if opts.beta == 0.0 else 2)
        row.b2 = opts.beta * opts.beta
    if opts.zd >= 0:
        if row.family != _F_LABEL and row.family != _F_BINARY:
            raise Error("RuntimeError: a given zero_division on a search scorer other than a label row")
        row.zd = opts.zd
        row.quiet = True
    if opts.sel_n > 0:
        # lane mf-score8: cohen_kappa_score's `labels` too (its chosen order)
        var listed = (row.family == _F_KAPPA or row.family == _F_LOG_LOSS or row.family == _F_BRIER
                      or row.family == _F_TOP_K or row.family == _F_HINGE or row.family == _F_D2P
                      or row.family == _F_ROC)
        if not listed and (row.family != _F_LABEL or row.metric == LBL_BALANCED or row.metric == LBL_MCC):
            raise Error("RuntimeError: a given labels list on a search scorer other than an averaged label row")
        row.sel_at = sel_base + 4 * opts.sel_from
        row.sel_n = opts.sel_n
    # lane mf-score6: average=None / 'samples' on an averaged label row, the
    # sample_weight words and their refusal word.
    if opts.none_word >= 0 or opts.samples:
        # lane mf-score8: average None on 'average_precision' and on roc_auc's
        # one-vs-rest row names the scorer by its words too
        var none_row = (row.family == _F_AP or row.family == _F_ROC or row.family == _F_REG) and not opts.samples
        if msel_scorer_label_row(row) != 2 and not none_row:
            raise Error("RuntimeError: average None or 'samples' on a search scorer other than an averaged label row")
        row.avg_none = opts.none_word >= 0
        row.repr_word = opts.none_word
        row.samples = opts.samples
    if opts.w_n != 0 or opts.w_word != SCORER_WEIGHTS_OK:
        if opts.w_n > 0 and not msel_scorer_weighted(row):
            raise Error("RuntimeError: sample_weight on a search scorer whose typed metric takes none")
        row.w_n = opts.w_n
        row.w_at = sel_base + 4 * opts.w_from
        row.w_word = opts.w_word
    # lane mf-score8 (module note): the regression options, the refusal word,
    # the normalize / adjusted flag, kappa's weights, the label value words.
    if opts.mo != REG_MO_UNIFORM:
        if (row.family != _F_REG or not reg_metric_takes_multioutput(row.metric)
                or (opts.mo != 1 and not reg_metric_takes_variance(row.metric))):
            raise Error("RuntimeError: a multioutput rule on a search scorer whose metric takes none")
        row.mo = opts.mo
    if opts.ff >= 0:
        if row.family != _F_REG or (row.metric != REG_R2 and row.metric != REG_EXPLAINED_VARIANCE):
            raise Error("RuntimeError: force_finite on a search scorer whose metric takes none")
        row.ff = opts.ff == 1
    if opts.param_word >= 0:
        # lane mf-rows8a: a binary label row on a non-classifier, its
        # pos_label's value (`msel_scorer_float_labels`)
        # lane mf-r9d round b: a non-classifier's average_precision / brier /
        # d2_brier pos_label value (`_float_proba_value`)
        var param_row = row.family == _F_KAPPA or row.family == _F_ROC or msel_scorer_v_measure(row) or (
            row.family == _F_BINARY) or row.family == _F_AP or row.family == _F_BRIER or row.family == _F_D2P or (
            row.family == _F_REG and (
            row.metric == REG_PINBALL or row.metric == REG_D2_PINBALL or row.metric == REG_TWEEDIE
            or row.metric == REG_D2_TWEEDIE))
        if not param_row:
            raise Error("RuntimeError: an alpha, power or replace_undefined_by on a search scorer that takes none")
        row.param = opts.param
        row.param_given = True
        row.param_word = opts.param_word
    row.refuse_word = opts.refuse_word
    if opts.flag >= 0:
        # (lane w1001: roc_auc_score's `average`, by average_precision's codes, which its multilabel targets alone read:
        # metrics/msel_scorer_other.mojo `_outputs_value`)
        var flag_row = (row.family == _F_LOG_LOSS or row.family == _F_TOP_K or row.family == _F_BRIER
                        or row.family == _F_AP or row.family == _F_ROC or msel_scorer_mi(row)
                        or (row.family == _F_LABEL and row.metric == LBL_BALANCED) or row.family == _F_KAPPA)
        if not flag_row:
            raise Error("RuntimeError: a normalize or adjusted flag on a search scorer that takes none")
        row.flag = opts.flag
    if opts.wmode != 0:
        # kappa's weights; on 'average_precision' (lane mf-score8) 1 marks a
        # given pos_label that is not 1 (the door's multiclass refusal)
        if row.family != _F_KAPPA and row.family != _F_AP:
            raise Error("RuntimeError: kappa weights on a search scorer other than cohen_kappa_score")
        row.wmode = opts.wmode
    if opts.lv_n > 0:
        # A regression row on a classifier (lane mf-score8), and every row on
        # a MULTI-OUTPUT classifier: its label and clustering rows (lane
        # mf-rows8b, `_multi_output_refusal` reads their values) and its
        # probability rows (lane mf-r9c, `_multi_classes`). Lane mf-r9c: the
        # guard that refused label value words on any row but a regression row
        # is removed (it refused rows8b's own multi-output label rows, whose
        # UNPACK hands them).
        row.lv_at = sel_base + 4 * opts.lv_from
        row.lv_n = opts.lv_n
    if opts.resp != 0:
        # lane mf-r9c (door :3670): a regression row over the make_scorer's
        # own response (`_response_regression`)
        if opts.wrong:
            # lane mf-r9d round b: a label row over predict_proba /
            # decision_function, or hinge_loss over predict_proba / predict
            var label_row = row.op == MEMBER_OP_PREDICT and row.family != _F_REG and row.family != _F_CLUSTER
            if not (label_row or row.family == _F_HINGE) or opts.resp == row.op:
                raise Error("RuntimeError: a wrong response on a search scorer that reads no other response")
            row.wrong = True
        elif row.family != _F_REG or (opts.resp != MEMBER_OP_PREDICT_PROBA and opts.resp != MEMBER_OP_DECISION
                                      and opts.resp != MEMBER_OP_TRANSFORM):
            raise Error("RuntimeError: a scorer's own response on a search scorer other than a regression row")
        row.op = opts.resp
    # lane mf-r9d (door :3789): the other numeric_mode tier's route and a
    # predict_log_proba response (a probability response's log)
    row.tier = opts.tier
    row.tier_word = opts.tier_word
    if opts.log:
        if row.op != MEMBER_OP_PREDICT_PROBA:
            raise Error("RuntimeError: predict_log_proba on a search scorer that reads no predict_proba")
        row.log = True
    return row


def msel_scorer_weighted(row: MselScorer) -> Bool:
    """Lane mf-score6: True for a row whose typed metric takes sample_weight:
    every row but max_error and the clustering scorers, whose metrics have no
    such parameter (scikit-learn's signatures and the doors')."""
    if row.family == _F_CLUSTER or row.family == _F_CLR:
        return False  # lane mf-score8: the likelihood-ratio metrics take none either
    return not (row.family == _F_REG and row.metric == REG_MAX_ERROR)


def msel_scorer_row(code: Int) raises -> MselScorer:
    """The table row of `code` with the row's own options."""
    if code == SCORER_ACCURACY:
        return MselScorer("accuracy", _F_ACCURACY, 0, 0, 1.0, MEMBER_OP_PREDICT)
    var t = _table()
    if code < 2 or code - 2 >= len(t):
        raise Error("RuntimeError: unknown search scorer code " + String(code))
    return t[code - 2]


# (audit seams, 2026-12-10: `label_accuracy_value`, accuracy's metric program run, is the scorer VALUE's, not the
# table's: moved unchanged to metrics/msel_scorer_run.mojo, its only caller; core holds no metric computation.)


def msel_scorer_code(name: String, has_decision: Bool) -> Int:
    """UNPACK's typed lookup: the code of the scorer `name` (`has_decision`:
    the estimator's class has `decision_function`, read once by the caller),
    or -1 when the RUN does not serve it."""
    if name == "accuracy":
        return SCORER_ACCURACY
    var t = _table()
    for i in range(len(t)):  # driver-loop: over the served scorer rows (a fixed table)
        if String(t[i].name) != name:
            continue
        if _dual(t[i]):
            if (t[i].op == MEMBER_OP_DECISION) != has_decision:
                continue
        return i + 2
    return -1


def msel_scorer_metric_name(metric: String, normalize: Bool) -> String:
    """Lane mf-score8: the row name of the connected metric `metric` (its
    plan name) as a make_scorer with response 'predict' wraps it: its
    get_scorer row (r2_score is 'r2', mean_squared_error
    'neg_mean_squared_error', ...) or its METRIC ROW; `normalize` picks
    zero_one_loss's and accuracy_score's row. "": no typed row."""
    if metric == "zero_one_loss":
        return String("zero_one_loss") if normalize else String("zero_one_loss(normalize=False)")
    if metric == "accuracy_score":
        return String("accuracy") if normalize else String("accuracy_score(normalize=False)")
    if (metric == "hamming_loss" or metric == "mean_pinball_loss" or metric == "mean_tweedie_deviance"
            or metric == "d2_tweedie_score" or metric == "d2_pinball_score" or metric == "cohen_kappa_score"
            or metric == "d2_absolute_error_score" or metric == "matthews_corrcoef" or metric == "hinge_loss"
            or metric == "d2_log_loss_score" or metric == "d2_brier_score" or metric == "positive_likelihood_ratio"):
        return metric.copy()
    if metric == "max_error":
        return String("neg_max_error")
    if metric == "negative_likelihood_ratio":
        return String("neg_negative_likelihood_ratio")
    if metric == "r2_score":
        return String("r2")
    if metric == "explained_variance_score":
        return String("explained_variance")
    if metric == "balanced_accuracy_score":
        return String("balanced_accuracy")
    if (metric == "mean_squared_error" or metric == "mean_absolute_error" or metric == "root_mean_squared_error"
            or metric == "mean_squared_log_error" or metric == "root_mean_squared_log_error"
            or metric == "mean_absolute_percentage_error" or metric == "median_absolute_error"
            or metric == "mean_poisson_deviance" or metric == "mean_gamma_deviance"):
        return "neg_" + metric
    return String("")


def msel_scorer_metric_code(metric: String, normalize: Bool) -> Int:
    """UNPACK's typed lookup of a METRIC ROW (lane mf-fitadm7; lane
    mf-score8: every connected metric with a typed row,
    `msel_scorer_metric_name`): the code of a native make_scorer over the
    connected metric `metric` (its plan name) with response 'predict', or
    -1 when no row serves it."""
    var name = msel_scorer_metric_name(metric, normalize)
    if name.byte_length() == 0:
        return -1
    if name == "accuracy":
        return SCORER_ACCURACY
    var t = _table()
    for i in range(len(t)):  # driver-loop: over the served scorer rows (a fixed table)
        if String(t[i].name) == name:
            return i + 2
    return -1


def msel_scorer_group_words(mut words: List[Float64], code: Int, positive: Int, opts: MselScorerOptions,
                            sels: List[Int32]):
    """UNPACK: one scorer's word group (module note), its `labels` codes
    read from `sels` at `opts.sel_from`. The one writer of the layout."""
    words.append(Float64(code))
    words.append(Float64(positive))
    words.append(1.0 if opts.flip else 0.0)
    words.append((2.0 if opts.pos_float else 1.0) if opts.pos_given else 0.0)
    words.append(Float64(opts.pos_word))
    words.append(Float64(opts.k))
    words.append(opts.beta)
    words.append(Float64(opts.zd))
    words.append(Float64(opts.sel_n))
    words.append(Float64(opts.none_word))
    words.append(1.0 if opts.samples else 0.0)
    words.append(Float64(opts.w_n))
    words.append(Float64(opts.w_word))
    # lane mf-score8
    words.append(Float64(opts.mo))
    words.append(Float64(opts.ff))
    words.append(opts.param)
    words.append(Float64(opts.param_word))
    words.append(Float64(opts.refuse_word))
    words.append(Float64(opts.flag))
    words.append(Float64(opts.wmode))
    words.append(Float64(opts.lv_n))
    words.append(Float64(opts.resp))  # lane mf-r9c
    words.append(Float64(opts.tier))  # lane mf-r9d
    words.append(Float64(opts.tier_word))
    words.append(1.0 if opts.log else 0.0)
    words.append(1.0 if opts.wrong else 0.0)  # lane mf-r9d round b
    for j in range(opts.sel_n):  # small-loop(the scorer's labels codes)
        words.append(Float64(sels[opts.sel_from + j]))
    for j in range(max(opts.w_n, 0)):  # driver-loop: over the sample_weight words (once per admission)
        words.append(Float64(sels[opts.w_from + j]))
    for j in range(2 * opts.lv_n):  # small-loop(the fit labels' value words, two each)
        words.append(Float64(sels[opts.lv_from + j]))


def msel_scorer_group_read(words: List[Float64], at: Int, mut code: Int, mut positive: Int,
                           mut opts: MselScorerOptions, mut sels: List[Int32]) raises -> Int:
    """The one reader of a scorer's word group at `at`: its code, positive
    word and options (the `labels` codes appended to `sels`). Answers the
    index after the group; raises on a short or malformed group."""
    if at < 0 or at + SCORER_GROUP_WORDS > len(words):
        raise Error("mojolearn: internal error (please report it): a search scorer's word group is cut short")
    code = Int(words[at])
    positive = Int(words[at + 1])
    opts = MselScorerOptions()
    opts.flip = words[at + 2] != 0.0
    opts.pos_given = words[at + 3] != 0.0
    opts.pos_float = words[at + 3] == 2.0
    opts.pos_word = Int(words[at + 4])
    opts.k = Int(words[at + 5])
    opts.beta = words[at + 6]
    opts.zd = Int(words[at + 7])
    var n = Int(words[at + 8])
    opts.none_word = Int(words[at + 9])
    opts.samples = words[at + 10] != 0.0
    var wn = Int(words[at + 11])
    opts.w_word = Int(words[at + 12])
    # lane mf-score8
    opts.mo = Int(words[at + 13])
    opts.ff = Int(words[at + 14])
    opts.param = words[at + 15]
    opts.param_word = Int(words[at + 16])
    opts.refuse_word = Int(words[at + 17])
    opts.flag = Int(words[at + 18])
    opts.wmode = Int(words[at + 19])
    var lv = Int(words[at + 20])
    opts.resp = Int(words[at + 21])  # lane mf-r9c
    opts.tier = Int(words[at + 22])  # lane mf-r9d
    opts.tier_word = Int(words[at + 23])
    opts.log = words[at + 24] != 0.0
    opts.wrong = words[at + 25] != 0.0  # lane mf-r9d round b
    if opts.tier < 0 or opts.tier > 1:
        raise Error("mojolearn: internal error (please report it): a search scorer's numeric_mode tier word is not 0 or 1")
    var wk = max(wn, 0)
    if (n < 0 or wn < -1 or lv < 0 or opts.w_word < SCORER_WEIGHTS_EMPTY
            or at + SCORER_GROUP_WORDS + n + wk + 2 * lv > len(words)):
        raise Error("mojolearn: internal error (please report it): a search scorer's labels codes are cut short")
    opts.sel_from = len(sels)
    opts.sel_n = n
    for j in range(n):  # small-loop(the scorer's labels codes)
        sels.append(Int32(Int(words[at + SCORER_GROUP_WORDS + j])))
    opts.w_from = len(sels)
    opts.w_n = wn
    for j in range(wk):  # driver-loop: over the sample_weight words (once per fit)
        sels.append(Int32(Int(words[at + SCORER_GROUP_WORDS + n + j])))
    opts.lv_from = len(sels)
    opts.lv_n = lv
    for j in range(2 * lv):  # small-loop(the fit labels' value words, two each; once per fit)
        sels.append(Int32(Int(words[at + SCORER_GROUP_WORDS + n + wk + j])))
    return at + SCORER_GROUP_WORDS + n + wk + 2 * lv


def msel_scorer_top_k(row: MselScorer) -> Bool:
    """True for 'top_k_accuracy' (its k is a make_scorer kwarg)."""
    return row.family == _F_TOP_K


def msel_scorer_pos_words(row: MselScorer, label_words: List[String], positive: Int) -> String:
    """The pos_label as scikit-learn's refusal prints it (`f"pos_label={pos_label}"`):
    1 unless the caller gave it (lane mf-msel5c), then its label's word
    (lane mf-tail5b: the word the UNPACK appended for it, `pos_word`, also
    for a label that is not one of the fit's)."""
    if not row.pos_given:
        return String("1")
    var at = row.pos_word if row.pos_word >= 0 else positive
    if at < 0 or at >= len(label_words):
        return String("1")
    var word = label_words[at]
    var n = word.byte_length()
    if n >= 2 and word.startswith("'") and word.endswith("'"):
        return String(word[byte=1 : n - 1])
    return word


def msel_scorer_label_row(row: MselScorer) -> Int:
    """UNPACK (lane mf-tail5b): which label options a row takes: 2 an
    averaged precision / recall / F / jaccard row (zero_division, `labels`,
    an F row's beta), 1 a binary one (zero_division, pos_label, beta; its
    `labels` ignored as `_check_set_wise_labels` ignores them), 0 none."""
    if row.family == _F_BINARY:
        return 1
    if row.family == _F_LABEL and row.metric != LBL_BALANCED and row.metric != LBL_MCC:
        return 2
    return 0


def msel_scorer_f_row(row: MselScorer) -> Bool:
    """True for an F row (f1 and its averages): the rows 'fbeta' maps onto."""
    return (row.family == _F_LABEL or row.family == _F_BINARY) and row.metric == LBL_F1


def msel_scorer_brier(row: MselScorer) -> Bool:
    """True for 'neg_brier_score' (lane mf-msel5c: a fold that lacks a class)
    and (lane mf-score8) the D^2 probability scores, which read their
    probabilities as brier_score_loss's door does (`_proba`: the label marks
    or a given pos_label for a one-column side, the same checks)."""
    return row.family == _F_BRIER or row.family == _F_D2P


def msel_scorer_cluster(row: MselScorer) -> Bool:
    """True for a clustering scorer (NMI, AMI and the label-pair metrics):
    the only scorers a clusterer member (no class codes) is scored by."""
    return row.family == _F_CLUSTER


def msel_scorer_cluster_entry(row: MselScorer) -> Bool:
    """True for a scorer that runs the metrics image's cluster entry (the
    UNPACK resolves it once)."""
    return row.family == _F_CLUSTER and row.metric >= _CL_PAIR


def _dual(row: MselScorer) -> Bool:
    """A scorer of response ('decision_function', 'predict_proba'): two rows,
    the UNPACK picks one by the class's methods. Lane mf-r9c: the
    multi_class rows of the dual 'roc_auc' scorer too (their names start
    "roc_auc(multi_class=")."""
    if row.family == _F_ROC and String(row.name).startswith("roc_auc(multi_class="):
        return True
    return (row.family == _F_ROC and row.metric == ROC_BINARY) or row.family == _F_AP or row.family == _F_TOP_K


def msel_scorer_positive(row: MselScorer) -> Bool:
    """True for a scorer that reads a positive label (its pos_label=1, mapped
    to a class code at UNPACK) the RUN requires among the classes."""
    return row.family == _F_BINARY


def msel_scorer_positive_kind(row: MselScorer) -> Int:
    """The positive word the UNPACK writes for `row` (SCORER_POSITIVE_*):
    the label 1's class code for the binary label scorers and
    'average_precision', the label marks for 'neg_brier_score'."""
    if row.family == _F_BINARY or row.family == _F_AP:
        return SCORER_POSITIVE_LABEL_ONE
    if row.family == _F_BRIER or row.family == _F_D2P:
        return SCORER_POSITIVE_MARKS
    return SCORER_POSITIVE_NONE


def msel_scorer_labels_from_truth(row: MselScorer) -> Bool:
    """True for the scorers whose metric takes its label set from the side's
    `y_true` (labels=None in scikit-learn: roc_auc and its ovr / ovo forms
    through `np.unique(y_true)`, log_loss through `LabelBinarizer().fit(y_true)`,
    top_k_accuracy through `np.unique(y_true)`): a fold estimator's own
    columns are read against THOSE labels (lane mf-kmeans5, the fold that
    lacks a class)."""
    # lane mf-score8: hinge_loss and the D^2 probability scores too; a
    # given `labels` list is the label set instead (no ranking by y_true)
    if row.sel_n > 0:
        return False
    return (row.family == _F_ROC or row.family == _F_LOG_LOSS or row.family == _F_TOP_K or row.family == _F_HINGE
            or row.family == _F_D2P)


def msel_scorer_takes_labels(row: MselScorer) -> Bool:
    """True for a row whose metric has a `labels` parameter that changes its value (lane w999: LogisticRegressionCV
    hands its folds' scorers the fit's classes, scikit-learn 1.9.1 _logistic.py `_log_reg_scoring_path`): the averaged
    label rows and the metrics that read their label set from y_true without it."""
    return msel_scorer_label_row(row) == 2 or row.family == _F_BRIER or msel_scorer_labels_from_truth(row)


def msel_scorer_numeric_only(row: MselScorer) -> Bool:
    """True for the regression rows that read no text, not even one that spells a number (`SCORER_NUMERIC_WORDS`)."""
    return row.family == _F_REG and (row.metric == REG_MEDAE or row.metric == REG_MAX_ERROR)


def msel_scorer_one_column_proba(row: MselScorer) -> Bool:
    """True for the Brier rows (the D^2 one too), which score one class's probabilities against a positive label."""
    return row.family == _F_BRIER or (row.family == _F_D2P and row.metric != 1)


def msel_scorer_roc_problem(row: MselScorer) -> Int:
    """Lane mf-score8: a roc_auc row's problem (ROC_*), -1 for another row."""
    return row.metric if row.family == _F_ROC else -1


def msel_scorer_mi(row: MselScorer) -> Bool:
    """Lane mf-score8: NMI or AMI (their `average_method` is the flag word)."""
    return row.family == _F_CLUSTER and row.metric < _CL_PAIR


def msel_scorer_v_measure(row: MselScorer) -> Bool:
    """Lane mf-score8: v_measure_score (its `beta` is the param word)."""
    return row.family == _F_CLUSTER and row.metric == _CL_PAIR + CLUSTER_OP_V_MEASURE


def msel_scorer_d2_proba(row: MselScorer) -> Bool:
    """Lane mf-score8: d2_log_loss_score / d2_brier_score."""
    return row.family == _F_D2P


def msel_scorer_float_proba(row: MselScorer) -> Bool:
    """Lane mf-r9d round b (door :4039): every probability or decision row a
    NON-classifier whose class has the response is scored by (scikit-learn
    hands the raw answer and the float targets to the metric,
    utils/_response.py line 232): roc_auc and its multiclass rows, log_loss,
    average_precision, brier, top_k_accuracy, hinge_loss and the D^2
    probability scores (`_float_proba_value`)."""
    return (row.family == _F_ROC or row.family == _F_LOG_LOSS or row.family == _F_AP or row.family == _F_BRIER
            or row.family == _F_TOP_K or row.family == _F_HINGE or row.family == _F_D2P)


def msel_scorer_float_labels(row: MselScorer) -> Bool:
    """Lane mf-score8 round b: a label row a non-classifier (a regressor, or
    a clusterer's ids) is scored by, its targets and predictions read as
    labels per side as scikit-learn's `_check_targets` reads them (integral
    values: 'binary' / 'multiclass'; any other: 'continuous', refused in its
    words): accuracy, the averaged label rows and balanced accuracy /
    matthews, the COUNT rows, cohen_kappa_score, the likelihood ratios, and
    (lane mf-rows8a) the binary label rows, their pos_label a number the
    UNPACK read once (`param`, printed as given at `param_word`) found among
    the side's float labels (`_float_binary_positive`)."""
    return (row.family == _F_ACCURACY or row.family == _F_LABEL or row.family == _F_COUNT or row.family == _F_KAPPA
            or row.family == _F_CLR or row.family == _F_BINARY or row.family == _F_RANKS)


def msel_scorer_label_ranks(row: MselScorer) -> Bool:
    """Lane w1033: a label-ranking metric (coverage_error, label_ranking_average_precision_score, label_ranking_loss),
    which reads any response of a classifier of several outputs as a column of scores a label."""
    return row.family == _F_RANKS


def msel_scorer_decision_only(row: MselScorer) -> Bool:
    """Lane mf-score8: a row whose response is decision_function alone
    (hinge_loss): a class without the method fails in scikit-learn's words."""
    return row.family == _F_HINGE


def msel_scorer_log_loss(row: MselScorer) -> Bool:
    """True for 'neg_log_loss'."""
    return row.family == _F_LOG_LOSS


def msel_scorer_ap(row: MselScorer) -> Bool:
    """True for 'average_precision' (its binary column is the positive's)."""
    return row.family == _F_AP


def msel_scorer_regression(row: MselScorer) -> Bool:
    """True for a scorer over a regressor's float32 predictions."""
    return row.family == _F_REG


def msel_scorer_binary_column(row: MselScorer) -> Bool:
    """True for the `_BINARY_PROBA` scorers that read one column of a
    two-class member's `predict_proba` ('neg_log_loss', 'roc_auc',
    'neg_brier_score', 'top_k_accuracy': column 1; 'average_precision': the
    positive's, `msel_scorer_ap`)."""
    if row.op != MEMBER_OP_PREDICT_PROBA:
        return False
    return (row.family == _F_LOG_LOSS or row.family == _F_ROC
            or row.family == _F_AP or row.family == _F_BRIER or row.family == _F_TOP_K or row.family == _F_D2P)


def _multi_type(values: List[Float32], numeric: Bool) -> String:
    """Lane mf-rows8b: scikit-learn's `type_of_target` of a side's rows x
    outputs block (sklearn 1.9 utils/multiclass.py: `is_multilabel` first,
    fewer than three distinct values, integral; then a non-integral float
    is 'continuous'; any other 2-D block 'multiclass', with the
    '-multioutput' suffix of more than one column). A string label block is
    never multilabel (its dtype is neither integer nor float)."""
    if not numeric:
        return "multiclass-multioutput"
    var first = Float32(0.0)
    var second = Float32(0.0)
    var distinct = 0
    for i in range(len(values)):  # driver-loop: over the block's values (integral, distinct up to three)
        var v = values[i]
        if not (v >= -9.0e18 and v <= 9.0e18):
            return "continuous-multioutput"  # NaN, an infinity or beyond an integer's range
        if Float32(Float64(Int(v))) != v:
            return "continuous-multioutput"
        if distinct == 0:
            first = v
            distinct = 1
        elif distinct == 1 and v != first:
            second = v
            distinct = 2
        elif distinct == 2 and v != first and v != second:
            distinct = 3
    if distinct < 3:
        return "multilabel-indicator"
    return "multiclass-multioutput"


def msel_multi_output_type(values: Int, count: Int) -> String:
    """Lane mf-rows8b: `type_of_target` of a regressor's float32 rows x
    outputs block at `values` (`count` words; more than one output), the
    words a stratified splitter's refusal names (core/ensemble_member.mojo
    `_fit_search`)."""
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=values)
    var block = List[Float32](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over the block's words (one copy)
        block[i] = p[unsafe_offset=i]
    return _multi_type(block, True)
