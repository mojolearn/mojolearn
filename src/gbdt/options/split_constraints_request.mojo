# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The split constraints of one fit as plain values, and the one request
string they travel in (the door's half; the images' half, which reads the
string back into a `TSplitConstraints`, is
`gbdt/options/split_constraints_text.mojo`, where the format is written
down). This module imports nothing of the learner, so the tree door
compiles it without the searcher's closure. A few dozen integers once per
fit: nothing to split across cores.
"""
from std.memory import bitcast

#: the format version, the string's first integer
comptime SPLIT_CONSTRAINTS_TEXT_VERSION = 1
#: the same format, for a fit grown by scikit-learn's bounded search
#: (`SplitConstraintsRequest.rows_rule`)
comptime SPLIT_CONSTRAINTS_TEXT_ROWS_RULE = 2
#: (lane w1070) format 2 with the fit's CATEGORY-SET columns after the groups
#: (`SplitConstraintsRequest.sets`): `S (feature count missing){S}`
comptime SPLIT_CONSTRAINTS_TEXT_SETS = 3
#: LightGBM's monotone_constraints_method (lane w1074): how a split on a
#: constrained feature bounds the leaves (`leafwise_score_body.mojo`,
#: "LIGHTGBM'S INTERMEDIATE AND ADVANCED METHODS")
#: 0: the word NOT GIVEN. The mid-point bounds with the leaf's own term at its
#: bounded value: the search and the bits every monotone fit had before the
#: word was read (our default, deterministic).
comptime MONOTONE_METHOD_BASIC = 0
comptime MONOTONE_METHOD_INTERMEDIATE = 1
comptime MONOTONE_METHOD_ADVANCED = 2
#: (lane w1074c) 3: 'basic' GIVEN by the word. The parameter is LightGBM's, so
#: the method is LightGBM's whole: the mid-point bounds with LightGBM's own
#: term (the leaf's gain at its unbounded value), as under 1 and 2.
comptime MONOTONE_METHOD_BASIC_NAMED = 3


def symmetric_rule_loss(loss: String) -> Bool:
    """(lane w1089f) Whether the loss of this name is one of CatBoost's with
    ONE output, which its two rules of a symmetric tree serve here:
    monotone_constraints (`greedy_subsets_searcher/isotonic_body.mojo`) and
    model_size_reg (`methods/model_size_reg.mojo`). One body for the
    constructor's refusals, the device fit's admission and the CPU fit's;
    asked once per fit. Outside: MultiClass and MultiClassOneVsAll (CatBoost
    refuses their constraints), MultiRMSE (several outputs a leaf), LightGBM's
    lambdarank and rank_xendcg, and scikit-learn's two own losses."""
    return (
        loss == "RMSE" or loss == "Logloss" or loss == "CrossEntropy"
        or loss == "MAE" or loss == "Quantile" or loss == "MAPE"
        or loss == "LogLinQuantile" or loss == "Poisson" or loss == "Huber"
        or loss == "Expectile" or loss == "Lq" or loss == "Tweedie"
        or loss == "QueryRMSE" or loss == "PairLogit" or loss == "YetiRank"
        or loss == "QuerySoftMax"
    )


def symmetric_monotone_loss(loss: String) -> Bool:
    """(lane w1089h) The losses monotone_constraints on symmetric trees are
    served for: `symmetric_rule_loss`'s and MultiRMSE, whose candidates are
    projected one output at a time and whose leaves are not
    (`greedy_subsets_searcher/isotonic_body.mojo` rule 6). One body for the
    constructor's refusal and both columns' admissions; asked once per fit."""
    return symmetric_rule_loss(loss) or loss == "MultiRMSE"


def symmetric_monotone_searcher(loss: String, ordered: Bool, pointwise: Bool) -> Bool:
    """(lane w1089i) Whether a fit of `symmetric_monotone_loss` takes the
    constraints with this boosting and searcher: Plain with the default
    searcher takes every loss, Ordered every one but the ranking losses, the
    pointwise searcher every one but those and MultiRMSE. One body for the
    constructor's refusal and both columns' admissions; asked once per fit."""
    if ordered or pointwise:
        return not grouped_rule_loss(loss) and not (pointwise and loss == "MultiRMSE")
    return True


def grouped_rule_loss(loss: String) -> Bool:
    """(lane w1089g) The losses of `symmetric_rule_loss` that read query
    groups, whose Ordered and pointwise fits do not carry model_size_reg
    (`TSplitConstraints.check_sized_fit`). Asked once per fit that gives it."""
    return loss == "QueryRMSE" or loss == "PairLogit" or loss == "YetiRank" or loss == "QuerySoftMax"


struct SplitConstraintsRequest(Copyable, Movable):
    """What the door read of the estimator's constraint parameters, as plain
    values (UNPACK fills it; `split_constraints_text` writes it).

    `monotone_length` is the length of a by-position monotone_constraints,
    or -1. `monotone_features[k]` takes sign `monotone_signs[k]` (1 or -1).
    Group `g` of interaction_constraints is
    `group_features[group_offsets[g]:group_offsets[g + 1]]`. `rows_rule`:
    HistGradientBoosting's fit, grown by scikit-learn's bounded search
    (`TSplitConstraints.rows_rule`). `sets` (lane w1070): that fit with
    scikit-learn's `categorical_features`; column `set_features[k]` is a
    category-set column of `set_counts[k]` fitted categories whose missing
    word is `set_missing[k]` (`TSplitConstraints.set_missing`). The three
    lists are empty in the request a constructor packs (the columns, their
    category counts and their missing codes are the fit's:
    gbdt/gbdt_member.mojo `_sk_sets_request` writes them)."""

    var rows_rule: Bool
    var sets: Bool
    var set_features: List[Int]
    var set_counts: List[Int]
    var set_missing: List[Int]
    var reg_alpha: Float64
    var max_delta_step: Float64
    var monotone_penalty: Float64
    var monotone_length: Int
    var monotone_features: List[Int]
    var monotone_signs: List[Int]
    var group_offsets: List[Int]
    var group_features: List[Int]
    # (lane w1074) LightGBM's monotone_constraints_method as its code
    # (MONOTONE_METHOD_*), read with monotone_constraints only
    var monotone_method: Int
    # (lane w1074) CatBoost's rsm: the share of the features drawn anew at
    # each split selection; 1.0 draws nothing. `draw_seed` is the fit's seed,
    # which keys the draws (`split_feature_draw.mojo`)
    var rsm: Float64
    var draw_seed: Int
    # (lane w1089d) CatBoost's model_size_reg, read only when `sized`: the
    # request string carries it as one word more
    # (`split_constraints_text.mojo`, the format's `R`)
    var sized: Bool
    var model_size_reg: Float64

    def __init__(out self):
        self.rows_rule = False
        self.sets = False
        self.set_features = List[Int]()
        self.set_counts = List[Int]()
        self.set_missing = List[Int]()
        self.reg_alpha = 0.0
        self.max_delta_step = 0.0
        self.monotone_penalty = 0.0
        self.monotone_length = -1
        self.monotone_features = List[Int]()
        self.monotone_signs = List[Int]()
        self.group_offsets = List[Int]()
        self.group_features = List[Int]()
        self.monotone_method = MONOTONE_METHOD_BASIC
        self.rsm = 1.0
        self.draw_seed = 0
        self.sized = False
        self.model_size_reg = 0.0

    def group_count(self) -> Int:
        return len(self.group_offsets) - 1 if len(self.group_offsets) > 0 else 0

    def draws(self) -> Bool:
        """Whether the fit draws features at each split selection."""
        return self.rsm < 1.0

    def constrains(self) -> Bool:
        """Whether the fit carries a constraint proper (a value bound, an
        allowed set, the L1 penalty or the step limit): what `active` was
        before a draw could make a request active too."""
        return (
            self.reg_alpha > 0.0
            or self.max_delta_step > 0.0
            or len(self.monotone_features) > 0
            or self.group_count() > 0
            or self.sets
        )

    def active(self) -> Bool:
        """Whether the fit sends a request string (else none is sent and the
        fit is the unconstrained one): a constraint, the draw, or (lane
        w1089d) model_size_reg given."""
        return self.constrains() or self.draws() or self.sized

    def has_tail(self) -> Bool:
        """Whether the string carries the three words after the groups (the
        method, the draw's share and its seed): only a request that sets one
        of them (or, lane w1089d, model_size_reg, whose word follows them)
        writes them, so every other request's string is the string it was."""
        return self.draws() or self.sized or (
            self.monotone_method != MONOTONE_METHOD_BASIC
            and len(self.monotone_features) > 0
        )


def _bits_text(value: Float64) -> String:
    # nonnegative finite values only (the door refused the rest), so the
    # sign bit is clear and the bits fit a signed Int
    return String(Int(bitcast[DType.uint64](value)))


def split_constraints_text(request: SplitConstraintsRequest) -> String:
    """The request string of an ACTIVE request (see the module docstring)."""
    var version = SPLIT_CONSTRAINTS_TEXT_VERSION
    if request.rows_rule:
        version = SPLIT_CONSTRAINTS_TEXT_ROWS_RULE
    if request.sets:
        version = SPLIT_CONSTRAINTS_TEXT_SETS
    var text = String(version)
    text += " " + _bits_text(request.reg_alpha)
    text += " " + _bits_text(request.max_delta_step)
    text += " " + _bits_text(request.monotone_penalty)
    text += " " + String(request.monotone_length)
    text += " " + String(len(request.monotone_features))
    for k in range(len(request.monotone_features)):  # driver-loop: over the constrained features (once per fit)
        text += " " + String(request.monotone_features[k])
        text += " " + String(request.monotone_signs[k])
    var groups = request.group_count()
    text += " " + String(groups)
    for g in range(groups):  # driver-loop: over the interaction groups (once per fit)
        var first = request.group_offsets[g]
        var last = request.group_offsets[g + 1]
        text += " " + String(last - first)
        for k in range(first, last):  # driver-loop: over one group's features
            text += " " + String(request.group_features[k])
    if request.sets:
        text += split_constraints_sets_tail(request.set_features, request.set_counts, request.set_missing)
    elif request.has_tail():
        # (lane w1074) T Q S: the method's code, the draw's share by its
        # Float64 bits, the fit's seed (a format-1 request only: a
        # category-set fit takes neither word)
        text += " " + String(request.monotone_method)
        text += " " + _bits_text(request.rsm)
        text += " " + String(request.draw_seed)
        if request.sized:
            # (lane w1089d) R: model_size_reg by its Float64 bits, written
            # only by a request that gives it
            text += " " + _bits_text(request.model_size_reg)
    return text^


def split_constraints_text_sets(text: String) -> Bool:
    """(lane w1070) Whether a fit's request string is format 3 (a fit with
    category-set columns), from its first word alone: what an admission that
    runs before the string is read asks (the stage options', on both
    columns). One prefix test, once per fit."""
    return text.startswith(String(SPLIT_CONSTRAINTS_TEXT_SETS) + " ")


def split_constraints_sets_tail(features: List[Int], counts: List[Int], missing: List[Int]) -> String:
    """(lane w1070) The words of a format-3 request after its groups, with
    their leading space: ` S (feature count missing){S}`. One body for the
    packer (no column yet: " 0") and for the fit, which writes its own columns
    in the packed tail's place. Once per fit."""
    var text = String(" ") + String(len(features))
    for k in range(len(features)):  # driver-loop: over the fit's category-set columns (once per fit)
        text += " " + String(features[k]) + " " + String(counts[k]) + " " + String(missing[k])
    return text^


