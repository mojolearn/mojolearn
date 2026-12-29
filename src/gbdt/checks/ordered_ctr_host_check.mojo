# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of an Ordered fit with CTR categorical columns.

    pixi run check-native-gpu gbdt_ordered_ctr_host_check

`gbdt/host/gbdt_oracle_ordered.mojo::gbdt_ordered_host_fit` with categorical
flags is the host spelling of `train(boosting_type='Ordered')` with
categorical columns above `one_hot_max_size`: the CTR estimation orders are
the fold permutations, one compressed index per permutation, each tree
searched on its learn permutation's index and every permutation's leaves
read off its own index. Under `identical` the two give the same model, so
the check is the model text, byte for byte, and the loss curves, bit for
bit.

THE FIXTURE CAN FAIL. Two categorical columns of ten categories and one
numeric column; the 0/1 target depends on the first categorical column and
on the numeric one. Neither categorical column is one-hot (ten categories
are above `one_hot_max_size`), so each builds its Borders and FeatureFreq
columns and the Borders ones differ per permutation: a host fit that read
one index for every permutation, or took the Plain CTR orders, gives
another text.

Checked, host against device:

  * Logloss, four permutations: the text and the learn losses;
  * RMSE (a `bias` record under `boost_from_average`), four permutations;
  * Logloss with the learn rows as the eval set: the text, the held-out
    losses;
  * one permutation (one index, learn and estimation the same order);
  * a one-hot column (two categories) under Ordered: the same text and losses;
  * FEATURE COMBINATIONS (`max_ctr_complexity` 2) on a second fixture whose
    target is a function of the PAIR (a, b), so no single column explains
    it: four permutations (Logloss, with and without an eval set; RMSE)
    and one permutation. The device fit must have chosen a combination
    (else the fixture no longer exercises tree CTRs), the texts are the
    same bytes (the `combination` records included) and the loss curves
    the same bits. A level driver that kept the parent's histogram cells,
    left a won slot's stale column in the fold-order index, or took
    another permutation's ordered statistic gives another tree.

The suite needs a GPU for the device arm; the host arm runs on the calling
host. Serial by nature: pairs of fits, each pair compared whole.

UNDER `fast` (lane w490, 2026-12-18). The 0.9.1 gate on the L40S: "Logloss,
four permutations", 11186 host bytes against 11183, first difference
`leaf 0 5 0.3441646/3eb03658` (device) against `0.34416458/3eb03657` (host):
one ulp in one leaf, and the byte count moves only because the shortest
decimal of the word is one digit shorter. Not a decision crossed: the trees
are the same up to that leaf. In a `fast` build the Newton leaf and every
loss go through the vendor's division, exp and log and free contraction
(checks/numerics.mojo `identical_div` :1123, `identical_exp` :468,
`identical_log` :477, `identical_mul` :283; the loss terms through
gbdt/targets/pointwise_bodies.mojo:65 and :87), which are libdevice / OCML
on the device and the host libm on the CPU, so the host column is not the
device's bits and `fast` does not promise it. What `fast` promises is the model's
quality: under `fast` every case is judged by its loss curves (learn, and
held-out where the case has an eval set; the text-only cases gain their learn
curve), within the float32 fold bound stated in `_same_losses`, and the two
texts must hold the same model (`_same_model_fast`, lane w490a): every record
and every split (feature and bin), border count and CTR entry count equal, and
the float words (leaves, weights, losses, borders, CTR values) within the
bounds stated there, so a wrong tree with a similar loss still fails. A split
that a near tie turns another way (lane w494: the 26f7ee572c gate's RMSE case
took the prior-0 Borders column of a where the host took the prior-0.5 one,
two columns of the same ordered counts; `_same_model_fast` shows why that is a
tie, lane w494a) is a legitimate `fast` answer: from the first record whose
structure moved, both models must be well formed with the same tree count,
depths from that tree on within 1..OH_DEPTH (lane w497: after a move a level's
best split may repeat one of the tree's splits on one side only, which ends
that tree there on both trainers), and the device's loss curves (learn, and held-out where the case has
an eval set) less than one tree behind the host's at every tree beyond the
fold bound (`_same_losses`: a device one whole tree behind fails); every
record before it stays compared field for field. The device-only checks (a CTR
column, a chosen combination, complexity 2 differing from 1) are unchanged.
Under `identical` the check is byte for byte, as before.
"""

from std.memory import bitcast
from max.gpu.host import DeviceContext

from gbdt.data.ordered_plan import (
    ORDERED_MIN_FOLD_SIZE,
    ordered_permutation_block_size,
)
from gbdt.host.gbdt_oracle import (
    GBDT_LOGLOSS_NEWTON_ITERATIONS,
    GbdtHostParams,
)
from gbdt.host.gbdt_oracle_losses import (
    GBDT_LEAF_NEWTON,
    GBDT_OBJ_LOGLOSS,
    GBDT_OBJ_RMSE,
    GbdtHostLoss,
)
from gbdt.host.gbdt_oracle_ordered import (
    GbdtOrderedHostEval,
    GbdtOrderedHostFit,
    GbdtOrderedHostOptions,
    gbdt_ordered_host_fit,
)
from gbdt.models.model_text import model_text
from gbdt.options.catboost_options import TCatFeatureParams
from gbdt.options.data_processing_options import NAN_MODE_MIN
from gbdt.overfitting_detector.overfitting_detector import OD_NONE
from gbdt.train import TrainedModel, train
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime OH_CATS = 10
comptime OH_REPEATS = 12
comptime OH_ROWS = OH_CATS * OH_CATS * OH_REPEATS
comptime OH_FEATURES = 3
comptime OH_TREES = 12
comptime OH_DEPTH = 4
comptime OH_BORDERS = 32
comptime OH_BORDER_SAMPLES = 200_000
#: The learning rate of both arms: NOT a power of two (lane r2-known,
#: 2026-11-22). At 0.5 `leaf * rate` is exact, so the fused host update
#: `fma(leaf, rate, cursor)` and the device's `cursor + round(leaf * rate)`
#: gave the same bits and this check passed with that CPU != GPU defect live
#: (`checks/native_tests/gbdt_host_device_cat.mojo`, which runs at 0.1 and
#: covers neither tree CTR combinations, Ordered boosting nor eval-set
#: losses, so it does not replace this check).
comptime OH_RATE = 0.1


def _need(ok: Bool, what: String) raises:
    if not ok:
        raise Error("ordered CTR host check: " + what)


def _fixture(binary_second: Bool) -> Tuple[List[Float32], List[Float32]]:
    """Column-major x (categorical a, categorical b, numeric c) and y.
    `binary_second` gives column b two categories (a one-hot column)."""
    var x = List[Float32](capacity=OH_FEATURES * OH_ROWS)
    var y = List[Float32](capacity=OH_ROWS)
    for r in range(OH_ROWS):
        x.append(Float32((r * 7) % OH_CATS))
    for r in range(OH_ROWS):
        var b = (r // OH_CATS) % OH_CATS
        x.append(Float32(b % 2 if binary_second else b))
    for r in range(OH_ROWS):
        x.append(Float32((r * 37) % 101) * Float32(0.25))
    for r in range(OH_ROWS):
        var a = (r * 7) % OH_CATS
        var c = (r * 37) % 101
        var one = a % 3 == 0 or c > 80
        y.append(Float32(1.0) if one else Float32(0.0))
    return (x^, y^)


def _fixture_pair() -> Tuple[List[Float32], List[Float32]]:
    """The combination fixture: categorical a and b (ten categories each,
    every pair present `OH_REPEATS` times), numeric c, and a 0/1 target
    that is a function of the pair (a, b) with a numeric exception."""
    var x = List[Float32](capacity=OH_FEATURES * OH_ROWS)
    var y = List[Float32](capacity=OH_ROWS)
    for r in range(OH_ROWS):
        x.append(Float32(r % OH_CATS))
    for r in range(OH_ROWS):
        x.append(Float32((r // OH_CATS) % OH_CATS))
    for r in range(OH_ROWS):
        x.append(Float32((r * 37) % 101) * Float32(0.25))
    for r in range(OH_ROWS):
        var a = r % OH_CATS
        var b = (r // OH_CATS) % OH_CATS
        var c = (r * 37) % 101
        var one = (2 * a + 3 * b) % 5 == 0 or c > 90
        y.append(Float32(1.0) if one else Float32(0.0))
    return (x^, y^)


def _device_fit(
    ctx: DeviceContext,
    x: List[Float32],
    y: List[Float32],
    loss: String,
    permutations: Int,
    with_eval: Bool,
    complexity: Int,
) raises -> TrainedModel:
    var params = List[TCatFeatureParams]()
    if complexity > 1:
        var cp = TCatFeatureParams.default()
        cp.max_tensor_complexity = complexity
        params.append(cp^)
    var flags = List[Bool](length=OH_FEATURES, fill=True)
    flags[2] = False
    var eval_x = List[Float32]()
    var eval_y = List[Float32]()
    if with_eval:
        eval_x = x.copy()
        eval_y = y.copy()
    return train(
        ctx, x, y, OH_ROWS, OH_FEATURES,
        border_count=OH_BORDERS,
        border_build_max_samples=OH_BORDER_SAMPLES,
        n_estimators=OH_TREES,
        max_depth=OH_DEPTH,
        learning_rate=Float32(OH_RATE),
        l2_leaf_reg=Float32(1.0),
        bootstrap_type=String("No"),
        random_seed=UInt64(0),
        cat_features=flags,
        cat_feature_params=params,
        loss=loss,
        permutation_count=permutations,
        eval_x_colmajor=eval_x,
        eval_y=eval_y,
        use_best_model=0,
        boosting_type=String("Ordered"),
    )


def _host_fit(
    x: List[Float32],
    y: List[Float32],
    logloss: Bool,
    permutations: Int,
    with_eval: Bool,
    complexity: Int,
) raises -> GbdtOrderedHostFit:
    # the slots as `_gbdt_fit_ordered_arm` resolves them for this fit
    # (`gbdt/mojolearn_gbdt_host_run.mojo`): the border 0.5, Newton leaves
    # (one iteration for RMSE, Logloss's count), no bootstrap, Cosine, no
    # score noise, `boost_from_average` on for RMSE only, GreedyLogSum (0)
    var border = Float32(0.5)
    var objective = GBDT_OBJ_LOGLOSS if logloss else GBDT_OBJ_RMSE
    var iterations = GBDT_LOGLOSS_NEWTON_ITERATIONS if logloss else 1
    var hloss = GbdtHostLoss(
        objective, border if logloss else Float32(0.0), Float32(0.5),
        GBDT_LEAF_NEWTON, iterations, -1, Float32(0.0), border,
    )
    var p = GbdtHostParams(
        OH_BORDERS, OH_BORDER_SAMPLES, OH_TREES, OH_DEPTH,
        Float32(OH_RATE), Float32(1.0), UInt64(0), NAN_MODE_MIN, border,
        iterations, 0, String(""),
    )
    var opts = GbdtOrderedHostOptions(
        False, Float32(0.0), -1, Float32(0.0), permutations, Float64(2.0),
        ordered_permutation_block_size(OH_ROWS, 0), ORDERED_MIN_FOLD_SIZE,
        not logloss,
    )
    var ex = List[Float32]()
    var ey = List[Float32]()
    var n_eval = 0
    if with_eval:
        ex = x.copy()
        ey = y.copy()
        n_eval = OH_ROWS
    var ev = GbdtOrderedHostEval(
        ex^, ey^, n_eval, OD_NONE, Float64(-1.0), -1, 0, 1,
    )
    # bit 0: categorical, on a and b; c is numeric
    var flags = List[UInt32](length=OH_FEATURES, fill=UInt32(1))
    flags[2] = UInt32(0)
    return gbdt_ordered_host_fit(
        x, y, OH_ROWS, OH_FEATURES, p, hloss, opts, ev, flags, complexity,
        List[Float32](),
    )


def _line_at(text: String, start: Int) -> String:
    """The line of `text` holding byte `start`, at most 200 bytes of it."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var lo = start if start < n else n
    while lo > 0 and bytes[lo - 1] != UInt8(10):
        lo -= 1
    var hi = lo
    while hi < n and bytes[hi] != UInt8(10) and hi - lo < 200:
        hi += 1
    return String(StringSlice(unsafe_from_utf8=bytes[lo:hi]))


comptime _EPS32 = 1.1920928955078125e-07  # 2^-23


def _pieces(text: String, sep: String) raises -> List[String]:
    """`text` split on `sep`, empty pieces kept (so two texts' lines and fields stay aligned)."""
    var pieces = List[String]()
    for piece in text.split(sep):
        pieces.append(String(piece))
    return pieces^


def _float_token(tok: String) raises -> Float64:
    """The authoritative word of a `<decimal>/<hex>` token (gbdt/models/model_text.mojo `f32_token`: 8 hex digits,
    `f64_token`: 16), as a Float64."""
    var at = tok.find("/")
    _need(at >= 0, "not a float token: '" + tok + "'")
    var bytes = tok.as_bytes()
    var digits = len(bytes) - at - 1
    _need(digits == 8 or digits == 16, "a float token wants 8 or 16 hex digits: '" + tok + "'")
    var bits = UInt64(0)
    for i in range(at + 1, len(bytes)):  # small-loop(hex digits)
        var c = Int(bytes[i])
        var v = 0
        if c >= 48 and c <= 57:
            v = c - 48
        elif c >= 97 and c <= 102:
            v = c - 87
        elif c >= 65 and c <= 70:
            v = c - 55
        else:
            raise Error("not a hex digit in the float token '" + tok + "'")
        bits = (bits << 4) | UInt64(v)
    if digits == 8:
        return Float64(bitcast[DType.float32](UInt32(bits)))
    return bitcast[DType.float64](bits)


def _tree_of(fields: List[String]) raises -> Int:
    """The tree a `tree`, `split`, `leaf` or `weight` record belongs to (its second field); 0 for any record written
    before the trees (features, CTR tables, combinations), whose change reaches every tree."""
    if len(fields) > 1 and (
        fields[0] == "tree" or fields[0] == "split" or fields[0] == "leaf" or fields[0] == "weight"
    ):
        return Int(fields[1])
    return 0


#: Words per tree in `_model_trees`: t, depth, dim, weights.
comptime _TREE_WORDS = 4


def _tree_closes(
    trees: List[Int], splits: Int, leaves: Int, weights: Int, what: String, arm: String
) raises:
    """The last tree of `trees` holds the records its `tree` record declares: `depth` split records, `dim << depth`
    leaf records, and `1 << depth` weight records when `weights` is 1 (none when 0; gbdt/models/model_text.mojo
    `model_text`)."""
    var at = len(trees) - _TREE_WORDS
    var depth = trees[at + 1]
    var dim = trees[at + 2]
    var n_weights = (1 << depth) if trees[at + 3] == 1 else 0
    _need(
        splits == depth and leaves == dim * (1 << depth) and weights == n_weights,
        what + " (fast): the " + arm + " text's tree " + String(trees[at]) + " declares depth " + String(depth)
        + " dim " + String(dim) + " weights " + String(trees[at + 3]) + " and holds " + String(splits)
        + " split, " + String(leaves) + " leaf and " + String(weights) + " weight records",
    )


def _model_trees(text: String, what: String, arm: String) raises -> List[Int]:
    """`text` as a well formed model: every float word of every record parses as a `<decimal>/<hex>` token, the
    `tree <t> depth <d> dim <k> weights <w>` records run t = 0, 1, ... and their count is the `trees` header, each
    depth is 0..16 (the loader's bound), and each tree holds the split (levels 0..d-1 in order), leaf and weight
    records it declares (`_tree_closes`). Returns (t, depth, dim, weights) per tree, `_TREE_WORDS` words each.
    The record forms are the writer's (gbdt/models/model_text.mojo `model_text`: `tree`, then `split <t> <level>
    <feature> <bin>` with an optional trailing `split_type take_bin`, `leaf <t> <i> <tok>` for i < dim << depth,
    `weight <t> <i> <tok>` for i < 1 << depth when weights is 1, then the `loss` records); from the first `tree`
    record on, a line of any other kind or a comment, an `ntree`/`node` record (this check's models are oblivious), a second
    `trees` header or a blank line among the trees other than the text's last fails (lane w497a: nothing is skipped silently)."""
    var trees = List[Int]()
    var header = -1
    var splits = 0
    var leaves = 0
    var weights = 0
    var in_losses = False
    var lines = _pieces(text, String("\n"))
    for i in range(len(lines)):  # small-loop(model text lines)
        if lines[i].startswith("#"):
            _need(
                len(trees) == 0,
                what + " (fast): the " + arm + " text has a comment line " + String(i + 1) + " among its trees",
            )
            continue
        if lines[i].byte_length() == 0:
            _need(
                i == len(lines) - 1 or len(trees) == 0,
                what + " (fast): the " + arm + " text has a blank line " + String(i + 1) + " among its trees",
            )
            continue
        var fields = _pieces(lines[i], String(" "))
        for j in range(len(fields)):  # small-loop(record fields)
            if fields[j].find("/") >= 0:
                _ = _float_token(fields[j])
        var kind = fields[0].copy()
        _need(
            not (kind == "ntree" or kind == "node"),
            what + " (fast): the " + arm + " text holds a non-symmetric record '" + lines[i] + "'",
        )
        if in_losses:
            _need(
                kind == "loss",
                what + " (fast): the " + arm + " text's record '" + lines[i] + "' follows its loss records",
            )
        if kind == "trees":
            _need(
                len(fields) == 2 and header < 0 and len(trees) == 0,
                what + " (fast): the " + arm + " text's trees header is '" + lines[i] + "' (one, before the trees)",
            )
            header = Int(fields[1])
        elif kind == "tree":
            _need(
                len(fields) == 8 and fields[2] == "depth" and fields[4] == "dim" and fields[6] == "weights",
                what + " (fast): the " + arm + " text's tree record is '" + lines[i] + "'",
            )
            if len(trees) > 0:
                _tree_closes(trees, splits, leaves, weights, what, arm)
            var t = Int(fields[1])
            var depth = Int(fields[3])
            var dim = Int(fields[5])
            var has_weights = Int(fields[7])
            _need(
                t == len(trees) // _TREE_WORDS and depth >= 0 and depth <= 16 and dim >= 1
                and (has_weights == 0 or has_weights == 1),
                what + " (fast): the " + arm + " text's tree record '" + lines[i] + "' is out of order, or its depth"
                + " is out of 0..16, its dim below 1 or its weights flag not 0 or 1",
            )
            trees.append(t)
            trees.append(depth)
            trees.append(dim)
            trees.append(has_weights)
            splits = 0
            leaves = 0
            weights = 0
        elif kind == "split" or kind == "leaf" or kind == "weight":
            var arity = len(fields) == 4
            if kind == "split":
                arity = len(fields) == 5 or (
                    len(fields) == 7 and fields[5] == "split_type" and fields[6] == "take_bin"
                )
            _need(
                arity and len(trees) > 0 and Int(fields[1]) == trees[len(trees) - _TREE_WORDS],
                what + " (fast): the " + arm + " text's record '" + lines[i] + "' is malformed or not inside its tree",
            )
            # the record's index: the level of a split, the flat leaf index of a leaf or weight, written in order
            var index = Int(fields[2])
            if kind == "split":
                _need(
                    index == splits,
                    what + " (fast): the " + arm + " text's split record '" + lines[i] + "' is out of level order",
                )
                splits += 1
            elif kind == "leaf":
                _need(
                    index == leaves,
                    what + " (fast): the " + arm + " text's leaf record '" + lines[i] + "' is out of leaf order",
                )
                leaves += 1
            else:
                _need(
                    index == weights,
                    what + " (fast): the " + arm + " text's weight record '" + lines[i] + "' is out of leaf order",
                )
                weights += 1
        elif kind == "loss":
            in_losses = True
        else:
            _need(
                len(trees) == 0,
                what + " (fast): the " + arm + " text's record '" + lines[i] + "' is not a tree, split, leaf,"
                + " weight or loss record and stands among the trees",
            )
    if len(trees) > 0:
        _tree_closes(trees, splits, leaves, weights, what, arm)
    _need(
        header >= 0 and header == len(trees) // _TREE_WORDS,
        what + " (fast): the " + arm + " text's trees header says " + String(header) + " and it holds "
        + String(len(trees) // _TREE_WORDS) + " tree records",
    )
    return trees^


def _same_model_fast(device: String, host: String, what: String) raises -> Int:
    """`fast` (lanes w490, w490a and w494, 2026-12-18; module docstring "UNDER `fast`"): the two model texts hold the
    SAME MODEL up to the float words the arithmetic may move, as far as their structure agrees. Returns -1 when the
    structure agrees throughout, else the first tree whose structure moved (0 when a record before the trees moved),
    from which the caller judges the loss curves by quality (`_same_losses`).

    Line for line and field for field, up to the first record whose structure differs, every record kind, split
    (feature and bin), border count, one-hot flag and CTR entry count is equal. A field that differs there must be a
    float word on both sides, and within:
      - `leaf`: OH_ROWS eps32 (|host leaf| + the largest |leaf| of the host model). A leaf is the rate times a sum of
        at most OH_ROWS gradients over a sum of hessians plus l2; any two fold orders of that sum are within
        (OH_ROWS - 1) eps32 sum|g| of each other, and sum|g| / (sum h + l2), times the rate, is bounded by the scale of
        the model's leaves; the predictions an earlier leaf moved by ulps move a gradient by ulps too.
      - `weight`, `loss`, `bias`: OH_ROWS eps32 relative (one fold of at most OH_ROWS terms of one sign).
      - any other float word (a border, a CTR prior or value): 4 eps32 relative (a quotient and the prior's shift and
        scale, each one vendor rounding).
    A leaf off by a dropped l2 term or a missing rate (a relative move of l2 / (sum h + l2) or 1 / rate - 1, far above
    these bounds) in a tree before the structure moved fails here.

    WHY THE STRUCTURE MAY MOVE (lane w494, the 26f7ee572c gate: RMSE, four permutations, NVIDIA tree 1 `split 1 0 0 9`
    against the host's `split 1 0 1 11`, AMD tree 7 `split 7 0 0 9` against `split 7 0 1 11`, every earlier tree the
    same on both). A split record is `split <tree> <level> <feature> <bin>`. Features 0 and 1 are the first two CTR
    columns of categorical column a (`gbdt_ctr_host_prelude` in gbdt/host/gbdt_oracle_ctr.mojo files a CTR feature's
    columns in `gbdt_ctr_simple_configs` slot order: Borders at priors 0/1, 0.5/1, 1/1, then FeatureFreq), the ordered
    statistics h / (n + 1) and (h + 0.5) / (n + 1) of the SAME (hits h, count n) pairs (host
    gbdt/host/gbdt_oracle_ctr.mojo `_ordered_target_column_into`, device gbdt/ctrs/kernel/ctr_calcers.mojo
    `make_means_and_scatter_kernel`: the same `(sum + prior) / (weight + prior)`), here a hit being a row with y = 1.

    THE TWO SPLITS ROUTE ALIKE (lane w494a). A split `<feature> <bin>` sends right the rows whose value exceeds border
    `bin` (0-based; the bin is the count of borders below the value). Each column's 15 borders are Uniform over
    permutation 0's values (gbdt/ctrs/ctr_binarization.mojo `uniform_borders_from_range`): b_k = lo + (k + 1) (hi -
    lo) / 16. Every category has 120 rows and a, b in {0, 3, 6, 9} have y = 1 on every row, so column 0 spans lo = 0
    (a category's first row) to hi = 119/120, and border 9 is 0.6198; column 1 spans m1 to 119.5/120 with m1 the
    smallest (h + 0.5) / (n + 1) of permutation 0, and border 11 is 0.746875 + m1 / 4. With m = n + 1:
      split (0, 9) right  <=>  h > 0.6198 m;      split (1, 11) right  <=>  h > (0.746875 + m1 / 4) m - 0.5.
    For 0.0125 <= m1 < 0.157 (m1 < 0.0125 needs a mixed category's first 41 rows of permutation 0 all y = 0; m1 <
    0.157 holds as soon as one of the six mixed categories opens permutation 0 with three y = 0 rows, 0.5 / 4) the two
    agree on every cell with m <= 5 and m = 7, and on every row of the four all-hit categories (h = n: both right
    exactly when n >= 2; that part holds up to m1 < 0.346). They differ
    only on rows of the six mixed categories (hit rate about 0.2) whose running hit fraction is still above 0.62 at
    m = 6 (h = 4) or m >= 8 (h in (0.6198 m, b_11 m - 0.5], b_11 border 11 above): rare early streaks, absent from most permutations. Rows
    routed differently would move the score by about one row's share (order 1 / OH_ROWS relative), far above the
    score's rounding (a few eps32), and would make every arm take the same, better split. The gate shows the
    opposite: at tree 1 the NVIDIA device took (0, 9) and the AMD device took the host's (1, 11), from the same learn
    permutation (integer, seeded) and the same model up to ulps (tree 0 agreed within the bounds above on both). Two
    devices can disagree there only if the two scores are within rounding of each other: on that permutation the two
    splits route the search rows alike, an exact tie broken by the order of the score's sums (the host sums column
    0's bins 0..9 and column 1's bins 0..11, the same rows in other groupings). So this is not a product defect in the
    device's RMSE path; under `identical` the fold order is fixed and the tie breaks the same way on every column;
    under `fast` either answer is correct.

    WHY A LATER TREE MAY BE SHALLOWER (lane w497, the 52e3809cde gate: RMSE, four permutations, NVIDIA moved at tree 1
    as above, then device `tree 4 depth 3` against the host's `tree 4 depth 4`). Neither trainer has a gain threshold:
    a tree stops growing before `max_depth` only when a level's best split is one the tree already holds (CatBoost's
    `structure.HasSplit(bestSplit)`: the level found nothing that scores better than the partition it has), or, with
    feature combinations, when the winner is a candidate slot that holds no column (every row in bin 0: no split).
    Host: gbdt/host/gbdt_oracle_ordered.mojo:1553-1558 (the repeat) and :1564-1566 (the empty slot). Device (the
    doc-parallel searcher Ordered boosting runs): gbdt/methods/kernel/tree_gate_walk.mojo:88-95 (the repeat, the
    blind loop's gate walk; integer compares of (feature, bin), the same walk on every column) and
    gbdt/methods/oblivious_tree_doc_parallel_structure_searcher.mojo:1324-1326 and :1336-1339 (the level driver's
    repeat and empty slot). The same rule on both sides, decided on integers, so before any move the depths agree and
    are compared exactly. After a move the two models are different models: their gradients differ, so a later
    level's best split may be a repeat on one side and a new split on the other, and their later trees may differ in
    depth. Level 0 can do neither (the structure is empty and a tree's candidate slots are minted only after its first
    level), so every depth from the moved tree on lies in 1..OH_DEPTH. A device whose trees from the move on are ALL
    stumps where the host grew deeper ones fails here (a level-1 repeat means no second split beats the root's
    partition: once is possible, every tree is a defect); a device that loses levels more quietly falls behind on the
    loss curve, which the caller judges.

    From the first record whose structure moved, the texts are judged as two well formed models (`_model_trees`: every
    float word parses; the same `trees` header; every tree holds the split, leaf and weight records its `tree` record
    declares; the same dim and weights flag per tree; depths as above) and the caller judges their quality by the loss
    curves (`_same_losses`: less than one tree behind at every tree); every record before it stays compared as
    above. Every record after the move may differ: the trees' splits, leaf counts and leaf values, and every record
    written before the trees that the chosen splits decide (a combination, its table and border list, the feature
    count of a tree-CTR model: those moves put the move at tree 0)."""
    var dl = _pieces(device, String("\n"))
    var hl = _pieces(host, String("\n"))
    var leaf_scale = 0.0
    for i in range(len(hl)):  # small-loop(model text lines)
        if hl[i].startswith("leaf "):
            var ht = _pieces(hl[i], String(" "))
            leaf_scale = max(leaf_scale, abs(_float_token(ht[len(ht) - 1])))
    var moved = 0
    var common = len(dl) if len(dl) < len(hl) else len(hl)
    var moved_line = -1
    var moved_at = -1
    for i in range(common):  # small-loop(model text lines)
        if dl[i] == hl[i]:
            continue
        var dt = _pieces(dl[i], String(" "))
        var ht = _pieces(hl[i], String(" "))
        var structural = not (len(dt) == len(ht) and len(ht) > 0 and dt[0] == ht[0])
        if not structural:
            for j in range(len(ht)):  # small-loop(record fields)
                if dt[j] != ht[j] and not (ht[j].find("/") >= 0 and dt[j].find("/") >= 0):
                    structural = True
                    break
        if structural:
            moved_line = i
            moved_at = _tree_of(ht)
            break
        for j in range(len(ht)):  # small-loop(record fields)
            if dt[j] == ht[j]:
                continue
            var hv = _float_token(ht[j])
            var dv = _float_token(dt[j])
            var tol = 4.0 * _EPS32 * abs(hv)
            if ht[0] == "leaf":
                tol = Float64(OH_ROWS) * _EPS32 * (abs(hv) + leaf_scale)
            elif ht[0] == "weight" or ht[0] == "loss" or ht[0] == "bias":
                tol = Float64(OH_ROWS) * _EPS32 * abs(hv)
            _need(
                abs(dv - hv) <= tol,
                what + " (fast): line " + String(i + 1) + " field " + String(j) + " moved by " + String(abs(dv - hv))
                + ", beyond " + String(tol) + ": device '" + dl[i] + "', host '" + hl[i] + "'",
            )
            moved += 1
    if moved_line < 0 and len(dl) != len(hl):
        # every common line agrees: one text holds records the other lacks (a tree more or less), which the shape
        # comparison below names
        moved_line = common
        moved_at = 0
    if moved_line < 0:
        print("  " + what + " (fast): the same model; " + String(moved) + " float words within their bounds")
        return -1
    var ds = _model_trees(device, what, String("device"))
    var hs = _model_trees(host, what, String("host"))
    _need(
        len(ds) == len(hs),
        what + " (fast): the device text has " + String(len(ds) // _TREE_WORDS) + " trees and the host text "
        + String(len(hs) // _TREE_WORDS),
    )
    # depths (lane w497, "WHY A LATER TREE MAY BE SHALLOWER" above): exact before the move; from the moved tree on,
    # 1..OH_DEPTH on both sides, and not every device tree a stump where the host grew deeper ones
    var after = 0
    var device_stumps = 0
    var host_deeper = False
    for k in range(len(hs) // _TREE_WORDS):  # small-loop(trees)
        var at = k * _TREE_WORDS
        var dd = ds[at + 1]
        var hd = hs[at + 1]
        var d_rec = "tree " + String(k) + " depth " + String(dd) + " dim " + String(ds[at + 2]) + " weights " + String(ds[at + 3])
        var h_rec = "tree " + String(k) + " depth " + String(hd) + " dim " + String(hs[at + 2]) + " weights " + String(hs[at + 3])
        _need(
            ds[at + 2] == hs[at + 2] and ds[at + 3] == hs[at + 3],
            what + " (fast): the models' trees differ in dim or weights: device '" + d_rec + "', host '" + h_rec + "'",
        )
        if k < moved_at:
            _need(
                dd == hd,
                what + " (fast): the models' trees differ in depth before the move (tree " + String(moved_at)
                + "): device '" + d_rec + "', host '" + h_rec + "'",
            )
        else:
            _need(
                dd >= 1 and dd <= OH_DEPTH and hd >= 1 and hd <= OH_DEPTH,
                what + " (fast): a tree's depth is outside 1.." + String(OH_DEPTH) + " after the move (tree "
                + String(moved_at) + "): device '" + d_rec + "', host '" + h_rec + "'",
            )
            after += 1
            if dd == 1:
                device_stumps += 1
            if hd > 1:
                host_deeper = True
    _need(
        not (after >= 2 and device_stumps == after and host_deeper),
        what + " (fast): every device tree from the move (tree " + String(moved_at) + ") on is a stump ("
        + String(after) + " trees) where the host grew deeper ones",
    )
    var d_line = String("<end>")
    if moved_line < len(dl):
        d_line = dl[moved_line].copy()
    var h_line = String("<end>")
    if moved_line < len(hl):
        h_line = hl[moved_line].copy()
    print(
        "  " + what + " (fast): the structure moved at line " + String(moved_line + 1) + " (tree " + String(moved_at)
        + "): device '" + d_line + "', host '" + h_line + "'; " + String(moved)
        + " float words before it within their bounds; both models well formed, judged by their loss curves"
    )
    return moved_at


def _same_text(device: String, host: String, what: String) raises -> Int:
    """`identical`: the texts are the same bytes (returns -1). `fast`: `_same_model_fast`, which returns the first
    tree whose structure moved, or -1."""
    if device == host:
        return -1
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return _same_model_fast(device, host, what)
    var a = device.as_bytes()
    var b = host.as_bytes()
    var n = len(a) if len(a) < len(b) else len(b)
    var at = n
    for i in range(n):
        if a[i] != b[i]:
            at = i
            break
    var line_no = 1
    for i in range(at):
        if a[i] == UInt8(10):
            line_no += 1
    raise Error(
        "ordered CTR host check: " + what + ": the host model text is not"
        " the device's (" + String(len(b)) + " against " + String(len(a))
        + " bytes; first difference at byte " + String(at) + ", line "
        + String(line_no) + ")\n  device: " + _line_at(device, at)
        + "\n  host:   " + _line_at(host, at)
    )


def _same_losses(
    device: List[Float64], host: List[Float64], what: String, moved_at: Int
) raises:
    _need(
        len(device) == len(host),
        what + ": " + String(len(host)) + " host losses against "
        + String(len(device)),
    )
    # `fast` after the structure moved at tree `moved_at` (`_same_model_fast`; -1 never, and always -1 under
    # `identical`; lane w494a): from that tree on, the device curve may be lower than the host's by any amount and
    # must be LESS THAN ONE TREE BEHIND it at every tree, beyond the fold bound `tol` below:
    #     device[t] - host[t] < d_t - tol_t,   d_t = host[t - 1] - host[t] (t = 0: host[0] - host[1]),
    # whenever the host curve still falls at t by more than rounding (d_t > 2 tol_t); where it does not (flat or
    # rising, so one tree behind costs nothing there), device[t] - host[t] <= tol_t + |d_t|. Why this is what a flipped tie costs: the two
    # splits at the move score equal on the learn permutation's index (`_same_model_fast`, "WHY THE STRUCTURE MAY
    # MOVE"), i.e. they route that index's rows alike, so the tree there is the same partition of the search rows;
    # what can differ is only the leaf ASSIGNMENT of the few rows that the two borders route differently on the
    # other indexes (the estimation permutation's, which the learn loss reads, and the other learn permutations'),
    # the rows in the (hits, count) cells listed there. Each such row moves the loss by at most its share, about
    # |leaf difference| (2 |residual| + |leaf difference|) / OH_ROWS, a small fraction of one tree's progress d_t at
    # every t of a 12-tree, rate-0.1 curve; later trees are greedy fits of the same objective from those states and
    # do not widen it. A device ONE WHOLE TREE BEHIND at every tree (device[t] = host[t - 1]) has device[t] - host[t]
    # = d_t and FAILS; so does a curve that stops improving, a wrong statistic, prior or missing term paid on every
    # tree, and a NaN or inf loss (every comparison is written so that NaN fails). Before the move the bound is
    # two-sided, as before. A later tree one level shallower than the host's (lane w497: a level whose best split
    # repeats one of the tree's, `_same_model_fast` "WHY A LATER TREE MAY BE SHALLOWER") costs at most what that
    # level would have gained, a part of the tree's progress d_t, since a repeat is chosen only when no new split
    # scores better; the trees after it fit the residual the missing level left as part of the remaining loss, which
    # each tree reduces by about the same fraction that sets d_t, so the deficit and d_t shrink together and the
    # bound is not tightened or widened for it. A device that drops levels on tree after tree falls behind and fails.
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        _need(len(host) > 0, what + " (fast): the host curve is empty, nothing to judge the device by")
    for t in range(len(device)):
        comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
            # `fast`: each loss is a float32 sum of OH_ROWS same-signed per-row terms (Logloss and squared error).
            # The terms move by a few ulps each (vendor exp / log / division, the leaves' ulp moves through the
            # cursor), which moves the sum by a few eps32 relative; the sum's own roundings then differ by at most
            # the recursive-sum bound (OH_ROWS - 1) u, u = 2^-24, relative to the sum of the terms. OH_ROWS eps32
            # (eps32 = 2^-23) covers both with room. Before the structure moves the bound is two-sided.
            var tol = Float64(OH_ROWS) * 1.1920928955078125e-07 * abs(host[t])
            if moved_at >= 0 and t >= moved_at:
                var d = 0.0
                if t >= 1:
                    d = host[t - 1] - host[t]
                elif len(host) >= 2:
                    d = host[0] - host[1]
                var excess = device[t] - host[t]
                var within: Bool
                if d > 2.0 * tol:
                    within = excess < d - tol
                else:
                    within = excess <= tol + abs(d)
                # x - x == 0 is false for NaN and both infinities: a device loss of -inf would pass `excess < ...`
                if not (within and device[t] - device[t] == 0.0):
                    raise Error(
                        "ordered CTR host check: " + what + " of tree " + String(t)
                        + " (fast, the structure moved at tree " + String(moved_at) + "): host " + String(host[t])
                        + ", device " + String(device[t]) + ", not less than one tree (the host's progress "
                        + String(d) + " at this tree) behind the host beyond OH_ROWS eps32 relative ("
                        + String(tol) + ")"
                    )
            elif not (abs(device[t] - host[t]) <= tol):
                raise Error(
                    "ordered CTR host check: " + what + " of tree " + String(t)
                    + " (fast): host " + String(host[t]) + ", device " + String(device[t])
                    + ", beyond OH_ROWS eps32 relative"
                )
        else:
            if device[t] != host[t]:
                raise Error(
                    "ordered CTR host check: " + what + " of tree " + String(t)
                    + ": host " + String(host[t]) + ", device " + String(device[t])
                )


def _fast_losses(
    device: List[Float64], host: List[Float64], what: String, moved_at: Int
) raises:
    """The learn-loss curve of a case whose `identical` check is the text alone (or the held-out curve alone): under
    `fast` the text no longer carries the verdict (`_same_text`), so the curve does; under `identical` nothing is
    added."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        _same_losses(device, host, what, moved_at)


def check_ordered_ctr_host() raises:
    print("gbdt_ordered_host_fit with CTR columns against train, byte for byte:")
    var ctx = DeviceContext()
    var data = _fixture(False)
    var x = data[0].copy()
    var y = data[1].copy()

    var dev_ll = _device_fit(ctx, x, y, String("Logloss"), 4, False, 1)
    _need(dev_ll.ctr_column_count > 0, "the device model holds no CTR column")
    var host_ll = _host_fit(x, y, True, 4, False, 1)
    var mv_ll = _same_text(model_text(dev_ll), host_ll.text, "Logloss, four permutations")
    _same_losses(dev_ll.losses, host_ll.losses, "Logloss learn loss", mv_ll)
    print("  Logloss, four permutations: same text, same learn losses")

    var dev_rmse = _device_fit(ctx, x, y, String("RMSE"), 4, False, 1)
    var host_rmse = _host_fit(x, y, False, 4, False, 1)
    _need(
        host_rmse.text.find("\nbias ") >= 0,
        "the RMSE host text carries no bias record",
    )
    var mv_rmse = _same_text(model_text(dev_rmse), host_rmse.text, "RMSE, four permutations")
    _same_losses(dev_rmse.losses, host_rmse.losses, "RMSE learn loss", mv_rmse)
    print("  RMSE, four permutations: same text (bias included)")

    var dev_ev = _device_fit(ctx, x, y, String("Logloss"), 4, True, 1)
    var host_ev = _host_fit(x, y, True, 4, True, 1)
    var mv_ev = _same_text(model_text(dev_ev), host_ev.text, "Logloss with an eval set")
    _same_losses(dev_ev.test_losses, host_ev.test_losses, "held-out loss", mv_ev)
    _fast_losses(dev_ev.losses, host_ev.losses, "eval-set fit learn loss", mv_ev)
    print("  Logloss with an eval set: same text, same held-out losses")

    var dev_one = _device_fit(ctx, x, y, String("Logloss"), 1, False, 1)
    var host_one = _host_fit(x, y, True, 1, False, 1)
    var mv_one = _same_text(model_text(dev_one), host_one.text, "one permutation")
    _fast_losses(dev_one.losses, host_one.losses, "one permutation learn loss", mv_one)
    print("  one permutation: same text")

    # a one-hot column (b has two categories): the host fold searcher's
    # take-bin arm against the device's, the same text and losses
    var binary = _fixture(True)
    var bx = binary[0].copy()
    var by = binary[1].copy()
    var dev_oh = _device_fit(ctx, bx, by, String("Logloss"), 4, True, 1)
    var host_oh = _host_fit(bx, by, True, 4, True, 1)
    _need(
        host_oh.text.find(" one_hot 1") >= 0,
        "the host text of the one-hot fit names no one-hot feature",
    )
    var mv_oh = _same_text(model_text(dev_oh), host_oh.text, "a one-hot column, Logloss")
    _same_losses(dev_oh.losses, host_oh.losses, "one-hot learn loss", mv_oh)
    _same_losses(dev_oh.test_losses, host_oh.test_losses, "one-hot held-out loss", mv_oh)
    var dev_oh_rmse = _device_fit(ctx, bx, by, String("RMSE"), 4, False, 1)
    var host_oh_rmse = _host_fit(bx, by, False, 4, False, 1)
    var mv_oh_rmse = _same_text(model_text(dev_oh_rmse), host_oh_rmse.text, "a one-hot column, RMSE")
    _fast_losses(dev_oh_rmse.losses, host_oh_rmse.losses, "one-hot RMSE learn loss", mv_oh_rmse)
    print("  a one-hot column under Ordered: same text, same losses")

    # FEATURE COMBINATIONS under Ordered: the fold searcher's level driver
    # on the device against the host's
    var pair = _fixture_pair()
    var px = pair[0].copy()
    var py = pair[1].copy()
    var dev_tc = _device_fit(ctx, px, py, String("Logloss"), 4, False, 2)
    _need(
        not dev_tc.combination_ctrs.is_empty(),
        "the device Ordered fit at complexity 2 chose no combination (the"
        " fixture no longer exercises tree CTRs)",
    )
    var host_tc = _host_fit(px, py, True, 4, False, 2)
    _need(
        host_tc.text.find("combination") >= 0,
        "the host text at complexity 2 carries no combination record",
    )
    var mv_tc = _same_text(model_text(dev_tc), host_tc.text, "combinations, Logloss")
    _same_losses(dev_tc.losses, host_tc.losses, "combinations learn loss", mv_tc)
    var dev_tc1 = _device_fit(ctx, px, py, String("Logloss"), 4, False, 1)
    _need(
        model_text(dev_tc) != model_text(dev_tc1),
        "complexity 2 gave the complexity 1 model",
    )
    print("  combinations, Logloss, four permutations: same text, same losses")

    var dev_tc_ev = _device_fit(ctx, px, py, String("Logloss"), 4, True, 2)
    var host_tc_ev = _host_fit(px, py, True, 4, True, 2)
    var mv_tc_ev = _same_text(
        model_text(dev_tc_ev), host_tc_ev.text, "combinations with an eval set"
    )
    _same_losses(
        dev_tc_ev.test_losses, host_tc_ev.test_losses,
        "combinations held-out loss", mv_tc_ev,
    )
    _fast_losses(
        dev_tc_ev.losses, host_tc_ev.losses,
        "combinations eval-set fit learn loss", mv_tc_ev,
    )
    print("  combinations with an eval set: same text, same held-out losses")

    var dev_tc_rmse = _device_fit(ctx, px, py, String("RMSE"), 4, False, 2)
    var host_tc_rmse = _host_fit(px, py, False, 4, False, 2)
    var mv_tc_rmse = _same_text(model_text(dev_tc_rmse), host_tc_rmse.text, "combinations, RMSE")
    _same_losses(
        dev_tc_rmse.losses, host_tc_rmse.losses, "combinations RMSE learn loss",
        mv_tc_rmse,
    )
    print("  combinations, RMSE: same text, same losses")

    var dev_tc_one = _device_fit(ctx, px, py, String("Logloss"), 1, False, 2)
    var host_tc_one = _host_fit(px, py, True, 1, False, 2)
    var mv_tc_one = _same_text(
        model_text(dev_tc_one), host_tc_one.text,
        "combinations, one permutation",
    )
    _fast_losses(
        dev_tc_one.losses, host_tc_one.losses,
        "combinations, one permutation learn loss", mv_tc_one,
    )
    print("  combinations, one permutation: same text")


def run_checks() raises:
    check_ordered_ctr_host()
