# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One body for the device and the host stage drivers (gbdt/methods/stage_boosting.mojo,
gbdt/host/gbdt_oracle_stages.mojo; lane w707) of what scikit-learn's GradientBoosting stages do and the learner's
ordinary loop does not. GPU-free.

ONE TREE PER CLASS PER STAGE (more than two classes, in HistGradientBoostingClassifier and in a
GradientBoostingClassifier with a parameter that asks for each class's own tree: gbdt/gbdt_member.mojo
`_sk_fit_config`; scikit-learn 1.9.1 sklearn/ensemble/_gb.py `_fit_stage`, _hist_gradient_boosting/gradient_boosting.py
`fit`). THE MODEL HOLDS SCIKIT-LEARN'S OWN RAW SCORES (lane w1067): one score column a class, K of them, none held at
0, each starting at the log of its class's share less the mean of those logs (gbdt/metrics/optimal_const_for_loss.mojo
`class_starts_of_sums`, centred) and taking its own class's trees and no other's, so decision_function,
staged_decision_function, init_ and an explainer's base value are the model's stored numbers as they are. (Before, the
model kept the learner's MultiClass form, classes - 1 columns with the last class at 0 and its tree taken off every
other column: the same probabilities, raw scores one number a row away from the reference's.)
Class k's tree is fitted on its own gradient y_k - p_k taken at the stage's start.

- p_k is the logistic of THE CLASS MARGIN r_k - log(sum over j != k of exp(r_j)) (`stage_class_margin`), so class k's
  gradient y_k - p_k, its Hessian p_k (1 - p_k) and its Newton leaf are the learner's own Logloss statements at that
  margin with target (y == k): no second copy of a gradient, a histogram or a leaf solver.
- scikit-learn's leaf is that Newton step times the learning rate, and in the GradientBoosting pair times (K - 1) / K
  too (`stage_class_rate`).
- Class k's leaf values go to column k and to no other (`stage_class_leaves`).
- A row's multinomial loss is the Logloss of its own class's margin at target 1 (log p_y = log sigmoid(margin_y)),
  so the stage's loss curve is the learner's Logloss value over `stage_own_margin` (the drivers' note).

THE LOSS CURVE UNDER subsample < 1 is read over the rows each stage drew, as scikit-learn's train_score_
(`stage_bag_losses`).

min_impurity_decrease UNDER subsample < 1: scikit-learn's N is the summed weight of the tree's own sample, so the bound
on the learner's gain is per unit of weight, times that sum (`stage_split_bound`).

ccp_alpha (`stage_prune`): each stage's tree is pruned before its leaves are estimated and applied, as scikit-learn's
DecisionTreeRegressor.fit prunes before `_update_terminal_regions`."""
from std.memory import bitcast

from checks.numerics import ftz, identical_exp, identical_log, identical_mul64
from ensemble.ccp_weakest_link import ccp_collapse_links
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import TSplitConstraints

comptime _F32Any = MutPointer[Float32, MutAnyOrigin]
#: (lane w1067) the Logloss border under which every class code (0, 1, ...) reads as the target 1: a row's multinomial
#: loss is the Logloss of its own class's margin at target 1 (the module note), on both stage drivers
comptime STAGE_OWN_CLASS_BORDER = -1.0


@always_inline
def stage_class_margin(raw: _F32Any, n_rows: Int, row: Int, classes: Int, k: Int) -> Float32:
    """Class k's margin of one row over the plane-major raw scores `raw[c * n_rows + row]`, c < classes (one column a
    class, none held at 0: lane w1067): r_k - (m + log(sum over j != k of exp(r_j - m))), m the largest of the others'
    scores. Two fewer tests a class than the form that read the last class as 0."""
    var own = raw[unsafe_offset=k * n_rows + row]
    var best = -Float32.MAX_FINITE
    for j in range(classes):  # small-loop(the classes)
        if j != k:
            var v = raw[unsafe_offset=j * n_rows + row]
            if v > best:
                best = v
    var total = Float32(0.0)
    for j in range(classes):  # small-loop(the classes)
        if j != k:
            total = ftz(total + identical_exp(ftz(raw[unsafe_offset=j * n_rows + row] - best)))
    return ftz(own - ftz(best + identical_log(total)))


@always_inline
def stage_own_margin(raw: _F32Any, n_rows: Int, row: Int, classes: Int, code: Float32) -> Float32:
    """(lane w1067) The margin of a row's OWN class (its class code `code`): the row's multinomial log-likelihood is
    log sigmoid of it, the Logloss of that margin at target 1, which is how both stage drivers read the loss curve
    (one launch or pass a loss; before, the learner's MultiClass kernel over the classes - 1 columns). A code outside
    the classes reads class 0 (the fit's codes are checked before the driver; nothing reads past the planes)."""
    var k = Int(code)
    if k < 0 or k >= classes:
        k = 0
    return stage_class_margin(raw, n_rows, row, classes, k)


@always_inline
def stage_class_target(code: Float32, k: Int) -> Float32:
    """1 for a row of class k, 0 for any other: class k's one-against-the-rest target."""
    if Int(code) == k:
        return Float32(1.0)
    return Float32(0.0)


@always_inline
def stage_abs_residual(target: Float32, score: Float32) -> Float32:
    """(lane w1049) A row's absolute residual, |y - score|: what the Huber stage's threshold is a quantile of
    (sklearn/ensemble/_gb.py `set_huber_delta`). One body for the device kernel and the host pass."""
    return ftz(abs(target - score))


@always_inline
def stage_huber_leaf(median: Float32, clipped_mean: Float32) -> Float32:
    """(lane w1049) A Huber stage's leaf value before the learning rate: the median of the leaf's residuals plus the
    weighted mean of their differences from it clipped at the stage's threshold (sklearn/_loss/loss.py HuberLoss
    `fit_intercept_only`), one float32 add on the host of both columns, over the leaves' values read back."""
    return ftz(median + clipped_mean)


def stage_class_rate(learning_rate: Float32, classes: Int, whole_step: Bool) -> Float32:
    """The factor of a class tree's Newton leaves: learning_rate (K - 1) / K, rounded once, for the GradientBoosting
    pair; learning_rate for the HistGradientBoosting pair (`whole_step`: sklearn _hist_gradient_boosting/grower.pyx's
    leaf is -learning_rate G / H). Once per fit."""
    if whole_step:
        return learning_rate
    return Float32(identical_mul64(Float64(learning_rate), Float64(classes - 1)) / Float64(classes))


def stage_constraints_check(split_constraints: List[TSplitConstraints], n_features: Int, scored: Bool) raises:
    """The split constraints a stage fit carries (audit w707a): interaction groups, which only choose the features a
    node may split on (HistGradientBoostingClassifier's interaction_cst with more than two classes), and, in a driver
    of the form that reads a scorer (`scored`; audit w1068a), HistGradientBoosting's bounded search
    (`TSplitConstraints.rows_rule`: a monotone sign, or interaction groups under a loss the other search does not
    carry), whose third search plane and leaf bounds that form alone holds. Every other monotone sign, reg_alpha and
    max_delta_step bound the leaf values, which the driver estimates without bounds: refused. Once per fit; nothing for
    a fit without constraints but the length test."""
    if len(split_constraints) == 0:
        return
    if len(split_constraints) != 1:
        raise Error("split_constraints holds the fit's one TSplitConstraints")
    split_constraints[0].check(n_features)
    if split_constraints[0].rows_rule:
        if split_constraints[0].categorical and not split_constraints[0].has_monotone():
            # (lane w1070) a fit with categorical_features: its bounded search holds no leaf bound (a categorical
            # feature takes no monotone sign), so both forms of the driver run it: one tree per class per stage of a
            # categorical fit, over the rows' third plane
            return
        if not scored:
            raise Error("the bounded search of HistGradientBoosting runs in the stage driver only under a scorer")
        return
    if (split_constraints[0].has_monotone() or split_constraints[0].reg_alpha > Float32(0.0)
            or split_constraints[0].max_delta_step > Float32(0.0)):
        raise Error("one tree per class per stage takes interaction constraints only")


def stage_split_bound(min_split_gain: Float64, tree_weight: Float32) -> Float64:
    """The bound on one tree's gains from the bound per unit of weight and the summed weights of its rows."""
    return identical_mul64(min_split_gain, Float64(tree_weight))


def stage_child_bound(min_child: Float64, fraction: Float64, tree_weight: Float32) -> Float64:
    """The least weight of a child of one tree: the count bound and the fraction of the summed weights of the tree's own
    rows, both as scikit-learn requires both."""
    return max(min_child, identical_mul64(fraction, Float64(tree_weight)))


def stage_class_leaves(values: List[Float32], classes: Int, k: Int) -> List[Float32]:
    """Class k's one-column leaf values as the model's `classes` columns, leaf-major: column k its values, every other
    column 0 (the module note; lane w1067: the last class's tree has its own column, where its values went, negated,
    to every other class's)."""
    var wide = List[Float32](length=len(values) * classes, fill=Float32(0.0))
    for i in range(len(values)):  # small-loop(one tree's leaves)
        wide[i * classes + k] = values[i]
    return wide^


def stage_bag_losses(sums: List[Float64], bag: List[Float64]) raises -> List[Float64]:
    """(audit w1067a) scikit-learn's train_score_ under subsample < 1 (sklearn/ensemble/_gb.py `_fit_stages`): after each
    stage the weighted mean loss of the rows THAT stage drew. `sums[i]`: the drawn rows' summed weighted loss at the
    scores stage i left; `bag[i]`: their summed weights. scikit-learn draws an exact count of rows, never none; this
    draw takes each row on its own, so a stage may draw none: it holds the loss of the stage before it, those before
    the first that drew a row its loss, and NaN when no stage drew one (gbdt/gb_oob_body.mojo `gb_oob_carry`'s rule for
    the rows left out). One division a stage, once per fit, for both drivers."""
    var stages = len(sums)
    if len(bag) != stages:
        raise Error("the stage driver summed " + String(stages) + " losses over " + String(len(bag)) + " draws")
    var means = List[Float64](length=stages, fill=bitcast[DType.float64](UInt64(0x7FF8000000000000)))
    var first = stages
    for i in range(stages):  # small-loop(the stages, once per fit)
        if bag[i] > 0.0:
            means[i] = sums[i] / bag[i]
            first = min(first, i)
        elif i > first:
            means[i] = means[i - 1]
    if first < stages:
        for i in range(first):  # small-loop(the leading stages that drew no row)
            means[i] = means[first]
    return means^


def stage_prune(
    mut feature: List[Int], mut bin: List[Int], mut left_leaves: List[Int], mut right_leaves: List[Int],
    mut leaf_weights: List[Float64], sums: List[Float32], alpha: Float64,
) raises -> Bool:
    """scikit-learn's minimal cost-complexity pruning (ensemble/ccp_weakest_link.mojo) of one stage's tree in the
    learner's pre-order form: node i splits `feature[i]` at `bin[i]` with `left_leaves[i]` and `right_leaves[i]`
    leaves below its sides, the leaves numbered left to right. `sums` holds [summed weight, summed weighted gradient]
    of each leaf's rows, the planes the tree was grown on.

    A node's cost is R(t) = N_t / N * (squared error of the gradients) = (sum w g^2 - S_t^2 / W_t) / N. The first term
    of a node is the sum of its leaves' first terms, so it leaves every R(t) - R(branch) unchanged and is not formed:
    the cost here is -S_t^2 / W_t / N. Rewrites the five lists in place and returns True when a split went. Model
    structure on the host, one tree's nodes; the working lists hold 2 nodes + 1 words (the largest index 2 nodes)."""
    var splits = len(feature)
    if splits == 0:
        return False
    if len(sums) < 2 * (splits + 1) or len(leaf_weights) != splits + 1:
        raise Error("stage_prune: a tree of " + String(splits) + " splits needs the sums of its "
            + String(splits + 1) + " leaves")
    var nodes = 2 * splits + 1
    # the level-order layout of the pruning body: a split's two children adjacent, after their parent
    var left = List[Int32](length=nodes, fill=Int32(-1))
    var split_of = List[Int](length=nodes, fill=-1)  # the pre-order node, -1 for a leaf
    var first_leaf = List[Int](length=nodes, fill=0)
    var parent = List[Int32](length=nodes, fill=Int32(-1))
    var keep = List[Int32](length=nodes, fill=Int32(1))
    split_of[0] = 0
    var made = 1
    for i in range(nodes):  # small-loop(one tree's nodes, level by level)
        var s = split_of[i]
        if s < 0:
            continue
        if made + 2 > nodes or s >= splits:
            raise Error("stage_prune: the tree's subtree sizes disagree with its node count")
        left[i] = Int32(made)
        parent[made] = Int32(i)
        parent[made + 1] = Int32(i)
        first_leaf[made] = first_leaf[i]
        first_leaf[made + 1] = first_leaf[i] + left_leaves[s]
        if left_leaves[s] > 1:
            split_of[made] = s + 1
        if right_leaves[s] > 1:
            split_of[made + 1] = s + left_leaves[s]
        made += 2
    if made != nodes:
        raise Error("stage_prune: the tree's subtree sizes disagree with its node count")
    var w = List[Float64](length=nodes, fill=0.0)
    var g = List[Float64](length=nodes, fill=0.0)
    var held = List[Float64](length=nodes, fill=0.0)  # the model's leaf weights, folded up as the leaves merge
    for i in range(nodes - 1, -1, -1):  # small-loop(one tree's nodes, leaves first)
        var l = Int(left[i])
        if l == -1:
            var leaf = first_leaf[i]
            w[i] = Float64(sums[2 * leaf])
            g[i] = Float64(sums[2 * leaf + 1])
            held[i] = leaf_weights[leaf]
        else:
            w[i] = w[l] + w[l + 1]
            g[i] = g[l] + g[l + 1]
            held[i] = held[l] + held[l + 1]
    var r_node = List[Float64](length=nodes, fill=0.0)
    var r_branch = List[Float64](length=nodes, fill=0.0)
    var n_leaves = List[Int64](length=nodes, fill=Int64(0))
    if w[0] > 0.0:
        for i in range(nodes):  # small-loop(one tree's nodes: their costs)
            if w[i] > 0.0:
                r_node[i] = -(identical_mul64(g[i], g[i]) / w[i]) / w[0]
    var kept = ccp_collapse_links(
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(left.unsafe_ptr())),
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(parent.unsafe_ptr())),
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(r_node.unsafe_ptr())),
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(r_branch.unsafe_ptr())),
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(n_leaves.unsafe_ptr())),
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(keep.unsafe_ptr())),
        nodes, alpha,
    )
    _ = len(parent)  # read through their addresses above
    _ = len(r_node)
    _ = len(r_branch)
    if kept == nodes:
        return False
    # the pruned tree back in pre-order
    var new_feature = List[Int]()
    var new_bin = List[Int]()
    var new_left = List[Int]()
    var new_right = List[Int]()
    var new_weights = List[Float64]()
    var stack: List[Int] = [0]
    while len(stack) > 0:  # small-loop(the pruned tree's nodes)
        var i = stack.pop()
        var l = Int(left[i])
        if l == -1 or keep[l] == Int32(0):
            new_weights.append(held[i])
            continue
        var s = split_of[i]
        new_feature.append(feature[s])
        new_bin.append(bin[s])
        new_left.append(Int(n_leaves[l]))
        new_right.append(Int(n_leaves[l + 1]))
        stack.append(l + 1)
        stack.append(l)
    feature = new_feature^
    bin = new_bin^
    left_leaves = new_left^
    right_leaves = new_right^
    leaf_weights = new_weights^
    return True
