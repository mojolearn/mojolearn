# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE GRADIENT BOOSTING SPLIT CONSTRAINTS' LANES (lane gbdt-constraints-4, 2026-11-29; RECORD OWED: the next
# release's one verification records them).
#
# One lane per parameter of GradientBoosting's constrained non-symmetric learner: monotone_constraints (with
# monotone_penalty), interaction_constraints, reg_alpha, max_delta_step and scale_pos_weight. Each lane is LIGHT (the
# first 400 rows of the fixture, a handful of shallow trees) and reaches its code path once per grower (Depthwise and
# Lossguide) on the GPU image and its CPU column. Every part is a digest of the fit's answer; the two sides must give
# the same words. Beside the digests each lane holds its fit to the PROPERTY the parameter promises (the prediction's
# direction over a grid, the features on a tree's paths, the size of a leaf, the equality of two spellings) and
# raises NumericalMismatch with the measured parts when it does not hold, so a fault that breaks the property reads
# DIVERGENT with the property named, not only a moved hash. The fault arms are in coverage_sabotage.tsv
# (coverage-gbdt-monotone_sign, -monotone_penalty, -interaction_allowed, -reg_alpha, -max_delta_step and
# coverage-bindings-scale_pos_weight).

#: Rows of every fit here: enough for depth-3 trees with a few rows in every leaf, no more.
_GBDT_CONSTRAINTS_ROWS = 400
#: Points of the grid a constrained feature is swept over, and the rows whose other features are held fixed.
_GBDT_CONSTRAINTS_GRID = 33
_GBDT_CONSTRAINTS_BASE_ROWS = 8


def _gbdt_constraints_data(X):
    """The lanes' rows and targets from the fixture: the first 400 rows, and a float32 target that RISES with
    feature 0, FALLS with feature 1 and carries a product of features 2 and 3 (single IEEE float32 operations, so the
    bytes are the same on every platform), with its sign as the binary target."""
    rows = min(_GBDT_CONSTRAINTS_ROWS, X.shape[0])
    F = np.ascontiguousarray(X[:rows], dtype=np.float32)
    two = np.float32(2.0)
    y = (F[:, 0] * two).astype(np.float32)
    y = (y - (F[:, 1] * two).astype(np.float32)).astype(np.float32)
    y = (y + (F[:, 2] * F[:, 3]).astype(np.float32)).astype(np.float32)
    yb = (y > np.float32(0.0)).astype(np.float32)
    return F, np.ascontiguousarray(y), np.ascontiguousarray(yb)


def _gbdt_constraints_kw(**options):
    """Every work-changing option set, except the ones a lane leaves unset on purpose because the constraint
    resolves them (score_function and leaf_estimation_method under monotone_constraints, leaf_estimation_iterations
    under reg_alpha)."""
    kw = dict(n_estimators=4, max_depth=3, learning_rate=0.5, l2_leaf_reg=1.0, border_count=16,
              boosting_type="Plain", random_state=7, bootstrap_type="No", random_strength=0.0,
              boost_from_average=False, min_data_in_leaf=1)
    kw.update(options)
    return kw


def _gbdt_constraints_parts(parts, name, m, F):
    parts[name] = _h(m.predict(F))
    parts[name + ":digest"] = _h(np.frombuffer(str(m.digest_).encode(), dtype=np.uint8))


def _gbdt_constraints_sweep(m, F, feature):
    """The model's raw scores with `feature` swept over a grid of its range and every other feature held at the
    values of a few rows: an array (base rows, grid points), the grid ascending."""
    lo, hi = np.float32(F[:, feature].min()), np.float32(F[:, feature].max())
    grid = np.linspace(lo, hi, _GBDT_CONSTRAINTS_GRID, dtype=np.float32)
    base = F[:_GBDT_CONSTRAINTS_BASE_ROWS]
    G = np.repeat(base, _GBDT_CONSTRAINTS_GRID, axis=0).astype(np.float32)
    G[:, feature] = np.tile(grid, base.shape[0])
    scores = np.asarray(m.predict(np.ascontiguousarray(G)), dtype=np.float32)
    return scores.reshape(base.shape[0], _GBDT_CONSTRAINTS_GRID)


def _gbdt_constraints_direction(said, name, m, F, feature, sign):
    """Append to `said` when the scores do not move in `sign`'s direction along the sweep of `feature` (sign 1:
    never decreasing, -1: never increasing, 0: constant). Each tree is a step function of the feature with ordered
    steps and float32 addition is monotone in each term, so the comparison is exact, with no tolerance."""
    steps = np.diff(_gbdt_constraints_sweep(m, F, feature), axis=1)
    if sign > 0:
        bad = int(np.count_nonzero(steps < 0))
    elif sign < 0:
        bad = int(np.count_nonzero(steps > 0))
    else:
        bad = int(np.count_nonzero(steps != 0))
    if bad:
        want = {1: "never decrease", -1: "never increase", 0: "stay constant"}[sign]
        said.append(f"{name}: the prediction must {want} in feature {feature}; {bad} of {steps.size} grid steps do not")


def _gbdt_constraints_tree_features(m):
    """Per tree of a fitted non-symmetric model, the set of features its nodes split on, read from the model text
    (`node <tree> <node> <feature> <bin> <left> <right>` records)."""
    trees = {}
    for line in str(m.model_).split("\n"):
        words = line.split(" ")
        if len(words) >= 5 and words[0] == "node":
            trees.setdefault(int(words[1]), set()).add(int(words[3]))
    return trees


def _gbdt_constraints_groups(said, name, m, groups):
    """Append to `said` every tree whose paths mix features the groups keep apart. With disjoint groups a tree's
    root fixes its group (XGBoost's rule: a node may use the features above it and every feature of each group that
    holds all of them), so the features of the WHOLE tree lie in one group, or are one feature that is in no group."""
    sets = [set(g) for g in groups]
    for tree, used in sorted(_gbdt_constraints_tree_features(m).items()):
        if any(used <= s for s in sets):
            continue
        if len(used) == 1 and not any(used & s for s in sets):
            continue
        said.append(f"{name}: tree {tree} splits on features {sorted(used)}, which no interaction group holds together")


def _gbdt_constraints_done(parts, said, first, Xh):
    if said:
        raise NumericalMismatch("; ".join(said), parts)
    return _fit(parts, first, lambda e: (e.predict(Xh),))


@lane("gbdt-monotone")
def _(ml, X, yc, yr, Xh=None):
    """monotone_constraints on the non-symmetric learner, three fits of 400 rows: Depthwise RMSE with features 0 and 1
    constrained to rise (the target rises with 0, so its splits are admissible and their mid-point bounds reach the
    children and the leaf values; it falls with 1, so those splits are refused); Lossguide Logloss with feature 0
    rising and feature 1 falling, given by position; and Depthwise RMSE with monotone_penalty above the tree depth,
    which keeps the constrained feature out of every level. score_function and leaf_estimation_method are left unset:
    the constraint resolves them to their Newton forms. Beside the digests, every constrained feature is swept over a
    33-point grid with the other features held at eight rows' values and the scores must move in its direction (and
    not at all under the penalty)."""
    F, y, yb = _gbdt_constraints_data(X)
    parts, said = {}, []
    dw = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="RMSE", grow_policy="Depthwise", monotone_constraints={0: 1, 1: 1})).fit(F, y)
    _gbdt_constraints_parts(parts, "depthwise_rmse", dw, F)
    _gbdt_constraints_direction(said, "depthwise_rmse", dw, F, 0, 1)
    _gbdt_constraints_direction(said, "depthwise_rmse", dw, F, 1, 1)
    signs = [1, -1] + [0] * (F.shape[1] - 2)
    lg = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="Logloss", grow_policy="Lossguide", max_leaves=8, monotone_constraints=signs)).fit(F, yb)
    _gbdt_constraints_parts(parts, "lossguide_logloss", lg, F)
    _gbdt_constraints_direction(said, "lossguide_logloss", lg, F, 0, 1)
    _gbdt_constraints_direction(said, "lossguide_logloss", lg, F, 1, -1)
    pen = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="RMSE", grow_policy="Depthwise", monotone_constraints={0: 1}, monotone_penalty=4.0)).fit(F, y)
    _gbdt_constraints_parts(parts, "depthwise_rmse_penalty", pen, F)
    _gbdt_constraints_direction(said, "depthwise_rmse_penalty", pen, F, 0, 0)
    return _gbdt_constraints_done(parts, said, dw, Xh)


@lane("gbdt-interaction")
def _(ml, X, yc, yr, Xh=None):
    """interaction_constraints=[[0, 1], [2, 3]] on the non-symmetric learner, two fits of 400 rows: Depthwise RMSE
    and Lossguide Logloss (the allowed-feature rows of both growers). Beside the digests, every tree of the fitted
    model is read from its text and must split on features of one group only (or on one feature that is in no
    group)."""
    F, y, yb = _gbdt_constraints_data(X)
    groups = [[0, 1], [2, 3]]
    parts, said = {}, []
    dw = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="RMSE", grow_policy="Depthwise", score_function="NewtonL2", leaf_estimation_method="Newton",
        leaf_estimation_iterations=1, interaction_constraints=groups)).fit(F, y)
    _gbdt_constraints_parts(parts, "depthwise_rmse", dw, F)
    _gbdt_constraints_groups(said, "depthwise_rmse", dw, groups)
    lg = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="Logloss", grow_policy="Lossguide", max_leaves=8, score_function="NewtonL2",
        leaf_estimation_method="Newton", leaf_estimation_iterations=1, interaction_constraints=groups)).fit(F, yb)
    _gbdt_constraints_parts(parts, "lossguide_logloss", lg, F)
    _gbdt_constraints_groups(said, "lossguide_logloss", lg, groups)
    return _gbdt_constraints_done(parts, said, dw, Xh)


@lane("gbdt-reg-alpha")
def _(ml, X, yc, yr, Xh=None):
    """reg_alpha (the L1 leaf penalty) on the non-symmetric learner, three fits of 400 rows: Depthwise RMSE and
    Lossguide Logloss at reg_alpha=4 (the soft threshold in the split gain and in the leaf value;
    leaf_estimation_iterations is left unset and resolves to 1), and Depthwise RMSE at a reg_alpha above every
    gradient sum, where every thresholded sum is zero and so every prediction must be exactly zero."""
    F, y, yb = _gbdt_constraints_data(X)
    parts, said = {}, []
    dw = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="RMSE", grow_policy="Depthwise", score_function="NewtonL2", leaf_estimation_method="Newton",
        reg_alpha=4.0)).fit(F, y)
    _gbdt_constraints_parts(parts, "depthwise_rmse", dw, F)
    lg = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="Logloss", grow_policy="Lossguide", max_leaves=8, score_function="NewtonL2",
        leaf_estimation_method="Newton", reg_alpha=4.0)).fit(F, yb)
    _gbdt_constraints_parts(parts, "lossguide_logloss", lg, F)
    big = ml.GradientBoosting(**_gbdt_constraints_kw(
        loss="RMSE", grow_policy="Depthwise", score_function="NewtonL2", leaf_estimation_method="Newton",
        reg_alpha=1.0e9)).fit(F, y)
    _gbdt_constraints_parts(parts, "depthwise_rmse_all_thresholded", big, F)
    scores = np.asarray(big.predict(F), dtype=np.float32)
    nonzero = int(np.count_nonzero(scores != 0))
    if nonzero:
        said.append(f"depthwise_rmse_all_thresholded: reg_alpha above every gradient sum must leave every prediction "
                    f"at zero; {nonzero} of {scores.size} are not")
    return _gbdt_constraints_done(parts, said, dw, Xh)


@lane("gbdt-max-delta-step")
def _(ml, X, yc, yr, Xh=None):
    """max_delta_step (the leaf value limit) on the non-symmetric learner, two fits of 400 rows: Depthwise RMSE with
    one Newton step and Lossguide Logloss with Gradient leaves at three iterations (every step of the walk is
    clamped). Beside the digests, no prediction may be further from zero than the trees times the learning rate times
    the limit (the fits start at zero), which an unconstrained fit of this target exceeds many times over."""
    F, y, yb = _gbdt_constraints_data(X)
    limit, trees, rate = 0.02, 4, 0.5
    bound = np.float32(trees * rate * limit * 1.001)
    parts, said = {}, []
    fits = [
        ("depthwise_rmse", y, dict(loss="RMSE", grow_policy="Depthwise", score_function="NewtonL2",
                                   leaf_estimation_method="Newton", leaf_estimation_iterations=1)),
        ("lossguide_logloss_gradient3", yb, dict(loss="Logloss", grow_policy="Lossguide", max_leaves=8,
                                                  score_function="NewtonL2", leaf_estimation_method="Gradient",
                                                  leaf_estimation_iterations=3)),
    ]
    first = None
    for name, target, options in fits:
        m = ml.GradientBoosting(**_gbdt_constraints_kw(
            n_estimators=trees, learning_rate=rate, max_delta_step=limit, **options)).fit(F, target)
        _gbdt_constraints_parts(parts, name, m, F)
        worst = np.float32(np.abs(np.asarray(m.predict(F), dtype=np.float32)).max())
        if not worst <= bound:
            said.append(f"{name}: with max_delta_step={limit} no prediction may exceed {float(bound)!r} in absolute "
                        f"value; the largest is {float(worst)!r}")
        first = first if first is not None else m
    return _gbdt_constraints_done(parts, said, first, Xh)


@lane("gbdt-scale-pos-weight")
def _(ml, X, yc, yr, Xh=None):
    """scale_pos_weight=3 on a Depthwise Logloss fit of 400 rows, and the same fit spelled class_weights=[1.0, 3.0]:
    the two are one mechanism, so their raw scores and their model texts must be the same bytes."""
    F, y, yb = _gbdt_constraints_data(X)
    common = dict(loss="Logloss", grow_policy="Depthwise", score_function="NewtonL2", leaf_estimation_method="Newton",
                  leaf_estimation_iterations=1)
    spw = ml.GradientBoosting(**_gbdt_constraints_kw(scale_pos_weight=3.0, **common)).fit(F, yb)
    cw = ml.GradientBoosting(**_gbdt_constraints_kw(class_weights=[1.0, 3.0], **common)).fit(F, yb)
    parts = {}
    _gbdt_constraints_parts(parts, "scale_pos_weight", spw, F)
    parts["class_weights"] = _h(cw.predict(F))
    mismatch = _oracle_mismatch(
        ("scale_pos_weight scores", np.asarray(spw.predict(F)), "class_weights scores", np.asarray(cw.predict(F))),
        ("scale_pos_weight model", np.frombuffer(str(spw.model_).encode(), dtype=np.uint8),
         "class_weights model", np.frombuffer(str(cw.model_).encode(), dtype=np.uint8)))
    said = [mismatch] if mismatch else []
    return _gbdt_constraints_done(parts, said, spw, Xh)


_batch_decl(_rows_calls("predict"), "gbdt-monotone", "gbdt-interaction", "gbdt-reg-alpha", "gbdt-max-delta-step",
            "gbdt-scale-pos-weight")
