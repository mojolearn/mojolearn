# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SELECTION OF A SelectFromModel OVER AN ESTIMATOR ALREADY FITTED (lane w931, 2026-12-26; scikit-learn 1.9.1
feature_selection/_from_model.py, prefit=True): `_get_support_mask` over a fitted member state, no fit. The rule (the
norm over a coefficient block's rows, the threshold, the max_features cut) is x_prep/select_rule.mojo's three functions,
the ONE body x_prep/prep_select_run.mojo `_from_model_run` calls after its fit. The read of the importance block is the
second half of that file's `rfe_member_importances` (a fit, then this read); ~/mojolearn-evidence/w931/needs.txt holds the
text with which that function calls `fitted_importances` in the place of its own copy.

ARITHMETIC: the host functions named above over the words the fitted state exports, the same on every column.
COST: once per adoption (a construction, a set_params or a load of a SelectFromModel(prefit=True)): one exported block
read, a few passes over the features. Nothing at a fit of any other state.
SECOND BINARY: compiled into each unit that calls it; no state."""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberPlan, MemberCall, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.rfe_source import RFE_COMPUTED_BAYES_SIGMA, RFE_COMPUTED_ONES, rfe_block_of, rfe_row_of
from x_prep.rfe_fit_words import SELECT_THRESHOLD_NUMBER, SELECT_THRESHOLD_MEAN, SELECT_THRESHOLD_FITTED_L1
from x_prep.select_rule import select_importance_norm, select_threshold, select_model_support


def fitted_importances(plan: MemberPlan, state: Int, mut d: Int, block: Int, squared: Bool, hops: List[Float64],
                       mut rows: Int) raises -> List[Float32]:
    """The importance block `block` of the fitted member `state` (x_prep/prep_select_run.mojo `rfe_member_importances`
    after its fit: the block code, its row, the forwarded path `hops`, its refusals' words), `rows` x d float32 words.
    `d` 0: the features are the block's columns, written back. BayesianRidge's computed sigma_
    (importance_getter='sigma_') is refused in words: its body is the linear unit's."""
    if block == RFE_COMPUTED_ONES:
        if d < 1:
            raise Error("ValueError: mojolearn: SelectFromModel(prefit=True): the fitted estimator does not say how many "
                        + "features it was fitted on")
        rows = 1
        return List[Float32](length=d, fill=1.0)
    if block == RFE_COMPUTED_BAYES_SIGMA:
        raise Error("NotImplementedError: mojolearn: SelectFromModel(prefit=True) does not read sigma_ of a fitted "
                    + "BayesianRidge; use importance_getter='coef_'")
    var row = rfe_row_of(block)
    var call = MemberCall(plan.route, state)
    call.block = rfe_block_of(block)
    if len(hops) > 0:
        call.params = Int(hops.unsafe_ptr())
        call.param_count = len(hops)
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    _ = len(hops)  # read through the export above
    var view = call.dst
    var first = 0
    rows = view.rows
    if row >= 0:
        if row >= view.rows:
            raise Error("ValueError: mojolearn: RFE importances have 0 columns, expected " + String(d))
        first = row
        rows = 1
    if d < 1:
        d = view.cols
    if d < 1 or view.cols != d:
        raise Error("ValueError: mojolearn: RFE importances have " + String(view.cols) + " columns, expected "
                    + String(d))
    if rows == 0 and squared and row < 0:
        rows = 1
        return List[Float32](length=d, fill=0.0)
    if rows < 1 or (rows > 1 and not squared):
        raise Error("ValueError: mojolearn: RFE importances are " + String(view.rows) + " x " + String(view.cols)
                    + " words, expected " + String(d) + " columns")
    var count = rows * d
    var words = List[Float32](length=count, fill=0.0)
    if view.dense_host(MEMBER_F32):
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=view.data + 4 * first * d), count=count)
    elif view.dense_host(MEMBER_F64):
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data + 8 * first * d)
        for i in range(count):  # small-loop(one exported block, once per adoption)
            words[i] = Float32(src[i])
    elif view.dense_host(MEMBER_I32):
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data + 4 * first * d)
        for i in range(count):  # small-loop(one exported block, once per adoption)
            words[i] = Float32(src[i])
    else:
        raise Error("TypeError: mojolearn: RFE importances must be a numeric host block")
    return words^


def fitted_selection(plan: MemberPlan, state: Int, features: Int, block: Int, squared: Bool, hops: List[Float64],
                     threshold_kind: Int, threshold_scale: Float64, threshold_number: Float64, norm_order: Float64,
                     max_features: Int) raises -> List[Float64]:
    """SelectFromModel's fitted words over the fitted member `state` of `features` features (0: as many as its
    importances say), in the layout of ensemble/ensemble_member.mojo META_BLOCK_RFE: [d, k, the d support words, the d
    ranking words, the k kept columns, threshold_]. The threshold's words are the admission's (META_RFE_P0 note
    there)."""
    var d = features
    var rows = 1
    var words = fitted_importances(plan, state, d, block, squared, hops, rows)
    var importances = select_importance_norm(words, rows, d, norm_order)
    var kind = threshold_kind
    var number = threshold_number
    if kind == SELECT_THRESHOLD_FITTED_L1:
        # threshold None over an ElasticNetCV: its FITTED l1_ratio_ (its SCALARS word 2), as `_from_model_run` reads it
        var scal = MemberCall(plan.route, state)
        scal.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, scal)
        if scal.dst.dtype != MEMBER_F64 or scal.dst.rows * scal.dst.cols < 3:
            raise Error("RuntimeError: mojolearn core: the ElasticNetCV's fitted l1_ratio_ is not readable")
        var ratio = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scal.dst.data)[2]
        if abs(ratio - 1.0) <= 1e-8 + 1e-5:  # numpy's isclose(l1_ratio_, 1.0)
            kind = SELECT_THRESHOLD_NUMBER
            number = 1e-5
        else:
            kind = SELECT_THRESHOLD_MEAN
    var threshold = select_threshold(kind, threshold_scale, number, importances, d)
    var support = select_model_support(importances, d, threshold, max_features)
    var kept = 0
    for j in range(d):  # small-loop(the features, once per adoption)
        if support[j] != 0.0:
            kept += 1
    var fitted = List[Float64](capacity=3 + 2 * d + kept)
    fitted.append(Float64(d))
    fitted.append(Float64(kept))
    for j in range(d):  # small-loop(the support words)
        fitted.append(1.0 if support[j] != 0.0 else 0.0)
    for j in range(d):  # small-loop(the ranking words: 1 kept, 2 dropped, as `_from_model_run`)
        fitted.append(1.0 if support[j] != 0.0 else 2.0)
    for j in range(d):  # small-loop(the kept columns)
        if support[j] != 0.0:
            fitted.append(Float64(j))
    fitted.append(threshold)
    return fitted^
