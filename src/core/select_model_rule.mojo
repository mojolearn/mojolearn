# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SELECTFROMMODEL'S SELECTION OVER A FITTED ESTIMATOR, ONE BODY (lane w931a, 2026-12-26): the read of a fitted member's
importance block, the norm over a coefficient block's rows, the threshold, the max_features cut. Its callers: RFE's
rounds and SelectFromModel's fit (x_prep/prep_select_run.mojo `rfe_member_importances`, `_from_model_run`) and a
SelectFromModel(prefit=True) (ensemble/ensemble_member.mojo `_prefit_read`, `_prefit_install`), which fits nothing. The
three rule functions were x_prep/select_rule.mojo's and the read the second half of `rfe_member_importances`; both moved
here, where the prep units and the trees unit may import them (no family imports another's module).

scikit-learn 1.9.1 sklearn/feature_selection/_from_model.py `_get_support_mask`, `_calculate_threshold` and _base.py
`_get_feature_importances`: with max_features the first max_features features of the stable order of -importance (numpy's
mergesort), else every feature; then every feature whose importance is < threshold dropped. The threshold: a number, or
scale * the mean or the median of the importances (numpy's median of the float32 importances).

ARITHMETIC: the decisions are over the float32 words the fitted state exports (the same on every column), in a fixed
order: float64 products pinned, float64 sums left to right, the sorts through core/host_sort64.mojo. The same on every
column. COST: the read once per RFE round or selector fit, the rule once per selector fit, over the d features.
SECOND BINARY: compiled into each unit that calls it; no state."""
from std.memory import unsafe_memcpy
from checks.numerics import ftz, identical_mul64, identical_pow64
from core.d64_words import dsqrt64  # norm_order 2's square root
from core.host_sort64 import host_sort_ids64
from core.median_pair import median_of_two
from core.member_abi import (
    MemberPlan, MemberCall, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.rfe_source import RFE_COMPUTED_ONES, rfe_block_of, rfe_row_of

#: SelectFromModel's threshold kinds (`RfeFitPlan.threshold_kind`; the admission resolves None to one of them,
#: model_selection/meta_admit_select.mojo): a number, or scale times the mean / the median
comptime SELECT_THRESHOLD_NUMBER = 0
comptime SELECT_THRESHOLD_MEAN = 1
comptime SELECT_THRESHOLD_MEDIAN = 2
#: threshold None over an ElasticNetCV (lane w550-a2a; scikit-learn's `_calculate_threshold`, read on the FITTED
#: estimator in `_get_support_mask`): 1e-5 when the fitted l1_ratio_ isclose 1 (numpy's rtol 1e-5, atol 1e-8), else
#: the mean; decided after the fit from the estimator's SCALARS block word 2 (core/schema/xlinear.json l1_ratio_)
comptime SELECT_THRESHOLD_FITTED_L1 = 3

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def select_sorted_words(values: List[Float32], d: Int) -> List[Float32]:
    """The d float32 words in ascending order (core/host_sort64.mojo: stable by value then index; no NaN given)."""
    var keys = List[Float64](length=max(d, 1), fill=0.0)
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        keys[j] = Float64(values[j])
    var order = host_sort_ids64(_F64P(unsafe_from_address=Int(keys.unsafe_ptr())), d)
    _ = len(keys)  # read by the sort through its address
    var ordered = List[Float32](length=max(d, 1), fill=Float32(0))
    for i in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        ordered[i] = values[order[i]]
    return ordered^


def select_importance_norm(words: List[Float32], rows: Int, m: Int, norm_order: Float64) -> List[Float32]:
    """SelectFromModel's importances (`_get_feature_importances(..., transform_func="norm")`): a vector (rows 1) its
    absolute values; a block of `rows` rows of m words numpy's vector norm of each column over the rows at
    `norm_order` (1: sum of absolute values; inf / -inf: the largest / smallest absolute value; any other order p:
    (sum |x|^p)^(1 / p), through the pinned pow seam). Float64 sums left to right, rounded to float32 once."""
    var out = List[Float32](length=max(m, 1), fill=Float32(0))
    var big = Float64(1.7976931348623157e308)
    for c in range(m):  # driver-loop: over the features (the fitted importances, feature metadata)
        if rows <= 1:
            out[c] = abs(words[c])
            continue
        var acc = Float64(0)
        if norm_order > big or norm_order < -big:
            acc = abs(Float64(words[c]))
            for r in range(1, rows):  # small-loop(the block's rows: classes or outputs)
                var v = abs(Float64(words[r * m + c]))
                if norm_order > 0.0:
                    acc = max(acc, v)
                else:
                    acc = min(acc, v)
        elif norm_order == 1.0:
            for r in range(rows):  # small-loop(the block's rows)
                acc += abs(Float64(words[r * m + c]))
        elif norm_order == 2.0:
            # numpy's ord=2 along an axis: sqrt(add.reduce(x * x)) (lane w550-a2a): pinned squares summed over the
            # rows in order, then the owned float64 square root (core/d64_words.mojo `dsqrt64`)
            for r in range(rows):  # small-loop(the block's rows)
                var v = Float64(words[r * m + c])
                acc += identical_mul64(v, v)
            acc = dsqrt64(acc)
        else:
            for r in range(rows):  # small-loop(the block's rows)
                acc += identical_pow64(abs(Float64(words[r * m + c])), norm_order)
            acc = identical_pow64(acc, 1.0 / norm_order)
        out[c] = Float32(acc)
    return out^


def select_threshold(kind: Int, scale: Float64, number: Float64, importances: List[Float32], m: Int) -> Float64:
    """SelectFromModel's threshold_ (`_calculate_threshold`, None already resolved): `number`, or `scale` times the
    mean (float64, summed left to right) or the median (numpy's median of the float32 words) of the m importances."""
    if kind == SELECT_THRESHOLD_NUMBER or m == 0:
        return number
    var reference = Float64(0)
    if kind == SELECT_THRESHOLD_MEAN:
        for c in range(m):  # driver-loop: over the features (feature metadata, once per fit)
            reference += Float64(importances[c])
        reference = reference / Float64(m)
    else:
        var ordered = select_sorted_words(importances, m)
        var middle = m // 2
        if m % 2 == 1:
            reference = Float64(ftz(ordered[middle]))
        else:
            reference = Float64(median_of_two(ordered[middle - 1], ordered[middle]))
    return identical_mul64(scale, reference)


def select_model_support(importances: List[Float32], m: Int, threshold: Float64, max_features: Int) -> List[Float32]:
    """SelectFromModel's support mask (module note): with max_features >= 0 the first max_features features of the
    stable ascending order of -importance (a NaN importance last), else all; then every importance < threshold off."""
    var support = List[Float32](length=max(m, 1), fill=Float32(0))
    if max_features < 0:
        for c in range(m):  # driver-loop: over the features (feature metadata, once per fit)
            support[c] = Float32(1)
    else:
        var keys = List[Float64](length=max(m, 1), fill=0.0)
        var top = Float64(1.7976931348623157e308)
        for c in range(m):  # driver-loop: over the features (feature metadata, once per fit)
            var v = importances[c]
            keys[c] = -Float64(v) if v == v else top
        var order = host_sort_ids64(_F64P(unsafe_from_address=Int(keys.unsafe_ptr())), m)
        _ = len(keys)  # read by the sort through its address
        for i in range(min(max_features, m)):  # driver-loop: over the kept candidates (feature metadata)
            support[order[i]] = Float32(1)
    for c in range(m):  # driver-loop: over the features (feature metadata, once per fit)
        if Float64(importances[c]) < threshold:
            support[c] = Float32(0)
    return support^


@always_inline
def fitted_importances(plan: MemberPlan, mut call: MemberCall, m: Int, block: Int, squared: Bool, hops: List[Float64],
                       mut rows: Int) raises -> List[Float32]:
    """The importance block `block` (core/rfe_source.mojo's block codes; not the computed BayesianRidge sigma_, the
    linear unit's) of the fitted state `call` holds, copied out (the view dies with the state): m words, or (rows, m)
    for a coefficient block with one row per class or output (`squared`); `rows` is set to its row count. `hops`: a
    dotted getter's words (`rfe_member_importances`; empty: the member's own block). Once per RFE round, selector fit
    or adoption of a prefit estimator."""
    if block == RFE_COMPUTED_ONES:
        # X_scale_: m ones (squared, m ones), as PACK writes it.
        rows = 1
        return List[Float32](length=m, fill=1.0)
    # A block code (lane mf-rfe7b, `rfe_block_code`): the block, and the row a named attribute is of it.
    var row = rfe_row_of(block)
    call.block = rfe_block_of(block)
    call.flags = 0
    if len(hops) > 0:
        call.params = Int(hops.unsafe_ptr())
        call.param_count = len(hops)
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    _ = len(hops)  # read through the export above
    call.params = 0
    call.param_count = 0
    var view = call.dst
    var first = 0
    rows = view.rows
    if row >= 0:
        # One row of the block (a StandardScaler's var_ of its stats block, ...).
        if row >= view.rows:
            raise Error("ValueError: mojolearn: RFE importances have 0 columns, expected " + String(m))
        first = row
        rows = 1
    if view.cols != m:
        # The deleted door's words for a named attribute of another width (`_keys_of`).
        raise Error("ValueError: mojolearn: RFE importances have " + String(view.cols) + " columns, expected " + String(m))
    if rows == 0 and squared and row < 0:
        # Lane mf-member8: an empty (0 x m) attribute (an AffinityPropagation fit with no exemplar): scikit-learn
        # squares it and sums it over its rows (sklearn/feature_selection/_base.py `_get_feature_importances`),
        # m zeros.
        rows = 1
        return List[Float32](length=m, fill=0)
    if rows < 1 or (rows > 1 and not squared):
        raise Error("ValueError: mojolearn: RFE importances are " + String(view.rows) + " x " + String(view.cols)
                    + " words, expected " + String(m) + " columns")
    var count = rows * m
    var words = List[Float32](length=count, fill=0)
    if view.dense_host(MEMBER_F32):
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](
            unsafe_from_address=view.data + 4 * first * m), count=count)
    elif view.dense_host(MEMBER_F64):
        # A float64 block (a mixture's means_): rounded to float32, as the door's float32 admission of the
        # attribute rounded it. Serial: one block per round, features x rows words.
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data + 8 * first * m)
        for i in range(count):  # small-loop(one exported block per round)
            words[i] = Float32(src[unsafe_offset=i])
    elif view.dense_host(MEMBER_I32):
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data + 4 * first * m)
        for i in range(count):  # small-loop(one exported block per round)
            words[i] = Float32(src[unsafe_offset=i])
    else:
        raise Error("TypeError: mojolearn: RFE importances must be a numeric host block")
    return words^


def fitted_l1_ratio(plan: MemberPlan, state: Int) raises -> Float64:
    """The fitted l1_ratio_ of the ElasticNetCV `state` (its SCALARS word 2), which SELECT_THRESHOLD_FITTED_L1 reads.
    Once per fit of such a selector."""
    var asked = MemberCall(plan.route, state)
    asked.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, asked)
    if asked.dst.dtype != MEMBER_F64 or asked.dst.rows * asked.dst.cols < 3:
        raise Error("RuntimeError: mojolearn core: the ElasticNetCV's fitted l1_ratio_ is not readable")
    return _F64P(unsafe_from_address=asked.dst.data)[unsafe_offset=2]


def select_support(words: List[Float32], rows: Int, m: Int, l1_ratio: Float64, threshold_kind: Int, scale: Float64,
                   given: Float64, norm_order: Float64, max_features: Int, mut threshold: Float64) -> List[Float32]:
    """THE SELECTION over the importance block `words` (rows x m): its support mask, `threshold` set to threshold_.
    `threshold_kind`, `scale`, `given`: the admission's threshold words; `l1_ratio` is read for
    SELECT_THRESHOLD_FITTED_L1 only. Once per fit or adoption."""
    var importances = select_importance_norm(words, rows, m, norm_order)
    var kind = threshold_kind
    var number = given
    if kind == SELECT_THRESHOLD_FITTED_L1:
        if abs(l1_ratio - 1.0) <= 1e-8 + 1e-5:  # numpy's isclose(l1_ratio_, 1.0)
            kind = SELECT_THRESHOLD_NUMBER
            number = 1e-5
        else:
            kind = SELECT_THRESHOLD_MEAN
    threshold = select_threshold(kind, scale, number, importances, m)
    return select_model_support(importances, m, threshold, max_features)
