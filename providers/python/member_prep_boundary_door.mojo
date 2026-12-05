# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Prep family: its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md; RUN:
core/prep_member.mojo). Published: RobustScaler (kind 0,
`_mojolearn_member = (35, 0)`), MaxAbsScaler (kind 1, `(35, 1)`; where the
image ships the direct fit, PREP3_MAXABS, the member runs it for a whole X,
as the door did, lane pyout-w4-L6), Binarizer (kind 2, `(35, 2)`), Normalizer (kind 3, `(35, 3)`),
PolynomialFeatures (kind 4, `(35, 4)`), QuantileTransformer (kind 5,
`(35, 5)`; a subsample below 1 is scikit-learn's refusal, in the door and
here), PowerTransformer (kind 6, `(35, 6)`), SimpleImputer (kind 7, `(35, 7)`),
KBinsDiscretizer (kind 8, `(35, 8)`; subsample / random_state as the
door's `kbins_sample_words`), SplineTransformer (kind 9,
`(35, 9)`), OrdinalEncoder (kind 10, `(35, 10)`) and OneHotEncoder (kind
11, `(35, 11)`) in every form the encode door serves (lane mf-enc6): given
categories (DATA, read here once), the infrequent grouping, a drop given
per column (DATA), every handle_unknown (OneHotEncoder's transform warnings
are the state's notice words, raised by the caller: core/member_notices.mojo
MEMBER_NOTICE_ONEHOT_UNKNOWN) and the FAST image's packed category route.
The family's other classes
(TargetEncoder IterativeImputer) carry no mark (each blocker in the lane's
RESULT file): a caller keeps their own doors, and admit refuses their kinds
in words.

  * `prep_member_admit` (UNPACK, once per member): the estimator's own route
    (`scaler_entries`, `scaler_route_held`: one record read; the x_prep
    transport entry and its capability bits), the switches the door reads
    per call (read once here), and the parameter words with the door's own
    checks in its order.
  * `prep_member_pack` (PACK): the fitted attributes of the door's fit
    (the deleted bindings/robust_native_pack.mojo `robust_fit`, bindings/maxabs_native_door.mojo
    `maxabs_fit`), from the state's blocks.
  * `prep_member_state` (UNPACK): a member state from a fitted estimator.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and two block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.classical_arrays_door import classical_address
from bindings.py_balanced import py_call, py_get, py_type, py_setitem, py_contains
from bindings.scaler_lifecycle_native_door import scaler_entries, scaler_requested_mode
from bindings.scaler_door_unpack import scaler_door_calls
# Lane pyout-w4d-L6: the route admission and the Binarizer / Normalizer admission and import moved unchanged to the
# leaf providers/python/member_prep_route_unpack.mojo (the stateless door's adapters import it without a cycle).
from providers.python.member_prep_route_unpack import (
    prep_kbins_admit as _kbins_admit, prep_kbins_state as _kbins_state,
    prep_route_admit as _route_admit, prep_stateless_admit as _stateless_admit, prep_stateless_state as _stateless_state,
    prep_poly_admit as _poly_admit, prep_poly_state as _poly_state,
    prep_quantile_admit as _quantile_admit, prep_power_admit as _power_admit, prep_int_field as _int_field,
    prep_import_vector as _import_vector, prep_quantile_power_state as _quantile_power_state,
    prep_imputer_admit as _imputer_admit, prep_import_indices as _import_indices, prep_imputer_state as _imputer_state,
    prep_spline_admit as _spline_admit, prep_spline_state as _spline_state,
    prep_ordinal_admit as _ordinal_admit, prep_onehot_admit as _onehot_admit, prep_encoder_state as _encoder_state,
)
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.prep_normalizer_lifecycle_unpack import _normalizer_norm as normalizer_norm
from bindings.prep_stateless_words_unpack import _fam as stateless_fam
from bindings.classical_arrays_door import classical_typed
from x_prep.prep_stateless_native_run import I64P, _poly_powers
from bindings.prep_encode_words_unpack import IDN_STATS_BLOCKED
from bindings.prep_encode_native_door import (
    _int_list as enc_int_list, encode_auto_categories, encode_drop_fields, encode_infrequent_fields,
)
# Lane pyout-w5-L6: the encoders' admission and import moved to the route leaf (imported above); the UNPACK helpers
# they read live in bindings/prep_encode_cats_unpack.mojo.
from bindings.prep_encode_cats_run import CatAuto, CatInfrequent
from bindings.prep_encode_onehot_run import OH_DROP_NONE
from bindings.prep_encode_imputer_run import IMP_MEAN, IMP_MEDIAN, IMP_MOST_FREQUENT, IMP_CONSTANT
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.scaler_route_unpack import (
    scaler_route_held, scaler_held_caps, scaler_held_flags, ScalerHeld, SCALER_CAP_MAXABS_DIRECT,
)
from bindings.x_prep_native_owner_door import xprep_caps, xprep_storage, xprep_take
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.robust_native_unpack import _quantiles as robust_quantiles, robust_range_refuse, robust_select_unpack
from bindings.robust_keys_unpack import robust_keys
from x_prep.robust_native_run import robust_range_valid, robust_unit_refuse
from bindings.robust_native_unpack import _truth as robust_truth
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import entry_ref_mode, entry_ref_vendor
from core.hostptr import f32_ptr
from core.prep_member import (
    PREP_KIND_ROBUST, PREP_ROBUST_PARAM_COUNT, PREP_BLOCK_CENTER, PREP_BLOCK_SCALE,
    PREP_KIND_MAXABS, PREP_MAXABS_PARAM_COUNT, PREP_BLOCK_MAX_ABS,
    PREP_KIND_BINARIZER, PREP_KIND_NORMALIZER, PREP_STATELESS_PARAM_COUNT,
    PREP_KIND_POLYNOMIAL, PREP_KIND_QUANTILE, PREP_KIND_POWER,
    PREP_POLY_PARAM_COUNT, PREP_QUANTILE_PARAM_COUNT, PREP_POWER_PARAM_COUNT,
    PREP_BLOCK_EXTRA, PREP_BLOCK_ANCHOR, PREP_BLOCK_ANCHOR_KIND,
    PREP_KIND_IMPUTER, PREP_IMPUTER_PARAM_COUNT,
    PREP_KIND_KBINS, PREP_KBINS_HEADER, PREP_KBINS_ONEHOT, PREP_KBINS_ONEHOT_DENSE, PREP_KBINS_ORDINAL,
    PREP_KIND_SPLINE, PREP_SPLINE_HEADER, PREP_KIND_ORDINAL, PREP_KIND_ONEHOT, PREP_BLOCK_GROUPS,
    PREP_BLOCK_INFREQUENT, PREP_BLOCK_DROP_IDX,
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS,
    PREP_ROUTE_MAXABS_DIRECT,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)


def _robust_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    # A SERVING admission of a fitted estimator (bindings/member_held_door.mojo `member_held`: a transform on its
    # fitted state) runs on the image of the mode it was FITTED in, as the public transform always did
    # (`numeric_mode_`; lane pyout-L6): a `set_params(numeric_mode=...)` after the fit does not move it.
    var mode = scaler_requested_mode(fields, context)
    if owner.serving:
        var fitted = py_get(fields, "numeric_mode_")
        if fitted is not None:
            mode = fitted
    var entries = scaler_entries(model, mode, context)
    prep_robust_fill(model, fields, mode, entries, context, owner)
    prep_robust_route(model, entries, scaler_route_held(model, entries), context, owner)


def prep_robust_route(model: PythonObject, entries: PythonObject, held: ScalerHeld, context: PythonObject,
    mut owner: MemberOwner) raises:
    """RobustScaler's member route over the image `entries` and its held selection `held` (the transport entry,
    its capability bits, the image words): fills `owner.plan.route` and `.pins`. Run after `prep_robust_fill`'s
    refusals, where the admission always resolved it. The public adapter runs it once per estimator and image
    (lane typed-core-L8 wave 4: a refit on the same `entries` reuses its held plan's route)."""
    _route_admit(model, entries, context, owner, scaler_held_caps(held), True)


def prep_robust_fill(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    """RobustScaler's parameter admission over an image the caller already resolved (`mode`, `entries`: the
    public door resolves them once for its X admission, lane pyout-L6; `_robust_admit` resolves them for every
    other caller): the door's reads and refusals in its order. Fills `owner.plan.params`; the route is
    `prep_robust_route`'s."""
    # The door's UNPACK and RUN (bindings/robust_native_pack.mojo, x_prep/robust_native_run.mojo; lane typed-core-L1):
    # the same admission, refusals and quantile route, in the door's order.
    var nk = robust_keys()
    var given = fields["quantile_range"]
    var quantiles = robust_quantiles(given, context, nk)
    var lo = Float64(py=quantiles[0])
    var hi = Float64(py=quantiles[1])
    if not robust_range_valid(lo, hi):
        robust_range_refuse(given)
    var unit = robust_truth(fields["unit_variance"], context)
    robust_unit_refuse(unit, lo, hi)
    var words = List[Float64](length=PREP_ROBUST_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_ROBUST)
    words[1] = 1.0 if robust_truth(fields["with_centering"], context) else 0.0
    words[2] = 1.0 if robust_truth(fields["with_scaling"], context) else 0.0
    words[3] = lo
    words[4] = hi
    words[5] = 1.0 if unit else 0.0
    var select = robust_select_unpack(mode, entries, context, nk)
    words[6] = 1.0 if select else 0.0
    # The door reads this per call; a member reads it once, here.
    # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    words[7] = 1.0
    words[8] = 1.0 if xprep_r3("work") else 0.0
    owner.plan.params = words^


def _maxabs_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    var mode = scaler_requested_mode(fields, context)
    var entries = scaler_entries(model, mode, context)
    var held = scaler_route_held(model, entries)
    prep_maxabs_fill(model, entries, held, scaler_held_flags(held, entries), context, owner)
    return True


def prep_maxabs_fill(model: PythonObject, entries: PythonObject, held: ScalerHeld, flags: Int,
    context: PythonObject, mut owner: MemberOwner) raises:
    """MaxAbsScaler's admission over an image route the caller already resolved (`entries`, the held selection
    `held` and its capability bits `flags`: the public door resolves them once for its X admission, lane
    pyout-w4-L6; `_maxabs_admit` resolves them for every other caller). Fills `owner.plan.route`, `.params` and
    `.pins`. Where the image ships the door's direct fit (SCALER_CAP_MAXABS_DIRECT, the measured PREP3_MAXABS route)
    the route carries PREP_ROUTE_MAXABS_DIRECT and the member's fit over a whole host X runs it, as the door's fit."""
    _route_admit(model, entries, context, owner, scaler_held_caps(held), True)
    if (flags & SCALER_CAP_MAXABS_DIRECT) != 0:
        owner.plan.route.flags |= PREP_ROUTE_MAXABS_DIRECT
    owner.plan.params = prep_maxabs_words()


def prep_maxabs_words() raises -> List[Float64]:
    """MaxAbsScaler's parameter words (core/prep_member.mojo layout), read where the door read them: per fit."""
    var words = List[Float64](length=PREP_MAXABS_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_MAXABS)
    # TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    words[1] = 1.0
    words[2] = 1.0 if xprep_r3("work") else 0.0
    return words^


# Lane pyout-w4f-L6: `_poly_admit` moved unchanged to the leaf providers/python/member_prep_route_unpack.mojo
# (`prep_poly_admit`; the PolynomialFeatures adapter the stateless door calls imports it without a module cycle).
# Lane pyout-w4i-L6: `_spline_admit` and `_spline_state` moved unchanged to the same leaf (`prep_spline_admit`,
# `prep_spline_state`) for the SplineTransformer adapter.


# Lane pyout-w5-L6: `_encoder_route`, `_encoder_words`, `_ordinal_admit`, `_onehot_admit` and `_encoder_state` moved
# unchanged to the leaf providers/python/member_prep_route_unpack.mojo (`prep_ordinal_admit`, `prep_onehot_admit`,
# `prep_encoder_state`, imported back under the old names), for an encoder adapter the encode door calls.


def prep_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    if kind == PREP_KIND_ROBUST:
        _robust_admit(model, fields, context, owner)
        return True
    if kind == PREP_KIND_MAXABS:
        return _maxabs_admit(model, fields, context, owner)
    if kind == PREP_KIND_BINARIZER or kind == PREP_KIND_NORMALIZER:
        _stateless_admit(model, fields, kind, context, owner)
        return True
    if kind == PREP_KIND_POLYNOMIAL:
        _poly_admit(model, fields, context, owner)
        return True
    if kind == PREP_KIND_QUANTILE:
        return _quantile_admit(model, fields, context, owner)
    if kind == PREP_KIND_POWER:
        _power_admit(model, fields, context, owner)
        return True
    if kind == PREP_KIND_IMPUTER:
        _imputer_admit(model, fields, context, owner)
        return True
    if kind == PREP_KIND_KBINS:
        return _kbins_admit(model, fields, context, owner)
    if kind == PREP_KIND_SPLINE:
        _spline_admit(model, fields, context, owner)
        return True
    if kind == PREP_KIND_ORDINAL:
        return _ordinal_admit(model, fields, context, owner)
    if kind == PREP_KIND_ONEHOT:
        return _onehot_admit(model, fields, context, owner)
    raise Error("ValueError: mojolearn: Prep member kind " + String(kind) + " is not published")


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _vector(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # The door's fitted vector type (`xprep_take` of a storage), so the
    # door's transform admits it as an exact fitted Array.
    var count = view.rows * view.cols
    var storage = xprep_storage(count, context)
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=storage[1])), src=f32_ptr(view.data), count=count)
    return xprep_take(storage[0], 0, count, 0, context["output_context"])


def prep_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the door's fit does."""
    if plan.kind < PREP_KIND_ROBUST or plan.kind > PREP_KIND_ONEHOT:
        raise Error("ValueError: mojolearn: Prep member kind " + String(plan.kind) + " is not published")
    var call = MemberCall(plan.route, state)
    var scalars = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var d = Int(words[0])
    if plan.kind == PREP_KIND_IMPUTER:
        _pack_imputer(fields, context, plan, call, d, words[1] != 0.0)
        return
    if plan.kind == PREP_KIND_KBINS:
        _pack_kbins(fields, context, plan, call, d, Int(words[1]))
        return
    if plan.kind == PREP_KIND_SPLINE:
        _pack_spline(fields, context, plan, call, d, Int(words[1]), Int(words[2]), Int(words[3]))
        return
    if plan.kind == PREP_KIND_ORDINAL or plan.kind == PREP_KIND_ONEHOT:
        _pack_encoder(model, fields, context, plan, call, d, Int(words[1]))
        return
    if plan.kind == PREP_KIND_POLYNOMIAL or plan.kind == PREP_KIND_QUANTILE or plan.kind == PREP_KIND_POWER:
        _pack_stateless_fitted(fields, context, plan, call, d, Int(words[1]) if plan.kind != PREP_KIND_POWER else 0)
        return
    if plan.kind == PREP_KIND_BINARIZER or plan.kind == PREP_KIND_NORMALIZER:
        # The doors' fit fields (Binarizer `_fit`; Normalizer normalizer_fit
        # also sets the fitted flag).
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
        if plan.kind == PREP_KIND_NORMALIZER:
            py_setitem(fields, "_mojolearn_fitted", True)
        return
    if plan.kind == PREP_KIND_MAXABS:
        # The door's maxabs_fit attributes, in its order.
        var seen = Int(words[1])
        py_setitem(fields, "max_abs_", _vector(_export(plan, call, PREP_BLOCK_MAX_ABS), context))
        py_setitem(fields, "scale_", _vector(_export(plan, call, PREP_BLOCK_SCALE), context))
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "n_samples_seen_", seen)
        py_setitem(fields, "numeric_mode_", scaler_requested_mode(fields, context))
        py_setitem(fields, "_mojolearn_fitted", True)
        if py_contains(fields, "feature_names_in_"):
            _ = py_call(fields.pop, "feature_names_in_")
        return
    var center = _export(plan, call, PREP_BLOCK_CENTER)
    py_setitem(fields, "center_", _vector(center, context) if center.cols > 0 else PythonObject(None))
    var scale = _export(plan, call, PREP_BLOCK_SCALE)
    py_setitem(fields, "scale_", _vector(scale, context) if scale.cols > 0 else PythonObject(None))
    py_setitem(fields, "numeric_mode_", scaler_requested_mode(fields, context))
    py_setitem(fields, "n_features_in_", d)
    py_setitem(fields, "_mojolearn_fitted", True)
    if py_contains(fields, "feature_names_in_"):
        _ = py_call(fields.pop, "feature_names_in_")


def _pack_kbins(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall, d: Int,
    stride: Int) raises:
    """The encode door's `_kbins_fit` PACK, in its order: bin_edges_ (one
    vector of n_bins_ + 1 edges per column), n_bins_ (int64), the flat
    `_edges` / `_ne` the door's transform reads, `_stride`."""
    var edges = _export(plan, call, PREP_BLOCK_CENTER)
    var counts = _export(plan, call, PREP_BLOCK_SCALE)
    if edges.rows * edges.cols != d * stride or counts.rows * counts.cols != d:
        raise Error("RuntimeError: mojolearn: a fitted KBinsDiscretizer block has the wrong size")
    var output = context["output_context"]
    var bin_edges = Python.list()
    var n_bins_ = classical_typed(Python.tuple(d), "<i8", output)
    var dest = I64P(unsafe_from_address=Int(py=classical_address(n_bins_)))
    var ne = f32_ptr(counts.data)
    for j in range(d):  # driver-loop: over the per-column edge counts (feature metadata)
        var count = Int(ne[j])
        _ = py_call(bin_edges.append, _vector(MemberMatrix(edges.data + 4 * j * stride, 1, count), context))
        dest[j] = Int64(count - 1)
        _ = n_bins_  # keep the Python object alive through the native write above
    py_setitem(fields, "bin_edges_", bin_edges)
    py_setitem(fields, "n_bins_", n_bins_)
    py_setitem(fields, "_edges", _vector(edges, context))
    py_setitem(fields, "_ne", _vector(counts, context))
    py_setitem(fields, "_stride", stride)
    py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
    py_setitem(fields, "n_features_in_", d)


def _encoder_state_of(plan: MemberPlan, mut call: MemberCall, d: Int, kmax: Int) raises -> CatAuto:
    # The fitted category state from the member's blocks (the docstring's table).
    var block = _export(plan, call, PREP_BLOCK_CENTER)
    var sizes = _export(plan, call, PREP_BLOCK_SCALE)
    var missing = _export(plan, call, PREP_BLOCK_EXTRA)
    if (block.rows * block.cols != max(d * kmax, 1) or sizes.rows * sizes.cols != d
            or missing.rows * missing.cols != d):
        raise Error("RuntimeError: mojolearn: a fitted encoder block has the wrong size")
    var state = CatAuto()
    state.d = d
    state.kmax = kmax
    state.block = List[Float32](length=block.rows * block.cols, fill=Float32(0))
    unsafe_memcpy(dest=f32_ptr(Int(state.block.unsafe_ptr())), src=f32_ptr(block.data), count=len(state.block))
    var sp = f32_ptr(sizes.data)
    var mp = f32_ptr(missing.data)
    for j in range(d):  # driver-loop: over the per-column category counts (feature metadata)
        state.sizes.append(Int(sp[j]))
        state.missing.append(Int(mp[j]))
    return state^


def _block_lists(view: MemberMatrix, d: Int) raises -> List[List[Int]]:
    # Per-column lists from export words `[k, k words]` (core/prep_member.mojo `_lists_words`).
    var words = f32_ptr(view.data)
    var count = view.rows * view.cols
    var lists = List[List[Int]]()
    var at = 0
    for _ in range(d):  # driver-loop: over the per-column lists (feature metadata)
        if at >= count:
            raise Error("RuntimeError: mojolearn: a fitted encoder block has the wrong size")
        var k = Int(words[at])
        var column = List[Int](capacity=k)
        for i in range(k):  # driver-loop: over one column's list
            column.append(Int(words[at + 1 + i]))
        lists.append(column^)
        at += 1 + k
    return lists^


def _block_ints(view: MemberMatrix) raises -> List[Int]:
    # A fitted float32 index block as ints (-1: None).
    var words = f32_ptr(view.data)
    var out = List[Int](capacity=view.rows * view.cols)
    for i in range(view.rows * view.cols):  # driver-loop: over the per-column indices (feature metadata)
        out.append(Int(words[i]))
    return out^


def _pack_encoder(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    mut call: MemberCall, d: Int, kmax: Int) raises:
    """The encode door's fit PACK in its order (bindings/prep_encode_native_door.mojo
    `encode_auto_categories`: categories_, the category record, `_missing`,
    `_infrequent` / `_grouping` None; with the grouping
    `encode_infrequent_fields`: `_infrequent`, `_grouping`,
    infrequent_categories_; OneHotEncoder's `encode_drop_fields`:
    `_drop_after` / drop_idx_), then its fields."""
    var state = _encoder_state_of(plan, call, d, kmax)
    encode_auto_categories(model, fields, state, context)
    var groups = _export(plan, call, PREP_BLOCK_GROUPS)
    if groups.rows * groups.cols > 0:
        var lists = CatInfrequent()
        lists.groups = _block_lists(groups, d)
        lists.infrequent = _block_lists(_export(plan, call, PREP_BLOCK_INFREQUENT), d)
        var columns = List[List[Float32]](capacity=d)
        for j in range(d):  # driver-loop: over the per-column category words (feature metadata)
            columns.append(state.column(j))
        encode_infrequent_fields(fields, lists, columns, context)
    if plan.kind == PREP_KIND_ONEHOT:
        var after = _block_ints(_export(plan, call, PREP_BLOCK_ANCHOR))
        var idx = _block_ints(_export(plan, call, PREP_BLOCK_DROP_IDX))
        encode_drop_fields(fields, after, idx, Int(plan.params[5]) == OH_DROP_NONE)
    py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
    py_setitem(fields, "n_features_in_", d)


def _pack_spline(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall, d: Int,
    nk: Int, k: Int, features: Int) raises:
    """The encode door's `_spline_fit` PACK, in its order: `_knots`, then
    per column bsplines_ (its knot row), `_lo`, `_hi`; `_nk`, `_k`,
    n_features_out_, numeric_mode_, n_features_in_."""
    var wd = nk + 2 * k
    var knots = _export(plan, call, PREP_BLOCK_CENTER)
    if knots.rows * knots.cols != d * wd:
        raise Error("RuntimeError: mojolearn: a fitted SplineTransformer block has the wrong size")
    py_setitem(fields, "_knots", _vector(knots, context))
    var bsplines = Python.list()
    var lows = Python.list()
    var highs = Python.list()
    var words = f32_ptr(knots.data)
    for c in range(d):  # driver-loop: per-column fitted spline knots (feature count)
        _ = py_call(bsplines.append, _vector(MemberMatrix(knots.data + 4 * c * wd, 1, wd), context))
        _ = py_call(lows.append, PythonObject(Float64(words[c * wd + k])))
        _ = py_call(highs.append, PythonObject(Float64(words[c * wd + k + nk - 1])))
    py_setitem(fields, "bsplines_", bsplines)
    py_setitem(fields, "_lo", lows)
    py_setitem(fields, "_hi", highs)
    py_setitem(fields, "_nk", nk)
    py_setitem(fields, "_k", k)
    py_setitem(fields, "n_features_out_", features)
    py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
    py_setitem(fields, "n_features_in_", d)


def _matrix(view: MemberMatrix, rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    # A (rows, cols) C-order fitted array of the door's storage type.
    var count = view.rows * view.cols
    if count != rows * cols:
        raise Error("RuntimeError: mojolearn: a fitted Prep member block has the wrong size")
    var storage = xprep_storage(count, context)
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=storage[1])), src=f32_ptr(view.data), count=count)
    return xprep_take(storage[0], 0, rows, cols, context["output_context"])


def _optional(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    return _vector(view, context) if view.rows * view.cols > 0 else PythonObject(None)


def _typed_words(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    # The door's `_words`: index words as a "<f4" classical array (count >= 1).
    var count = view.rows * view.cols
    var out = classical_typed(Python.tuple(count), "<f4", context["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(view.data), count=count)
    return out


def _index_list(view: MemberMatrix) raises -> List[Int]:
    var out = List[Int](capacity=view.rows * view.cols)
    var words = f32_ptr(view.data)
    for i in range(view.rows * view.cols):  # driver-loop: over fitted column indices (feature metadata)
        out.append(Int(words[i]))
    return out^


def _pack_imputer(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall, d: Int,
    shared: Bool) raises:
    """The encode door's `_imputer_fit` PACK, in its order (statistics_ and
    `_fill` are one object unless the strategy is constant or a column was
    empty)."""
    var statistics = _vector(_export(plan, call, PREP_BLOCK_CENTER), context)
    py_setitem(fields, "statistics_", statistics)
    py_setitem(fields, "_fill", statistics if shared else _vector(_export(plan, call, PREP_BLOCK_SCALE), context))
    py_setitem(fields, "_keep", enc_int_list(_index_list(_export(plan, call, PREP_BLOCK_EXTRA))))
    py_setitem(fields, "_indicator", enc_int_list(_index_list(_export(plan, call, PREP_BLOCK_ANCHOR))))
    py_setitem(fields, "numeric_mode_", context["backend_fields"]["_DEFAULT_MODE"])
    py_setitem(fields, "n_features_in_", d)


def _pack_stateless_fitted(fields: PythonObject, context: PythonObject, plan: MemberPlan, mut call: MemberCall,
    d: Int, second: Int) raises:
    """The stateless door's fitted attributes (`_fit` polynomial branch,
    `_quantile_fit`, `_power_fit`), in its order. `second` is the scalars
    block's second word (n_output_features_, n_quantiles_)."""
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    if plan.kind == PREP_KIND_POLYNOMIAL:
        var nout = second
        var index_view = _export(plan, call, PREP_BLOCK_CENTER)
        var index_words = _typed_words(index_view, context)
        var start_view = _export(plan, call, PREP_BLOCK_SCALE)
        var start_words = _typed_words(start_view, context)
        # powers_ from the term table, as the door's `_poly_powers`.
        var index = List[Int](capacity=index_view.cols)
        var start = List[Int](capacity=start_view.cols)
        var ip = f32_ptr(index_view.data)
        var sp = f32_ptr(start_view.data)
        for i in range(index_view.rows * index_view.cols):  # driver-loop: over polynomial term table words (feature metadata)
            index.append(Int(ip[i]))
        for i in range(start_view.rows * start_view.cols):  # driver-loop: over polynomial term starts (feature metadata)
            start.append(Int(sp[i]))
        var powers = classical_typed(Python.tuple(max(nout, 1), d), "<i8", context["output_context"])
        _poly_powers(I64P(unsafe_from_address=Int(py=classical_address(powers))), d, nout, index, start)
        _ = powers  # keep the Python object alive through the native call above
        py_setitem(fields, "_poly_index", index_words)
        py_setitem(fields, "_poly_start", start_words)
        py_setitem(fields, "n_output_features_", nout)
        py_setitem(fields, "powers_", powers)
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", mode)
        return
    if plan.kind == PREP_KIND_QUANTILE:
        var nq = second
        py_setitem(fields, "_q", _vector(_export(plan, call, PREP_BLOCK_CENTER), context))
        py_setitem(fields, "quantiles_", _matrix(_export(plan, call, PREP_BLOCK_EXTRA), nq, d, context))
        py_setitem(fields, "references_", _vector(_export(plan, call, PREP_BLOCK_SCALE), context))
        py_setitem(fields, "n_quantiles_", nq)
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)
        return
    py_setitem(fields, "lambdas_", _vector(_export(plan, call, PREP_BLOCK_EXTRA), context))
    py_setitem(fields, "_pt_anchor", _optional(_export(plan, call, PREP_BLOCK_ANCHOR), context))
    py_setitem(fields, "_pt_anchor_kind", _optional(_export(plan, call, PREP_BLOCK_ANCHOR_KIND), context))
    py_setitem(fields, "_mean", _optional(_export(plan, call, PREP_BLOCK_CENTER), context))
    py_setitem(fields, "_scale", _optional(_export(plan, call, PREP_BLOCK_SCALE), context))
    py_setitem(fields, "_method", Int(plan.params[1]))
    py_setitem(fields, "numeric_mode_", mode)
    py_setitem(fields, "n_features_in_", d)


def _import(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int, d: Int,
    context: PythonObject) raises:
    var source = fields[name]
    call.block = block
    call.flags = 0
    if source is None:
        call.x = MemberMatrix(0, 1, 0)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        return
    var vector = prep_fitted_vector(source, context)
    if Int(py=vector.size) != d:
        raise Error(("MaxAbsScaler " if plan.kind == PREP_KIND_MAXABS else "RobustScaler ") + name
                    + " must hold one value per feature")
    call.x = MemberMatrix(Int(py=classical_address(vector)), 1, d)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = vector


def prep_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var maxabs = plan.kind == PREP_KIND_MAXABS
    if plan.kind == PREP_KIND_BINARIZER or plan.kind == PREP_KIND_NORMALIZER:
        return _stateless_state(fields, plan)
    if plan.kind == PREP_KIND_POLYNOMIAL or plan.kind == PREP_KIND_QUANTILE or plan.kind == PREP_KIND_POWER:
        return _fitted_state(fields, context, plan)
    if plan.kind == PREP_KIND_IMPUTER:
        return _imputer_state(fields, context, plan)
    if plan.kind == PREP_KIND_KBINS:
        return _kbins_state(fields, context, plan)
    if plan.kind == PREP_KIND_SPLINE:
        return _spline_state(fields, context, plan)
    if plan.kind == PREP_KIND_ORDINAL or plan.kind == PREP_KIND_ONEHOT:
        return _encoder_state(model, fields, context, plan)
    if plan.kind != PREP_KIND_ROBUST and not maxabs:
        raise Error("ValueError: mojolearn: Prep member kind " + String(plan.kind) + " is not published")
    if (not py_contains(fields, "n_features_in_")
            or not py_contains(fields, "max_abs_" if maxabs else "center_")):
        raise Error("NotFittedError: this member is not fitted yet")
    var bi = builtin_types()
    var estimator = String("MaxAbsScaler") if maxabs else String("RobustScaler")
    if py_type(fields["n_features_in_"]) is not bi[].t_int:
        raise Error("TypeError: " + estimator + " n_features_in_ must be a native integer")
    var d = Int(py=fields["n_features_in_"])
    var scalars: List[Float64] = [Float64(d)]
    if maxabs:
        if not py_contains(fields, "n_samples_seen_") or py_type(fields["n_samples_seen_"]) is not bi[].t_int:
            raise Error("TypeError: MaxAbsScaler n_samples_seen_ must be a native integer")
        scalars.append(Float64(Int(py=fields["n_samples_seen_"])))
        # A None max_abs_ / scale_ imports an empty block (`_import`): the public transform read scale_ alone and
        # transformed without a divisor when it was None (the deleted bindings/maxabs_native_door.mojo
        # `_maxabs_apply`; lane pyout-w4-L6), and the member's transform does the same.
    var call = member_new(plan)
    try:
        _import(plan, call, fields, "max_abs_" if maxabs else "center_", PREP_BLOCK_CENTER, d, context)
        _import(plan, call, fields, "scale_", PREP_BLOCK_SCALE, d, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# Lane pyout-w4g-L6: `_int_field`, `_import_vector` and the quantile / power branches of `_fitted_state` moved
# unchanged to the admission leaf (`prep_int_field`, `prep_import_vector`, `prep_quantile_power_state`).
def _fitted_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    # PolynomialFeatures / QuantileTransformer / PowerTransformer: the
    # attributes the stateless door's transform reads.
    if plan.kind == PREP_KIND_POLYNOMIAL:
        # Lane pyout-w4f-L6: the polynomial branch moved unchanged to the admission leaf (the public adapter's miss).
        return _poly_state(fields, context, plan)
    return _quantile_power_state(fields, context, plan)


# Lane pyout-w4g-L6: `_import_indices` and `_imputer_state` moved unchanged to the admission leaf
# (`prep_import_indices`, `prep_imputer_state`), as `_imputer_admit` (`prep_imputer_admit`).
