# SPDX-License-Identifier: Apache-2.0
"""The selectors' PUBLIC adapter (lane pyout-w5-L6, docs/plans/PYTHON_OUT_OF_CORE.md): VarianceThreshold's fit and
fit_transform, SelectKBest's fit and fit_transform (`kbest_public_fit`, called by the encode door; see its docstring for
its route record) and every `_SelectorMixin.transform` the stateless door serves (VarianceThreshold, SelectKBest) as
UNPACK -> `member_call` -> PACK over the Select member (core/select_member.mojo, kind 0 VarianceThreshold, kind 1
SelectKBest), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo, its no-array form). The
door (bindings/prep_stateless_native_door.mojo `_stateless_kinds`) keeps the public lifecycle around these and decides
and computes nothing of its own; it admits X (`xprep_values`) before calling here, as before.

  UNPACK  the image selection of the door (`stateless_entries`: the process's default mode at fit, `numeric_mode_` at
          transform; the door hands it in), X's admitted record, the door's fitted refusals at transform in its words
          and order (`_select_keep`), the kept columns of the CURRENT `_mask` (`_support_columns`, per call, as the
          door: a user edit of `_mask` behaves as before); the family's admission (the route words, the image words,
          threshold) on the estimator's FIRST fit only: a refit reuses the held plan (`member_held_route_plan`) and
          re-reads the threshold, which the door read per fit.
  RUN     one member operation with the GIL released (the family is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT into a NEW state (VarianceThreshold's `_variance_fit` program), or TRANSFORM (one gather_cols
          stage, the door's `_select_gather_run`) in the door's own arena (`xprep_storage` of `select_dst_arena`,
          handed as `dst` under MEMBER_DST_ARENA: the member runs there and copies nothing), the kept columns as words
          past the kind's words (SELECT_COLUMNS_GIVEN).
  PACK    `variances_` (a view of the state's VARIANCES block), `_mask` (a new list of bools, as the door),
          `numeric_mode_`, `n_features_in_`, in the door's `_variance_fit` order; the output with the door's
          `xprep_take(arena, out, n, k)` (a view of a large mapped arena, else one copy, by the door's thresholds).

THE BLOCK LIST: `variances_` -> SELECT_BLOCK_VARIANCES (a view; not compared: no transform reads it); `_mask` -> a list
built from SELECT_BLOCK_SUPPORT at fit (never a view; read per transform from the field, never compared);
`n_features_in_` -> SCALARS[0] (a word, compared: the transform reads only the width from the state). The hold is the
no-array form (`member_held_scalars`, the one marker view): the transform hands the member the current kept columns,
so a state that is stale in anything but the width cannot change an output. A MISS (no owner: unpickle, clone, copy,
a SelectKBest fitted by its encode door, a changed width) imports a SERVING state once (support of the current kept
columns and the width, `select_serving_state`) and holds it. Without the owner type loaded (`member_held_type_ready`
False) a fit's state is freed after its PACK (`variances_` copied) and each transform imports once and frees.

SERIAL BY NATURE: one public operation's UNPACK and PACK (a few record reads, the support list over the features); the
member's programs run X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_scalars_keep, member_held_scalars, member_held_route_plan, member_route_keep, member_route_plan,
)
from bindings.classical_labels_door import classical_encode_labels
from bindings.admitted_input_unpack import admit_f32
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_words_unpack import _support_columns
from bindings.x_prep_native_owner_door import xprep_take
from bindings.classical_arrays_door import classical_address, classical_typed
from core.hostptr import f32_ptr
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_I32,
)
from core.member_families import MEMBER_FAMILY_SELECT
from core.select_member import (
    SELECT_KIND_VARIANCE, SELECT_KIND_KBEST, SELECT_BLOCK_VARIANCES, SELECT_BLOCK_SUPPORT, SELECT_BLOCK_SCORES,
    SELECT_BLOCK_PVALUES, SELECT_COLUMNS_GIVEN, SELECT_EXPORT_REFUSED, SELECT_Y_OF_ROWS,
    SELECT_SCORE_F_CLASSIF, SELECT_SCORE_CHI2, SELECT_SCORE_MI_CLASSIF, select_dst_arena,
)
from providers.python.member_select_route_unpack import (
    select_variance_admit_on, select_variance_words, select_serving_admit, select_serving_state,
    select_kbest_admit_on, select_kbest_words,
)
from providers.python.prep_binarizer_public_door import prep_record_x, prep_stateless_member_call, prep_stateless_dst

# The door's refusal of a fit that keeps no feature: the member's words up to the threshold's text, which the PACK
# rebuilds with Python's own format(threshold, ".5f") (the member's `_fixed5` serves native callers).
comptime _NO_FEATURE = "No feature in X meets the variance threshold "


def _name(model: PythonObject) raises -> String:
    return String(py_type(model).__name__)


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The door's float32 array of the words, one copy (the loose rule's PACK, and a refused fit's).
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _export(plan: MemberPlan, mut call: MemberCall, block: Int, flags: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _mask(support: MemberMatrix, d: Int) raises -> PythonObject:
    """The door's `_mask`: a new list of exact bools over the support words."""
    var words = f32_ptr(support.data)
    var mask = Python.list()
    for j in range(d):  # driver-loop: over the fitted support mask (feature metadata)
        _ = py_call(mask.append, PythonObject(words[j] != 0))
    return mask


def _kept(support: MemberMatrix, d: Int) -> Int:
    var words = f32_ptr(support.data)
    var k = 0
    for j in range(d):  # driver-loop: over the fitted support mask (feature metadata)
        if words[j] != 0:
            k += 1
    return k


def _fit_plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's fit: the one its held state was made with on this image selection and
    context (a refit resolves nothing; the threshold is re-read here, as the door read it per fit), else admitted and
    resolved ONCE here (the admission reads the threshold)."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published and prior.plan.kind == SELECT_KIND_VARIANCE:
        var plan = prior.plan.copy()
        # The door's `_variance_fit` reads: the route's capabilities (held in the plan), then float(threshold). The
        # image words of a held plan are this selection's (a serving plan carries them too).
        plan.params = select_variance_words(fields, mode, entries)
        return plan^
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_SELECT
    owner.plan.kind = SELECT_KIND_VARIANCE
    select_variance_admit_on(model, fields, mode, entries, run, owner)
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SELECT, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _refused_pack(fields: PythonObject, plan: MemberPlan, state: Int, d: Int, run: PythonObject) raises:
    """A fit that kept no feature: the door wrote `variances_` (its arena's copy) and `_mask` (all False) before its
    refusal, so the PACK does too, from the refused state's words (SELECT_EXPORT_REFUSED). Failure path only."""
    var call = MemberCall(plan.route, state)
    var variances = _export(plan, call, SELECT_BLOCK_VARIANCES, SELECT_EXPORT_REFUSED)
    py_setitem(fields, "variances_", _copy_words(variances.data, d, run))
    var support = _export(plan, call, SELECT_BLOCK_SUPPORT, SELECT_EXPORT_REFUSED)
    py_setitem(fields, "_mask", _mask(support, d))


def variance_public_fit(model: PythonObject, values: PythonObject, entries: PythonObject, run: PythonObject,
    project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the kept columns of the training rows) of the
    public VarianceThreshold `model` over the door's admitted X record `values`, on the image selection `entries` of
    the process's default mode and the route context `run`."""
    var fields = py_fields(model)
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var x = prep_record_x(values)
    var plan = _fit_plan(model, fields, mode, entries, run)
    var call = member_new(plan)
    try:
        # RUN: `_variance_fit`'s program (column statistics, var_ptp, the binary64 key and compare).
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        var message = String(error)
        if message.startswith(_NO_FEATURE):
            # The door's PACK before its refusal, then its words with Python's .5f text of the threshold.
            try:
                _refused_pack(fields, plan, call.state, x.cols, run)
            finally:
                member_free(plan, call)
            var builtins = native_loaded_module("builtins")
            var text = _NO_FEATURE + String(py_call(builtins.format, fields["threshold"], ".5f"))
            if x.rows == 1:
                text += " (X contains only one sample)"
            raise Error(text)
        member_free(plan, call)
        raise error^
    var state = call.state
    # PACK, in the door's `_variance_fit` order.
    var d = x.cols
    var k = 0
    var keeper = PythonObject(None)
    try:
        var variances = _export(plan, call, SELECT_BLOCK_VARIANCES, 0)
        var support = _export(plan, call, SELECT_BLOCK_SUPPORT, 0)
        k = _kept(support, d)
        if member_held_type_ready():
            var words: List[Float64] = [Float64(d)]
            keeper = member_held_scalars_keep(model, entries, run, entries, plan, state, words^)
            py_setitem(fields, "variances_", member_view_array(keeper, variances.data, d, 0, "<f4",
                                                               run["output_context"]))
        else:
            py_setitem(fields, "variances_", _copy_words(variances.data, d, run))
        py_setitem(fields, "_mask", _mask(support, d))
    except error:
        if keeper is None:
            member_free(plan, call)
        raise error^
    py_setitem(fields, "numeric_mode_", mode)
    py_setitem(fields, "n_features_in_", d)
    var output = PythonObject(None)
    if project:
        # The door's fit_transform: its transform over the same X record on the fitted support (no hold lookup:
        # the state is this fit's; its kept columns are the `_mask` just written).
        try:
            output = _gather(plan, state, x.x, x.row_index, x.record[1], x.rows, d, k, run, plan.params, False)
        finally:
            if keeper is None:
                member_free(plan, call)
    elif keeper is None:
        member_free(plan, call)
    _ = keeper
    _ = x^
    _ = entries
    if project:
        return output
    return model


def _gather(plan: MemberPlan, state: Int, x: MemberMatrix, row_index: MemberMatrix, pin_object: PythonObject,
    n: Int, d: Int, k: Int, run: PythonObject, words: List[Float64], given: Bool) raises -> PythonObject:
    """RUN + PACK of one selector transform on `state`: the door's arena (`xprep_storage` of `select_dst_arena`), the
    member's gather_cols in it (`given`: `words` are the kind's words then the caller's k kept columns,
    SELECT_COLUMNS_GIVEN; else the kind's words and the state's own columns), the door's
    `xprep_take(arena, out, n, k)`."""
    var call = member_call_of(plan, state)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    call.flags = SELECT_COLUMNS_GIVEN if given else 0
    var layout = select_dst_arena(n, d, k)
    var dst = prep_stateless_dst(call, layout, n, k, run)
    prep_stateless_member_call(plan, call, MEMBER_OP_TRANSFORM, x, row_index, pin_object, run)
    _ = len(words)  # the words live past the run
    var output = xprep_take(dst[0], layout.out, n, k, py_item(run, "output_context"))
    _ = dst
    return output


def select_public_transform(model: PythonObject, kind: Int, values: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> PythonObject:
    """`_SelectorMixin.transform` of the public selector `model` (Select member kind `kind`: VarianceThreshold or
    SelectKBest) over the door's admitted X record `values`, on the image selection `entries` of `numeric_mode_`
    (the door's caller checked the model is fitted), with the door's refusals in its words and order."""
    var fields = py_fields(model)
    var name = _name(model)
    var x = prep_record_x(values)
    # UNPACK, in the door's `_select_keep` order: fitted, the width, the current kept columns, none kept.
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + name + " instance is not fitted yet")
    var d = x.cols
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != d:
        raise Error("mojolearn: X has " + String(d) + " features, " + name + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var keep = _support_columns(fields["_mask"])
    if len(keep) == 0:
        raise Error("mojolearn: no features were selected")
    var words: List[Float64] = [Float64(d)]
    var held = member_held_scalars(model, entries, run, words)
    var plan = held.plan.copy()
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image (the route of the door's transform), a serving
        # state imported ONCE (the current support and the width), then held.
        var prior = member_held_route_plan(model, entries, run)
        if prior.published and prior.plan.kind == kind:
            plan = prior.plan.copy()
        else:
            var owner = MemberOwner()
            owner.serving = True
            owner.plan.family = MEMBER_FAMILY_SELECT
            owner.plan.kind = kind
            select_serving_admit(model, kind, fields["numeric_mode_"], entries, run, owner)
            owner.plan.member = member_resolve_family(MEMBER_FAMILY_SELECT, owner.plan.route)
            plan = owner.plan.copy()
        state = select_serving_state(plan, keep, d)
        if member_held_type_ready():
            var held_words: List[Float64] = [Float64(d)]
            keeper = member_held_scalars_keep(model, entries, run, entries, plan, state, held_words^)
        else:
            loose = True
    # The kind's words, then the current kept columns (SELECT_COLUMNS_GIVEN): the door's `_words(keep)` of this call.
    var params = List[Float64](capacity=len(plan.params) + len(keep))
    for i in range(len(plan.params)):  # small-loop(params: the kind's four or seven words)
        params.append(plan.params[i])
    for i in range(len(keep)):  # driver-loop: over the kept columns (feature metadata)
        params.append(Float64(keep[i]))
    var output = PythonObject(None)
    try:
        output = _gather(plan, state, x.x, x.row_index, x.record[1], x.rows, d, len(keep), run, params, True)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output


def _kbest_plan(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    run: PythonObject) raises -> MemberPlan:
    """SelectKBest's fit plan: its member route kept per estimator in the route record (`member_route_plan`, made
    for this selection and the encode door's route context: the fit-only record, so the transform's serving hold
    under the stateless door's context never replaces it), with this fit's words re-read in the door's order and
    words (the door read score_func and k per fit); else admitted and resolved ONCE here and kept."""
    var held = member_route_plan(model, entries, run)
    if held.published and held.plan.kind == SELECT_KIND_KBEST:
        var plan = held.plan.copy()
        plan.params = select_kbest_words(fields, mode, entries, run)
        return plan^
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_SELECT
    owner.plan.kind = SELECT_KIND_KBEST
    select_kbest_admit_on(model, fields, mode, entries, run, owner)
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SELECT, owner.plan.route)
    owner.published = True
    member_route_keep(model, entries, run, owner.pins, owner.plan)
    return owner.plan.copy()


def _kbest_scores_pack(fields: PythonObject, plan: MemberPlan, mut call: MemberCall, flags: Int, d: Int,
    run: PythonObject) raises:
    """The door's `scores_` and `pvalues_` (its `_take1` copies; pvalues_ None for r_regression and the mutual
    information scores), in its order."""
    var scores = _export(plan, call, SELECT_BLOCK_SCORES, flags)
    py_setitem(fields, "scores_", _copy_words(scores.data, d, run))
    var pvalues = _export(plan, call, SELECT_BLOCK_PVALUES, flags)
    py_setitem(fields, "pvalues_", _copy_words(pvalues.data, d, run) if pvalues.cols > 0 else PythonObject(None))


def kbest_public_fit(model: PythonObject, values: PythonObject, y: PythonObject, entries: PythonObject,
    run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the kept columns of the training rows) of the
    public SelectKBest `model` over the door's admitted X record `values` and the targets `y`, on the image selection
    `entries` of the process's default mode and the encode door's route context `run` (bindings/prep_encode_native_door
    `_select_fit`, then its `_select_transform`, before lane pyout-w5-L6).

    The fitted state is not held: SelectKBest's transform is served by the stateless door (its own route context),
    whose hold reads only the width and is handed the current `_mask`'s columns per call, so the fit PACKs copies
    (the door's own copy count: `_take1` of scores_ / pvalues_) and frees its state; the route is kept per estimator
    (`_kbest_plan`)."""
    var fields = py_fields(model)
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var x = prep_record_x(values)
    var n = x.rows
    var d = x.cols
    # UNPACK, in the door's `_select_fit` order: the selection (the door's caller made it), the words (score_func's
    # refusal, int(k)), then y as the score function reads it (class codes, or the float32 target).
    var plan = _kbest_plan(model, fields, mode, entries, run)
    var score = Int(plan.params[1])
    var classif = score == SELECT_SCORE_F_CLASSIF or score == SELECT_SCORE_CHI2 or score == SELECT_SCORE_MI_CLASSIF
    var y_owner = PythonObject(None)
    var y_view = MemberMatrix()
    var classes = 0
    if classif:
        var labels = classical_encode_labels(y, run)
        if labels.n != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        y_owner = labels.codes
        y_view = MemberMatrix(Int(py=classical_address(y_owner)), n, 1, MEMBER_I32)
        classes = len(labels.classes)
    else:
        var target = admit_f32(y, 1, "y", run, finite=False)
        if target.rows != n:
            raise Error("mojolearn: X and y have different numbers of rows")
        y_view = MemberMatrix(target.address, n, 1)
        y_owner = target.array
    plan.classes = classes
    var call = member_new(plan)
    try:
        call.y = y_view
        call.classes = classes
        if x.row_index.rows > 0:
            # X is a fold of a device-resident base: y is the fold's own targets.
            call.flags = SELECT_Y_OF_ROWS
        # RUN: the score program with the top-k stages in it (or the mutual-information program), the chi2 and
        # k-range refusals in the door's words.
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        if String(error).startswith("mojolearn: k should be"):
            # The door published scores_ / pvalues_ before its k-range refusal.
            try:
                var refused = MemberCall(plan.route, call.state)
                _kbest_scores_pack(fields, plan, refused, SELECT_EXPORT_REFUSED, d, run)
            finally:
                member_free(plan, call)
            raise error^
        member_free(plan, call)
        raise error^
    _ = y_owner  # the targets live past the run
    # PACK, in the door's order: scores_, pvalues_, `_mask`, numeric_mode_, n_features_in_; then fit_transform's
    # gather on this fit's state. The state is freed on every path (not held: see the docstring).
    var output = model
    try:
        _kbest_scores_pack(fields, plan, call, 0, d, run)
        var support = _export(plan, call, SELECT_BLOCK_SUPPORT, 0)
        var k = _kept(support, d)
        py_setitem(fields, "_mask", _mask(support, d))
        py_setitem(fields, "numeric_mode_", mode)
        py_setitem(fields, "n_features_in_", d)
        if project:
            # The door's fit_transform: `_select_transform` over the same X record (its `_select_keep` refusal of
            # no kept column, then one gather_cols stage on the fitted support: the state's own columns).
            if k == 0:
                raise Error("mojolearn: no features were selected")
            output = _gather(plan, call.state, x.x, x.row_index, x.record[1], n, d, k, run, plan.params, False)
    finally:
        member_free(plan, call)
    _ = x^
    _ = entries
    return output
