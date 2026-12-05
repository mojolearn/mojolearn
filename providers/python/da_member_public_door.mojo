# SPDX-License-Identifier: Apache-2.0
"""LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis public
operations over their member (MEMBER_FAMILY_DISCRIMINANT kinds 0 and 1,
core/discriminant_member.mojo) with THE VIEW HOLD (lane typed-core-L2, wave
4j; the form of providers/python/gnb_member_public_door.mojo, whose X, run
and export helpers it reuses). The caller is
bindings/prep_classify_native_door.mojo `_dispatch`.

  * fit: UNPACK as the old door's `_lda_fit` / `_qda_fit` (the parameter
    checks and words, `discriminant_member_words`; X; the label encoding;
    the process mode and its image words); NEW + FIT of a new member state
    (the same `cls_lda_svd_program`, `cls_lda_cov_program`,
    `cls_qda_fit_program`; the member's count, eigenvalue and rank
    refusals, QDA's class named by its label here); PACK AS VIEWS: every
    fitted array is a view of the state's blocks (QDA's per-class
    covariance_, rotations_ and scalings_ lists are views of each class's
    contiguous slice), except LDA svd's scalings_ (the strided rank columns
    of `_scal_full`: a copy, as before); the scalars as the door wrote them.
  * transform / fit_transform (LDA), predict, predict_proba,
    predict_log_proba, predict_joint_log_proba, decision_function, score:
    the held state (the block addresses the scoring and transform programs
    read and the identity of `numeric_mode_`), else ONE import and the fields
    re-pointed; the same programs.

transform reads the estimator's `solver` parameter and its `_max_components`
/ `_rank` per call, as the old door did, and hands them to the member
(`call.block` DA_TRANSFORM_CALLER - solver, the width in `call.dst`): a
set_params(solver=...) or an edited width after fit gives the old door's
result with no import.

SERIAL BY NATURE: one public call drives one member operation.
"""
from std.python import Python, PythonObject
from std.memory import unsafe_memcpy
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.classical_labels_door import classical_decode_labels, classical_score_from_codes
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.member_view_array_pack import member_view_array
from bindings.native_array_storage_door import native_array_empty
from bindings.prep_classify_common_door import (
    XIn, check_fitted, check_width, cls_x2d, cls_mode, cls_repr, encode_y, da_solver_is, classical_shared,
)
from bindings.prep_classify_prog_door import i32_array
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_fields
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM,
    MEMBER_BLOCK_SCALARS, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_F64, MEMBER_I32,
)
from core.member_families import MEMBER_FAMILY_DISCRIMINANT
from core.naive_bayes_member import NB_ROUTE_PROBA64, NB_FIT_ROWS_TAKEN
from core.discriminant_member import (
    DA_KIND_LDA, DA_KIND_QDA, DA_PARAM_HEAD, DA_BLOCK_MEANS, DA_BLOCK_PRIORS, DA_BLOCK_XBAR, DA_BLOCK_COEF,
    DA_BLOCK_INTER, DA_BLOCK_SCAL, DA_BLOCK_EVR, DA_BLOCK_COV, DA_BLOCK_PAIR_COEF, DA_BLOCK_PAIR_INTER,
    DA_BLOCK_ROT, DA_BLOCK_LOGC, DA_BLOCK_ROTATIONS, DA_BLOCK_SCALINGS, DA_QUERY_LOG_PROBA, DA_QUERY_JOINT,
    DA_TRANSFORM_CALLER,
)
from bindings.prep_classify_prog_run import CLS_LDA_SVD, CLS_LDA_LSQR, CLS_LDA_EIGEN
from providers.python.gnb_member_public_door import (
    GNB_PREDICT, GNB_PROBA, GNB_LOG_PROBA, GNB_JOINT, GNB_SCORE, _gnb_address, _mode_words, _gnb_x, _gnb_run,
    _gnb_export, nb_field_key,
)
from providers.python.member_naive_bayes_boundary_door import naive_bayes_member_route
from providers.python.member_discriminant_boundary_door import (
    discriminant_member_words, discriminant_member_words_tail, discriminant_member_state, discriminant_query_state,
    DA_GROUP_SCORE, DA_GROUP_PAIR,
    DA_GROUP_TRANSFORM, DA_GROUPS,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: The query codes of `da_public_query` beyond the naive Bayes ones.
comptime DA_DECISION = 5
comptime DA_TRANSFORM = 6

comptime _RANK_REFUSAL = "mojolearn: the covariance matrix of class code "


def da_kind(kind: String) -> Int:
    """The member kind of the door's kind word ("lda", "qda")."""
    return DA_KIND_LDA if kind == "lda" else DA_KIND_QDA


def _da_field_keys(fields: PythonObject, mode: PythonObject, kind: Int) raises -> List[Int]:
    """THE VIEW HOLD's key (THE OBJECT FORM: each field's data address and
    identity). QDA: means_, `_rot`, `_logc`, the fields every QDA query
    reads (the old door read them by address per call); at PACK read from
    the fields as published (the views themselves, each the root of its
    base chain). LDA (wave 6 lane ANC): no field is read by every query
    (member_discriminant_boundary_door.mojo DA_GROUP_*), so the key is the
    one object every LDA query reads, the fitted `numeric_mode_` (address
    -1, its identity: the owner pins it, `_da_pack_views`), and each query
    compares its own group's two fields as the owner's extras
    (`_da_group_hit`). One pair, read without an attribute read."""
    var keys = List[Int](capacity=6)
    if kind == DA_KIND_LDA:
        keys.append(-1)
        keys.append(Int(mode._obj_ptr))
        return keys^
    var nk = prep_keys()
    nb_field_key(keys, fields, nk[].k_da_means_)
    nb_field_key(keys, fields, nk[].k_da__rot)
    nb_field_key(keys, fields, nk[].k_da__logc)
    return keys^


#: An LDA owner's extra key of a group its state does not hold (wave 6 lane ANC): an address no field reads as
#: (`_gnb_address` gives -1 or a data address) and identity 0 (no object), so the query that reads that group
#: never hits this state and imports once.
comptime _DA_UNHELD = -2


def _da_group_extras(mut extras: List[Int], fields: PythonObject, group: Int, held: Bool) raises:
    """Append LDA group `group`'s two extra key pairs (`_da_group_hit`'s order): the fields as published when the
    state holds the group (`held`), else `_DA_UNHELD` twice."""
    if not held:
        for _ in range(2):  # small-loop(the group's two fields)
            extras.append(_DA_UNHELD)
            extras.append(0)
        return
    var nk = prep_keys()
    if group == DA_GROUP_SCORE:
        nb_field_key(extras, fields, nk[].k_da__coef)
        nb_field_key(extras, fields, nk[].k_da__inter)
    elif group == DA_GROUP_PAIR:
        nb_field_key(extras, fields, nk[].k_da_coef_)
        nb_field_key(extras, fields, nk[].k_da_intercept_)
    else:
        nb_field_key(extras, fields, nk[].k_da_xbar_)
        nb_field_key(extras, fields, nk[].k_da__scal_full)


def _da_group_hit(held: MemberHeldView, fields: PythonObject, group: Int) raises -> Bool:
    """THE VIEW HOLD's per-query check of an LDA owner (wave 6 lane ANC): the two fields of the group this query
    reads are still the views of its state's blocks (extras 2 * group and 2 * group + 1, the address and identity of
    each, `member_held_object_extra`). A group the state does not hold was keyed `_DA_UNHELD`: never a hit."""
    var nk = prep_keys()
    var first = PythonObject(None)
    var second = PythonObject(None)
    if group == DA_GROUP_SCORE:
        first = py_get(fields, nk[].k_da__coef)
        second = py_get(fields, nk[].k_da__inter)
    elif group == DA_GROUP_PAIR:
        first = py_get(fields, nk[].k_da_coef_)
        second = py_get(fields, nk[].k_da_intercept_)
    else:
        first = py_get(fields, nk[].k_da_xbar_)
        second = py_get(fields, nk[].k_da__scal_full)
    return (member_held_object_extra(held, 2 * group, first, _gnb_address(first))
            and member_held_object_extra(held, 2 * group + 1, second, _gnb_address(second)))


def _da_plan(model: PythonObject, mode: PythonObject, context: PythonObject, var words: List[Float64],
    mut route_pins: PythonObject, kind: Int) raises -> MemberPlan:
    """The member plan of the image `mode` selects: the held state's plan
    when it was made in this route context for the same mode (a refit or an
    import resolves nothing), else resolved ONCE here (the x_prep image the
    door's run selected, as the naive Bayes members')."""
    var identical = String(mode) == "identical"
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, context, context)
    if prior.published and (prior.plan.route.mode == 1) == identical:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
    else:
        var owner = MemberOwner()
        naive_bayes_member_route(model, mode, context, owner)
        plan = owner.plan.copy()
        plan.member = member_resolve_family(MEMBER_FAMILY_DISCRIMINANT, plan.route)
        route_pins = owner.pins
    plan.family = MEMBER_FAMILY_DISCRIMINANT
    plan.kind = kind
    plan.params = words^
    return plan^


def _da_import_words(kind: Int, solver: Int) -> List[Float64]:
    """The parameter words of a state imported for a query: the programs
    read the kind, the solver (transform's 'lsqr' refusal and centering)
    and the R3 / C04 words; those are taken from the fitted fields' route
    by the caller (`solver`), the rest are fit-only."""
    var words = List[Float64](length=DA_PARAM_HEAD, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(solver)
    return words^


def _da_refuse(error: Error, fields: PythonObject) raises -> Error:
    """QDA's rank refusal names its class by label (the old door's words);
    the member names the class code. Any other refusal is unchanged."""
    var text = String(error)
    if not text.startswith(_RANK_REFUSAL):
        return Error(text)
    var at = text.find(" is not full rank")
    if at < 0:
        return Error(text)
    var code = atol(String(text[byte=String(_RANK_REFUSAL).byte_length():at]))
    var nk = prep_keys()
    var classes = py_item(fields, nk[].k_classes_)
    return Error("mojolearn: the covariance matrix of class " + cls_repr(classes[code])
                 + String(text[byte=at:text.byte_length()]))


struct _DaOut(Movable):
    """One state's scalars and the block views PACK reads."""
    var d: Int
    var K: Int
    var rank: Int
    var components: Int
    var blocks: List[MemberMatrix]

    def __init__(out self):
        self.d = 0
        self.K = 0
        self.rank = 0
        self.components = 0
        self.blocks = List[MemberMatrix]()


def _da_out(plan: MemberPlan, state: Int) raises -> _DaOut:
    """EXPORT of the scalars and every family block (an absent block is an
    empty view): views, no copy."""
    var out = _DaOut()
    var call = MemberCall(plan.route, state)
    var scalars = _gnb_export(plan, call, MEMBER_BLOCK_SCALARS)
    var head = _F64P(unsafe_from_address=scalars.data)
    out.d = Int(head[0])
    out.K = Int(head[1])
    out.rank = Int(head[2])
    out.components = Int(head[3])
    var all: List[Int] = [DA_BLOCK_MEANS, DA_BLOCK_PRIORS, DA_BLOCK_XBAR, DA_BLOCK_COEF, DA_BLOCK_INTER,
                          DA_BLOCK_SCAL, DA_BLOCK_EVR, DA_BLOCK_COV, DA_BLOCK_PAIR_COEF, DA_BLOCK_PAIR_INTER,
                          DA_BLOCK_ROT, DA_BLOCK_LOGC, DA_BLOCK_ROTATIONS, DA_BLOCK_SCALINGS]
    out.blocks = List[MemberMatrix](capacity=len(all))
    for i in range(len(all)):  # driver-loop: over the family's fourteen fitted blocks
        out.blocks.append(_gnb_export(plan, call, all[i]))
    return out^


def _da_block(dst: _DaOut, block: Int) -> MemberMatrix:
    return dst.blocks[block - DA_BLOCK_MEANS]


def _da_address(dst: _DaOut, block: Int) -> Int:
    """A block's address, -1 when the state has none (as `_gnb_address` of
    an absent field)."""
    var view = _da_block(dst, block)
    return view.data if view.rows * view.cols > 0 else -1


def _da_view(owner: PythonObject, dst: _DaOut, block: Int, rows: Int, cols: Int, oc: PythonObject) raises -> PythonObject:
    """A public array over a whole block: a view pinned by the owner; an
    empty block an empty array (the old door's `ClsProg.get` of no words)."""
    var view = _da_block(dst, block)
    if view.rows * view.cols == 0:
        return classical_typed(Python.tuple(0), "<f4", oc)
    return member_view_array(owner, view.data, rows, cols, "<f4", oc)


def _da_pieces(owner: PythonObject, dst: _DaOut, block: Int, rows: Int, cols: Int,
    oc: PythonObject) raises -> PythonObject:
    """QDA's per-class list over a classes x (rows * cols) block: each
    class's contiguous slice as a view pinned by the owner."""
    var view = _da_block(dst, block)
    var pieces = Python.list()
    for k in range(dst.K):  # driver-loop: per-class blocks (class count)
        _ = py_call(pieces.append, member_view_array(owner, view.data + 4 * k * rows * max(cols, 1), rows, cols, "<f4", oc))
    return pieces


def _da_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    route_pins: PythonObject, mode: PythonObject, publish: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner and point
    the fitted fields at views of its blocks; `publish` (a fit) writes every
    fitted attribute in the old door's order, else (an import) only the
    held fields are re-pointed. Frees `state` when it raises before the
    owner holds it. Returns the owner."""
    var nk = prep_keys()
    var kind = plan.kind
    var solver = Int(plan.params[1])
    var out = _DaOut()
    try:
        out = _da_out(plan, state)
    except error:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        raise error^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys
    # (`_da_field_keys` of the fields as published, `_da_keyed`). The owner pins `mode` (THE KEY's identity:
    # LDA's key pair, QDA's word). LDA holds no scalar word (its key is the mode pair, `_da_field_keys`).
    # (Wave 6 lane ANC: the `_scal_full` an unscaled LDA state was keyed and pinned with is gone: a state without
    # the transform's records keys that group `_DA_UNHELD`, so transform imports once and reads the field then.)
    var owner = member_held_object_keep(model, context, context, Python.tuple(route_pins, mode), plan, state,
        _mode_words(mode) if kind == DA_KIND_QDA else List[Float64]())
    # The array context the old door's ClsProg.get published through (mojolearn Arrays).
    var oc = py_item(context, nk[].k_output_context)
    var d = out.d
    var K = out.K
    if kind == DA_KIND_QDA:
        if publish:
            if _da_address(out, DA_BLOCK_COV) >= 0:
                py_setitem(fields, nk[].k_da_covariance_, _da_pieces(owner, out, DA_BLOCK_COV, d, d, oc))
        py_setitem(fields, nk[].k_da_means_, _da_view(owner, out, DA_BLOCK_MEANS, K, d, oc))
        if publish:
            py_setitem(fields, nk[].k_da_priors_, _da_view(owner, out, DA_BLOCK_PRIORS, K, 0, oc))
            py_setitem(fields, nk[].k_da_rotations_, _da_pieces(owner, out, DA_BLOCK_ROTATIONS, d, d, oc))
            py_setitem(fields, nk[].k_da_scalings_, _da_pieces(owner, out, DA_BLOCK_SCALINGS, d, 0, oc))
        py_setitem(fields, nk[].k_da__rot, _da_view(owner, out, DA_BLOCK_ROT, K * d * d, 0, oc))
        py_setitem(fields, nk[].k_da__logc, _da_view(owner, out, DA_BLOCK_LOGC, K, 0, oc))
        if publish:
            py_setitem(fields, nk[].k_numeric_mode_, mode)
            py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
        return _da_keyed(owner, fields, mode, kind, out)
    if not publish:
        # an import: the groups the state holds only (wave 6 lane ANC: a group it does not hold, absent or not
        # admissible in the user's fields, is left as it is and keyed `_DA_UNHELD`, `_da_keyed`)
        if _da_held(out, DA_GROUP_SCORE):
            var coef = _da_view(owner, out, DA_BLOCK_COEF, K, d, oc)
            var inter = _da_view(owner, out, DA_BLOCK_INTER, K, 0, oc)
            py_setitem(fields, nk[].k_da__coef, coef)
            py_setitem(fields, nk[].k_da__inter, inter)
            if K != 2:
                py_setitem(fields, nk[].k_da_coef_, coef)
                py_setitem(fields, nk[].k_da_intercept_, inter)
        if _da_held(out, DA_GROUP_PAIR):
            py_setitem(fields, nk[].k_da_coef_, _da_view(owner, out, DA_BLOCK_PAIR_COEF, 1, d, oc))
            py_setitem(fields, nk[].k_da_intercept_, _da_view(owner, out, DA_BLOCK_PAIR_INTER, 1, 0, oc))
        if _da_held(out, DA_GROUP_TRANSFORM):
            py_setitem(fields, nk[].k_da_xbar_, _da_view(owner, out, DA_BLOCK_XBAR, d, 0, oc))
            py_setitem(fields, nk[].k_da__scal_full, _da_view(owner, out, DA_BLOCK_SCAL, d, d, oc))
        return _da_keyed(owner, fields, mode, kind, out)
    if solver == CLS_LDA_SVD:
        # the old `_lda_fit` order
        if _da_address(out, DA_BLOCK_COV) >= 0:
            py_setitem(fields, nk[].k_da_covariance_, _da_view(owner, out, DA_BLOCK_COV, d, d, oc))
        py_setitem(fields, nk[].k__rank, PythonObject(out.rank))
        py_setitem(fields, nk[].k_da_means_, _da_view(owner, out, DA_BLOCK_MEANS, K, d, oc))
        py_setitem(fields, nk[].k_da_priors_, _da_view(owner, out, DA_BLOCK_PRIORS, K, 0, oc))
        py_setitem(fields, nk[].k_da_xbar_, _da_view(owner, out, DA_BLOCK_XBAR, d, 0, oc))
        py_setitem(fields, nk[].k_da__scal_full, _da_view(owner, out, DA_BLOCK_SCAL, d, d, oc))
        # the rank columns of the (d, d) scalings (Array.__getitem__'s strided copy), as the old
        # `_lda_fit` built them: an empty (d, 0) array at rank 0, else one row copy per feature
        var rank = out.rank
        var scalings = classical_wrap_array(native_array_empty("f"), Python.tuple(d, 0), "<f4", "C", oc)
        if rank > 0:
            scalings = classical_typed(Python.tuple(d, rank), "<f4", oc)
            var dest = _F32P(unsafe_from_address=Int(py=classical_address(scalings)))
            var src = _F32P(unsafe_from_address=_da_block(out, DA_BLOCK_SCAL).data)
            for i in range(d):  # driver-loop: over the scalings' rows (model structure)
                unsafe_memcpy(dest=dest + i * rank, src=src + i * d, count=rank)
            _ = scalings  # keep the Python object alive through the copies above
        py_setitem(fields, nk[].k_da_scalings_, scalings)
    else:
        # the old `_lda_cov_solver` order
        py_setitem(fields, nk[].k_da_means_, _da_view(owner, out, DA_BLOCK_MEANS, K, d, oc))
        py_setitem(fields, nk[].k_da_priors_, _da_view(owner, out, DA_BLOCK_PRIORS, K, 0, oc))
        py_setitem(fields, nk[].k_da_xbar_, _da_view(owner, out, DA_BLOCK_XBAR, d, 0, oc))
        py_setitem(fields, nk[].k_da_covariance_, _da_view(owner, out, DA_BLOCK_COV, d, d, oc))
    var coef = _da_view(owner, out, DA_BLOCK_COEF, K, d, oc)
    var inter = _da_view(owner, out, DA_BLOCK_INTER, K, 0, oc)
    py_setitem(fields, nk[].k_da__coef, coef)
    py_setitem(fields, nk[].k_da__inter, inter)
    if K == 2:
        py_setitem(fields, nk[].k_da_coef_, _da_view(owner, out, DA_BLOCK_PAIR_COEF, 1, d, oc))
        py_setitem(fields, nk[].k_da_intercept_, _da_view(owner, out, DA_BLOCK_PAIR_INTER, 1, 0, oc))
    else:
        py_setitem(fields, nk[].k_da_coef_, coef)
        py_setitem(fields, nk[].k_da_intercept_, inter)
    py_setitem(fields, nk[].k__max_components, PythonObject(out.components))
    if solver == CLS_LDA_SVD:
        py_setitem(fields, nk[].k_da_explained_variance_ratio_,
                   _da_view(owner, out, DA_BLOCK_EVR, out.components, 0, oc))
    elif solver == CLS_LDA_EIGEN:
        var full = _da_view(owner, out, DA_BLOCK_SCAL, d, d, oc)
        py_setitem(fields, nk[].k_da_scalings_, full)
        py_setitem(fields, nk[].k_da__scal_full, full)
        py_setitem(fields, nk[].k__rank, PythonObject(d))
        py_setitem(fields, nk[].k_da_explained_variance_ratio_,
                   _da_view(owner, out, DA_BLOCK_EVR, out.components, 0, oc))
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return _da_keyed(owner, fields, mode, kind, out)


def _da_held(dst: _DaOut, group: Int) -> Bool:
    """Whether the state holds LDA block group `group` (wave 6 lane ANC): its blocks are not empty (the pair
    rows only with two classes; a fit's state holds the scoring group always, the pair rows with two classes,
    the transform's records except after 'lsqr')."""
    if group == DA_GROUP_SCORE:
        return _da_address(dst, DA_BLOCK_COEF) >= 0 and _da_address(dst, DA_BLOCK_INTER) >= 0
    if group == DA_GROUP_PAIR:
        return dst.K == 2 and _da_address(dst, DA_BLOCK_PAIR_COEF) >= 0 and _da_address(dst, DA_BLOCK_PAIR_INTER) >= 0
    return _da_address(dst, DA_BLOCK_XBAR) >= 0 and _da_address(dst, DA_BLOCK_SCAL) >= 0


def _da_keyed(owner: PythonObject, fields: PythonObject, mode: PythonObject, kind: Int,
    dst: _DaOut) raises -> PythonObject:
    """STEP 2 of THE OBJECT FORM, once per fit or import: the owner's key of
    the fields as `_da_pack_views` published them (LDA: the mode pair, and
    each group's two fields as extras, `_DA_UNHELD` for a group the state
    does not hold). Returns the owner."""
    var extras = List[Int](capacity=4 * DA_GROUPS)
    if kind == DA_KIND_LDA:
        for group in range(DA_GROUPS):  # small-loop(LDA's three block groups, once per fit or import)
            _da_group_extras(extras, fields, group, _da_held(dst, group))
    member_held_view_identify(owner, _da_field_keys(fields, mode, kind), extras)
    return owner


def _da_solver_word(fields: PythonObject) raises -> Int:
    """The solver word of an import: 'lsqr' when the `solver` parameter is
    'lsqr' or the fields hold no `_scal_full`, else the parameter's. No
    query reads it (wave 6 lane ANC: the transform's records are imported by
    group, `discriminant_query_state`, and transform takes the solver
    parameter per call, DA_TRANSFORM_CALLER); it is the state's fit word."""
    var nk = prep_keys()
    if da_solver_is(fields, "lsqr") or py_get(fields, nk[].k_da__scal_full) is None:
        return CLS_LDA_LSQR
    if da_solver_is(fields, "eigen"):
        return CLS_LDA_EIGEN
    return CLS_LDA_SVD


def _da_hold(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    context: PythonObject, group: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the read fields are
    still its blocks and numeric_mode_ the object it was kept with; else the
    fitted fields imported ONCE with the image of `mode`, kept, and
    re-pointed. LDA (wave 6 lane ANC): `group` (DA_GROUP_*) is the block
    group this query reads: the key is the mode pair and the hit also
    compares that group's two fields (`_da_group_hit`); a miss imports that
    group as the old door read it for this query, and the others when they
    can be admitted (`discriminant_query_state`), so a model fitted in this
    process, or imported whole once, serves every query from one state; a
    query whose group could not be held imports once when it comes. QDA:
    `group` unread."""
    if kind == DA_KIND_LDA:
        var hit = member_held_object_view(model, context, context, _da_field_keys(fields, mode, kind),
            List[Float64]())
        if hit.published and _da_group_hit(hit, fields, group):
            return hit^
    else:
        var hit = member_held_object_view(model, context, context, _da_field_keys(fields, mode, kind),
            _mode_words(mode))
        if hit.published:
            return hit^
    var held = MemberHeldView()
    var route_pins = PythonObject(None)
    var words = _da_import_words(kind, _da_solver_word(fields) if kind == DA_KIND_LDA else CLS_LDA_SVD)
    var plan = _da_plan(model, mode, context, words^, route_pins, kind)
    # the image words the programs read (R3, C04), as the fit's words carry them
    plan.params = _da_query_words(model, fields, kind, mode, plan.params, context)
    var state = 0
    if kind == DA_KIND_LDA:
        state = discriminant_query_state(fields, context, plan, group)
    else:
        state = discriminant_member_state(model, fields, context, PythonObject(None), plan)
    var owner = _da_pack_views(model, py_fields(model), context, plan, state, route_pins, mode, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _da_query_words(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    base: List[Float64], context: PythonObject) raises -> List[Float64]:
    """An import's words: the kind and solver of `base`, the image words of
    `mode` (R3 work region, C04 centering) as `discriminant_member_words`
    computes them; the parameter checks are not repeated (a fitted model's
    parameters were checked at its fit)."""
    var words = base.copy()
    words[10] = 1.0 if xprep_r3("work") else 0.0
    words[11] = 1.0 if (kind == DA_KIND_LDA and (classical_shared(mode, context) & 4) != 0) else 0.0
    return words^


def _da_count_refusal(kind: Int, n: Int, d: Int, K: Int, words: List[Float64]) raises:
    """The old fit door's class count refusals (f2ed0dbf1e `_lda_fit` :1064-1069, `_qda_fit` :1215-1216), in
    its words; core/discriminant_member.mojo `_fit_lda` / `_fit_qda` make the same ones at FIT."""
    if kind == DA_KIND_LDA:
        if K < 2 or n <= K:
            raise Error("mojolearn: LinearDiscriminantAnalysis needs at least two classes and more samples than classes")
        if Int(words[6]) > min(K - 1, d):
            raise Error("mojolearn: n_components cannot be larger than min(n_features, n_classes - 1)")
    elif K < 2:
        raise Error("mojolearn: QuadraticDiscriminantAnalysis needs at least two classes")


def da_public_fit(model: PythonObject, fields: PythonObject, kind_word: String, X: PythonObject, y: PythonObject,
    context: PythonObject) raises -> XIn:
    """LinearDiscriminantAnalysis / QuadraticDiscriminantAnalysis .fit;
    returns the admitted X (LDA fit_transform's input)."""
    var nk = prep_keys()
    var kind = da_kind(kind_word)
    var mode = cls_mode(context)
    # `context` is the kind's checking context already (`_dispatch`: LDA's typed one).
    # The old door's order (f2ed0dbf1e `_lda_fit` / `_qda_fit`): the parameter checks before X here; X, y, the
    # class count checks; then the reads it made after them (`discriminant_member_words_tail`).
    var words = discriminant_member_words(model, fields, kind, mode, context, True, True)
    var arr = cls_x2d(X, context)
    var n = arr.n
    var codes = encode_y(model, fields, y, n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    try:
        discriminant_member_words_tail(words, fields, kind, K, context, True)
    except error:
        # The class count refusals the old door made before those reads (the member makes them again at FIT;
        # here only on this refusal path, so a fit that passes pays nothing).
        _da_count_refusal(kind, n, arr.d, K, words)
        raise error^
    var route_pins = PythonObject(None)
    var plan = _da_plan(model, mode, context, words^, route_pins, kind)
    # A DeviceRows fold: its base + int64 row numbers on a route that gathers, the rows gathered on the device as
    # the old door's `ClsProg.run` gathered them (`_mojolearn_device_rows`); else its host rows. Its labels are the
    # fold's own (NB_FIT_ROWS_TAKEN, read by the member's shared `_fit_views`). (w7 round 1 cost audit: this took
    # the fold's host rows and uploaded them per fit since e8578070aa.)
    var x = _gnb_x(arr, plan.route.flags, True, context)
    var call = member_new(plan)
    call.x = x.x
    call.row_index = x.index
    call.block = NB_FIT_ROWS_TAKEN
    call.y = MemberMatrix(Int(py=classical_address(codes)), n, 1, MEMBER_I32)
    call.classes = K
    try:
        _gnb_run(plan, call, MEMBER_OP_FIT, x.pin_source, context)
    except error:
        member_free(plan, call)
        var refused = _da_refuse(error, fields)
        raise refused^
    _ = x.keep  # X's words are read by address through the call above
    _ = codes
    _ = _da_pack_views(model, fields, context, plan, call.state, route_pins, mode, True)
    return arr^


def da_public_transform(model: PythonObject, fields: PythonObject, arr: XIn,
    context: PythonObject) raises -> PythonObject:
    """LinearDiscriminantAnalysis.transform of an admitted X (fit_transform's
    too): the held state's `cls_lda_transform_program`."""
    var nk = prep_keys()
    check_fitted(model, fields)
    check_width(model, fields, arr.d)
    if da_solver_is(fields, "lsqr"):
        raise Error("NotImplementedError: mojolearn: transform not implemented for 'lsqr' solver (use 'svd' or 'eigen').")
    # the old door's per-call reads: the width (`_max_components`, `_rank`) and the solver parameter
    var mc = min(Int(py=py_item(fields, nk[].k__max_components)), Int(py=py_item(fields, nk[].k__rank)))
    var solver = CLS_LDA_EIGEN if da_solver_is(fields, "eigen") else CLS_LDA_SVD
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var held = _da_hold(model, fields, DA_KIND_LDA, mode, context, DA_GROUP_TRANSFORM)
    # A DeviceRows fold: base + row numbers on a route that gathers, gathered on the device as the old door's
    # `ClsProg.run` did; else its host rows. w7 round 1 cost audit: this took the fold's host rows and uploaded
    # them per call since e8578070aa.
    var x = _gnb_x(arr, held.plan.route.flags, True, context)
    var call = MemberCall(held.plan.route, held.state)
    call.row_index = x.index
    var result = classical_typed(Python.tuple(arr.n, mc), "<f4", py_item(context, nk[].k_output_context))
    call.dst = MemberMatrix(Int(py=classical_address(result)), arr.n, mc, MEMBER_F32)
    call.block = DA_TRANSFORM_CALLER - solver
    call.x = x.x
    _gnb_run(held.plan, call, MEMBER_OP_TRANSFORM, x.pin_source, context)
    _ = x.keep  # X's words are read by address through the call above
    _ = held.keeper  # the owner holds the state through the call above
    return result


def da_public_query(model: PythonObject, fields: PythonObject, kind_word: String, X: PythonObject,
    y: PythonObject, query: Int, context: PythonObject) raises -> PythonObject:
    """predict (GNB_PREDICT), predict_proba, predict_log_proba,
    predict_joint_log_proba, score (y read) and decision_function
    (DA_DECISION) over the held state."""
    var nk = prep_keys()
    var kind = da_kind(kind_word)
    check_fitted(model, fields)
    var classes = py_item(fields, nk[].k_classes_)
    var K = len(classes)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var arr = cls_x2d(X, context)
    check_width(model, fields, arr.d)
    var n = arr.n
    # the block group this query reads (LDA): the two-class decision the pair rows, any other the scoring blocks
    var group = DA_GROUP_PAIR if (kind == DA_KIND_LDA and query == DA_DECISION and K == 2) else DA_GROUP_SCORE
    var held = _da_hold(model, fields, kind, mode, context, group)
    # A DeviceRows fold: base + row numbers on a route that gathers, gathered on the device as the old door's
    # `ClsProg.run` did; else its host rows. w7 round 1 cost audit: this took the fold's host rows and uploaded
    # them per call since e8578070aa.
    var x = _gnb_x(arr, held.plan.route.flags, True, context)
    var call = MemberCall(held.plan.route, held.state)
    call.row_index = x.index
    var oc = py_item(context, nk[].k_output_context)
    var result = PythonObject(None)
    var operation = MEMBER_OP_PREDICT
    if query == GNB_PROBA:
        # float64 probabilities on an image that exports x_prep_proba64
        var p64 = (held.plan.route.flags & NB_ROUTE_PROBA64) != 0
        result = classical_typed(Python.tuple(n, K), "<f8" if p64 else "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F64 if p64 else MEMBER_F32)
        operation = MEMBER_OP_PREDICT_PROBA
    elif query == GNB_LOG_PROBA or query == GNB_JOINT:
        result = classical_typed(Python.tuple(n, K), "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F32)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = DA_QUERY_LOG_PROBA if query == GNB_LOG_PROBA else DA_QUERY_JOINT
    elif query == DA_DECISION:
        # one column with two classes (1-D, as the old door's get), else n x K
        result = classical_typed(Python.tuple(n), "<f4", oc) if K == 2 else classical_typed(Python.tuple(n, K), "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, 1 if K == 2 else K, MEMBER_F32)
        operation = MEMBER_OP_DECISION
    else:
        result = i32_array(n, context)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, 1, MEMBER_I32)
    call.x = x.x
    _gnb_run(held.plan, call, operation, x.pin_source, context)
    _ = x.keep  # X's words are read by address through the call above
    _ = held.keeper  # the owner holds the state through the call above
    if query == GNB_PREDICT:
        return classical_decode_labels(classes, result, context)
    if query == GNB_SCORE:
        return PythonObject(classical_score_from_codes(y, classes, result, PythonObject(None), PythonObject(None),
                                                       context))
    return result
