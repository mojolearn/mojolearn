# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Discriminant family: its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md; worked form
providers/python/member_naive_bayes_boundary_door.mojo). Kind 0 is
LinearDiscriminantAnalysis (`_mojolearn_member = (MEMBER_FAMILY_DISCRIMINANT, 0)`
on the class), kind 1 QuadraticDiscriminantAnalysis; a kind the member entry
does not serve (core/discriminant_member.mojo `discriminant_kind_published`)
is not published (admit answers False and the caller keeps its door).

  * `discriminant_member_admit` (UNPACK, once per member): the estimator's
    own parameter checks in its fit door's words
    (bindings/prep_classify_native_door.mojo `_lda_fit`, `_qda_fit`), the
    process mode its fit runs in, the x_prep image that fit selects (the
    NaiveBayes boundary's `_route`), the image's mode words
    (`cls_da_mode`, the C04 bit) and the parameter words of
    core/discriminant_member.mojo. False (the caller keeps the door): an
    `n_components` below one.
  * `discriminant_member_pack` (PACK): the fitted attributes the
    estimator's own fit writes, from the member state's blocks; the class
    labels through the label hook (`member_labels_take`).
  * `discriminant_member_state` (UNPACK): a member state from a fitted
    estimator.
  * `discriminant_query_state` (UNPACK): an LDA public query's hold-miss
    state, the block group that query reads (and the others when they can
    be admitted).

SERIAL BY NATURE: one member's admission or publication (field reads and
one copy per fitted block); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner, member_labels_take
from bindings.py_balanced import py_call, py_contains, py_item, py_setitem, py_type
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from bindings.native_array_storage_door import native_array_empty
from bindings.prep_keys_unpack import prep_keys
from bindings.prep_classify_prog_door import f32_input
from bindings.prep_classify_common_door import (
    cls_mode, cls_float, cls_repr, float_list, check_priors, given_priors, classical_shared, cls_da_mode,
    da_shrinkage, da_check_estimator_shrinkage, da_solver_is, lda_n_components,
)
from bindings.prep_classify_prog_run import CLS_LDA_SVD, CLS_LDA_LSQR, CLS_LDA_EIGEN
from bindings.prep_lda_admission_door import lda_native_context
from bindings.x_prep_native_owner_run import xprep_r3
from core.hostptr import f32_ptr
from core.discriminant_member import (
    DA_KIND_LDA, DA_KIND_QDA, DA_PARAM_HEAD, DA_BLOCK_MEANS, DA_BLOCK_PRIORS, DA_BLOCK_XBAR, DA_BLOCK_COEF,
    DA_BLOCK_INTER, DA_BLOCK_SCAL, DA_BLOCK_EVR, DA_BLOCK_COV, DA_BLOCK_PAIR_COEF, DA_BLOCK_PAIR_INTER,
    DA_BLOCK_ROT, DA_BLOCK_LOGC, DA_BLOCK_ROTATIONS, DA_BLOCK_SCALINGS, DA_IMPORT_QUERY, discriminant_kind_published,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from providers.python.member_naive_bayes_boundary_door import _route, _export, _array

comptime _ESTIMATOR_REFUSAL = "TypeError: covariance_estimator cannot invoke Python callbacks; use covariance_estimator=None and the native solver/shrinkage configuration"


def _kind_name(kind: Int) -> String:
    if kind == DA_KIND_QDA:
        return String("QuadraticDiscriminantAnalysis")
    return String("LinearDiscriminantAnalysis")


def discriminant_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False: this class has no member entry
    (an unpublished kind; every published setting is a member route or the
    door's refusal in its words since lane mf-lin6)."""
    if not discriminant_kind_published(kind):
        return False
    var mode = cls_mode(context)
    var words = discriminant_member_words(model, fields, kind, mode, context)
    _route(model, mode, context, owner)
    owner.plan.params = words^
    return True


def discriminant_member_words(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    context: PythonObject, typed: Bool = False, defer_tail: Bool = False) raises -> List[Float64]:
    """The estimator's own parameter checks in its fit door's words and the
    parameter words of core/discriminant_member.mojo for the image of
    `mode` (its mode words `cls_da_mode` and the C04 bit). Read per fit, as
    the door read them (the public door, providers/python/da_member_public_door.mojo,
    and `discriminant_member_admit`). `typed`: `context` is already the
    kind's checking context (the public door's `_dispatch` made LDA's).
    `defer_tail` (the public fit): only the checks the old door made before X
    (f2ed0dbf1e `_lda_fit` :1044-1058, `_qda_fit` :1193-1208); QDA's
    reg_param, tol, store_covariance and the priors are left to
    `discriminant_member_words_tail`, which the door calls after X and y."""
    var nk = prep_keys()
    var who = _kind_name(kind)
    var lda = kind == DA_KIND_LDA
    # LDA's door checks its parameters against the concrete type tuples of
    # its typed context (built once per class context).
    var checks = lda_native_context(context) if (lda and not typed) else context
    var est = py_item(fields, nk[].k_covariance_estimator)
    if not lda and est is not None:
        raise Error(_ESTIMATOR_REFUSAL)
    var svd = da_solver_is(fields, "svd")
    var eigen = da_solver_is(fields, "eigen")
    var lsqr = lda and da_solver_is(fields, "lsqr")
    if not (svd or eigen or lsqr):
        raise Error("mojolearn: invalid solver " + cls_repr(py_item(fields, nk[].k_solver)))
    if svd and py_item(fields, nk[].k_shrinkage) is not None:
        raise Error("NotImplementedError: mojolearn: shrinkage not supported with 'svd' solver.")
    if est is not None and svd:
        raise Error("mojolearn: covariance estimator is not supported with svd solver. Try another solver")
    da_check_estimator_shrinkage(est, py_item(fields, nk[].k_shrinkage))
    if est is not None:
        raise Error(_ESTIMATOR_REFUSAL)
    var shr = da_shrinkage(py_item(fields, nk[].k_shrinkage), checks)
    var sixth = -1.0
    if lda:
        # None: -1; below 1: scikit-learn's own refusal (lane mf-lin6, `lda_n_components`).
        sixth = Float64(lda_n_components(py_item(fields, nk[].k_n_components)))
    elif defer_tail:
        sixth = 0.0  # QDA's reg_param: read by `discriminant_member_words_tail`, after X and y
    elif not eigen:
        sixth = cls_float(py_item(fields, nk[].k_reg_param))
    else:
        sixth = 0.0
    var priors = List[Float64]()
    if not defer_tail and py_item(fields, nk[].k_priors) is not None:
        priors = float_list(py_item(fields, nk[].k_priors), checks)
        if len(priors) == 0:
            raise Error("mojolearn: " + who + ": number of priors must match number of classes")
        check_priors(priors, who, False)
    var da = cls_da_mode(mode, context)
    var words = List[Float64](length=DA_PARAM_HEAD + len(priors), fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(CLS_LDA_SVD if svd else (CLS_LDA_EIGEN if eigen else CLS_LDA_LSQR))
    if shr:
        words[2] = 1.0
        words[3] = shr.value()
    # tol and store_covariance as the fit door read them: QDA always, LDA only for 'svd' (its 'lsqr' / 'eigen'
    # program reads neither, and the door never converted them there: a value it accepted is not refused).
    if (not lda or svd) and not defer_tail:
        words[4] = cls_float(py_item(fields, nk[].k_tol))
        words[5] = 1.0 if Bool(py=py_item(fields, nk[].k_store_covariance)) else 0.0
    words[6] = sixth
    words[7] = 1.0 if da.stats_blocked else 0.0
    words[8] = 1.0 if da.class_onepass else 0.0
    words[9] = Float64(da.gram)
    words[10] = 1.0 if xprep_r3("work") else 0.0
    words[11] = 1.0 if (lda and (classical_shared(mode, context) & 4) != 0) else 0.0
    words[12] = Float64(len(priors))
    for i in range(len(priors)):  # driver-loop: over the user prior list (class-count sized)
        words[DA_PARAM_HEAD + i] = priors[i]
    return words^


def discriminant_member_words_tail(mut words: List[Float64], fields: PythonObject, kind: Int, classes: Int,
    context: PythonObject, typed: Bool = False) raises:
    """The parameter reads the old fit door made after X, y and the class count checks, in its order: LDA 'svd'
    tol, the priors (`given_priors`: the count, then the values), store_covariance (f2ed0dbf1e `_lda_fit`
    :1075-1079); LDA 'lsqr' / 'eigen' the priors (`_lda_cov_solver` :1118); QDA reg_param ('svd'), the priors,
    store_covariance (`_qda_fit` :1219-1223), then tol (the old door read it after the run: a double fault of a
    non-real tol and a one-sample class refuses the tol here). Fills the words `discriminant_member_words`
    left with `defer_tail`."""
    var nk = prep_keys()
    var who = _kind_name(kind)
    var lda = kind == DA_KIND_LDA
    var checks = lda_native_context(context) if (lda and not typed) else context
    var svd = Int(words[1]) == CLS_LDA_SVD
    if lda and svd:
        words[4] = cls_float(py_item(fields, nk[].k_tol))
    if not lda and svd:
        words[6] = cls_float(py_item(fields, nk[].k_reg_param))
    var priors = List[Float64]()
    if py_item(fields, nk[].k_priors) is not None:
        priors = given_priors(py_item(fields, nk[].k_priors), classes, who, False, checks)
    if not lda or svd:
        words[5] = 1.0 if Bool(py=py_item(fields, nk[].k_store_covariance)) else 0.0
    if not lda:
        words[4] = cls_float(py_item(fields, nk[].k_tol))
    words[12] = Float64(len(priors))
    for i in range(len(priors)):  # driver-loop: over the user prior list (class-count sized)
        words.append(priors[i])


def _piece(address: Int, rows: Int, cols: Int, matrix: Bool, context: PythonObject) raises -> PythonObject:
    # One class's part of a per-class block, as the door's `ClsProg.get`.
    return _array(MemberMatrix(address, rows, cols), matrix, context)


def _put(fields: PythonObject, name: String, plan: MemberPlan, mut call: MemberCall, block: Int, matrix: Bool,
    context: PythonObject) raises:
    py_setitem(fields, PythonObject(name), _array(_export(plan, call, block), matrix, context))


def discriminant_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the door's fit does (`_lda_fit`, `_lda_cov_solver`, `_qda_fit`)."""
    if not discriminant_kind_published(plan.kind):
        raise Error("ValueError: mojolearn: Discriminant member kind " + String(plan.kind) + " is not published")
    var labels = member_labels_take(fields, b)
    if labels is not None:
        py_setitem(fields, "classes_", labels)
    var call = MemberCall(plan.route, state)
    var scalars = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var d = Int(words[0])
    var K = Int(words[1])
    var rank = Int(words[2])
    var components = Int(words[3])
    # The mode word the fit ran in: the route's image word.
    var mode_word = String("identical") if plan.route.mode == 1 else String("fast")
    var solver = Int(plan.params[1])
    if plan.kind == DA_KIND_QDA:
        var kept = _export(plan, call, DA_BLOCK_COV)
        if kept.rows > 0:
            var covs = Python.list()
            for k in range(K):  # driver-loop: per-class covariance blocks (class count)
                _ = py_call(covs.append, _piece(kept.data + 4 * k * d * d, d, d, True, context))
            py_setitem(fields, "covariance_", covs)
        _put(fields, "means_", plan, call, DA_BLOCK_MEANS, True, context)
        _put(fields, "priors_", plan, call, DA_BLOCK_PRIORS, False, context)
        var evec = _export(plan, call, DA_BLOCK_ROTATIONS)
        var s2 = _export(plan, call, DA_BLOCK_SCALINGS)
        var rotations = Python.list()
        var scalings = Python.list()
        for k in range(K):  # driver-loop: per-class rotation and scaling blocks (class count)
            _ = py_call(rotations.append, _piece(evec.data + 4 * k * d * d, d, d, True, context))
            _ = py_call(scalings.append, _piece(s2.data + 4 * k * d, 1, d, False, context))
        py_setitem(fields, "rotations_", rotations)
        py_setitem(fields, "scalings_", scalings)
        _put(fields, "_rot", plan, call, DA_BLOCK_ROT, False, context)
        _put(fields, "_logc", plan, call, DA_BLOCK_LOGC, False, context)
        py_setitem(fields, "numeric_mode_", PythonObject(mode_word))
        py_setitem(fields, "n_features_in_", PythonObject(d))
        py_setitem(fields, "_mojolearn_fitted", True)
        return
    var cov = _export(plan, call, DA_BLOCK_COV)
    if cov.rows > 0:
        py_setitem(fields, "covariance_", _array(cov, True, context))
    if solver == CLS_LDA_SVD:
        py_setitem(fields, "_rank", PythonObject(rank))
    _put(fields, "means_", plan, call, DA_BLOCK_MEANS, True, context)
    _put(fields, "priors_", plan, call, DA_BLOCK_PRIORS, False, context)
    _put(fields, "xbar_", plan, call, DA_BLOCK_XBAR, False, context)
    if solver != CLS_LDA_LSQR:
        var scal = _export(plan, call, DA_BLOCK_SCAL)
        var full = _array(scal, True, context)
        py_setitem(fields, "_scal_full", full)
        if solver == CLS_LDA_EIGEN:
            py_setitem(fields, "scalings_", full)
            py_setitem(fields, "_rank", PythonObject(d))
        else:
            # the rank columns of the (d, d) scalings (the door's strided copy)
            var scalings = classical_wrap_array(native_array_empty("f"), Python.tuple(d, 0), "<f4", "C",
                                                context["output_context"])
            if rank > 0:
                scalings = classical_typed(Python.tuple(d, rank), "<f4", context["output_context"])
                var dest = f32_ptr(Int(py=classical_address(scalings)))
                var src = f32_ptr(scal.data)
                for i in range(d):  # driver-loop: over the scalings' rows (model structure)
                    unsafe_memcpy(dest=dest + i * rank, src=src + i * d, count=rank)
                _ = scalings  # keep the Python object alive through the copies above
            py_setitem(fields, "scalings_", scalings)
    var coef = _array(_export(plan, call, DA_BLOCK_COEF), True, context)
    var inter = _array(_export(plan, call, DA_BLOCK_INTER), False, context)
    py_setitem(fields, "_coef", coef)
    py_setitem(fields, "_inter", inter)
    if K == 2:
        _put(fields, "coef_", plan, call, DA_BLOCK_PAIR_COEF, True, context)
        _put(fields, "intercept_", plan, call, DA_BLOCK_PAIR_INTER, False, context)
    else:
        py_setitem(fields, "coef_", coef)
        py_setitem(fields, "intercept_", inter)
    py_setitem(fields, "_max_components", PythonObject(components))
    if solver != CLS_LDA_LSQR:
        _put(fields, "explained_variance_ratio_", plan, call, DA_BLOCK_EVR, False, context)
    py_setitem(fields, "numeric_mode_", PythonObject(mode_word))
    py_setitem(fields, "n_features_in_", PythonObject(d))
    py_setitem(fields, "_mojolearn_fitted", True)


def _import(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int, rows: Int,
    cols: Int, context: PythonObject) raises:
    var who = _kind_name(plan.kind)
    if not py_contains(fields, PythonObject(name)):
        raise Error("NotFittedError: this " + who + " member needs its fitted " + name)
    var value = f32_input(fields[PythonObject(name)], context)
    if Int(py=value.size) != rows * cols:
        raise Error("ValueError: " + who + " " + name + " does not hold its fitted size")
    call.block = block
    call.flags = 0
    call.x = MemberMatrix(Int(py=classical_address(value)), rows, cols)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = value  # the member copied the words in before the buffer is released


def _native_int(fields: PythonObject, name: String, who: String) raises -> Int:
    var bi = builtin_types()
    var value = fields[PythonObject(name)]
    if py_type(value) is not bi[].t_int:
        raise Error("TypeError: " + who + " " + name + " must be a native integer")
    return Int(py=value)


#: The LinearDiscriminantAnalysis block groups a public query reads (wave 6 lane ANC; the old door's per-call reads,
#: f2ed0dbf1e bindings/prep_classify_native_door.mojo): predict, predict_proba, predict_log_proba,
#: predict_joint_log_proba, score and decision_function with more than two classes read `_coef` and `_inter`
#: (`_score_attrs` :186-190); decision_function with two classes reads coef_ and intercept_ (`_decision_function`
#: :432-433, `_sized_attr`); transform reads xbar_ and `_scal_full` (`_lda_transform` :1174-1175, `_sized_attr`).
#: No field is read by every query. The adapter's hold keys each group as one pair of extras
#: (da_member_public_door.mojo `_da_hold`).
comptime DA_GROUP_SCORE = 0
comptime DA_GROUP_PAIR = 1
comptime DA_GROUP_TRANSFORM = 2
comptime DA_GROUPS = 3


def _lda_query_value(fields: PythonObject, name: String, words: Int, required: Bool,
    context: PythonObject) raises -> PythonObject:
    """One fitted block of an LDA query import. `required` (the query reads it): the old door's read, in its words
    and order: `fields[name]` (absent: its KeyError), `f32_input`, then (`words` > 0) `_sized_attr`'s size refusal.
    Not required: None when it is absent, not admissible or not of `words` words (nothing refused: no query of
    this call reads it; the state then does not hold its group). `words` 0: the size is checked by the caller."""
    if required:
        var value = f32_input(fields[PythonObject(name)], context)
        if words > 0 and Int(py=value.size) != words:
            raise Error("ValueError: LinearDiscriminantAnalysis " + name + " does not hold its fitted size")
        return value
    if not py_contains(fields, PythonObject(name)):
        return PythonObject(None)
    try:
        var value = f32_input(fields[PythonObject(name)], context)
        if words <= 0 or Int(py=value.size) == words:
            return value
        return PythonObject(None)
    except:
        return PythonObject(None)


def _lda_query_import(plan: MemberPlan, mut call: MemberCall, value: PythonObject, block: Int, rows: Int,
    cols: Int) raises:
    """One admitted block copied into the state (the member copies the words before `value` is released)."""
    call.block = block
    call.flags = 0
    call.x = MemberMatrix(Int(py=classical_address(value)), rows, cols)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = value  # read by address inside the call above


def discriminant_query_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, need: Int) raises -> Int:
    """UNPACK of a LinearDiscriminantAnalysis public query's hold miss (wave 6 lane ANC; the caller is
    da_member_public_door.mojo `_da_hold`; it frees nothing: a raise frees the state here). A new member state
    (DA_IMPORT_QUERY) holding the block group `need` (DA_GROUP_*) read as the old door read it for that query (its
    reads, refusals and words: `_lda_query_value`), plus each other group that is present and admissible, so that
    a query of another kind is served by the same state; nothing is refused for those, an inadmissible one is not
    held (its block exports empty, the adapter neither re-points nor keys it, and the query that reads it imports
    once, then, in the old words). Before, one import required every group for every query: a predict refused an
    absent or NaN xbar_ / `_scal_full`, a transform an absent `_inter`, though the old queries never read them.
    The class count word: `_inter`'s size when the scoring group is held (as before); 2 for the two-class decision
    (its own `len(classes_)`, read by the caller); else 2, a word no query of that state reads (it holds neither
    the scoring nor the pair rows). `_max_components` / `_rank`: as lane ANB read them (Int() as the old transform,
    0 when absent or not convertible; the public transform reads them itself before the hold)."""
    var who = String("LinearDiscriminantAnalysis")
    var d = _native_int(fields, "n_features_in_", who)
    var score = need == DA_GROUP_SCORE
    var pair = need == DA_GROUP_PAIR
    var project = need == DA_GROUP_TRANSFORM
    var K = 2
    # The scoring group, `_coef` then `_inter` (the old `_score_attrs` order); its size words from `_inter`.
    var coef = _lda_query_value(fields, "_coef", 0, score, context)
    var inter = PythonObject(None)
    if coef is not None:
        inter = _lda_query_value(fields, "_inter", 0, score, context)
    var scored = False
    if inter is not None:
        var classes = Int(py=inter.size)
        if score and (d < 1 or classes < 2):
            raise Error("ValueError: " + who + " does not hold a fitted state")
        if score and Int(py=coef.size) != classes * d:
            raise Error("ValueError: " + who + " _coef does not hold its fitted size")
        # optional: whole, and (for the two-class decision) of its two classes
        scored = score or (classes >= 2 and Int(py=coef.size) == classes * d and (not pair or classes == 2))
        if scored:
            K = classes
    # The pair rows: the two-class decision's (`_sized_attr` of coef_ (d words), intercept_ (1)); optional only
    # beside a held two-class scoring group.
    var pcoef = PythonObject(None)
    var pinter = PythonObject(None)
    if pair or (scored and K == 2):
        pcoef = _lda_query_value(fields, "coef_", d, pair, context)
        if pcoef is not None:
            pinter = _lda_query_value(fields, "intercept_", 1, pair, context)
    var paired = pcoef is not None and pinter is not None
    # The transform's records (`_sized_attr` of xbar_ (d words), `_scal_full` (d x d)).
    var xbar = _lda_query_value(fields, "xbar_", d, project, context)
    var scal = PythonObject(None)
    if xbar is not None:
        scal = _lda_query_value(fields, "_scal_full", d * d, project, context)
    var projected = xbar is not None and scal is not None
    var rank = 0
    var components = 0
    if py_contains(fields, "_max_components"):
        try:
            components = Int(py=fields[PythonObject("_max_components")])
        except:
            components = 0
    if py_contains(fields, "_rank"):
        try:
            rank = Int(py=fields[PythonObject("_rank")])
        except:
            rank = 0
    var scalars: List[Float64] = [Float64(d), Float64(K), Float64(rank), Float64(components)]
    var call = member_new(plan)
    try:
        if scored:
            _lda_query_import(plan, call, coef, DA_BLOCK_COEF, K, d)
            _lda_query_import(plan, call, inter, DA_BLOCK_INTER, 1, K)
        if paired:
            _lda_query_import(plan, call, pcoef, DA_BLOCK_PAIR_COEF, 1, d)
            _lda_query_import(plan, call, pinter, DA_BLOCK_PAIR_INTER, 1, 1)
        if projected:
            _lda_query_import(plan, call, xbar, DA_BLOCK_XBAR, 1, d)
            _lda_query_import(plan, call, scal, DA_BLOCK_SCAL, d, d)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE | DA_IMPORT_QUERY
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


def discriminant_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`). The META callers' import (every
    block whole); QDA's public hold miss too. An LDA public query's miss is
    `discriminant_query_state`."""
    if not discriminant_kind_published(plan.kind):
        raise Error("ValueError: mojolearn: Discriminant member kind " + String(plan.kind) + " is not published")
    var who = _kind_name(plan.kind)
    var lda = plan.kind == DA_KIND_LDA
    # the block whose size is the class count
    var sized = String("_inter") if lda else String("_logc")
    if not py_contains(fields, "n_features_in_") or not py_contains(fields, PythonObject(sized)):
        raise Error("NotFittedError: This " + who + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var d = _native_int(fields, "n_features_in_", who)
    var K = Int(py=f32_input(fields[PythonObject(sized)], context).size)
    if d < 1 or K < 2:
        raise Error("ValueError: " + who + " does not hold a fitted state")
    var solver = Int(plan.params[1])
    var rank = d
    var components = 0
    if lda:
        components = _native_int(fields, "_max_components", who) if py_contains(fields, "_max_components") else 0
        rank = _native_int(fields, "_rank", who) if py_contains(fields, "_rank") else 0
    var scalars: List[Float64] = [Float64(d), Float64(K), Float64(rank), Float64(components)]
    var call = member_new(plan)
    try:
        if lda:
            _import(plan, call, fields, "_coef", DA_BLOCK_COEF, K, d, context)
            _import(plan, call, fields, "_inter", DA_BLOCK_INTER, 1, K, context)
            if K == 2:
                _import(plan, call, fields, "coef_", DA_BLOCK_PAIR_COEF, 1, d, context)
                _import(plan, call, fields, "intercept_", DA_BLOCK_PAIR_INTER, 1, 1, context)
            # xbar_ for every solver (each fit publishes it; the public door's view hold
            # compares it, lane typed-core-L2 wave 4j), the scalings where the fit has them
            _import(plan, call, fields, "xbar_", DA_BLOCK_XBAR, 1, d, context)
            if solver != CLS_LDA_LSQR:
                _import(plan, call, fields, "_scal_full", DA_BLOCK_SCAL, d, d, context)
        else:
            _import(plan, call, fields, "means_", DA_BLOCK_MEANS, K, d, context)
            _import(plan, call, fields, "_rot", DA_BLOCK_ROT, K, d * d, context)
            _import(plan, call, fields, "_logc", DA_BLOCK_LOGC, 1, K, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state
