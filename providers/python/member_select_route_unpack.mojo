# SPDX-License-Identifier: Apache-2.0
"""The Select member's admission (lane pyout-w4i-L6): `select_member_admit` and `_kbest_admit`, moved unchanged from
the Select boundary (providers/python/member_select_boundary_door.mojo, which imports them back); lane pyout-w5-L6 adds
the word functions the public adapter re-reads per fit, the admission on the caller's selection, and the serving plan
and state of a selector's transform (providers/python/select_public_door.mojo). A leaf: it imports no
preprocessing door and no member boundary, so the selector adapters the stateless and encode doors call import it
without a module cycle.

SERIAL BY NATURE: one member's admission (a few record reads).
"""
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_get
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.prep_entry_cache_unpack import prep_entry_word
from bindings.x_prep_native_owner_run import xprep_r3
from bindings.py_typed_call import py_call_typed
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.prep_encode_words_unpack import enc_caps, _is_str as enc_is_str
from bindings.prep_stateless_words_unpack import _fam as stateless_fam
from providers.python.member_prep_route_unpack import prep_route_admit
from core.select_member import (
    SELECT_KIND_VARIANCE, SELECT_VARIANCE_PARAM_COUNT, SELECT_KIND_KBEST, SELECT_KBEST_PARAM_COUNT,
    SELECT_SCORE_F_CLASSIF, SELECT_SCORE_CHI2, SELECT_SCORE_F_REGRESSION, SELECT_SCORE_R_REGRESSION,
    SELECT_SCORE_MI_CLASSIF, SELECT_SCORE_MI_REGRESSION, SELECT_BLOCK_SUPPORT,
)
from core.member_abi import (
    MemberPlan, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)


def select_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    if kind == SELECT_KIND_KBEST:
        return _kbest_admit(model, fields, context, owner)
    if kind != SELECT_KIND_VARIANCE:
        raise Error("ValueError: mojolearn: Select member kind " + String(kind) + " is not published")
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, context)
    select_variance_admit_on(model, fields, mode, entries, context, owner)
    return True


def select_variance_words(fields: PythonObject, mode: PythonObject, entries: PythonObject) raises -> List[Float64]:
    """VarianceThreshold's four NEW words (lane pyout-w5-L6: split out of `select_member_admit`, unchanged): the
    door's float(threshold) (`_f64_input`, per fit), the image's family switches, the R3 work region."""
    var words = List[Float64](length=SELECT_VARIANCE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_VARIANCE)
    # The door's float(threshold) (`_f64_input`), read once (the door per fit).
    words[1] = Float64(py=py_call(builtin_types()[].t_float, fields["threshold"]))
    # `_fam`: the identical binding's family switches, 0 on another tier.
    words[2] = Float64(prep_entry_word(entries, "x_prep_idn_fam")) if String(mode) == "identical" else 0.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    return words^


def select_variance_admit_on(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    """`select_member_admit` of VarianceThreshold on the caller's image selection `entries` of `mode` (the public
    adapter selected it already: no second selection). The door's order: the route's capabilities, then the
    threshold (`_variance_fit`: `stateless_caps`, then float(threshold))."""
    var caps = stateless_caps(model, entries)
    var words = select_variance_words(fields, mode, entries)
    prep_route_admit(model, entries, context, owner, caps, False)
    owner.plan.params = words^


def select_serving_admit(model: PythonObject, kind: Int, mode: PythonObject, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    """A SERVING plan for a selector's transform (lane pyout-w5-L6): the route words of the door's transform
    (`_select_transform_routed`: the estimator's stateless route, `stateless_caps`) and the kind's IMAGE words (the
    family switches, the R3 region, SelectKBest's mutual-information work word: what a refit reuses from the held
    plan), never a user parameter (the door's transform read none: threshold, score_func and k are re-read by every
    fit). The kept columns travel per call (SELECT_COLUMNS_GIVEN: the caller's index words, read in place)."""
    if kind != SELECT_KIND_VARIANCE and kind != SELECT_KIND_KBEST:
        raise Error("ValueError: mojolearn: Select member kind " + String(kind) + " is not published")
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    if kind == SELECT_KIND_VARIANCE:
        var words = List[Float64](length=SELECT_VARIANCE_PARAM_COUNT, fill=0.0)
        words[0] = Float64(SELECT_KIND_VARIANCE)
        words[2] = Float64(prep_entry_word(entries, "x_prep_idn_fam")) if String(mode) == "identical" else 0.0
        words[3] = 1.0 if xprep_r3("work") else 0.0
        owner.plan.params = words^
        return
    var words = List[Float64](length=SELECT_KBEST_PARAM_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[3] = Float64(stateless_fam(mode, entries))
    words[4] = 1.0 if xprep_r3("work") else 0.0
    words[6] = _mi_work_word(mode, context)
    owner.plan.params = words^


def select_serving_state(plan: MemberPlan, keep: List[Int], d: Int) raises -> Int:
    """A SERVING member state for a selector's transform (lane pyout-w5-L6): the support of the kept columns `keep`
    (the transform's current `_mask`, read by the caller) and n_features_in_ `d`, nothing else (the transform reads
    only the width and the columns, which it is handed per call). An index outside [0, d) is left out here; the
    transform refuses it in the member's words (the door's gather read outside X's row). The caller frees it or
    hands it to its held owner."""
    var support = List[Float32](length=max(d, 1), fill=Float32(0))
    for i in range(len(keep)):  # driver-loop: over the kept columns (feature metadata)
        if keep[i] >= 0 and keep[i] < d:
            support[keep[i]] = Float32(1)
    var scalars: List[Float64] = [Float64(d)]
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = SELECT_BLOCK_SUPPORT
        call.x = MemberMatrix(Int(support.unsafe_ptr()), 1, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(scalars)  # the imported words live past the import calls
    _ = len(support)
    return call.state


def _mi_work_word(mode: PythonObject, context: PythonObject) raises -> Float64:
    # The door's mutual-information `scratch`: select_mi_work on the fast tier.
    var mi_work = py_get(context, "select_mi_work")
    return 1.0 if (mi_work is not None and Bool(py=mi_work) and String(mode) == "fast") else 0.0


def _kbest_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # The encode door's `_select_fit` UNPACK, read once here (the door per fit). Lane pyout-w5-L6: the words are
    # `select_kbest_words` (the public adapter re-reads them per refit), on the selection made first (the door's
    # order: its X admission selected before any word was read).
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, context)
    select_kbest_admit_on(model, fields, mode, entries, context, owner)
    return True


def select_kbest_words(fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject) raises -> List[Float64]:
    """SelectKBest's seven NEW words in the door's `_select_fit` read order and refusal words (lane pyout-w5-L6:
    split out of `_kbest_admit`, unchanged): score_func's builtin name (a user callable refused), int(k) unless
    'all', then the image words (the family switches, the R3 region, the mutual-information work word)."""
    var b = builtin_types()
    var builtin = py_get(context["prep_encode_scores"], fields["score_func"])
    if builtin is None:
        raise Error("TypeError: mojolearn: SelectKBest score_func must be f_classif, chi2, f_regression, "
                    + "r_regression, mutual_info_classif or mutual_info_regression; a user callable is not supported")
    var name = String(builtin)
    var score = SELECT_SCORE_F_CLASSIF
    if name == "chi2":
        score = SELECT_SCORE_CHI2
    elif name == "f_regression":
        score = SELECT_SCORE_F_REGRESSION
    elif name == "r_regression":
        score = SELECT_SCORE_R_REGRESSION
    elif name == "mutual_info_classif":
        score = SELECT_SCORE_MI_CLASSIF
    elif name == "mutual_info_regression":
        score = SELECT_SCORE_MI_REGRESSION
    elif name != "f_classif":
        raise Error("TypeError: mojolearn: SelectKBest score_func must be f_classif, chi2, f_regression, "
                    + "r_regression, mutual_info_classif or mutual_info_regression; a user callable is not supported")
    var k_arg = fields["k"]
    var k = 0
    var keep_all = enc_is_str(k_arg) and String(k_arg) == "all"
    if not keep_all:
        # The door's int(k); any integer, a negative one too: the member's fit
        # raises the door's range words after the scores, as the door's fit.
        k = Int(py=py_call_typed(b[].t_int, k_arg))
    var words = List[Float64](length=SELECT_KBEST_PARAM_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[1] = Float64(score)
    words[2] = Float64(k)
    words[3] = Float64(stateless_fam(mode, entries))
    words[4] = 1.0 if xprep_r3("work") else 0.0
    words[5] = 1.0 if keep_all else 0.0
    words[6] = _mi_work_word(mode, context)
    return words^


def select_kbest_admit_on(model: PythonObject, fields: PythonObject, mode: PythonObject, entries: PythonObject,
    context: PythonObject, mut owner: MemberOwner) raises:
    """`_kbest_admit` on the caller's image selection `entries` of `mode`: the words, then the route of the encode
    door's fit (`enc_caps`: the run capabilities of the estimator's route)."""
    var words = select_kbest_words(fields, mode, entries, context)
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
