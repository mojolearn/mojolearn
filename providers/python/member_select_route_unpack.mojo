# SPDX-License-Identifier: Apache-2.0
"""The Select member's admission (lane pyout-w4i-L6): `select_member_admit` and `_kbest_admit`, moved unchanged from
the Select boundary (providers/python/member_select_boundary_door.mojo, which imports them back). A leaf: it imports no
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
    SELECT_SCORE_MI_CLASSIF, SELECT_SCORE_MI_REGRESSION,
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
    var words = List[Float64](length=SELECT_VARIANCE_PARAM_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_VARIANCE)
    # The door's float(threshold) (`_f64_input`), read once (the door per fit).
    words[1] = Float64(py=py_call(builtin_types()[].t_float, fields["threshold"]))
    # `_fam`: the identical binding's family switches, 0 on another tier.
    words[2] = Float64(prep_entry_word(entries, "x_prep_idn_fam")) if String(mode) == "identical" else 0.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    prep_route_admit(model, entries, context, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    return True


def _kbest_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    # The encode door's `_select_fit` UNPACK, read once here (the door per fit).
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
    var mode = context["backend_fields"]["_DEFAULT_MODE"]
    var entries = scaler_entries(model, mode, context)
    var words = List[Float64](length=SELECT_KBEST_PARAM_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[1] = Float64(score)
    words[2] = Float64(k)
    words[3] = Float64(stateless_fam(mode, entries))
    words[4] = 1.0 if xprep_r3("work") else 0.0
    words[5] = 1.0 if keep_all else 0.0
    # The door's mutual-information `scratch`: select_mi_work on the fast tier.
    var mi_work = py_get(context, "select_mi_work")
    words[6] = 1.0 if (mi_work is not None and Bool(py=mi_work) and String(mode) == "fast") else 0.0
    prep_route_admit(model, entries, context, owner, enc_caps(model, entries), False)
    owner.plan.params = words^
    return True
