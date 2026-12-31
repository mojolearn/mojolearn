# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN EXPLAINER OF ANY MODEL AS NODES OF THAT MODEL (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)):
the form `explained` of autograd/member_compose.mojo, KernelExplainer's and PermutationExplainer's shap_values in X. With x a row, b_r
the background's R rows, z_S a coalition's mask, f the model's own predict_proba (or its predict) and l the link,

  v(S) = l((1 / R) sum_r f(z_S x + (1 - z_S) b_r))        phi_f = sum_S a_f(S) v(S)

The masks and the numbers a are constants of the call (xtrees/coalition_shares.mojo: the explainer's own draws), so the values are the
session's operations over ONE node of the model: the mixed rows, its answers, their means, the link, one product. The gradient in x is
the model's own in its rows, through that node; a model constant between thresholds, whose node has none, is refused by its own name.

THE MODEL AND THE BACKGROUND are the ones the explainer was made of in this graph ({"@new": {"model": {"@state": {"@input": 0}}, ..}}):
the construction puts both by (`explained_made`), since a state answers neither.

NOT DONE, refused in words: an explainer that was not made in this graph; a background that is a tensor of the session (its gradient
would be left out); l1_reg that selects features (a choice made of the values themselves); a gradient in the background; more than
_MOST_WORDS words of mixed rows.

CARE: a construction in a session that records pays two compares of its class's name; a call whose X requires no gradient what every
estimator over others pays. A call taken apart runs the model twice, once inside the explainer and once as a node, as every other. The
loops are over the background's words. State: an entry of `FnNodes.member_tensors` an explainer. Unsafe memory operations: the uploads
by the address of a list alive past the copy."""
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED, CastIn
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_param_value, verify_c_state_class
from sequence.exec_trait import Exec
from autograd.member_compose import _alive, _asks, _explain, _member_run, _own_value, _session, _state_of
from autograd.ops_api import (
    OPS_ADD, OPS_DIV, OPS_LOG, OPS_MATMUL_N, OPS_MEAN_N, OPS_MUL, OPS_RESHAPE_N, OPS_SUB, OPS_TAKE, OpsSession,
)
from autograd.rankn import ShapeN
from xtrees.coalition_shares import CoalitionShares, KernelSchedule, kernel_shares, permutation_count, permutation_shares

comptime _MOST_WORDS = 4194304
comptime _MADE = ":made of"


def explained_class(name: String) -> Bool:
    """Whether class `name` is one of this module."""
    return name == "KernelExplainer" or name == "PermutationExplainer"


def explained_made[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], words: List[Int], explainer: Int
) raises:
    """The construction of `explainer` on the tensors `hs`: its model's tensor and its plan put by for its later calls."""
    var pi = s[].fnn.find(words)
    if pi < 0 or len(s[].fnn.plans[pi].member.lent) != 1:
        return
    var at = s[].fnn.plans[pi].member.lent[0].input
    if at < 0 or at >= len(hs):
        return
    var made: List[Int] = [hs[at], pi]
    s[].fnn.member_tensors[String(explainer) + _MADE] = made^
    s[].fnn.member_classes[String(explainer) + _MADE] = List[String]()


def explained_composed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], words: List[Int], first: Int
) raises -> Int:
    """The tensor that stands for `first`, the answer of the call of `name` ("KernelExplainer.shap_values") on the tensors `hs`: the
    call's own values with the gradient of the nodes they are made of; `first` itself where X requires none or the call is not stated."""
    if len(hs) < 2 or not s[].tape.is_recording():
        return first
    var asked = False
    for k in range(len(hs)):  # small-loop(the explainer and the rows)
        asked = asked or _asks(s, hs[k])
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0:
        return first
    var state = 0
    var x = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var i = s[].fnn.plans[pi].array_inputs[k]
        if i < 0 or i >= len(hs):
            continue
        if s[].fnn.plans[pi].array_keys[k] == "@state":
            state = hs[i]
        elif s[].fnn.plans[pi].array_keys[k] == "X":
            x = hs[i]
    var made = List[Int]()
    var last = 0
    var why = String("")
    if state == 0 or x == 0 or s[].int_words[s[]._slot(x)] or s[].shapes[s[]._slot(x)].ndim != 2:
        why = String("its X is no matrix of numbers in the session")
    else:
        try:
            last = explained_run(s, String(name[byte=:name.rfind(".")]), state, x, pi, made, why)
        except e:
            last = 0  # (the class's own answer stands, and its backward says why)
            why = String(e)
    if last != 0:
        var shape = s[].shapes[s[]._slot(first)]
        if shape.count() != s[].shapes[s[]._slot(last)].count():
            last = 0
            why = String("the nodes it is made of have other extents than its own answer")
        else:
            var ints: List[Int] = [0]
            for axis in range(shape.ndim):  # small-loop(two or three axes)
                ints.append(shape.d[axis])
            last = _session(s, OPS_RESHAPE_N, [last], ints, made)
    if last == 0:
        s[]._drop_temps(made)
        _explain(s, first, why)
        return first
    return _own_value(s, first, last, made, name)


def explained_run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, state: Int, x: Int, call: Int, mut made: List[Int], mut why: String
) raises -> Int:
    """The attributions (rows, features, outputs) of the rows x by explainer `state`, the call's plan `call`, as nodes (module note);
    0 with `why`: a form this module does not state."""
    var key = String(state) + _MADE
    if key not in s[].fnn.member_tensors or not _alive(s, s[].fnn.member_tensors[key][0]):
        why = "its model is none of this graph's: make the '" + owner + "' in it, of a model that is a tensor of the session"
        return 0
    var model = s[].fnn.member_tensors[key][0]
    var plan = s[].fnn.member_tensors[key][1]
    var background = List[Float32]()
    var d = s[].shapes[s[]._slot(x)].d[1]
    for k in range(len(s[].fnn.plans[plan].member.new_keys)):  # small-loop(the construction's named values)
        if s[].fnn.plans[plan].member.new_keys[k] == "data":
            ref given = s[].fnn.plans[plan].member.new_values[k]
            if given.cols == d or (given.cols == 0 and d == 1):
                for i in range(len(given.numbers)):  # native data loop (the background, once a recorded call)
                    background.append(Float32(given.numbers[i]))
    var behind = len(background) // d
    if behind == 0 or behind * d != len(background):
        why = String("its background data is no matrix of numbers written in its construction")
        return 0
    var kept = _state_of(s, state)
    var beneath = _state_of(s, model)
    if kept == 0 or beneath == 0:
        why = "the model of '" + owner + "' was fitted on a tensor that requires a gradient, or in another graph"
        return 0
    var seed = 0
    var drawn = verify_c_param_value(kept, String("random_state"))
    if drawn.kind == SCHEMA_VALUE_INT:
        seed = Int(drawn.integer)
    var logit = owner == "KernelExplainer" and verify_c_param_value(kept, String("link")).text == "logit"
    # the call's own settings: how many coalitions, or walks
    var asked = 2 * d + 2048 if owner == "KernelExplainer" else 10
    for k in range(len(s[].fnn.plans[call].keys)):  # small-loop(the call's named values)
        ref value = s[].fnn.plans[call].values[k]
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if s[].fnn.plans[call].keys[k] == "l1_reg":
            var none_kept = (value.kind == SCHEMA_VALUE_TEXT and value.text == "auto") or (
                value.kind != SCHEMA_VALUE_TEXT and value.number == 0.0 and (value.kind != SCHEMA_VALUE_BOOL or value.integer == 0))
            if not none_kept:
                why = String("its l1_reg selects features by the values themselves: a choice")
                return 0
        elif value.kind == SCHEMA_VALUE_INT:
            asked = Int(value.integer)
    var n = s[].shapes[s[]._slot(x)].d[0]
    var shares = CoalitionShares(0, 0, 0)
    if owner == "KernelExplainer":
        var schedule = KernelSchedule(d, asked)
        if _too_many(n, schedule.drawn() + 2, behind, d, why):
            return 0
        shares = kernel_shares(n, d, schedule, seed)
        if shares.unsettled:
            why = String("its coalitions are too few to settle every feature's value")
            return 0
    else:
        if asked < 1 or _too_many(n, permutation_count(d, asked), behind, d, why):
            return 0
        shares = permutation_shares(n, d, asked, seed)
    var v = _coalition_answers(s, model, verify_c_state_class(beneath), x, shares, background, made, why)
    if v == 0:
        return 0
    var none = List[Int]()
    if logit:
        var ones = List[Float32](length=1, fill=Float32(1))
        var one = _put(s, ones, ShapeN.of([1]), made)
        v = _session(s, OPS_LOG, [_session(s, OPS_DIV, [v, _session(s, OPS_SUB, [one, v], none, made)], none, made)], none, made)
    var by = _put(s, shares.shares, ShapeN.of([n, d, shares.count]), made)
    return _session(s, OPS_MATMUL_N, [by, v], none, made)


def _too_many(n: Int, count: Int, behind: Int, d: Int, mut why: String) -> Bool:
    if n * count * behind * d <= _MOST_WORDS:
        return False
    why = String("its mixed rows hold more than ") + String(_MOST_WORDS) + " words: ask for fewer rows, coalitions or background rows"
    return True


def _coalition_answers[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], model: Int, owner: String, x: Int, shares: CoalitionShares,
    background: List[Float32], mut made: List[Int], mut why: String
) raises -> Int:
    """(rows, coalitions, outputs): the model's mean answer over the background to each coalition of each row."""
    var n = s[].shapes[s[]._slot(x)].d[0]
    var d = s[].shapes[s[]._slot(x)].d[1]
    var behind = len(background) // d
    var count = shares.count
    var mixed = n * count * behind
    var masks = List[Float32](length=mixed * d, fill=Float32(0))
    var others = List[Float32](length=mixed * d, fill=Float32(0))
    var of_row = List[Int32](length=mixed, fill=Int32(0))
    for t in range(n * count):  # native data loop (the coalitions of the call, once a recorded call)
        for r in range(behind):  # native data loop (the background's rows)
            var at = t * behind + r
            of_row[at] = Int32(t // count)
            for f in range(d):  # native data loop (one row's features)
                var on = shares.masks[t * d + f]
                masks[at * d + f] = on
                if on == Float32(0):
                    others[at * d + f] = background[r * d + f]
    var none = List[Int]()
    var down: List[Int] = [0]
    var ids = s[].upload_ids(CastIn(Int(of_row.unsafe_ptr()), CAST_KIND_SIGNED, 4, 1, mixed, mixed * 4, 4), ShapeN.of([mixed]))
    made.append(ids)
    s[].ex.sync()  # (the numbers are this function's: read before it lets them go)
    _ = len(of_row)
    var rows = _session(s, OPS_TAKE, [x, ids], down, made)
    var own = _session(s, OPS_MUL, [rows, _put(s, masks, ShapeN.of([mixed, d]), made)], none, made)
    var asked = _session(s, OPS_ADD, [own, _put(s, others, ShapeN.of([mixed, d]), made)], none, made)
    var told = 0
    try:
        told = _member_run(s, owner, String("predict_proba"), model, asked, made, why)
    except:
        told = 0  # (a model without one: its predict)
    if told == 0:
        why = String("")
        told = _member_run(s, owner, String("predict"), model, asked, made, why)
    if told == 0:
        return 0
    if s[].int_words[s[]._slot(told)]:
        why = String("its model answers labels, which are choices")
        return 0
    var outputs = s[].shapes[s[]._slot(told)].count() // mixed
    if outputs * mixed != s[].shapes[s[]._slot(told)].count():
        why = String("its model's answer has other extents than its rows")
        return 0
    var ints: List[Int] = [0, n, count, behind, outputs]
    told = _session(s, OPS_RESHAPE_N, [told], ints, made)
    var over: List[Int] = [0, 2]
    return _session(s, OPS_MEAN_N, [told], over, made)


def _put[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], values: List[Float32], shape: ShapeN, mut made: List[Int]
) raises -> Int:
    """Numbers of this call as a constant tensor of the session."""
    var cols = shape.d[shape.ndim - 1]
    var rows = shape.count() // cols
    var h = s[].upload_nd(CastIn(Int(values.unsafe_ptr()), CAST_KIND_FLOAT, 4, rows, cols, cols * 4, 4), shape, False)
    made.append(h)
    s[].ex.sync()  # (the numbers are the caller's: read before it lets them go)
    return h
