# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ESTIMATOR OVER OTHER ESTIMATORS AS NODES OF THEIRS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)). A
pipeline, a search or a vote has no derivative of its own: its answer is made of its members' answers, and each of those is a
function node with that member's rule. So in a recording session a call of such an estimator in rows that require a gradient is
also run as the nodes it is made of, and the tensor the caller gets is the last of them:

  steps     Pipeline                         x through each step's transform, then the last step's method
  inner     the searches (best_estimator_), the threshold classifiers, SelfTrainingClassifier, RANSACRegressor (estimator_)
  chosen    RFE, RFECV                       the columns kept, then estimator_'s method
  mean      VotingRegressor, VotingClassifier (soft), BaggingRegressor, BaggingClassifier   the mean of the members' answers
  columns   MultiOutputRegressor, OneVsRestClassifier.decision_function, FeatureUnion   the members' answers side by side
  stacked   StackingRegressor, StackingClassifier    the members' answers (and x, passthrough) side by side, into final_estimator_
  chain     RegressorChain                   each member reads x and the answers before its own
  turned    TransformedTargetRegressor       regressor_, then transformer_'s inverse

WHICH MEMBERS: the fitted attributes the class shows (`named_steps`, `estimators_`, ...), each a node; a member that is such an
estimator itself is taken apart the same way.

WHEN IT IS NOT DONE, the call's own tensor is answered, as before, and a backward through it is refused in words: the state was
fitted on a tensor that requires a gradient (its members' fits carry none), an argument beside X, a setting this module does not
state (weights, voting='hard', a chain's order, a bag's own columns, func), a member that refuses, or an answer of another shape than
the class's own.

THE VALUES are the members' float32 answers put together by the session's operations: the class adds in float64 where it averages,
so an average may differ from the class's own in its last place. One order on every column: the same bits.

CARE. A session that records nothing, a call on no estimator of this table and rows that need no gradient pay the first tests alone
(`member_composed`). A call taken apart runs its members twice, once within the class and once as nodes, and copies each member (the
attribute answers a new state). The loops are over members. State: none. Unsafe memory operations: none."""
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_param_value, verify_c_state_class
from sequence.exec_trait import Exec
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, fn_node_words
from autograd.function_rules_expr import rule_cut, rule_row
from autograd.ops_api import (
    OPS_ADD, OPS_CONCAT, OPS_NARROW, OPS_RESHAPE_N, OPS_SCALE, OPS_TAKE, OpsSession,
)

#: class | its members' attribute | how they make the answer | the methods taken apart
comptime COMPOSED: StaticString = """
Pipeline|named_steps|steps|predict,predict_proba,predict_log_proba,decision_function,score_samples,transform
GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV|best_estimator_|inner|predict,predict_proba,predict_log_proba,decision_function,transform
FixedThresholdClassifier,TunedThresholdClassifierCV,SelfTrainingClassifier|estimator_|inner|predict_proba,predict_log_proba,decision_function
RANSACRegressor|estimator_|inner|predict
RFE,RFECV|estimator_|chosen|predict,predict_proba,predict_log_proba,decision_function,transform
VotingRegressor|estimators_|mean|predict
VotingClassifier|estimators_|mean|predict_proba
BaggingRegressor|estimators_|mean|predict
BaggingClassifier|estimators_|mean|predict_proba
MultiOutputRegressor|estimators_|columns|predict
OneVsRestClassifier|estimators_|columns|decision_function
FeatureUnion|named_transformers|columns|transform
StackingRegressor|estimators_|stacked|predict
StackingClassifier|estimators_|stacked|predict_proba
RegressorChain|estimators_|chain|predict
TransformedTargetRegressor|regressor_|turned|predict
"""

comptime _STATE_ONLY: StaticString = "{\"@state\": {\"@input\": 0}}"
comptime _STATE_AND_X: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"


def member_composed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], words: List[Int], first: Int
) raises -> Int:
    """The tensor that stands for `first`, the answer of the call of `name` on the tensors `hs`, with its members' gradients; `first`
    itself where the call is not one this module takes apart (module note)."""
    if not s[].tape.is_recording() or len(hs) != 2:
        return first
    var dot = name.rfind(".")
    if dot <= 0:
        return first
    var row = String("")
    if rule_row(COMPOSED, String(name[byte=:dot]), row) < 0:
        return first
    if s[].int_words[s[]._slot(first)]:
        return first
    var pi = s[].fnn.find(words)
    if pi < 0:
        return first
    ref plan = s[].fnn.plans[pi]
    if len(plan.keys) > 0 or len(plan.array_keys) != 2 or plan.array_keys[0] != "@state" or plan.array_keys[1] != "X":
        return first  # (an argument beside the state and X)
    var state = hs[plan.array_inputs[0]]
    var x = hs[plan.array_inputs[1]]
    if s[].int_words[s[]._slot(x)] or not s[].tape.requires_grad(s[].tensors[s[]._slot(x)]):
        return first
    var made = List[Int]()
    var last = 0
    try:
        last = _member_run(s, String(name[byte=:dot]), String(name[byte=dot + 1:]), state, x, made)
    except:
        last = 0  # (a member that refuses: the class's own answer stands, and its backward says why)
    if last == 0 or not _same_extents(s, last, first):
        s[]._drop_temps(made)
        return first
    return last


def _same_extents[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], a: Int, b: Int
) raises -> Bool:
    var one = s[].shapes[s[]._slot(a)]
    var other = s[].shapes[s[]._slot(b)]
    if one.ndim != other.ndim:
        return False
    for k in range(one.ndim):  # small-loop(a tensor's axes: at most 8)
        if one.d[k] != other.d[k]:
            return False
    return True


def _node[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], text: StaticString, mut made: List[Int]
) raises -> Int:
    """One function node; its tensor is put among `made`."""
    var none = List[Float32]()
    var h = s[].op(OPS_FUNCTION, hs, fn_node_words(name, String(text)), none)
    made.append(h)
    return h


def _session[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], code: Int, hs: List[Int], ints: List[Int], mut made: List[Int]
) raises -> Int:
    """One operation of the session; its tensor is put among `made`."""
    var none = List[Float32]()
    var h = s[].op(code, hs, ints, none)
    made.append(h)
    return h


def _column[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, mut made: List[Int]
) raises -> Int:
    """A member's answer as columns: (n,) as (n, 1)."""
    var shape = s[].shapes[s[]._slot(h)]
    if shape.ndim != 1:
        return h
    var ints: List[Int] = [0, shape.d[0], 1]
    return _session(s, OPS_RESHAPE_N, [h], ints, made)


def _members[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, mut classes: List[String], mut made: List[Int]
) raises -> List[Int]:
    """The states attribute `path` shows, in its order, each a tensor of the session, and their classes; none for an attribute
    that shows no state."""
    var found = List[Int]()
    classes.clear()
    var first = _node(s, path, [state], _STATE_ONLY, made)
    var slot = s[]._slot(first)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return found^
    var primary = s[].fnn.output_of(slot)
    var entries = List[Int]()
    var numbers = List[Int]()
    for k in range(len(s[].fnn.records[ri].member.answered)):  # small-loop(the members)
        var entry = s[].fnn.records[ri].member.answered[k].entry
        entries.append(entry)
        numbers.append(s[].fnn.records[ri].numbers[entry])
        classes.append(verify_c_state_class(s[].fnn.records[ri].member.answered[k].state))
    for k in range(len(entries)):  # small-loop(as above)
        if entries[k] == primary:
            found.append(first)
        else:
            found.append(_session(s, OPS_FUNCTION_OUTPUT, [first], [numbers[k]], made))
    return found^


def _is_none(state: Int, key: String) raises -> Bool:
    return verify_c_param_value(state, key).kind == SCHEMA_VALUE_NONE


def _is_true(state: Int, key: String) raises -> Bool:
    var value = verify_c_param_value(state, key)
    return value.kind == SCHEMA_VALUE_BOOL and value.integer != 0


def _state_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int
) raises -> Int:
    """The library's state behind tensor `h`; 0 for one that was fitted on a tensor that requires a gradient, or that is none."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return 0
    ref member = s[].fnn.records[ri].member
    if len(member.fitted_on) > 0:
        return 0
    var part = member.place(s[].fnn.output_of(slot))
    if part == -1:
        return member.state
    return member.answered[part].state if part >= 0 else 0


def _member_run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, state: Int, x: Int, mut made: List[Int]
) raises -> Int:
    """`owner`.`method` of x as the nodes it is made of; a node of its own for a class that is made of none; 0 where this module
    does not state it. It calls itself for a member that is made of members: as deep as the caller nested them."""
    var row = String("")
    var path = owner + "."
    if rule_row(COMPOSED, owner, row) < 0:
        return _node(s, path + method, [state, x], _STATE_AND_X, made)
    var columns = rule_cut(row, ord("|"))
    if method not in rule_cut(columns[3], ord(",")):
        return 0
    var kept = _state_of(s, state)
    if kept == 0:
        return 0
    var form = columns[2].copy()
    if form == "mean":
        if owner.startswith("Voting"):
            if not _is_none(kept, String("weights")):
                return 0
            if method == "predict_proba" and verify_c_param_value(kept, String("voting")).text != "soft":
                return 0
        else:
            var share = verify_c_param_value(kept, String("max_features"))
            if _is_true(kept, String("bootstrap_features")) or share.kind == SCHEMA_VALUE_TEXT or share.number != 1.0:
                return 0  # (each member reads columns of its own)
    if owner == "FeatureUnion" and not _is_none(kept, String("transformer_weights")):
        return 0
    if form == "chain" and not _is_none(kept, String("order")):
        return 0
    var classes = List[String]()
    if form == "chosen":
        var places = _node(s, path + "get_support_indices", [state], _STATE_ONLY, made)
        var at: List[Int] = [1]
        var taken = _session(s, OPS_TAKE, [x, places], at, made)
        if method == "transform":
            return taken
        var inner = _members(s, path + columns[1], state, classes, made)
        if len(inner) != 1:
            return 0
        return _member_run(s, classes[0], method, inner[0], taken, made)
    var members = _members(s, path + columns[1], state, classes, made)
    var count = len(members)
    if count == 0:
        return 0
    if form == "inner":
        return _member_run(s, classes[0], method, members[0], x, made) if count == 1 else 0
    if form == "steps":
        var now = x
        for k in range(count - 1):  # driver-loop: over the pipeline's steps
            now = _member_run(s, classes[k], String("transform"), members[k], now, made)
            if now == 0:
                return 0
        return _member_run(s, classes[count - 1], method, members[count - 1], now, made)
    if form == "turned":
        var answer = _member_run(s, classes[0], method, members[0], x, made)
        if answer == 0:
            return 0
        if _is_none(kept, String("transformer")):
            return answer if _is_none(kept, String("func")) and _is_none(kept, String("inverse_func")) else 0
        var by = List[String]()
        var turn = _members(s, path + "transformer_", state, by, made)
        if len(turn) != 1:
            return 0
        var wide = _column(s, answer, made)
        var back = _member_run(s, by[0], String("inverse_transform"), turn[0], wide, made)
        if back == 0 or s[].shapes[s[]._slot(answer)].ndim != 1:
            return back
        var line: List[Int] = [0, s[].shapes[s[]._slot(answer)].d[0]]
        return _session(s, OPS_RESHAPE_N, [back], line, made)
    var last: List[Int] = [1]
    if form == "chain":
        var rows = x
        var answers = List[Int]()
        for k in range(count):  # driver-loop: over the chain's members, each of which reads the answers before it
            var one = _member_run(s, classes[k], method, members[k], rows, made)
            if one == 0:
                return 0
            var column = _column(s, one, made)
            answers.append(column)
            if k + 1 < count:
                rows = _session(s, OPS_CONCAT, [rows, column], last, made)
        return _session(s, OPS_CONCAT, answers, last, made) if count > 1 else answers[0]
    var parts = List[Int]()
    for k in range(count):  # driver-loop: over the members, whose answers are independent device calls
        var one = _member_run(s, classes[k], method, members[k], x, made)
        if one == 0:
            return 0
        parts.append(one)
    if form == "mean":
        var none = List[Int]()
        var total = parts[0]
        for k in range(1, count):  # driver-loop: over the members' answers, added in their order
            if not _same_extents(s, parts[k], total):
                return 0
            total = _session(s, OPS_ADD, [total, parts[k]], none, made)
        var share: List[Float32] = [Float32(1.0 / Float64(count))]
        var h = s[].op(OPS_SCALE, [total], none, share)
        made.append(h)
        return h
    if owner == "OneVsRestClassifier" and count == 1:
        return parts[0]
    for k in range(count):  # driver-loop: over the members' answers
        if owner == "StackingClassifier":
            var shape = s[].shapes[s[]._slot(parts[k])]
            if shape.ndim != 2:
                return 0
            if shape.d[1] == 2:  # (of two classes the second one's probability alone is a column)
                var second: List[Int] = [1, 1, 0, 1, 1]
                parts[k] = _session(s, OPS_NARROW, [parts[k]], second, made)
        parts[k] = _column(s, parts[k], made)
    if form == "stacked":
        if owner == "StackingClassifier":
            var how = verify_c_param_value(kept, String("stack_method"))
            if how.text != "auto" and how.text != "predict_proba":
                return 0
        if _is_true(kept, String("passthrough")):
            parts.append(x)
    var side = parts[0] if len(parts) == 1 else _session(s, OPS_CONCAT, parts, last, made)
    if form == "columns":
        return side
    var by = List[String]()
    var final = _members(s, path + "final_estimator_", state, by, made)
    if len(final) != 1:
        return 0
    return _member_run(s, by[0], method, final[0], side, made)
