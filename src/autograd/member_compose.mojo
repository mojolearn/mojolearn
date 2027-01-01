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
  voted     OneVsOneClassifier.decision_function   the pairs' votes, and their confidences summed (`_voted`; lane w1250)
  stacked   StackingRegressor, StackingClassifier    the members' answers (and x, passthrough) side by side, into final_estimator_
  chain     RegressorChain, ClassifierChain  each member reads x and the answers before its own, in the chain's order
  selected  ColumnTransformer                each entry's columns through its transformer, side by side (`_selected`; lane w1268)
  calibrated  CalibratedClassifierCV.predict_proba   each fold's classifier through its calibrators, and their mean (`_calibrated`)
  shares    GaussianProcessClassifier.predict_proba of more than two classes   each class's binary model's chance over their sum
  interval  SplitConformalRegressor, CrossConformalRegressor, ConformalizedQuantileRegressor .predict, .predict_interval (`_intervals`)
  turned    TransformedTargetRegressor       regressor_, then transformer_'s inverse
  recurrent, convolutional   the estimators that are ONE NETWORK: no members, the session's own operations over the fitted
                             numbers (autograd/member_compose_nets.mojo; lane w1106i)
Beside the table, a BLOCK FED TOKEN BY TOKEN (step, a forward given a state, a decode session's methods) is run as its forward of
the whole sequence, which has a rule (autograd/member_compose_blocks.mojo; lane w1106i); and a captured or imported PROGRAM (run,
run_if, while_loop, ...) is run as the operations it holds (autograd/member_compose_programs.mojo; lane w1106i).
  effects  SLearner, TLearner, XLearner, DRLearner .effect, .predict, .ate over models that are not linear (lane w1106g): the models'
            answers for T1 less those for T0 (models_, models_final_ after featurizer_); over linear ones their coefficients have a rule
  outcomes  IPWEstimator.estimate_ate, NearestNeighborMatch.estimate_att, in y: the sum of weight times outcome, by the weights_ and
            the pairs of the call itself
  shuffled  inspection.permutation_importance over an estimator of the session, in X, y and sample_weight (lane w1250): the score of
            its predictions less that of its predictions with one column's rows shuffled, by the function's own shuffles; for the
            scores of values (r2 and the negative errors)
  crossed   model_selection.permutation_test_score's score and permutation_scores over a plain estimator, in X and y (lane w1250): the
            mean over the folds of an int cv of the scores of an estimator fitted on the other folds; its p-value counts
  partial   inspection.partial_dependence over an estimator of the session, in X and sample_weight (lane w1268): the responses to X
            with the features' columns at each point of their grid, one call of the estimator, and their mean (`_partial_tables`)
  packed    odr.run_odr (ODR.run) over data that make_data or make_real_data (Data, RealData) packed in the same graph as one array of
            whole-number words, which no gradient passes (lane w1268): odr.odr of the arrays they were packed from, whose rule is the
            fit's own; the weights of a RealData as 1 / s^2 and the inverses of its covariances; a ready model as the program its family
            writes, an implicit one by odr.odr's job; and odr.restart_odr and the data's weights the same way (`_packed_fit`)
  conformity  SplitConformalClassifier's conformity_scores_ and quantiles_ in the rows conformalize was given (lane w1250): the
            probabilities the held classifier gives them, summed over the classes that stand before the true one

THE LINE (lane w1110e; AGENTS.md "Where a body lives"). This module walks members' nodes and names no class: which class is made of
what is a line in the class's own family, answered through the rule door (autograd/rule_door.mojo RULE_OP_COMPOSED; autograd/
member_family.mojo `composed`): the classes | the members' attribute | the form, a word above | the methods taken apart | what the
class adds, words with a comma between:
  without weights   a setting of that name must be None        soft          VotingClassifier's voting must be 'soft'
  every column      each member reads every column of X        one as it is  a single member's answer is the class's
  chances           the members answer tables of probabilities, stacked as such
  labels            (chain) the members are classifiers: their second class's answer, and chain_method what the later ones read
  crossed, ends     (interval) the models are the folds', or the lower end's, the upper end's and the median's
  beside, each, crossed, final     (effects) how the learner's models make an effect: `_effects_run`
  lstm, gru, rnn, classes          (recurrent, convolutional) the cell, and that the answer is chances
The lines are in ensemble/rule_rows_selectors.mojo, x_linear/rule_rows_models.mojo, sequence/rule_rows_perceptron.mojo,
covariance/rule_rows_estimators.mojo and mamba/rule_rows_blocks.mojo. The programs' alone is here (PROGRAMS_RUN): the class is the
engine's own.

WHICH MEMBERS: the fitted attributes the class shows (`named_steps`, `estimators_`, ...), each a node; a member that is such an
estimator itself is taken apart the same way.

WHEN IT IS NOT DONE, the call's own tensor is answered, as before, and a backward through it is refused IN WORDS THAT SAY WHY
(audit w1106a: the refusal of the call's own node takes them, `_explain`): the state was fitted on a tensor that requires a
gradient (its members' fits carry none), a setting this module does not state (weights, voting='hard', a bag's own columns, func), an answer of other extents than the class's own, or a member whose node failed, named with its class and method.
A member that has no derivative (a tree, a vote by label) is a node like every other: the backward through it is refused by that
member's own name, never answered 0.

THE VALUE IS THE CLASS'S OWN, WITH OR WITHOUT A GRADIENT (audit w1106a). The members' float32 answers put together by session
operations may differ from the class's own answer in the last place (the class averages in float64). So the tensor the caller gets is
    own - (still(members) - members)        own, still: the class's answer and the members', as constants (OPS_DETACH)
whose value is the class's own bit for bit (x - x is +0, and y - (+0) is y, a negative zero too; a members' answer that is not
finite gives NaN) and whose gradient is the members'. A predict answers the same bits whether a gradient is asked or not.
The two are compared (audit w1106l, `_checked`): members' answers that are not the class's own to a hundredth of its size are the
answers of another estimator than this one (a setting no line above names), and the backward is refused in words.

CARE (audit w1106a). Whether a path is one of this table is decided ONCE, at its first call in a session that records
(`member_compose_serves`, autograd/session_member.mojo `_signed`; an inference session decides nothing, audit w1106j); every other call of Session.function tests one local word and nothing else. A call of
this table pays, in a session that records, two tests of its tensors before anything is looked up. A call that is taken apart
(rows that require a gradient) runs its members twice: once inside the class, whose answer is the value, and once as nodes, whose
tape the backward reads; one pass cannot give both, the class being one call of the library. The members' states are the ones
the attribute answered, a copy each (autograd/member_node.mojo MemberAnswered): they are made once per estimator and graph and read
again by every later call (`FnNodes.member_tensors`), not once per call. A class's line is asked for once per class per session, when
the first path of the class is decided, in the library unit the class's own call runs in; a call reads it from the session's dictionary
(it scanned this module's table before). The loops are over members.
State: `FnNodes.member_tensors`, `member_classes` and `composed`, a session's own. Unsafe memory operations: the row
numbers `_rows_tensor` hands to `upload_ids` by their address, alive past the copy."""
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JsonDoc, json_count, json_item, json_kind, json_member,
    json_parse, json_string, json_truthy, json_write,
)
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_param_value, verify_c_state_class
from sequence.exec_trait import Exec
from autograd.function_bind import FN_PACKED as _PACKED, FN_PACKED_AGAIN as _PACKED_AGAIN
from autograd.function_bind import FN_CROSSED as _CROSSED, FN_PARTIAL as _PARTIAL, FN_SHUFFLED as _SHUFFLED  # lane w1250
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, FnRefusal, fn_node_words
from autograd.rule_door import RULE_FIT_NAMED as MEMBER_FIT_NAMED  # lane w1250
from autograd.rule_text import rule_cut, rule_row  # lane w1110: the table's text, of no rule (was function_rules_expr's)
from autograd.function_rules import fn_rule_composed  # lane w1110e: the class's line, through the rule door
from autograd.function_rules import fn_rule_entries, fn_rule_ready_program  # audit w1268a: through it too
from autograd.rule_door import RULE_ENTRY_DROP, RULE_ENTRY_FITTED
from autograd.session_ops_extra import OPS_GATHER_AXIS, OPS_TOPK_INDICES
from autograd.member_compose_blocks import BlockFed, blocks_fed, members_forget  # lane w1106i
from autograd.member_compose_nets import NetInputs, net_composed_form, net_run  # lane w1106i
from autograd.member_compose_nets import _slice as _piece  # lane w1268
from autograd.member_rule_marks import MARK_MOST, member_real_words, member_text_values, member_whole_values  # lane w1268
from autograd.member_compose_programs import PROGRAMS_RUN, programs_run  # lane w1106i
from autograd.ops_api import (
    OPS_ABS, OPS_ADD, OPS_COMPARE, OPS_CONCAT, OPS_DETACH, OPS_DIV, OPS_FULL, OPS_MATMUL, OPS_MAX, OPS_MAXIMUM, OPS_MEAN_N, OPS_MINIMUM,
    OPS_EXP, OPS_MUL, OPS_PERMUTE,
    OPS_NARROW, OPS_RESHAPE_N, OPS_SCALE, OPS_SEGMENT_SUM, OPS_SIGMOID, OPS_SQRT, OPS_SUB, OPS_SUM_N, OPS_TAKE, OPS_WHERE, OpsSession,
)
from autograd.rankn import ShapeN  # lane w1250, and the three below
from core.cast_in import CAST_KIND_SIGNED, CastIn
from core.member_schema_types import SCHEMA_VALUE_INT
from core.msel_split_words import MselCounterRng
from core.splitmix64 import splitmix_pair
from core.verify_c import verify_c_param_names
from std.builtin.sort import sort
from randstreams.stream import rs_permutation_chain, rs_permutation_half
from autograd.rule_text import rule_value_text as _value_text  # lane w1106g: a call's treatment as the JSON of another
from autograd.member_node import _attribute_length  # lane w1106g

comptime _STATE_ONLY: StaticString = "{\"@state\": {\"@input\": 0}}"
comptime _STATE_AND_X: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"

comptime _INTERP: StaticString = "{\"x\": {\"@input\": 0}, \"xp\": {\"@input\": 1}, \"fp\": {\"@input\": 2}}"
comptime _STATE_X_AND_Y: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"y\": {\"@input\": 2}}"

#: of the two functions this module takes apart (lane w1250; autograd/function_bind.mojo FN_SHUFFLED, FN_CROSSED) the most shuffled
#: copies, or fits, it runs again, and the stream of the importances' shuffles (ensemble/meta_more_run.mojo MORE_STREAM_REPEAT)
comptime _MOST_SHUFFLED = 256
#: the most numbers `partial` hands an estimator at once (lane w1268)
comptime _MOST_CELLS = 67108864
comptime _STREAM_REPEAT = 3


# ================================================================================================ the line of a class
def _line_asked[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String
) raises:
    """`FnNodes.composed` holds the columns of class `owner`'s line (module note, THE LINE) from here on: asked of the class's family
    through the rule door the first time the session meets the class, one dictionary read after it."""
    if owner not in s[].fnn.composed:
        var line = fn_rule_composed(owner)
        var columns = List[String]()
        if line.byte_length() > 0:
            columns = rule_cut(line, ord("|"))
        s[].fnn.composed[owner] = columns^


def _form_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String
) raises -> String:
    """How the answers of class `owner` are made, "" for a class that is made of none."""
    _line_asked(s, owner)
    return s[].fnn.composed[owner][2].copy() if len(s[].fnn.composed[owner]) > 0 else String("")


def _line_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String
) raises -> List[String]:
    """The five columns of class `owner`'s line; none for a class that is made of none."""
    _line_asked(s, owner)
    return s[].fnn.composed[owner].copy()


def member_composed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], words: List[Int], first: Int,
    mut outs: List[Int], now: Int,
) raises -> Int:
    """The tensor that stands for `first`, the answer of the call of `name` on the tensors `hs`: the call's own values with its
    members' gradients; `first` itself where the call is not taken apart (module note). Called for a path of this table alone
    (`member_compose_serves`). `outs`: the call's tensors, `first` among them; the
    others of a network that answers several (a recurrent step's final states) are replaced here the same way. `now`: 1 + the
    place among them of the object the call changed (0: none)."""
    if not s[].tape.is_recording():
        return first
    if name == _SHUFFLED:  # lane w1250
        return _importances(s, hs, words, first, outs)
    if name == _CROSSED:
        return _permutation_test(s, hs, words, first, outs)
    if name == _PARTIAL:  # lane w1268
        return _partial(s, hs, words, first, outs)
    if name.startswith("odr."):  # lane w1268: what reads packed data
        return _packed_fit(s, name, hs, words, first, outs)
    var at = name.rfind(".")
    var owner = String(name[byte=:at])
    var method = String(name[byte=at + 1:])
    var line = String("")
    if rule_row(PROGRAMS_RUN, owner, line) >= 0:  # lane w1106i: a program (its state may be the plan's)
        return _program(s, method, hs, words, first, outs)
    var form = _form_of(s, owner)
    if form == "fed":  # lane w1106i: a block fed token by token
        return _fed(s, owner, method, hs, words, first, outs, now)
    if form == "weighted" or form == "paired" or form == "effects":  # lane w1106g
        return _causal_composed(s, owner, method, form, hs, words, first)
    if form == "conformity":  # lane w1250
        return _conformed(s, owner, method, hs, first)
    if form == "interval":  # lane w1268
        return _intervals(s, owner, method, hs, words, first, outs)
    if form == "shares" and s[].shapes[s[]._slot(first)].ndim == 2 and s[].shapes[s[]._slot(first)].d[1] == 2:
        return first  # (of two classes the call's own node has a rule)
    if len(hs) < 2:
        return first
    # rows that require no gradient: two tests of the call's tensors, and nothing is looked up
    var asked = False
    for k in range(len(hs)):  # small-loop(the state and the rows; a network's initial states)
        var slot = s[]._slot(hs[k])
        if not s[].int_words[slot] and s[].tape.requires_grad(s[].tensors[slot]):
            asked = True
    if not asked or s[].int_words[s[]._slot(first)]:
        return first
    var pi = s[].fnn.find(words)
    if pi < 0:
        return first
    if net_composed_form(form):  # lane w1106i: an estimator that is one network
        return _network(s, owner, method, hs, pi, first, outs)
    ref plan = s[].fnn.plans[pi]
    if len(plan.keys) > 0 or len(plan.array_keys) != 2 or plan.array_keys[0] != "@state" or plan.array_keys[1] != "X":
        _explain(s, first, String("it was given an argument beside X"))
        return first
    var state = _array_at(s, hs, pi, 0)
    var x = _array_at(s, hs, pi, 1)
    if state == 0 or x == 0 or s[].int_words[s[]._slot(x)] or not s[].tape.requires_grad(s[].tensors[s[]._slot(x)]):
        return first
    var made = List[Int]()
    var last = 0
    var why = String("")
    try:
        last = _member_run(s, owner, method, state, x, made, why)
    except e:
        last = 0  # (a member whose node failed: the class's own answer stands, and its backward says which and why)
        why = String(e)
    if last != 0:
        last = _laid_as(s, last, first, made)
    if last != 0 and not _same_extents(s, last, first):
        last = 0
        why = String("its members' answer has other extents than its own")
    if last == 0:
        s[]._drop_temps(made)
        _explain(s, first, why)
        return first
    return _own_value(s, first, last, made, name)


def _fed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, hs: List[Int], words: List[Int], first: Int,
    outs: List[Int], now: Int,
) raises -> Int:
    """`member_composed` of a block's or a decode session's method that feeds or carries a state (lane w1106i;
    autograd/member_compose_blocks.mojo). An answer that needs a gradient it cannot have is refused: at the backward where the
    call's own tokens require one, and here where only tokens the state has seen do, since the answer would be a constant."""
    var pi = s[].fnn.find(words)
    if pi < 0:
        return first
    var made = List[Int]()
    var answer = BlockFed()
    try:
        answer = blocks_fed(s, owner, _line_of(s, owner)[1], method, hs, pi, first, outs, now, made)
    except e:
        answer.last = 0  # (the call's own answer stands, and its backward says why)
        answer.why = String(e)
    if answer.last != 0:
        return _own_value(s, first, answer.last, made, String(""))
    s[]._drop_temps(made)
    if answer.why.byte_length() > 0:
        if not s[].tape.requires_grad(s[].tensors[s[]._slot(first)]):
            raise Error("ValueError: Session.function: " + owner + "." + method + ": the state has seen tokens that require a "
                + "gradient, and this answer cannot have one: " + answer.why)
        _explain(s, first, answer.why)
    return first


def _program[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], method: String, hs: List[Int], words: List[Int], first: Int,
    mut outs: List[Int],
) raises -> Int:
    """`member_composed` of a captured or imported program's run (lane w1106i; autograd/member_compose_programs.mojo): the
    tensor for `first`, and in `outs` those for the program's further outputs."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the program's inputs)
        var slot = s[]._slot(hs[k])
        if not s[].int_words[slot] and s[].tape.requires_grad(s[].tensors[slot]):
            asked = True
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0:
        return first
    var made = List[Int]()
    var answers = List[Int]()
    var why = String("")
    try:
        answers = programs_run(s, method, hs, pi, first, made)
    except e:
        why = String(e)  # (the call's own answer stands, and its backward says why)
    if why.byte_length() == 0 and len(answers) > len(outs):
        why = String("its nodes answer more outputs than the call")
    for k in range(len(answers) if why.byte_length() == 0 else 0):  # small-loop(the program's outputs)
        if not s[].int_words[s[]._slot(outs[k])] and not _same_extents(s, answers[k], outs[k]):
            why = String("its nodes' answer has other extents than its own")
    if why.byte_length() > 0:
        s[]._drop_temps(made)
        for k in range(len(outs)):  # small-loop(the call's tensors)
            _explain(s, outs[k], why)
        return first
    var stands = first
    for k in range(len(answers)):  # small-loop(as above; one of whole numbers has no gradient and stays)
        if s[].int_words[s[]._slot(outs[k])] or s[].int_words[s[]._slot(answers[k])]:
            continue
        var own = _own_value(s, outs[k], answers[k], made, String(""))
        if outs[k] == first:
            stands = own
        outs[k] = own
    return stands


def _network[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, hs: List[Int], pi: Int, first: Int,
    mut outs: List[Int],
) raises -> Int:
    """`member_composed` of an estimator that is one network (lane w1106i; autograd/member_compose_nets.mojo): the tensor for
    `first`, and in `outs` those for the call's further outputs."""
    var given = NetInputs(0)
    var state = 0
    var why = String("")
    # (everything read of the plan here: the operations below may add plans, and move the list that holds this one)
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].values[k].kind != SCHEMA_VALUE_NONE:
            why = "'" + s[].fnn.plans[pi].keys[k] + "' was given as numbers: give it as a tensor of the session"
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        ref key = s[].fnn.plans[pi].array_keys[k]
        var i = s[].fnn.plans[pi].array_inputs[k]
        if key == "@state":
            state = hs[i] if i >= 0 and i < len(hs) else 0
        elif i < 0 or i >= len(hs) or not given.takes(key, hs[i]):
            why = "'" + key + "' is not a tensor its network reads"
    if state == 0 or given.x == 0:
        why = String("its state or its X is no tensor of the session")
    var made = List[Int]()
    var further = List[Int]()
    var last = 0
    if why.byte_length() == 0:
        var kept = _state_of(s, state)
        if kept == 0:
            why = _elsewhere(owner)
        else:
            try:
                last = net_run(s, owner, method, _line_of(s, owner), state, kept, given, made, further, why)
                if last != 0:
                    last = _laid_as(s, last, first, made)
            except e:
                last = 0  # (the class's own answer stands, and its backward says why)
                why = String(e)
    if last != 0 and (not _same_extents(s, last, first) or len(further) + 1 > len(outs)):
        last = 0
        why = String("its network's answer has other extents than its own")
    if last == 0:
        s[]._drop_temps(made)
        for k in range(len(outs)):  # small-loop(the call's tensors)
            _explain(s, outs[k], why)
        return first
    var at = 0
    for k in range(len(outs)):  # small-loop(as above: `first`, then the further ones in their order)
        if outs[k] == first or at >= len(further):
            continue
        outs[k] = _own_value(s, outs[k], further[at], made, String(""))
        at += 1
    return _own_value(s, first, last, made, String(""))


def _laid_as[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, like: Int, mut made: List[Int]
) raises -> Int:
    """Tensor `h` in the extents of `like` where the two differ by axes of one place alone (one target: (n, 1) and (n,)); `h`
    itself otherwise."""
    var one = s[].shapes[s[]._slot(h)]
    var other = s[].shapes[s[]._slot(like)]
    var left = List[Int]()
    var right = List[Int]()
    for k in range(one.ndim):  # small-loop(a tensor's axes: at most 8)
        if one.d[k] != 1:
            left.append(one.d[k])
    for k in range(other.ndim):  # small-loop(as above)
        if other.d[k] != 1:
            right.append(other.d[k])
    if one.ndim == other.ndim or other.ndim == 0 or left != right:
        return h
    var ints: List[Int] = [0]
    for k in range(other.ndim):  # small-loop(as above)
        ints.append(other.d[k])
    return _session(s, OPS_RESHAPE_N, [h], ints, made)


def member_compose_serves[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String
) raises -> Bool:
    """Whether path `name` ("Pipeline.predict") is a method of an estimator over others that this module takes apart. Asked once
    per path per session that records, at the path's first call there; the class's line once per class."""
    var dot = name.rfind(".")
    if dot <= 0:
        return False
    var owner = String(name[byte=:dot])
    var method = String(name[byte=dot + 1:])
    var row = String("")
    if rule_row(PROGRAMS_RUN, owner, row) >= 0:
        return method in rule_cut(rule_cut(row, ord("|"))[1], ord(","))
    var columns = _line_of(s, owner)
    return len(columns) > 0 and method in rule_cut(columns[3], ord(","))


def _explain[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], first: Int, why: String
) raises:
    """The backward through the call's own tensor `first` is refused in the words `why` (FnRefusal.why: decided when the node
    ran), in the place of "has no derivative rule" alone (audit w1106a: a defect in a member's node showed as that). On the way
    to a refusal only; the call's own refusal is the last of the graph's, or near it."""
    if why.byte_length() == 0:
        return
    var t = s[].tensors[s[]._slot(first)]
    var count = len(s[].fnn.refusals)
    for back in range(count):  # small-loop(the graph's refused nodes, the last first)
        var j = count - 1 - back
        var held = s[].fnn.refusals[j].tensor
        if held._owner != t._owner or held._generation != t._generation or held._index != t._index:
            continue
        if s[].fnn.refusals[j].state != 0:  # (what a layer's own rule reads at its backward: no refusal's words)
            continue
        if len(s[].fnn.refusals[j].flag) == 0 and s[].fnn.refusals[j].why.byte_length() == 0:
            s[].fnn.refusals[j].why = String("it is not differentiated through its members: ") + why
        return


def _own_value[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], first: Int, last: Int, mut made: List[Int], checked: String
) raises -> Int:
    """The call's own values with the members' gradient (module note, THE VALUE): own - (still(members) - members). Four
    elementwise operations of a call that is taken apart; the same on every column. `checked`: the call's name where the
    two values are compared (`_checked`); "" for a network, a fed block or a program, whose nodes are the call's own
    operations over its own numbers and which may run in a training loop."""
    var none = List[Int]()
    var no_fs = List[Float32]()
    var own = s[].op(OPS_DETACH, [first], none, no_fs)
    made.append(own)
    var still = s[].op(OPS_DETACH, [last], none, no_fs)
    made.append(still)
    var nothing = s[].op(OPS_SUB, [still, last], none, no_fs)
    made.append(nothing)
    var h = s[].op(OPS_SUB, [own, nothing], none, no_fs)
    made.append(h)
    if checked.byte_length() > 0:
        _checked(s, checked, h, own, still, made)
    return h


def _checked[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, h: Int, own: Int, still: Int, mut made: List[Int]
) raises:
    """The backward through `h`, the tensor that stands for the call of `name`, is refused where the members' answers put
    together, `still`, are not the class's own answer `own` to a hundredth of its size (audit w1106l): a setting this module
    does not know would otherwise give the gradient of another estimator, silently. Both are constants; nine elementwise
    operations of a call that is taken apart, whose one value only a backward through `h` reads (`FnRefusal.flag`)."""
    var line: List[Int] = [0, s[].shapes[s[]._slot(own)].count()]
    var none = List[Int]()
    var told = _session(s, OPS_RESHAPE_N, [own], line, made)
    var stated = _session(s, OPS_RESHAPE_N, [still], line, made)
    var apart = _session(s, OPS_SUB, [stated, told], none, made)
    var gap = _session(s, OPS_ABS, [apart], none, made)
    var sizes = _session(s, OPS_ABS, [told], none, made)
    var whole: List[Int] = [1, 0]
    var most = _session(s, OPS_MAX, [sizes], whole, made)
    var wide = _session(s, OPS_ADD, [sizes, most], none, made)
    var hundredth: List[Float32] = [Float32(0.01)]
    var allowed = s[].op(OPS_SCALE, [wide], none, hundredth)
    made.append(allowed)
    var floor = _of_value(s, [1], Float32(1.0e-6), made)
    var bound = _session(s, OPS_ADD, [allowed, floor], none, made)
    var off = _session(s, OPS_COMPARE, [gap, bound], [1], made)
    _refused_where(s, h, off, name, String("the answers of the estimators it is made of, put together, are not its own answer: a setting of ")
                   + "the class says how, which its derivative does not know", made)


def _refused_where[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, marks: Int, name: String, words: String, mut made: List[Int]
) raises:
    """A backward through tensor `h` is refused, in `words` about the call of `name`, where a value of the line `marks`, all of them 0 or
    1, is 1. One reduction, whose one value only such a backward reads (`FnRefusal.flag`)."""
    var whole: List[Int] = [1, 0]
    var flag = _session(s, OPS_MAX, [marks], whole, made)
    var refusal = FnRefusal(s[].tensors[s[]._slot(h)], name)
    refusal.flag.append(s[].tensors[s[]._slot(flag)])
    refusal.text = words.copy()
    s[].fnn.refusals.append(refusal^)


def _unserved[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, moving: Int, name: String, words: String, mut made: List[Int]
) raises -> Int:
    """Answer `h` of a call of `name` that no gradient reaches, though it moves with tensor `moving`, which requires one: its own values
    (less 0 times the other's sum, so that it requires one too), whose backward is refused in `words`. A constant in its place would be
    a gradient of 0 without a word."""
    var none = List[Int]()
    var every: List[Int] = [0]
    var total = _session(s, OPS_SUM_N, [moving], every, made)
    var nothing: List[Float32] = [Float32(0)]
    var still = s[].op(OPS_SCALE, [total], none, nothing)
    made.append(still)
    var ints: List[Int] = [0]
    for _ in range(s[].shapes[s[]._slot(h)].ndim):  # small-loop(the answer's axes)
        ints.append(1)
    var zero = _session(s, OPS_RESHAPE_N, [still], ints, made)
    var own = _session(s, OPS_SUB, [h, zero], none, made)
    var certain = _of_value(s, [1], Float32(1), made)
    _refused_where(s, own, certain, name, words, made)
    return own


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
    """One function node; its tensor is put among `made`. A node that fails says which it is: the member's class and method."""
    var none = List[Float32]()
    var h = 0
    try:
        h = s[].op(OPS_FUNCTION, hs, fn_node_words(name, String(text)), none)
    except e:
        raise Error("its member's node '" + name + "' failed: " + String(e))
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
    that shows no state. The attribute answers a COPY of each member, so the tensors of one estimator and graph are made once
    and read again by every later call (`FnNodes.member_tensors`; module note CARE): no copy a call."""
    var found = List[Int]()
    classes.clear()
    var key = String(state) + ":" + path
    if key in s[].fnn.member_tensors:
        var known = s[].fnn.member_tensors[key].copy()
        var alive = len(known) > 0
        for k in range(len(known)):  # small-loop(the members)
            alive = alive and _alive(s, known[k])
        if alive:
            classes = s[].fnn.member_classes[key].copy()
            return known^
        # (the graph that held them is gone, or the call that made them failed: every entry is of that graph)
        members_forget(s, False)  # (but the lists of the blocks' states: autograd/member_compose_blocks.mojo)
    found = _members_asked(s, path, state, classes, made)
    if len(found) > 0:
        s[].fnn.member_tensors[key] = found.copy()
        s[].fnn.member_classes[key] = classes.copy()
    return found^


def _alive[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int
) -> Bool:
    """Tensor `h` is a live tensor of the session that a function node of the live graph answered."""
    try:
        var slot = s[]._slot(h)
        return s[].fnn.record_of(slot, s[].generation[slot]) >= 0
    except:
        return False


def _members_asked[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, mut classes: List[String], mut made: List[Int]
) raises -> List[Int]:
    """`_members`, asked of the attribute: one node, which answers the members' states."""
    var found = List[Int]()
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


def _elsewhere(owner: String) -> String:
    """Why the state of `owner` is not taken apart (`_state_of` answers 0): the members' answers are differentiated in X, and what the
    fits read is not."""
    return ("the state of " + owner + " was fitted on a tensor that requires a gradient, or in another graph: the gradient passes through "
            + "its members' answers, in X, and not through their fits, so fit it in this graph on detached tensors")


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
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, state: Int, x: Int, mut made: List[Int],
    mut why: String
) raises -> Int:
    """`owner`.`method` of x as the nodes it is made of; a node of its own for a class that is made of none; 0 where this module
    does not state it, with `why` in words that name the class (audit w1106a). It calls itself for a member that is made of
    members: as deep as the caller nested them."""
    var path = owner + "."
    var columns = _line_of(s, owner)
    if len(columns) == 0:
        return _node(s, path + method, [state, x], _STATE_AND_X, made)
    if method not in rule_cut(columns[3], ord(",")):
        why = "'" + path + method + "' is not made of its members' answers"
        return 0
    var kept = _state_of(s, state)
    if kept == 0:
        why = _elsewhere(owner)
        return 0
    var form = columns[2].copy()
    if net_composed_form(form):  # lane w1106i: a member that is one network
        var further = List[Int]()
        return net_run(s, owner, method, columns, state, kept, NetInputs(x), made, further, why)
    var one_as_it_is = False
    var chances = False
    var labelled = False
    var adds = rule_cut(columns[4], ord(","))
    for k in range(len(adds)):  # small-loop(what the class adds to its form: none, one or two)
        if adds[k].startswith("without "):
            var setting = String(adds[k][byte=8:])
            if not _is_none(kept, setting):
                why = "'" + owner + "' has " + setting
                return 0
        elif adds[k] == "soft":
            if verify_c_param_value(kept, String("voting")).text != "soft":
                why = "'" + owner + "' votes by label (voting='hard'), which has no derivative"
                return 0
        elif adds[k] == "every column":
            var share = verify_c_param_value(kept, String("max_features"))
            if _is_true(kept, String("bootstrap_features")) or share.kind == SCHEMA_VALUE_TEXT or share.number != 1.0:
                why = "each member of '" + owner + "' reads columns of its own (max_features, bootstrap_features)"
                return 0
        elif adds[k] == "one as it is":
            one_as_it_is = True
        elif adds[k] == "chances":
            chances = True
        elif adds[k] == "labels":  # lane w1268
            labelled = True
    var classes = List[String]()
    if form == "selected":  # lane w1268
        return _selected(s, owner, path + columns[1], state, kept, x, made, why)
    if form == "chosen":
        var places = _node(s, path + "get_support_indices", [state], _STATE_ONLY, made)
        var at: List[Int] = [1]
        var taken = _session(s, OPS_TAKE, [x, places], at, made)
        if method == "transform":
            return taken
        var inner = _members(s, path + columns[1], state, classes, made)
        if len(inner) != 1:
            why = "'" + path + columns[1] + "' shows no fitted estimator"
            return 0
        return _member_run(s, classes[0], method, inner[0], taken, made, why)
    var members = _members(s, path + columns[1], state, classes, made)
    var count = len(members)
    if count == 0 or (form == "inner" and count != 1):
        why = "'" + path + columns[1] + "' shows no fitted estimator"
        return 0
    if form == "inner":
        return _member_run(s, classes[0], method, members[0], x, made, why)
    if form == "steps":
        var now = x
        for k in range(count - 1):  # driver-loop: over the pipeline's steps
            now = _member_run(s, classes[k], String("transform"), members[k], now, made, why)
            if now == 0:
                return 0
        return _member_run(s, classes[count - 1], method, members[count - 1], now, made, why)
    if form == "turned":
        var answer = _member_run(s, classes[0], method, members[0], x, made, why)
        if answer == 0:
            return 0
        if _is_none(kept, String("transformer")):
            if _is_none(kept, String("func")) and _is_none(kept, String("inverse_func")):
                return answer
            why = "'" + owner + "' turns its target by func and inverse_func, which are not estimators"
            return 0
        var by = List[String]()
        var turn = _members(s, path + "transformer_", state, by, made)
        if len(turn) != 1:
            why = "'" + path + "transformer_' shows no fitted estimator"
            return 0
        var wide = _column(s, answer, made)
        var back = _member_run(s, by[0], String("inverse_transform"), turn[0], wide, made, why)
        if back == 0 or s[].shapes[s[]._slot(answer)].ndim != 1:
            return back
        var line: List[Int] = [0, s[].shapes[s[]._slot(answer)].d[0]]
        return _session(s, OPS_RESHAPE_N, [back], line, made)
    var last: List[Int] = [1]
    if form == "shares":  # audit w1268a: of two classes a node of its own; of more each class's chance over their sum
        if count < 2:
            return _node(s, path + method, [state, x], _STATE_AND_X, made)
        var chance_of = List[Int]()
        for k in range(count):  # driver-loop: over the classes' models, whose answers are independent device calls
            var table = _member_run(s, classes[k], method, members[k], x, made, why)
            if table == 0:
                return 0
            chance_of.append(_second_class(s, table, made))
        var side = _session(s, OPS_CONCAT, chance_of, last, made)
        var whole = _session(s, OPS_SUM_N, [side], [1, 1], made)
        return _session(s, OPS_DIV, [side, whole], List[Int](), made)
    if form == "calibrated":  # lane w1268
        return _calibrated(s, owner, path, state, kept, classes, members, x, made, why)
    if form == "chain":
        # lane w1268: member k is of output order_[k], and the answers stand in the outputs' own order; a classifier chain's
        # members are handed what chain_method says of those before them: their labels, constant between two answers, or values
        var order = member_whole_values(kept, String("order_"))
        if len(order.numbers) != count:
            why = "'" + path + "order_' does not say the output of each member (or there are more than " + String(MARK_MOST) + ")"
            return 0
        var handed = method.copy()
        var said = 0
        if labelled:
            handed = member_text_values(kept, String("chain_method_")).text  # (of a list, the one the fit chose)
            if handed.byte_length() == 0:
                why = "'" + path + "chain_method_' does not say what its members are handed"
                return 0
            if handed == "predict":
                var told = _node(s, path + "predict", [state, x], _STATE_AND_X, made)
                said = _session(s, OPS_DETACH, [told], List[Int](), made)
        var rows = x
        var answers = List[Int](length=count, fill=0)
        for k in range(count):  # driver-loop: over the chain's members, each of which reads the answers before it
            var output = Int(order.numbers[k])
            if output < 0 or output >= count or answers[output] != 0:
                why = "'" + path + "order_' is no order of its outputs"
                return 0
            var one = _member_run(s, classes[k], method, members[k], rows, made, why)
            if one == 0:
                return 0
            var column = _second_class(s, one, made) if labelled else _column(s, one, made)
            answers[output] = column
            if k + 1 == count:
                break
            if said != 0:
                column = _piece(s, said, 1, output, 1, made)
            elif handed != method:
                one = _member_run(s, classes[k], handed, members[k], rows, made, why)
                if one == 0:
                    return 0
                column = _second_class(s, one, made)
            rows = _session(s, OPS_CONCAT, [rows, column], last, made)
        return _session(s, OPS_CONCAT, answers, last, made) if count > 1 else answers[0]
    var parts = List[Int]()
    var asked = method.copy()
    var half = Float32(0)  # (`voted`: the confidence above which a member votes for its second class)
    for k in range(count):  # driver-loop: over the members, whose answers are independent device calls
        var one = 0
        if form == "voted" and k == 0:
            # a member's confidence is its decision_function, or where its class has none its second class's probability
            try:
                one = _member_run(s, classes[k], asked, members[k], x, made, why)
            except:
                one = 0
            if one == 0:
                asked = String("predict_proba")
                half = Float32(0.5)
        if one == 0:
            one = _member_run(s, classes[k], asked, members[k], x, made, why)
        if one == 0:
            return 0
        parts.append(one)
    if form == "voted":
        return _voted(s, parts, half, made)
    if form == "mean":
        var none = List[Int]()
        var total = parts[0]
        for k in range(1, count):  # driver-loop: over the members' answers, added in their order
            if not _same_extents(s, parts[k], total):
                why = "the members of '" + owner + "' answer other extents than one another (classes of their own)"
                return 0
            total = _session(s, OPS_ADD, [total, parts[k]], none, made)
        var share: List[Float32] = [Float32(1.0 / Float64(count))]
        var h = s[].op(OPS_SCALE, [total], none, share)
        made.append(h)
        return h
    if one_as_it_is and count == 1:
        return parts[0]
    for k in range(count):  # driver-loop: over the members' answers
        if chances:
            var shape = s[].shapes[s[]._slot(parts[k])]
            if shape.ndim != 2:
                why = "a member of '" + owner + "' answers no table of probabilities"
                return 0
            if shape.d[1] == 2:  # (of two classes the second one's probability alone is a column)
                var second: List[Int] = [1, 1, 0, 1, 1]
                parts[k] = _session(s, OPS_NARROW, [parts[k]], second, made)
        parts[k] = _column(s, parts[k], made)
    if form == "stacked":
        if chances:
            var how = verify_c_param_value(kept, String("stack_method"))
            if how.text != "auto" and how.text != "predict_proba":
                why = "'" + owner + "' stacks by stack_method='" + how.text + "'; its members' predict_proba is what is stated"
                return 0
        if _is_true(kept, String("passthrough")):
            parts.append(x)
    var side = parts[0] if len(parts) == 1 else _session(s, OPS_CONCAT, parts, last, made)
    if form == "columns":
        return side
    var by = List[String]()
    var final = _members(s, path + "final_estimator_", state, by, made)
    if len(final) != 1:
        why = "'" + path + "final_estimator_' shows no fitted estimator"
        return 0
    return _member_run(s, by[0], method, final[0], side, made, why)


def _second_class[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, mut made: List[Int]
) raises -> Int:
    """A classifier's answer about its second class as a column (lane w1268): of a table of two classes the second column, else the
    answer itself."""
    var shape = s[].shapes[s[]._slot(h)]
    return _piece(s, h, 1, 1, 1, made) if shape.ndim == 2 and shape.d[1] == 2 else _column(s, h, made)


def _selected[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, path: String, state: Int, kept: Int, x: Int, mut made: List[Int],
    mut why: String
) raises -> Int:
    """ColumnTransformer.transform (lane w1268): each entry's columns of x through its transformer, side by side in the entries' order;
    'passthrough' the columns themselves, 'drop' none, and last the columns no entry names, by `remainder`: as they are, or through its
    fitted estimator."""
    var shape = s[].shapes[s[]._slot(x)]
    if shape.ndim != 2:
        why = "'" + owner + "' was given an X that is no matrix"
        return 0
    # [what the entry is, how many columns, the columns] of each entry and, last, of the remainder: the class's family says
    var told = fn_rule_entries(owner, kept, shape.d[1])
    var classes = List[String]()
    var members = List[Int]()
    var parts = List[Int]()
    var axis: List[Int] = [1]
    var at = 0
    var u = 0  # (the fitted entries met: `path` shows theirs, and not the remainder's)
    while at + 2 <= len(told):  # driver-loop: over the entries, whose answers are independent device calls
        var kind = Int(told[at])
        var count = Int(told[at + 1])
        var columns = List[Int32](capacity=count)
        for j in range(count):  # small-loop(the entry's columns)
            columns.append(Int32(Int(told[at + 2 + j])))
        at += 2 + count
        var rest = at >= len(told)
        if kind == RULE_ENTRY_FITTED and not rest:
            u += 1
        if kind == RULE_ENTRY_DROP or count == 0:
            continue
        var chosen = _rows_tensor(s, columns, made)
        var part = _session(s, OPS_TAKE, [x, chosen], axis, made)
        if kind == RULE_ENTRY_FITTED:
            var place = 0 if rest else u - 1
            if rest or len(members) == 0:
                var shown = path.copy()
                if rest:
                    shown = owner + "._remainder"
                members = _members(s, shown, state, classes, made)
            if place >= len(members):
                why = "'" + owner + "' does not show every fitted transformer"
                return 0
            part = _member_run(s, classes[place], String("transform"), members[place], part, made, why)
            if part == 0:
                return 0
        parts.append(_column(s, part, made))
    if len(parts) == 0:
        why = "no column of X reaches the answer of '" + owner + "'"
        return 0
    return _session(s, OPS_CONCAT, parts, axis, made) if len(parts) > 1 else parts[0]


def _calibrated[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, path: String, state: Int, kept: Int, classes: List[String],
    members: List[Int], x: Int, mut made: List[Int], mut why: String
) raises -> Int:
    """CalibratedClassifierCV.predict_proba (lane w1268): of each fitted (classifier, calibrators) pair the classifier's scores, its
    decision_function or where its class has none its predict_proba, each through its calibrator, and the mean over the pairs. A
    sigmoid is 1 / (1 + exp(a f + b)), an isotonic one the line pieces between its knots, constant outside them; of two classes the
    second one's calibrated score p beside 1 - p, of more every class's over their sum. The calibrators are `calibrators_`: the
    pairs, then a pair's classes, its calibrators' number and of each its kind, a, b, knots, their places and heights."""
    var words = member_real_words(kept, String("calibrators_"))
    var count = len(members)
    if len(words) < 1 or Int(words[0]) != count:
        why = "'" + path + "calibrators_' does not hold the calibrators of each of its classifiers"
        return 0
    var none = List[Int]()
    var last: List[Int] = [1]
    var one = _of_value(s, [1, 1], Float32(1), made)
    var table = 0  # (the words as a tensor of one line, for the knots)
    var asked = String("decision_function")
    var total = 0
    var at = 1
    for u in range(count):  # driver-loop: over the pairs, whose answers are independent device calls
        var held = Int(words[at])
        at += 1 + held
        var several = Int(words[at])
        at += 1
        if several < 1 or (held > 0 and held != max(several, 2)):
            why = "a fold of '" + owner + "' lacked a class"
            return 0
        var scores = 0
        if u == 0:
            try:
                scores = _member_run(s, classes[u], asked, members[u], x, made, why)
            except:
                scores = 0
            if scores == 0:
                asked = String("predict_proba")
                why = String("")
        if scores == 0:
            scores = _member_run(s, classes[u], asked, members[u], x, made, why)
        if scores == 0:
            return 0
        scores = _second_class(s, scores, made) if several == 1 else scores
        var n = s[].shapes[s[]._slot(scores)].d[0]
        var parts = List[Int]()
        for j in range(several):  # driver-loop: over the class columns (one calibrator each)
            var score = scores if several == 1 else _piece(s, scores, 1, j, 1, made)
            var bends = words[at] != 0.0
            var a = words[at + 1]
            var b = words[at + 2]
            var m = Int(words[at + 3])
            at += 4
            if not bends or m == 1:
                var by: List[Float32] = [Float32(0) if bends else Float32(-a)]
                var turned = s[].op(OPS_SCALE, [score], none, by)
                made.append(turned)
                var middle = _of_value(s, [1, 1], Float32(words[at + 1]) if bends else Float32(-b), made)
                var line = _session(s, OPS_ADD, [turned, middle], none, made)
                parts.append(line if bends else _session(s, OPS_SIGMOID, [line], none, made))
            else:
                if table == 0:
                    var shown = _node(s, path + "calibrators_", [state], _STATE_ONLY, made)
                    table = _session(s, OPS_RESHAPE_N, [shown], [0, len(words)], made)
                var points = _session(s, OPS_RESHAPE_N, [score], [0, n], made)
                var knots = _piece(s, table, 0, at, m, made)
                var heights = _piece(s, table, 0, at + m, m, made)
                var bent = _node(s, String("interpolate.interp"), [points, knots, heights], _INTERP, made)
                # (its line pieces have one slope before a knot and another after it: audit w1268a)
                var across = _session(s, OPS_RESHAPE_N, [knots], [0, 1, m], made)
                var at_knot = _session(s, OPS_COMPARE, [score, across], [0], made)
                var marks = _session(s, OPS_RESHAPE_N, [at_knot], [0, n * m], made)
                _refused_where(s, bent, marks, path + "predict_proba", String("a score lies on a knot of an isotonic calibrator, where its ")
                               + "slope changes", made)
                parts.append(_column(s, bent, made))
            at += 2 * m
        var chances = 0
        if several == 1:
            var other = _session(s, OPS_SUB, [one, parts[0]], none, made)
            chances = _session(s, OPS_CONCAT, [other, parts[0]], last, made)
        else:
            var side = _session(s, OPS_CONCAT, parts, last, made)
            var whole = _session(s, OPS_SUM_N, [side], [1, 1], made)
            # (a row whose every calibrated score is 0: the class answers equal chances, which `_checked` then tells from these 0)
            var zero = _of_value(s, [1, 1], Float32(0), made)
            var empty = _session(s, OPS_COMPARE, [whole, zero], [0], made)
            whole = _session(s, OPS_ADD, [whole, empty], none, made)
            chances = _session(s, OPS_DIV, [side, whole], none, made)
        if total != 0 and not _same_extents(s, chances, total):
            why = "a fold of '" + owner + "' lacked a class"
            return 0
        total = chances if total == 0 else _session(s, OPS_ADD, [total, chances], none, made)
    var share: List[Float32] = [Float32(1.0 / Float64(count))]
    var h = s[].op(OPS_SCALE, [total], none, share)
    made.append(h)
    return h


def _intervals[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, hs: List[Int], words: List[Int], first: Int,
    mut outs: List[Int]
) raises -> Int:
    """`member_composed` of a conformal regressor's predict and predict_interval in X (lane w1268): the prediction of the model it holds,
    and the two ends, each a model's prediction moved by a residual of the rows it was conformalized on, which X does not move."""
    var pi = -1
    for k in range(len(hs)):  # small-loop(the call's tensors)
        if _asks(s, hs[k]):
            pi = s[].fnn.find(words)
            break
    if pi < 0 or len(outs) < 1:
        return first
    var state = 0
    var x = 0
    var why = String("")
    var by = String("mean")  # (aggregate_predictions: "" for None)
    var infinite = False
    # (everything read of the plan here: the operations below may add plans, and move the list that holds this one)
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        ref key = s[].fnn.plans[pi].array_keys[k]
        if key == "@state":
            state = _array_at(s, hs, pi, k)
        elif key == "X":
            x = _array_at(s, hs, pi, k)
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        ref value = s[].fnn.plans[pi].values[k]
        if s[].fnn.plans[pi].keys[k] == "aggregate_predictions":
            by = value.text.copy() if value.kind == SCHEMA_VALUE_TEXT else String("")
        elif s[].fnn.plans[pi].keys[k] == "allow_infinite_bounds":
            infinite = value.number != 0.0
    var made = List[Int]()
    var point = 0
    var ends = 0
    if state == 0 or x == 0:
        why = String("its state or its X is no tensor of the session")
    else:
        try:
            point = _interval_parts(s, owner, method == "predict_interval", state, x, by, infinite, ends, made, why)
        except e:
            point = 0  # (a member whose node failed: the class's own answer stands, and its backward says which and why)
            ends = 0
            why = String(e)
    if point != 0:
        point = _laid_as(s, point, outs[0], made)
        if not _same_extents(s, point, outs[0]):
            point = 0
            why = String("its members' answer has other extents than its own")
    if point == 0 and ends == 0:
        s[]._drop_temps(made)
        for k in range(len(outs)):  # small-loop(the call's tensors)
            _explain(s, outs[k], why)
        return first
    var stands = first
    if point == 0:
        _explain(s, outs[0], why)
    else:
        var own = _own_value(s, outs[0], point, made, owner + "." + method)
        if outs[0] == first:
            stands = own
        outs[0] = own
    if len(outs) > 1:
        if ends == 0 or s[].shapes[s[]._slot(outs[1])].ndim != 3:
            _explain(s, outs[1], why)
            return stands
        # own - (still - ends) where the end is finite: its own bits, and the gradient of the models' predictions
        var none = List[Int]()
        var own = _session(s, OPS_DETACH, [outs[1]], none, made)
        var still = _session(s, OPS_DETACH, [ends], none, made)
        var nothing = _session(s, OPS_SUB, [still, ends], none, made)
        var itself = _session(s, OPS_SUB, [own, own], none, made)
        var there = _session(s, OPS_COMPARE, [itself, itself], [0], made)  # 0 for an infinite end
        var moved = _session(s, OPS_MUL, [nothing, there], none, made)
        var laid = _session(s, OPS_SUB, [own, moved], none, made)
        if outs[1] == first:
            stands = laid
        outs[1] = laid
    return stands


def _interval_parts[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, both: Bool, state: Int, x: Int, by: String, infinite: Bool,
    mut ends: Int, mut made: List[Int], mut why: String
) raises -> Int:
    """The point prediction of a conformal regressor as (n, 1), 0 with `why` where this module does not state it; and in `ends`, asked
    of `both`, what its interval's two ends move with, (n, 2, 1), or by CrossConformalRegressor's method 'plus' the intervals themselves."""
    var path = owner + "."
    var columns = _line_of(s, owner)
    var kept = _state_of(s, state)
    if kept == 0:
        why = _elsewhere(owner)
        return 0
    var crossed = columns[4] == "crossed"
    var classes = List[String]()
    var members = _members(s, path + columns[1], state, classes, made)
    if len(members) < 1 or (columns[4] == "ends" and len(members) != 3):
        why = "'" + path + columns[1] + "' does not show its fitted models"
        return 0
    var parts = List[Int]()
    for k in range(len(members)):  # driver-loop: over the models, whose answers are independent device calls
        var one = _member_run(s, classes[k], String("predict"), members[k], x, made, why)
        if one == 0:
            return 0
        parts.append(_column(s, one, made))
    var none = List[Int]()
    var whole = 0  # (crossed: the model of every row)
    var way = String("")
    if crossed:
        way = verify_c_param_value(kept, String("method")).text
        if by == "" or (both and way == "base"):
            var others = List[String]()
            var model = _members(s, path + "estimator_", state, others, made)
            if len(model) != 1:
                why = "'" + path + "estimator_' shows no fitted estimator"
                return 0
            whole = _member_run(s, others[0], String("predict"), model[0], x, made, why)
            if whole == 0:
                return 0
            whole = _column(s, whole, made)
    if both:
        var low = parts[0]
        var high = parts[1] if columns[4] == "ends" else parts[0]
        if way == "base":
            low = whole
            high = whole
        elif way == "minmax":
            for k in range(1, len(parts)):  # driver-loop: over the fold models
                low = _session(s, OPS_MINIMUM, [low, parts[k]], none, made)
                high = _session(s, OPS_MAXIMUM, [high, parts[k]], none, made)
        if way == "plus":
            ends = _crossed_ends(s, path, state, kept, parts, infinite, made)
        elif owner == "SplitConformalRegressor" and verify_c_param_value(kept, String("conformity_score")).text == "residual_normalized":
            ends = _scaled_ends(s, path, state, kept, parts[0], x, infinite, made, why)
            if ends == 0:
                return 0
        else:
            var side = _session(s, OPS_CONCAT, [low, high], [1], made)
            ends = _session(s, OPS_RESHAPE_N, [side], [0, s[].shapes[s[]._slot(low)].d[0], 2, 1], made)
    if not crossed:
        return parts[2] if columns[4] == "ends" else parts[0]
    if by == "":
        return whole
    if by == "median":
        return _middle_of(s, parts, path + "predict", made)
    var total = parts[0]
    for k in range(1, len(parts)):  # driver-loop: over the fold models' answers, added in their order
        total = _session(s, OPS_ADD, [total, parts[k]], none, made)
    var share: List[Float32] = [Float32(1.0 / Float64(len(parts)))]
    var h = s[].op(OPS_SCALE, [total], none, share)
    made.append(h)
    return h


def _middle_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], parts: List[Int], name: String, mut made: List[Int]
) raises -> Int:
    """The median of the columns `parts`, row by row, as (n, 1) (audit w1268a): the middle one of an odd number in their order, half the
    sum of the two middle ones of an even number. It moves with the column it is read from; where another column has the same value
    the two may have different slopes, and a backward is refused in words."""
    var k = len(parts)
    if k == 1:
        return parts[0]
    var across: List[Int] = [1]
    var side = _session(s, OPS_CONCAT, parts, across, made)  # (n, k)
    var n = s[].shapes[s[]._slot(side)].d[0]
    var places = _session(s, OPS_TOPK_INDICES, [side], [k, 1, 0], made)
    var ordered = _session(s, OPS_GATHER_AXIS, [side, places], across, made)
    var none = List[Int]()
    var middle = _piece(s, ordered, 1, k // 2, 1, made)
    if k % 2 == 0:
        var below = _piece(s, ordered, 1, k // 2 - 1, 1, made)
        var both = _session(s, OPS_ADD, [below, middle], none, made)
        var half: List[Float32] = [Float32(0.5)]
        middle = s[].op(OPS_SCALE, [both], none, half)
        made.append(middle)
    if k == 2:
        return middle  # (their half sum, whichever is the less)
    # the least and the greatest value the median reads against the neighbour outside (two middle ones may change places)
    var low = (k - 1) // 2 - 1
    var high = k // 2
    var one = _piece(s, ordered, 1, low, 1, made)
    var two = _piece(s, ordered, 1, high + 1, 1, made)
    var outside = _session(s, OPS_CONCAT, [one, two], across, made)
    var three = _piece(s, ordered, 1, low + 1, 1, made)
    var four = _piece(s, ordered, 1, high, 1, made)
    var inside = _session(s, OPS_CONCAT, [three, four], across, made)
    var ties = _session(s, OPS_COMPARE, [outside, inside], [0], made)
    var marks = _session(s, OPS_RESHAPE_N, [ties], [0, 2 * n], made)
    _refused_where(s, middle, marks, name, String("two of the models the median is read from have one prediction there"), made)
    return middle


def _crossed_ends[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, kept: Int, parts: List[Int], infinite: Bool,
    mut made: List[Int]
) raises -> Int:
    """The CV+ intervals of the fold models' predictions: the library's own function of them, of the residuals (as targets of a
    prediction 0) and of each row's fold, whose rule knows which model an end is (conformal/rules_intervals.mojo)."""
    var scores = _node(s, path + "conformity_scores_", [state], _STATE_ONLY, made)
    var folds = _node(s, path + "folds_", [state], _STATE_ONLY, made)
    var m = s[].shapes[s[]._slot(scores)].count()
    var targets = _session(s, OPS_RESHAPE_N, [scores], [0, m], made)
    var zeros = _of_value(s, [m], Float32(0), made)
    var tall = List[Int]()
    for k in range(len(parts)):  # driver-loop: over the fold models
        tall.append(_session(s, OPS_RESHAPE_N, [parts[k]], [0, 1, s[].shapes[s[]._slot(parts[k])].d[0]], made))
    var models = _session(s, OPS_CONCAT, tall, [0], made) if len(tall) > 1 else tall[0]
    var level = verify_c_param_value(kept, String("confidence_level"))
    var text = String("{\"y_true\": {\"@input\": 0}, \"y_pred_oof\": {\"@input\": 1}, \"folds\": {\"@input\": 2}, \"y_pred_folds\": {\"@input\": 3}")
    var fine = True
    text += ", \"confidence_level\": " + _value_text(level, fine)
    text += String(", \"allow_infinite_bounds\": ") + ("true" if infinite else "false") + "}"
    var no_fs = List[Float32]()
    var h = s[].op(OPS_FUNCTION, [targets, zeros, folds, models], fn_node_words(String("conformal.cross_conformal_interval"), text), no_fs)
    made.append(h)
    return h


def _scaled_ends[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, kept: Int, point: Int, x: Int, infinite: Bool,
    mut made: List[Int], mut why: String
) raises -> Int:
    """The intervals of a split conformal regressor whose rows have scales (conformity_score='residual_normalized', lane w1422): the
    library's own function of the prediction and of the scales, e to the power of what the model of the residuals says at X, and of the
    kept scores (as targets of a prediction 0 at the scale 1). 0 with `why` where that model is not shown or not served."""
    var classes = List[String]()
    var models = _members(s, path + "residual_estimator_", state, classes, made)
    if len(models) != 1:
        why = "'" + path + "residual_estimator_' shows no fitted estimator"
        return 0
    var logs = _member_run(s, classes[0], String("predict"), models[0], x, made, why)
    if logs == 0:
        return 0
    var none = List[Int]()
    var n = s[].shapes[s[]._slot(point)].d[0]
    var flat = _session(s, OPS_RESHAPE_N, [logs], [0, n], made)
    var scales = _session(s, OPS_EXP, [flat], none, made)
    var told = _session(s, OPS_RESHAPE_N, [point], [0, n], made)
    var scores = _node(s, path + "conformity_scores_", [state], _STATE_ONLY, made)
    var m = s[].shapes[s[]._slot(scores)].count()
    var targets = _session(s, OPS_RESHAPE_N, [scores], [0, m], made)
    var zeros = _of_value(s, [m], Float32(0), made)
    var ones = _of_value(s, [m], Float32(1), made)
    var level = verify_c_param_value(kept, String("confidence_level"))
    var text = String("{\"y_pred\": {\"@input\": 0}, \"y_conformalize\": {\"@input\": 1}, \"y_pred_conformalize\": {\"@input\": 2}, \"sigma\": {\"@input\": 3}")
    text += ", \"sigma_conformalize\": {\"@input\": 4}, \"conformity_score\": \"residual_normalized\""
    var fine = True
    text += ", \"confidence_level\": " + _value_text(level, fine)
    text += String(", \"allow_infinite_bounds\": ") + ("true" if infinite else "false") + "}"
    var no_fs = List[Float32]()
    var h = s[].op(OPS_FUNCTION, [told, targets, zeros, scales, ones], fn_node_words(String("conformal.split_conformal_interval"), text), no_fs)
    made.append(h)
    return h


def _voted[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], parts: List[Int], half: Float32, mut made: List[Int]
) raises -> Int:
    """OneVsOneClassifier's decision_function of its pairs' confidences c, pair (0, 1) first (lane w1250): class k has the sum S_k of
    c over the pairs it is second in less the sum over those it is first in, and answers votes_k + S_k / (3 (|S_k| + 1)); a vote is
    c above `half`, constant between two. Of two classes, the second one's alone. A few elementwise operations a pair."""
    var classes = 2
    while classes * (classes - 1) // 2 < len(parts):  # small-loop(the classes)
        classes += 1
    var none = List[Int]()
    var sums = List[Int](length=classes, fill=0)
    var votes = List[Int](length=classes, fill=0)
    var one = _of_value(s, [1, 1], Float32(1), made)
    var above = _of_value(s, [1, 1], half, made)
    var pair = 0
    for i in range(classes):  # driver-loop: over the pairs of classes (model structure)
        for j in range(i + 1, classes):  # driver-loop: over the pairs of classes
            var c = _column(s, parts[pair], made)
            pair += 1
            var shape = s[].shapes[s[]._slot(c)]
            if shape.d[1] == 2:
                var second: List[Int] = [1, 1, 0, 1, 1]
                c = _session(s, OPS_NARROW, [c], second, made)
            var vote = _session(s, OPS_COMPARE, [c, above], [1], made)
            var other = _session(s, OPS_SUB, [one, vote], none, made)
            sums[j] = c if sums[j] == 0 else _session(s, OPS_ADD, [sums[j], c], none, made)
            votes[j] = vote if votes[j] == 0 else _session(s, OPS_ADD, [votes[j], vote], none, made)
            if sums[i] == 0:
                var zero = _of_value(s, [1, 1], Float32(0), made)
                sums[i] = _session(s, OPS_SUB, [zero, c], none, made)
            else:
                sums[i] = _session(s, OPS_SUB, [sums[i], c], none, made)
            votes[i] = other if votes[i] == 0 else _session(s, OPS_ADD, [votes[i], other], none, made)
    var three = _of_value(s, [1, 1], Float32(3), made)
    var answers = List[Int]()
    for k in range(1 if classes == 2 else 0, classes):  # driver-loop: over the classes
        var size = _session(s, OPS_ABS, [sums[k]], none, made)
        var grown = _session(s, OPS_ADD, [size, one], none, made)
        var under = _session(s, OPS_MUL, [three, grown], none, made)
        var share = _session(s, OPS_DIV, [sums[k], under], none, made)
        answers.append(_session(s, OPS_ADD, [votes[k], share], none, made))
    var last: List[Int] = [1]
    return _session(s, OPS_CONCAT, answers, last, made) if len(answers) > 1 else answers[0]


# ================================================================================================ importances by shuffling (lane w1250)
def _importances[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], words: List[Int], first: Int, mut outs: List[Int]
) raises -> Int:
    """`member_composed` of inspection.permutation_importance over an estimator of the session (module note, shuffled): the call's
    own tables with the gradient of the predictions they are scores of."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the call's tensors)
        asked = asked or _asks(s, hs[k])
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0 or len(outs) < 3:
        return first
    var made = List[Int]()
    var why = String("")
    var tables = List[Int]()
    try:
        tables = _shuffled_scores(s, hs, pi, made, why)
    except e:
        tables.clear()
        why = String(e)
    if len(tables) == 0:
        s[]._drop_temps(made)
        for k in range(len(outs)):  # small-loop(the three tables)
            _explain(s, outs[k], why)
        return first
    var stands = first
    for k in range(3):  # small-loop(the mean, the deviation, the table)
        var ints: List[Int] = [0]
        var shape = s[].shapes[s[]._slot(outs[k])]
        for axis in range(shape.ndim):  # small-loop(one or two axes)
            ints.append(shape.d[axis])
        var laid = _session(s, OPS_RESHAPE_N, [tables[k]], ints, made)
        var own = _own_value(s, outs[k], laid, made, String(_SHUFFLED))
        if outs[k] == first:
            stands = own
        outs[k] = own
    return stands


def _shuffled_scores[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, mut made: List[Int], mut why: String
) raises -> List[Int]:
    """The mean and the deviation of each column's importances and the importances themselves, (columns, repeats): the score of every
    row less the score of X with the column's rows shuffled, the shuffles the function's own (randstreams/stream.mojo
    `rs_permutation_chain`, ensemble/meta_more_run.mojo MORE_STREAM_REPEAT)."""
    var nothing = List[Int]()
    if len(s[].fnn.plans[pi].member.lent) != 1:
        why = String("its estimator is none of the session's")
        return nothing^
    var state = hs[s[].fnn.plans[pi].member.lent[0].input]
    var kept = _state_of(s, state)
    if kept == 0:
        why = _elsewhere(String("its estimator"))
        return nothing^
    var owner = verify_c_state_class(kept)
    var x = 0
    var y = 0
    var w = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var h = _array_at(s, hs, pi, k)
        if h == 0:
            why = String("its arrays are no tensors of the session")
            return nothing^
        if s[].fnn.plans[pi].array_keys[k] == "X":
            x = h
        elif s[].fnn.plans[pi].array_keys[k] == "y":
            y = h
        elif s[].fnn.plans[pi].array_keys[k] == "sample_weight":
            w = h
    var repeats = 5
    var seed = UInt64(0)
    var score = String("r2")
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var key = s[].fnn.plans[pi].keys[k].copy()
        var value = s[].fnn.plans[pi].values[k].copy()
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if key == "n_repeats":
            repeats = Int(value.number)
        elif key == "random_state":
            seed = UInt64(Int(value.integer))
        elif key == "scoring":
            score = value.text.copy()
        elif key == "max_samples" and (value.kind == SCHEMA_VALUE_INT or value.number != 1.0):
            why = String("max_samples draws the rows it scores")
            return nothing^
    var metric = String("")
    var sign = _metric_of(score, metric, why)
    if metric.byte_length() == 0:
        return nothing^
    if x == 0 or y == 0 or s[].int_words[s[]._slot(y)]:
        why = String("its X or its y is no tensor of numbers")
        return nothing^
    var shape = s[].shapes[s[]._slot(x)]
    var m = shape.d[0]
    var d = shape.d[1] if shape.ndim == 2 else 0
    if d < 1 or d * repeats > _MOST_SHUFFLED:
        why = String("more than ") + String(_MOST_SHUFFLED) + " shuffled copies"
        return nothing^
    var baseline = _scored(s, owner, metric, state, x, y, w, made, why)
    if baseline == 0:
        return nothing^
    var none = List[Int]()
    var across: List[Int] = [1]
    var down: List[Int] = [0]
    var orders = List[Int]()  # each repeat's rows, one tensor for every column
    for r in range(repeats):  # driver-loop: over the repeats
        var rows = List[Int32](length=m, fill=Int32(0))
        var half = rs_permutation_half(UInt64(m))
        for j in range(m):  # native data loop (one repeat's order, once a recorded call)
            rows[j] = Int32(Int(rs_permutation_chain(seed, UInt64(_STREAM_REPEAT), UInt64(m), half, r, UInt64(j))))
        orders.append(_rows_tensor(s, rows, made))
    var cells = List[Int]()
    for c in range(d):  # driver-loop: over the columns
        var cut: List[Int] = [1, 0, 2, c, 1, 1]  # (axis, no piece, by start: the start, the length, the step)
        var column = _session(s, OPS_NARROW, [x], cut, made)
        for r in range(repeats):  # driver-loop: over the repeats, whose predictions are independent device calls
            var parts = List[Int]()
            if c > 0:
                var before: List[Int] = [1, 0, 2, 0, c, 1]
                parts.append(_session(s, OPS_NARROW, [x], before, made))
            parts.append(_session(s, OPS_TAKE, [column, orders[r]], down, made))
            if c + 1 < d:
                var after: List[Int] = [1, 0, 2, c + 1, d - c - 1, 1]
                parts.append(_session(s, OPS_NARROW, [x], after, made))
            var copy = _session(s, OPS_CONCAT, parts, across, made) if len(parts) > 1 else parts[0]
            var one = _scored(s, owner, metric, state, copy, y, w, made, why)
            if one == 0:
                return nothing^
            var drop = _session(s, OPS_SUB, [baseline, one], none, made)
            var signed = drop
            if sign < Float32(0):
                signed = _session(s, OPS_SUB, [one, baseline], none, made)
            cells.append(signed)
    var flat = _session(s, OPS_CONCAT, cells, down, made) if len(cells) > 1 else cells[0]
    var square: List[Int] = [0, d, repeats]
    var importances = _session(s, OPS_RESHAPE_N, [flat], square, made)
    var kept_axis: List[Int] = [1, 1]
    var mean = _session(s, OPS_MEAN_N, [importances], kept_axis, made)
    var apart = _session(s, OPS_SUB, [importances, mean], none, made)
    var squares = _session(s, OPS_MUL, [apart, apart], none, made)
    var spread = _session(s, OPS_MEAN_N, [squares], kept_axis, made)
    # (the root's slope is 0 where every repeat gives one number)
    var zero = _of_value(s, [1, 1], Float32(0), made)
    var unit = _of_value(s, [1, 1], Float32(1), made)
    var moves = _session(s, OPS_COMPARE, [spread, zero], [1], made)
    var held = _session(s, OPS_WHERE, [moves, spread, unit], none, made)
    var root = _session(s, OPS_SQRT, [held], none, made)
    var deviation = _session(s, OPS_MUL, [root, moves], none, made)
    var tables: List[Int] = [mean, deviation, importances]
    return tables^


# ================================================================================================ partial dependence (lane w1268)
def _partial[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], words: List[Int], first: Int, mut outs: List[Int]
) raises -> Int:
    """`member_composed` of inspection.partial_dependence over an estimator of the session (module note, partial): the call's own
    tables with the gradient of the responses they hold."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the call's tensors)
        asked = asked or _asks(s, hs[k])
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0:
        return first
    var made = List[Int]()
    var why = String("")
    var laid = List[Int](length=len(outs), fill=0)
    try:
        _partial_tables(s, hs, pi, outs, laid, made, why)
    except e:
        why = String(e)
        laid = List[Int](length=len(outs), fill=0)
    if why.byte_length() > 0:
        s[]._drop_temps(made)
        for k in range(len(outs)):  # small-loop(the grids and the tables)
            _explain(s, outs[k], why)
        return first
    var stands = first
    for k in range(len(outs)):  # small-loop(as above)
        if laid[k] == 0:
            continue
        var ints: List[Int] = [0]
        var shape = s[].shapes[s[]._slot(outs[k])]
        for axis in range(shape.ndim):  # small-loop(a table's axes)
            ints.append(shape.d[axis])
        var as_own = _session(s, OPS_RESHAPE_N, [laid[k]], ints, made)
        var own = _own_value(s, outs[k], as_own, made, String(_PARTIAL))
        if outs[k] == first:
            stands = own
        outs[k] = own
    return stands


comptime _GRID_OF_VALUES = 0
comptime _GRID_CATEGORIES = 1
comptime _GRID_GIVEN = 2


def _column_told(doc: JsonDoc, node: Int, names: List[String]) raises -> Int:
    """The column a feature names, by its number or by its name among `names`; -1 for neither."""
    if json_kind(doc, node) == JSON_NUMBER:
        return Int(json_number_value(doc.text[node].copy()))
    if json_kind(doc, node) != JSON_STRING:
        return -1
    var name = json_string(doc, node)
    for k in range(len(names)):  # small-loop(the columns' names)
        if names[k] == name:
            return k
    return -1


def _features_told(arguments: String, d: Int, mut features: List[Int], mut forms: List[Int]) raises -> Bool:
    """The columns a call of partial_dependence asks about, and what each one's grid is made of (_GRID_*), out of its arguments as the
    function reads them (model_selection/inspection_features.mojo): a feature by its number or its name; categorical_features a mask of d,
    or numbers and names; a key of custom_values as the feature was named. False: they are not told, or one is asked twice. Once a
    recorded call."""
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](arguments.as_bytes()))
    var names = List[String]()
    var listed_names = json_member(doc, root, "feature_names")
    if listed_names >= 0 and json_kind(doc, listed_names) == JSON_ARRAY:
        for k in range(json_count(doc, listed_names)):  # small-loop(the columns' names)
            names.append(json_string(doc, json_item(doc, listed_names, k)))
    var asked = json_member(doc, root, "features")
    if asked < 0:
        return False
    var listed = json_kind(doc, asked) == JSON_ARRAY
    var labels = List[String]()
    for k in range(json_count(doc, asked) if listed else 1):  # small-loop(the features: one or two)
        var node = json_item(doc, asked, k) if listed else asked
        var at = _column_told(doc, node, names)
        if at < 0 or at >= d or at in features:
            return False
        features.append(at)
        labels.append(json_string(doc, node) if json_kind(doc, node) == JSON_STRING else String(at))
    forms = List[Int](length=len(features), fill=_GRID_OF_VALUES)
    var marked = json_member(doc, root, "categorical_features")
    if marked >= 0 and json_kind(doc, marked) == JSON_ARRAY:
        var count = json_count(doc, marked)
        var mask = count == d
        for k in range(count):  # small-loop(the categorical values)
            var node = json_item(doc, marked, k)
            if json_kind(doc, node) == JSON_STRING:
                mask = False
            elif json_kind(doc, node) == JSON_NUMBER:
                var number = json_number_value(doc.text[node].copy())
                mask = mask and (number == 0.0 or number == 1.0)
        for j in range(len(features)):  # small-loop(the features)
            for k in range(count):  # small-loop(the categorical values)
                var node = json_item(doc, marked, k)
                var named = False
                if mask:
                    var on = json_kind(doc, node) == JSON_TRUE
                    if json_kind(doc, node) == JSON_NUMBER:
                        on = json_number_value(doc.text[node].copy()) != 0.0
                    named = on and k == features[j]
                else:
                    named = _column_told(doc, node, names) == features[j]
                if named:
                    forms[j] = _GRID_CATEGORIES
    var given = json_member(doc, root, "custom_values")
    if given >= 0 and json_kind(doc, given) == JSON_OBJECT:
        for j in range(len(features)):  # small-loop(the features)
            if json_member(doc, given, labels[j]) >= 0:
                forms[j] = _GRID_GIVEN
    return len(features) > 0


def _output_name[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int
) raises -> String:
    """The name of the output of its call that tensor `h` is, "" for none."""
    var slot = s[]._slot(h)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    return s[].fnn.records[ri].out_names[s[].fnn.output_of(slot)].copy() if ri >= 0 else String("")


def _partial_tables[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, outs: List[Int], mut laid: List[Int], mut made: List[Int],
    mut why: String
) raises:
    """In `laid`, for each of the call's tables `outs`, the values its nodes give it, or `why`. With P grid points and n rows the
    estimator answers P n rows at once: X with the features' columns at point p, for every p. A grid is the feature's distinct values,
    where it has fewer than grid_resolution, each the X it came from; else the points between its two quantiles, evenly placed. The
    points custom_values gives and the values of a categorical feature are constants (audit w1268a)."""
    if len(s[].fnn.plans[pi].member.lent) != 1:
        why = String("its estimator is none of the session's")
        return
    var state = hs[s[].fnn.plans[pi].member.lent[0].input]
    var kept = _state_of(s, state)
    if kept == 0:
        why = _elsewhere(String("its estimator"))
        return
    var owner = verify_c_state_class(kept)
    var x = 0
    var w = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var h = _array_at(s, hs, pi, k)
        if s[].fnn.plans[pi].array_keys[k] == "X":
            x = h
        elif s[].fnn.plans[pi].array_keys[k] == "sample_weight":
            w = h
            if h == 0:
                why = String("its sample_weight is no tensor of the session")
                return
    if x == 0:
        why = String("its X is no tensor of the session")
        return
    var features = List[Int]()
    var resolution = 100
    var response = String("auto")
    var ends = String("[0.05, 0.95]")
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var key = s[].fnn.plans[pi].keys[k].copy()
        var value = s[].fnn.plans[pi].values[k].copy()
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if key == "grid_resolution":
            resolution = Int(value.number)
        elif key == "response_method":
            response = value.text.copy()
        elif key == "percentiles":
            var fine = True
            ends = _value_text(value, fine)
        elif key == "method" and value.text == "recursion":
            why = String("method='recursion' walks trees, whose answer is constant between their thresholds")
            return
    var shape = s[].shapes[s[]._slot(x)]
    var n = shape.d[0]
    var d = shape.d[1] if shape.ndim == 2 else 0
    var forms = List[Int]()  # by feature, what its grid is made of
    if not _features_told(s[].fnn.plans[pi].arguments, d, features, forms):
        why = String("its features are not told as different columns of X")
        return
    var place = List[Int](length=d, fill=-1)
    for j in range(len(features)):  # small-loop(the features: one or two)
        place[features[j]] = j
    var none = List[Int]()
    var across: List[Int] = [1]
    var down: List[Int] = [0]
    var grids = List[Int]()  # each feature's grid as (points, 1), moving with X
    var sizes = List[Int]()
    var points = 1
    for k in range(len(outs)):  # driver-loop: over the features' grids (one or two)
        if not _output_name(s, outs[k]).startswith("grid_values") or len(grids) >= len(features):
            continue
        var m = s[].shapes[s[]._slot(outs[k])].count()
        var column = _piece(s, x, 1, features[len(grids)], 1, made)  # (n, 1)
        var held = _session(s, OPS_DETACH, [outs[k]], none, made)
        var known = _session(s, OPS_RESHAPE_N, [held], [0, m, 1], made)
        var grid = 0
        if forms[len(grids)] != _GRID_OF_VALUES:
            grid = known  # (the caller's own points, and the names of categories, stand still)
        elif m < resolution:
            var line = _session(s, OPS_RESHAPE_N, [column], [0, 1, n], made)
            var told = _session(s, OPS_DETACH, [line], none, made)
            var from_row = _session(s, OPS_COMPARE, [known, told], [0], made)  # (m, n)
            var count = _session(s, OPS_SUM_N, [from_row], [1, 1], made)
            var total = _session(s, OPS_MATMUL, [from_row, column], none, made)
            grid = _session(s, OPS_DIV, [total, count], none, made)
            # (a value of two rows: the smallest move of one of them makes one more grid point)
            var single = _of_value(s, [1, 1], Float32(1), made)
            var shared = _session(s, OPS_COMPARE, [count, single], [1], made)
            var marks = _session(s, OPS_RESHAPE_N, [shared], [0, m], made)
            _refused_where(s, grid, marks, String(_PARTIAL), String("two rows of X have one value of a feature whose grid is its distinct ")
                           + "values, so the grid gains a point when one of them moves: name the feature in categorical_features, whose "
                           + "values stand still, or give its grid by custom_values", made)
        else:
            var line = _session(s, OPS_RESHAPE_N, [column], [0, n], made)
            var text = String("{\"a\": {\"@input\": 0}, \"prob\": ") + ends + "}"
            var no_fs = List[Float32]()
            var pair = s[].op(OPS_FUNCTION, [line], fn_node_words(String("stats.mstats.mquantiles"), text), no_fs)
            made.append(pair)
            var both = _session(s, OPS_RESHAPE_N, [pair], [0, 2, 1], made)
            var low = _piece(s, both, 0, 0, 1, made)
            var high = _piece(s, both, 0, 1, 1, made)
            var least = _piece(s, known, 0, 0, 1, made)
            var most = _piece(s, known, 0, m - 1, 1, made)
            var up = _session(s, OPS_SUB, [known, least], none, made)
            var wide = _session(s, OPS_SUB, [most, least], none, made)
            var share = _session(s, OPS_DIV, [up, wide], none, made)
            var apart = _session(s, OPS_SUB, [high, low], none, made)
            var over = _session(s, OPS_MUL, [apart, share], none, made)
            grid = _session(s, OPS_ADD, [low, over], none, made)
        laid[k] = grid
        grids.append(grid)
        sizes.append(m)
        points *= m
    if len(grids) != len(features) or len(grids) == 0 or points * n * d > _MOST_CELLS:
        why = String("its grids are not told, or it asks more than ") + String(_MOST_CELLS) + " numbers of the estimator at once"
        return
    # the rows of X, once a point; and the place on each feature's grid (the last feature's runs fastest)
    var rows = List[Int32](capacity=points * n)
    for _ in range(points):  # native data loop (the row numbers, once a recorded call)
        for i in range(n):  # native data loop (as above)
            rows.append(Int32(i))
    var every = _rows_tensor(s, rows, made)
    var columns = List[Int]()
    for c in range(d):  # driver-loop: over the columns
        if place[c] < 0:
            var given = _piece(s, x, 1, c, 1, made)
            columns.append(_session(s, OPS_TAKE, [given, every], down, made))
            continue
        var after = 1
        for j in range(place[c] + 1, len(sizes)):  # small-loop(the features after this one)
            after *= sizes[j]
        for p in range(points):  # native data loop (the grid's numbers, once a recorded call)
            var at = Int32((p // after) % sizes[place[c]])
            for i in range(n):  # native data loop (as above)
                rows[p * n + i] = at
        var spots = _rows_tensor(s, rows, made)
        columns.append(_session(s, OPS_TAKE, [grids[place[c]], spots], down, made))
    var table = _session(s, OPS_CONCAT, columns, across, made) if d > 1 else columns[0]
    var answer = 0
    var tries: List[String] = [String("predict_proba"), String("decision_function"), String("predict")]
    if response != "auto":
        tries = [response.copy()]
    for k in range(len(tries)):  # small-loop(what the estimator answers with, scikit-learn's order)
        try:
            answer = _member_run(s, owner, tries[k], state, table, made, why)
        except e:
            answer = 0
            why = String(e)
        if answer != 0:
            answer = _column(s, answer, made) if tries[k] == "predict" else _second_class(s, answer, made)
            break
    if answer == 0:
        return
    why = String("")
    var outputs = s[].shapes[s[]._slot(answer)].d[1]
    var cube = _session(s, OPS_RESHAPE_N, [answer], [0, points, n, outputs], made)
    var turned: List[Int] = [0, 2, 1, 0]
    for k in range(len(outs)):  # small-loop(the call's tables)
        var name = _output_name(s, outs[k])
        if name == "individual":
            laid[k] = _session(s, OPS_PERMUTE, [cube], turned, made)
        elif name == "average":
            var mean = 0
            if w == 0:
                mean = _session(s, OPS_MEAN_N, [cube], _across_kept(), made)
            else:
                var by = _session(s, OPS_RESHAPE_N, [w], [0, 1, n, 1], made)
                var weighted = _session(s, OPS_MUL, [cube, by], none, made)
                var above = _session(s, OPS_SUM_N, [weighted], _across_kept(), made)
                var under = _session(s, OPS_SUM_N, [by], _across_kept(), made)
                mean = _session(s, OPS_DIV, [above, under], none, made)
            laid[k] = _session(s, OPS_PERMUTE, [mean], turned, made)


def _across_kept() -> List[Int]:
    """A reduction's integers: over axis 1, kept with length 1."""
    return [1, 1]


# ================================================================================================ a fit of packed data (lane w1268)
def _packed_fit[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, hs: List[Int], words: List[Int], first: Int, mut outs: List[Int]
) raises -> Int:
    """`member_composed` of the functions that read what odr.make_data or odr.make_real_data packed (module note, packed): odr.run_odr's
    and odr.restart_odr's own answers, beta and delta with the gradient of odr.odr's; a weight's with that of what it was made of. An
    answer that has none is refused in words at a backward through it (`_unserved`)."""
    var pi = s[].fnn.find(words)
    if pi < 0:
        return first
    var data = 0
    var model = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        if s[].fnn.plans[pi].array_keys[k] == "data":
            data = _array_at(s, hs, pi, k)
        elif s[].fnn.plans[pi].array_keys[k] == "model":
            model = _array_at(s, hs, pi, k)
    if data == 0:
        return first
    var of_data = _record_at(s, data)
    if of_data < 0:
        return first
    # a tensor they were packed from that requires a gradient: with none, the answers are constants and may be
    var made = List[Int]()
    var moving = 0
    for i in range(len(s[].fnn.records[of_data].grad_input)):  # small-loop(the arrays the data were packed from)
        if not s[].fnn.records[of_data].grad_ids[i] and s[].tape.requires_grad(s[].fnn.records[of_data].grad_input[i]):
            moving = _input_again(s, of_data, i, made)
            break
    if moving == 0:
        return first
    if name != _PACKED and name != _PACKED_AGAIN:
        return _packed_weights(s, name, of_data, first, outs, made)
    var why = String("")
    var fitted = 0
    var tried = List[Int]()
    try:
        fitted = _unpacked_fit(s, hs, pi, data, of_data, _record_at(s, model) if model != 0 else -1, tried, why)
    except e:
        fitted = 0
        why = String(e)
    if fitted == 0:
        s[]._drop_temps(tried)
    var stands = first
    for k in range(len(outs)):  # small-loop(the fit's answers)
        if s[].int_words[s[]._slot(outs[k])]:
            continue
        var answer = _output_name(s, outs[k])
        var own = 0
        if fitted != 0 and (answer == "beta" or answer == "delta"):
            var told = fitted if answer == "beta" else _output_named(s, fitted, answer, made)
            own = _own_value(s, outs[k], told, made, name)
        else:
            var said = "its data were made of tensors that require a gradient, and this fit cannot give them one: " + why
            if fitted != 0:
                said = ("of a fit of packed data beta and delta have a gradient, and '" + answer + "' has none (xplus is x + delta, y the "
                        + "model's values there, odr.model_values, and eps y less the data's)")
            own = _unserved(s, outs[k], moving, name, said, made)
        if outs[k] == first:
            stands = own
        outs[k] = own
    return stands


def _packed_weights[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], name: String, of_data: Int, first: Int, mut outs: List[Int], mut made: List[Int]
) raises -> Int:
    """odr.data_x_weights and odr.data_y_weights of data packed from tensors: the call's own values with the gradient of the weights,
    deviations or covariances they were made of (audit w1268a); `first` where those are no tensor that requires one."""
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](s[].fnn.plans[s[].fnn.records[of_data].plan].arguments.as_bytes()))
    var given: List[String] = ["we", "sy", "covy"]
    if name.endswith("_x_weights"):
        given = ["wd", "sx", "covx"]
    for k in range(3):  # small-loop(what a weight may be given as)
        var i = _input_of(doc, json_member(doc, root, given[k]))
        if i < 0:
            continue
        var h = _input_again(s, of_data, i, made)
        if h == 0 or not _asks(s, h):
            return first
        var own = 0
        if k == 0:
            var ints: List[Int] = [0]
            var held = s[].shapes[s[]._slot(first)]
            for axis in range(held.ndim):  # small-loop(the weights' axes)
                ints.append(held.d[axis])
            var laid = _session(s, OPS_RESHAPE_N, [h], ints, made)
            own = _own_value(s, first, laid, made, name)
        else:
            own = _weights_of(s, h, k == 1, first, made)
        for j in range(len(outs)):  # small-loop(the call's tensors: one)
            if outs[j] == first:
                outs[j] = own
        return own
    return first


def _record_at[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int
) raises -> Int:
    """The record of the function call that answered tensor `h`, -1 for none of the live graph."""
    var slot = s[]._slot(h)
    return s[].fnn.record_of(slot, s[].generation[slot])


struct _Unpacked(Movable):
    """The arguments of a call as they are written anew: its JSON members so far, and the tensors they name."""
    var members: String
    var given: List[Int]

    def __init__(out self):
        self.members = String("")
        self.given = List[Int]()

    def put(mut self, name: String, h: Int):
        """Argument `name` is tensor `h`."""
        self.members += (", \"" if self.members.byte_length() > 0 else "\"") + name + "\": {\"@input\": " + String(len(self.given)) + "}"
        self.given.append(h)

    def write(mut self, name: String, doc: JsonDoc, at: Int) raises:
        """Argument `name` as node `at` of `doc` writes it."""
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        self.members += (", \"" if self.members.byte_length() > 0 else "\"") + name + "\": " + String(from_utf8=Span(bytes))


def _input_of(doc: JsonDoc, at: Int) raises -> Int:
    """The input that a call's argument, node `at`, names; -1: it is written in the call."""
    if json_kind(doc, at) != JSON_OBJECT:
        return -1
    var mark = json_member(doc, at, "@input")
    return Int(json_number_value(doc.text[mark].copy())) if mark >= 0 else -1


def _input_again[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], ri: Int, i: Int, mut made: List[Int]
) raises -> Int:
    """Another handle of input `i` of record `ri`'s call, which owns nothing; 0: the record did not keep its inputs."""
    if i >= len(s[].fnn.records[ri].grad_input):
        return 0
    var t = s[].fnn.records[ri].grad_input[i]
    var whole = s[].fnn.records[ri].grad_ids[i]
    var h = s[]._add(t, 0, False, 0)
    s[].int_words[s[]._slot(h)] = whole
    made.append(h)
    return h


def _weights_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, spread: Bool, own: Int, mut made: List[Int]
) raises -> Int:
    """The weights of standard deviations `h` (`spread`), 1 / s^2, or of covariances, their reciprocals or inverse matrices, with the values
    `own` the packed data hold."""
    var none = List[Int]()
    var shape = s[].shapes[s[]._slot(h)]
    var told = 0
    if spread or shape.ndim < 2 or (shape.ndim == 2 and shape.d[0] != shape.d[1]):
        var one = _of_value(s, List[Int](length=max(shape.ndim, 1), fill=1), Float32(1), made)
        var under = _session(s, OPS_MUL, [h, h], none, made) if spread else h
        told = _session(s, OPS_DIV, [one, under], none, made)
    else:
        var table = _session(s, OPS_PERMUTE, [h], [0, 2, 0, 1], made) if shape.ndim == 3 else h  # (m, m, n) as (n, m, m)
        told = _node(s, String("linalg.inv"), [table], "{\"a\": {\"@input\": 0}}", made)
        if shape.ndim == 3:
            told = _session(s, OPS_PERMUTE, [told], [0, 1, 2, 0], made)
    var ints: List[Int] = [0]
    var held = s[].shapes[s[]._slot(own)]
    for k in range(held.ndim):  # small-loop(the weights' axes)
        ints.append(held.d[k])
    var laid = _session(s, OPS_RESHAPE_N, [told], ints, made)
    return _own_value(s, own, laid, made, String(_PACKED))


def _unpacked_fit[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, data: Int, of_data: Int, of_model: Int, mut made: List[Int],
    mut why: String
) raises -> Int:
    """beta of odr.odr given what the data and the model of plan `pi`'s call were packed from; 0 with `why` where that is not told."""
    var ready = String("")  # (a ready model's function: unilinear_model and its like)
    if of_model >= 0 and s[].fnn.records[of_model].name != "odr.make_model" and s[].fnn.records[of_model].name.endswith("_model"):
        ready = s[].fnn.records[of_model].name.copy()
    if of_model < 0 or (ready.byte_length() == 0 and s[].fnn.records[of_model].name != "odr.make_model"):
        why = String("its model was made by no function of odr in this graph: call odr.make_model, or a ready model's function, in it")
        return 0
    var maker = s[].fnn.records[of_data].name.copy()
    if maker != "odr.make_data" and maker != "odr.make_real_data":
        why = String("its data were not made by odr.make_data or odr.make_real_data")
        return 0
    var texts: List[String] = [s[].fnn.plans[s[].fnn.records[of_model].plan].arguments.copy(),
                               s[].fnn.plans[s[].fnn.records[of_data].plan].arguments.copy(), s[].fnn.plans[pi].arguments.copy()]
    var call = _Unpacked()
    var fixed = False
    var started = False  # (the call gave beta0)
    var job = -1  # (as the call gave it)
    var implicit = False
    var derived = False  # (the model holds a derivative of its own)
    # the call's own arguments first (its ifixx stands for the data's), then the model's and the data's
    var order: List[Int] = [2, 0, 1]
    for step in range(3):  # small-loop(the three calls)
        var which = order[step]
        var doc = JsonDoc()
        var root = json_parse(doc, List[UInt8](texts[which].as_bytes()))
        for k in range(json_count(doc, root)):  # small-loop(a call's arguments)
            var name = doc.names[root][k].copy()
            var at = json_item(doc, root, k)
            if json_kind(doc, at) == JSON_NULL or name == "meta" or name == "estimate":
                continue
            var i = _input_of(doc, at)
            if which == 2:
                if (name == "data" or name == "model" or name == "overwrite" or name == "iprint" or name == "errfile" or name == "rptfile"
                        or name == "iwork" or name == "iter" or name == "last_work"):
                    # (iter, last_work: a restart goes on to the end its run goes to)
                    continue
                if name == "job" and json_kind(doc, at) == JSON_NUMBER:
                    job = Int(json_number_value(doc.text[at].copy()))
                    continue
                fixed = fixed or name == "ifixx"
                started = started or name == "beta0"
                if i >= 0:
                    call.put(name, hs[i])
                    continue
            elif which == 0:
                if name == "device" or ready.byte_length() > 0:  # (a ready model's program is written below)
                    continue
                if name == "implicit":
                    implicit = json_truthy(doc, at)
                    continue
                derived = derived or name == "fjacb" or name == "fjacd"
                if i >= 0:
                    var h = _input_again(s, of_model, i, made)
                    if h == 0:
                        why = "its model's '" + name + "' is a tensor that requires no gradient, which the model did not keep: write its numbers in the call"
                        return 0
                    call.put(name, h)
                    continue
            else:
                if name == "device":
                    continue
                if name == "fix":
                    if fixed:
                        continue
                    name = String("ifixx")
                var weighed = name == "sx" or name == "covx" or name == "sy" or name == "covy"
                var of_x = name.endswith("x")
                if implicit and i >= 0 and (name == "y" or name == "we" or (weighed and not of_x)):
                    var number = _input_again(s, of_data, i, made)
                    if _asks(s, number):
                        why = String("of an implicit model y is the count of its equations, and its weight the first penalty, which shapes the ")
                        why += "way to the answer and not the answer: give them as numbers"
                        return 0
                if weighed:
                    # (the weights the packed data hold: the constants, or the values of what follows)
                    var held = _node(s, String("odr.data_x_weights") if of_x else String("odr.data_y_weights"), [data],
                                     "{\"data\": {\"@input\": 0}}", made)
                    if i >= 0:
                        held = _weights_of(s, _input_again(s, of_data, i, made), name.startswith("s"), held, made)
                    call.put(String("wd") if of_x else String("we"), held)
                    continue
                if i >= 0:
                    call.put(name, _input_again(s, of_data, i, made))
                    continue
            call.write(name, doc, at)
    if ready.byte_length() > 0:
        # (audit w1268a) SciPy's closed forms as a program of one observation, which the regression's family writes; its start is ones
        var x_told = _output_named(s, data, String("x"), made)
        if x_told == 0:
            why = String("the x of its data is not told")
            return 0
        var extent = s[].shapes[s[]._slot(x_told)]
        var program = fn_rule_ready_program(ready, texts[0], extent.d[0] if extent.ndim == 2 else 1)
        if program.text.byte_length() == 0:
            why = "'" + ready + "' makes no ready model"
            return 0
        call.members += ", \"fcn\": {\"@make\": \"UserObjective\", \"program\": " + program.text + "}"
        if not started:
            call.members += ", \"beta0\": {\"@array\": [1.0"
            for _ in range(1, program.number):  # small-loop(the parameters)
                call.members += ", 1.0"
            call.members += "]}"
    if implicit:
        # (odr.odr says it by job's last digit; with a job given, the model's own derivatives are used by its second digit)
        job = (31 if derived else 1) if job < 0 else job - job % 10 + 1
    if job >= 0:
        call.members += ", \"job\": " + String(job)
    call.members += ", \"full_output\": true"
    var h = s[].op(OPS_FUNCTION, call.given, fn_node_words(String("odr.odr"), String("{") + call.members + "}"), List[Float32]())
    made.append(h)
    return h


#: SCORERS (lane w1249; here since audit w1250a, one table for the functions over an estimator): the scorer's names | the function of
#: metrics | its sign | what it reads: values (predict), labels (predict), chances (predict_proba), second (the second class's of two),
#: decisions
comptime SCORERS: StaticString = """
r2|r2_score|+|values
explained_variance|explained_variance_score|+|values
d2_absolute_error_score|d2_absolute_error_score|+|values
neg_max_error|max_error|-|values
neg_median_absolute_error|median_absolute_error|-|values
neg_mean_absolute_error|mean_absolute_error|-|values
neg_mean_absolute_percentage_error|mean_absolute_percentage_error|-|values
neg_mean_squared_error|mean_squared_error|-|values
neg_mean_squared_log_error|mean_squared_log_error|-|values
neg_root_mean_squared_error|root_mean_squared_error|-|values
neg_root_mean_squared_log_error|root_mean_squared_log_error|-|values
neg_mean_poisson_deviance|mean_poisson_deviance|-|values
neg_mean_gamma_deviance|mean_gamma_deviance|-|values
neg_log_loss|log_loss|-|chances
d2_log_loss_score|d2_log_loss_score|+|chances
neg_brier_score|brier_score_loss|-|second
d2_brier_score|d2_brier_score|+|second
accuracy|accuracy_score|+|labels
balanced_accuracy|balanced_accuracy_score|+|labels
matthews_corrcoef|matthews_corrcoef|+|labels
f1|f1_score|+|labels
precision|precision_score|+|labels
recall|recall_score|+|labels
jaccard|jaccard_score|+|labels
average_precision|average_precision_score|+|decisions
roc_auc|roc_auc_score|+|decisions
"""


def _metric_of(score: String, mut metric: String, mut why: String) raises -> Float32:
    """The function of metrics the scorer `score` is, and its sign (SCORERS); no function, and `why`, for one that reads no predicted
    values."""
    var row = String("")
    if rule_row(SCORERS, score, row) >= 0:
        var columns = rule_cut(row, ord("|"))
        if columns[3] == "values":
            metric = String("metrics.") + columns[1]
            return Float32(1) if columns[2] == "+" else Float32(-1)
    why = "the score '" + score + "' is none of a prediction's values (r2, neg_mean_squared_error and the like)"
    return Float32(-1)


# ================================================================================================ the permutation test (lane w1250)
def _permutation_test[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], words: List[Int], first: Int, mut outs: List[Int]
) raises -> Int:
    """`member_composed` of model_selection.permutation_test_score (module note, crossed): its score and its permutation_scores with
    the gradient of the fits, the predictions and the metrics they are the means of. Its p-value counts, and keeps its refusal."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the call's tensors)
        asked = asked or _asks(s, hs[k])
    var pi = s[].fnn.find(words) if asked else -1
    if pi < 0 or len(outs) < 2:
        return first
    var stands = first
    for which in range(2):  # small-loop(the score, the permutations' scores)
        var made = List[Int]()
        var why = String("")
        var laid = 0
        try:
            laid = _crossed_scores(s, hs, pi, which == 1, made, why)
        except e:
            laid = 0
            why = String(e)
        if laid == 0:
            s[]._drop_temps(made)
            _explain(s, outs[which], why)
            continue
        var ints: List[Int] = [0]
        var shape = s[].shapes[s[]._slot(outs[which])]
        for axis in range(shape.ndim):  # small-loop(none or one axis)
            ints.append(shape.d[axis])
        laid = _session(s, OPS_RESHAPE_N, [laid], ints, made)
        var own = _own_value(s, outs[which], laid, made, String(_CROSSED))
        if outs[which] == first:
            stands = own
        outs[which] = own
    return stands


def _crossed_scores[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, permuted: Bool, mut made: List[Int], mut why: String
) raises -> Int:
    """The mean score of the folds' estimators on the rows each fold holds out: one number of the true targets, or (`permuted`) one a
    permutation of them; 0 with `why` where the call is not stated here. The folds are KFold's, blocks of consecutive rows (an int cv
    and targets that are numbers); permutation t is the call's own: the rows in the order of splitmix_pair under draw t's salt
    (x_metrics/split.mojo, core/msel_split_words.mojo MselCounterRng)."""
    var x = 0
    var y = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var h = _array_at(s, hs, pi, k)
        if h != 0 and s[].fnn.plans[pi].array_keys[k] == "X":
            x = h
        elif h != 0 and s[].fnn.plans[pi].array_keys[k] == "y":
            y = h
        else:
            why = "its " + s[].fnn.plans[pi].array_keys[k] + " (its groups, a sparse matrix or texts) has no gradient here"
            return 0
    var folds = 5
    var count = 100
    var seed = UInt64(0)
    var score = String("r2")
    var estimator = 0
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var key = s[].fnn.plans[pi].keys[k].copy()
        var value = s[].fnn.plans[pi].values[k].copy()
        if key == "random_state" and value.kind == SCHEMA_VALUE_NONE and permuted:
            why = String("random_state is None, so its permutations are drawn anew at every call")
            return 0
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if key == "estimator" and len(value.handles) == 1:
            estimator = Int(value.handles[0])
        elif key == "cv":
            if value.kind != SCHEMA_VALUE_INT:
                why = String("cv is a splitter or a list of folds, whose rows its derivative does not read: give the number of folds")
                return 0
            folds = Int(value.integer)
        elif key == "n_permutations":
            count = Int(value.number)
        elif key == "random_state":
            seed = UInt64(Int(value.integer))
        elif key == "scoring":
            score = value.text.copy()
        elif key == "params":
            why = String("params weighs the fits")
            return 0
    if len(s[].fnn.plans[pi].member.lent) == 1:
        estimator = _state_of(s, hs[s[].fnn.plans[pi].member.lent[0].input])
    if estimator == 0:
        why = String("its estimator is not known here")
        return 0
    if x == 0 or y == 0 or s[].int_words[s[]._slot(y)] or s[].int_words[s[]._slot(x)] or s[].shapes[s[]._slot(y)].ndim != 1:
        why = String("its X or its y is no tensor of numbers")
        return 0
    var metric = String("")
    var sign = _metric_of(score, metric, why)
    if metric.byte_length() == 0:
        return 0
    var tests = count if permuted else 1
    var n = s[].shapes[s[]._slot(x)].d[0]
    if folds < 2 or folds > n or tests < 1 or tests * folds > _MOST_SHUFFLED:
        why = String("more than ") + String(_MOST_SHUFFLED) + " fits (n_permutations times the folds)"
        return 0
    var owner = verify_c_state_class(estimator)
    if len(_line_of(s, owner)) > 0:
        why = "its estimator '" + owner + "' is made of others: record the fits, the predictions and the scores"
        return 0
    var settings = _settings_text(estimator, String(""), String(""), why)
    if settings.byte_length() == 0:
        return 0
    var down: List[Int] = [0]
    var no_fs = List[Float32]()
    var unfitted = s[].op(OPS_FUNCTION, List[Int](), fn_node_words(owner, settings), no_fs)
    made.append(unfitted)
    # each fold's rows, one tensor for every permutation
    var kept_rows = List[Int]()
    var starts = List[Int]()
    var lengths = List[Int]()
    var at = 0
    for f in range(folds):  # driver-loop: over the folds
        var held = n // folds + (1 if f < n % folds else 0)
        starts.append(at)
        lengths.append(held)
        var rows = List[Int32](capacity=n - held)
        for i in range(n):  # native data loop (a fold's rows, once a recorded call)
            if i < at or i >= at + held:
                rows.append(Int32(i))
        kept_rows.append(_rows_tensor(s, rows, made))
        at += held
    var parts = List[Int]()
    for f in range(folds):  # driver-loop: over the folds (what is fitted and scored of X, the same for every permutation)
        parts.append(_session(s, OPS_TAKE, [x, kept_rows[f]], down, made))
        var cut: List[Int] = [0, 0, 2, starts[f], lengths[f], 1]
        parts.append(_session(s, OPS_NARROW, [x], cut, made))
    var scores = List[Int]()
    var draws = MselCounterRng(seed, UInt64(0))
    for t in range(tests):  # driver-loop: over the permutations, whose fits are independent device calls
        var targets = y
        if permuted:
            var order = _drawn_order(n, Int(draws.salt()))
            var drawn = _rows_tensor(s, order, made)
            targets = _session(s, OPS_TAKE, [y, drawn], down, made)
        for f in range(folds):  # driver-loop: over the folds
            var of_fit = _session(s, OPS_TAKE, [targets, kept_rows[f]], down, made)
            var cut: List[Int] = [0, 0, 2, starts[f], lengths[f], 1]
            var of_score = _session(s, OPS_NARROW, [targets], cut, made)
            var fitted = _node(s, owner + ".fit", [unfitted, parts[2 * f], of_fit], _STATE_X_AND_Y, made)
            var one = _scored(s, owner, metric, fitted, parts[2 * f + 1], of_score, 0, made, why)
            if one == 0:
                return 0
            scores.append(one)
    var flat = _session(s, OPS_CONCAT, scores, down, made)
    var square: List[Int] = [0, tests, folds]
    var table = _session(s, OPS_RESHAPE_N, [flat], square, made)
    var across: List[Int] = [0, 1]
    var mean = _session(s, OPS_MEAN_N, [table], across, made)
    if sign > Float32(0):
        return mean
    var turned: List[Float32] = [sign]
    var h = s[].op(OPS_SCALE, [mean], List[Int](), turned)
    made.append(h)
    return h


def _settings_text(state: Int, param: String, value: String, mut why: String) raises -> String:
    """The arguments of a node that makes an estimator of state `state`'s class and settings, its setting `param` the JSON `value` ("":
    as it is); "" with `why` for a setting that has no form there (another estimator), and where `param` is none of them."""
    var names = rule_cut(verify_c_param_names(state), ord("\n"))
    var text = String("")
    var found = param.byte_length() == 0
    for k in range(1, len(names)):  # small-loop(a class's parameters, the count before them)
        if names[k].byte_length() == 0:
            continue
        var fine = True
        var one = value.copy()
        if names[k] == param:
            found = True
        else:
            one = _value_text(verify_c_param_value(state, names[k]), fine)
        if not fine:
            why = "its estimator's setting '" + names[k] + "' is no number, word or list of numbers"
            return String("")
        text += (String(", \"") if text.byte_length() > 0 else String("\"")) + names[k] + "\": " + one
    if not found:
        why = "'" + param + "' is no setting of the estimator itself"
        return String("")
    return "{\"@new\": {" + text + "}}"


def _rows_tensor[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], rows: List[Int32], mut made: List[Int]
) raises -> Int:
    """Row numbers as a tensor of the session, for OPS_TAKE."""
    var m = len(rows)
    var h = s[].upload_ids(CastIn(Int(rows.unsafe_ptr()), CAST_KIND_SIGNED, 4, 1, m, m * 4, 4), ShapeN.of([m]))
    made.append(h)
    s[].ex.sync()  # (the rows are the caller's: read before it lets them go)
    return h


def _drawn_order(n: Int, salt: Int) raises -> List[Int32]:
    """0 .. n - 1 in the order of splitmix_pair under `salt` (x_metrics/split.mojo `permute_unit`)."""
    var rows = List[Int32](capacity=n)
    for i in range(n):  # native data loop (one permutation's rows)
        rows.append(Int32(i))

    def before(a: Int32, b: Int32) {imm salt} -> Bool:
        var one = splitmix_pair(Int(a), salt)
        var other = splitmix_pair(Int(b), salt)
        return one < other or (one == other and a < b)

    sort(Span(rows), before)
    return rows^


def _scored[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, metric: String, state: Int, x: Int, y: Int, w: Int,
    mut made: List[Int], mut why: String
) raises -> Int:
    """The metric of the estimator's predictions of x, one number of extent 1."""
    var predicted = _member_run(s, owner, String("predict"), state, x, made, why)
    if predicted == 0:
        return 0
    predicted = _laid_as(s, predicted, y, made)
    var given: List[Int] = [y, predicted]
    var text = String("{\"y_true\": {\"@input\": 0}, \"y_pred\": {\"@input\": 1}")
    if w != 0:
        given.append(w)
        text += ", \"sample_weight\": {\"@input\": 2}"
    var no_fs = List[Float32]()
    var h = s[].op(OPS_FUNCTION, given, fn_node_words(metric, text + "}"), no_fs)
    made.append(h)
    var line: List[Int] = [0, 1]
    return _session(s, OPS_RESHAPE_N, [h], line, made)


# ================================================================================================ conformity scores (lane w1250)
def _conformed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, hs: List[Int], first: Int
) raises -> Int:
    """`member_composed` of what a conformal classifier shows of the rows it was conformalized on (module note, conformity): the
    attribute's own values with the gradient of the held classifier's probabilities of those rows."""
    var at_state = s[]._slot(hs[0])
    var ri = s[].fnn.record_of(at_state, s[].generation[at_state]) if len(hs) == 1 else -1
    if ri < 0 or len(s[].fnn.records[ri].member.fitted_on) == 0 or s[].int_words[s[]._slot(first)]:
        return first
    var made = List[Int]()
    var why = String("")
    var last = 0
    try:
        last = _conformity(s, owner, method, hs[0], ri, first, made, why)
        if last != 0:
            var ints: List[Int] = [0]
            var shape = s[].shapes[s[]._slot(first)]
            for k in range(shape.ndim):  # small-loop(the answer's axes: one or two)
                ints.append(shape.d[k])
            last = _session(s, OPS_RESHAPE_N, [last], ints, made)
    except e:
        last = 0  # (the attribute's own values stand, and their backward says why)
        why = String(e)
    if last == 0:
        s[]._drop_temps(made)
        _explain(s, first, why)
        return first
    return _own_value(s, first, last, made, owner + "." + method)


def _conformity[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, state: Int, ri: Int, first: Int,
    mut made: List[Int], mut why: String
) raises -> Int:
    """The scores of the rows, or the quantiles taken of them. With the ranks of the classes standing the score of row i is linear in
    its probabilities p: lac 1 - p_y; aps the sum of p over the classes that are not less probable than y; raps the same and a
    penalty of the rank, a constant (autograd reads it of the scores themselves). A quantile is the score at its place."""
    if s[].fnn.records[ri].member.fitted_as != MEMBER_FIT_NAMED:
        why = String("its rows and labels are no two tensors of the session, or something else it holds depends on a tensor")
        return 0
    var kept = s[].fnn.records[ri].member.state
    var x = 0
    var y = 0
    for k in range(len(s[].fnn.records[ri].member.fitted_inputs)):  # small-loop(the arrays it was conformalized on)
        var t = s[].fnn.records[ri].member.fitted_on[k]
        var labels = (s[].fnn.records[ri].member.fitted_labels >> k) & 1 != 0
        var name = s[].fnn.records[ri].member.fitted_inputs[k].copy()
        # (another handle of the same tensor, which owns nothing)
        var h = s[]._add(t, 0, False, 0)
        s[].int_words[s[]._slot(h)] = labels
        made.append(h)
        if name.startswith("X"):
            x = h
        elif name.startswith("y"):
            y = h
    if x == 0 or y == 0 or not s[].tape.requires_grad(s[].tensors[s[]._slot(x)]):
        why = String("its rows or its labels are no tensor of the session")
        return 0
    var none = List[Int]()
    var path = owner + "."
    var classes = List[String]()
    var held = _members(s, path + "estimator_", state, classes, made)
    if len(held) != 1:
        why = "'" + path + "estimator_' shows no fitted classifier"
        return 0
    # (the classifier was fitted before the rows were scored: it does not depend on them, as a state read of this one would)
    var slot = s[]._slot(held[0])
    s[].fnn.records[s[].fnn.record_of(slot, s[].generation[slot])].member.fitted_on.clear()
    var chances = _member_run(s, classes[0], String("predict_proba"), held[0], x, made, why)
    if chances == 0:
        return 0
    var shape = s[].shapes[s[]._slot(chances)]
    if shape.ndim != 2:
        why = String("its classifier answers no table of probabilities")
        return 0
    var n = shape.d[0]
    var line: List[Int] = [0, n, 1]
    var column: List[Int] = [1, 1]  # (the sum of each row, kept as a column)
    if s[].int_words[s[]._slot(y)]:
        var dims = s[].shapes[s[]._slot(y)].dims()
        var ones = _of_value(s, dims, Float32(1), made)
        var zeros = _of_value(s, dims, Float32(0), made)
        y = _session(s, OPS_WHERE, [ones, y, zeros], none, made)
    var told = _session(s, OPS_RESHAPE_N, [y], line, made)
    var names = _node(s, classes[0] + ".classes_", [held[0]], _STATE_ONLY, made)
    var across: List[Int] = [0, 1, shape.d[1]]
    if s[].int_words[s[]._slot(names)]:
        var dims = s[].shapes[s[]._slot(names)].dims()
        var ones = _of_value(s, dims, Float32(1), made)
        var zeros = _of_value(s, dims, Float32(0), made)
        names = _session(s, OPS_WHERE, [ones, names, zeros], none, made)
    var wide = _session(s, OPS_RESHAPE_N, [names], across, made)
    var is_it = _session(s, OPS_COMPARE, [told, wide], [0], made)
    var own = _session(s, OPS_MUL, [is_it, chances], none, made)
    var of_true = _session(s, OPS_SUM_N, [own], column, made)  # (n, 1)
    var kind = verify_c_param_value(kept, String("conformity_score")).text
    var scores: Int
    if kind == "aps" or kind == "raps":
        var still = _session(s, OPS_DETACH, [of_true], none, made)
        var table = _session(s, OPS_DETACH, [chances], none, made)
        var before = _session(s, OPS_COMPARE, [table, still], [1], made)
        var taken = _session(s, OPS_MUL, [before, chances], none, made)
        var above = _session(s, OPS_SUM_N, [taken], column, made)
        scores = _session(s, OPS_ADD, [above, of_true], none, made)
    else:
        var one = _of_value(s, [1, 1], Float32(1), made)
        scores = _session(s, OPS_SUB, [one, of_true], none, made)
    var row: List[Int] = [0, 1, n]
    var moving = _session(s, OPS_RESHAPE_N, [scores], row, made)
    var of_levels = method == "quantiles_"
    if not of_levels and kind != "raps":
        return moving
    # the scores as the class shows them, one line a level where raps has a rank of its own a level
    var shown = _node(s, path + "conformity_scores_", [state], _STATE_ONLY, made) if of_levels else first
    var levels = s[].shapes[s[]._slot(shown)].count() // n
    var lines: List[Int] = [0, levels, n]
    var numbers = _session(s, OPS_DETACH, [shown], none, made)
    var fixed = _session(s, OPS_RESHAPE_N, [numbers], lines, made)
    var stands = _session(s, OPS_DETACH, [moving], none, made)
    var step = _session(s, OPS_SUB, [moving, stands], none, made)
    var both = _session(s, OPS_ADD, [fixed, step], none, made)
    if not of_levels:
        return both
    var count = s[].shapes[s[]._slot(first)].count()
    var tall: List[Int] = [0, count, 1]
    var limits = _session(s, OPS_DETACH, [first], none, made)
    var wanted = _session(s, OPS_RESHAPE_N, [limits], tall, made)
    var there = _session(s, OPS_COMPARE, [fixed, wanted], [0], made)  # (levels, n)
    var many = _session(s, OPS_SUM_N, [there], column, made)
    var share = _session(s, OPS_DIV, [there, many], none, made)
    var parts = _session(s, OPS_MUL, [share, both], none, made)
    return _session(s, OPS_SUM_N, [parts], column, made)


# ================================================================================================ causal estimates (lane w1106g)
def _causal_composed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, form: String, hs: List[Int], words: List[Int],
    first: Int
) raises -> Int:
    """`member_composed` of a causal estimate: the call's own value with the gradient of its models' answers, or of the outcomes."""
    var asked = False
    for k in range(len(hs)):  # small-loop(the call's tensors: at most five)
        var slot = s[]._slot(hs[k])
        if not s[].int_words[slot] and s[].tape.requires_grad(s[].tensors[slot]):
            asked = True
    var pi = s[].fnn.find(words)
    if not asked or pi < 0:
        return first
    var made = List[Int]()
    var why = String("")
    var last = 0
    try:
        var columns = _line_of(s, owner)
        if form == "weighted":
            last = _weighted_outcomes(s, owner + "." + columns[1], hs, pi, first, made, why)
        elif form == "paired":
            last = _paired_outcomes(s, owner + "." + columns[1], hs, pi, made, why)
        else:
            last = _effects_run(s, owner, method, columns, hs, pi, made, why)
        if last != 0:
            # the class's own extents: one number, or one a row
            var shape = s[].shapes[s[]._slot(first)]
            var ints: List[Int] = [0]
            for k in range(shape.ndim):  # small-loop(the answer's axes: none or one)
                ints.append(shape.d[k])
            last = _session(s, OPS_RESHAPE_N, [last], ints, made)
    except e:
        last = 0  # (a member whose node failed: the class's own answer stands, and its backward says which and why)
        why = String(e)
    if last == 0:
        s[]._drop_temps(made)
        _explain(s, first, why)
        return first
    return _own_value(s, first, last, made, owner + "." + method)


def _asks[E: Exec & Movable & Deinitable](s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int) raises -> Bool:
    """Tensor `h` holds numbers and requires a gradient."""
    var slot = s[]._slot(h)
    return not s[].int_words[slot] and s[].tape.requires_grad(s[].tensors[slot])


def _array_at[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, k: Int
) -> Int:
    """The tensor that is array argument k of plan pi's call; 0: none, an array written in the call has a number past the tensors'."""
    var i = s[].fnn.plans[pi].array_inputs[k]
    return hs[i] if i >= 0 and i < len(hs) else 0


def _of_value[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], dims: List[Int], value: Float32, mut made: List[Int]
) raises -> Int:
    """A constant of extents `dims`."""
    var fs: List[Float32] = [value]
    var h = s[].op(OPS_FULL, List[Int](), dims, fs)
    made.append(h)
    return h


def _summed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, mut made: List[Int]
) raises -> Int:
    """The sum of a vector, one number of extent 1."""
    var ints: List[Int] = [1, 0]
    return _session(s, OPS_SUM_N, [h], ints, made)


def _output_named[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], first: Int, name: String, mut made: List[Int]
) raises -> Int:
    """Output `name` of the call that made `first`, a tensor; the state that call left for the name "@state"; 0: it has none."""
    var slot = s[]._slot(first)
    var ri = s[].fnn.record_of(slot, s[].generation[slot])
    if ri < 0:
        return 0
    var primary = s[].fnn.output_of(slot)
    var entry = s[].fnn.records[ri].member.entry if name == "@state" else -1
    if name != "@state":
        for k in range(len(s[].fnn.records[ri].out_names)):  # small-loop(the call's outputs)
            if s[].fnn.records[ri].out_names[k] == name:
                entry = k
    if entry < 0:
        return 0
    if entry == primary:
        return first
    var number = s[].fnn.records[ri].numbers[entry]
    return _session(s, OPS_FUNCTION_OUTPUT, [first], [number], made)


def _marks[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, mut made: List[Int]
) raises -> Int:
    """(n,): the treatment the call was given, 1 or 0, as numbers; 0: it is not told. A list of the call's text is read by a
    function that is 0 at 0 and not at 1, whose answer is compared with a half: the numbers reach the session by its own way in."""
    var none = List[Int]()
    var told = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        if s[].fnn.plans[pi].array_keys[k] == "treatment":
            told = _array_at(s, hs, pi, k)
    if told != 0:
        if not s[].int_words[s[]._slot(told)]:
            return _session(s, OPS_DETACH, [told], none, made)
        var shape = s[].shapes[s[]._slot(told)]
        var ones = _of_value(s, shape.dims(), Float32(1), made)
        var zeros = _of_value(s, shape.dims(), Float32(0), made)
        return _session(s, OPS_WHERE, [ones, told, zeros], none, made)
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        if s[].fnn.plans[pi].keys[k] == "treatment":
            var fine = True
            var numbers = _value_text(s[].fnn.plans[pi].values[k], fine)
            if not fine:
                return 0
            var fs = List[Float32]()
            var grown = s[].op(OPS_FUNCTION, none, fn_node_words(String("special.expm1"), "{\"x\": {\"@array\": " + numbers + "}}"), fs)
            made.append(grown)
            var half = _of_value(s, [1], Float32(0.5), made)
            return _session(s, OPS_COMPARE, [grown, half], [1], made)
    return 0


def _outcomes_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], hs: List[Int], pi: Int, mut made: List[Int], mut why: String
) raises -> Int:
    """The call's `y` as a vector; 0 where something else of the call requires the gradient."""
    var y = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        var h = _array_at(s, hs, pi, k)
        if s[].fnn.plans[pi].array_keys[k] == "y":
            y = h
        elif h != 0 and s[].fnn.plans[pi].array_keys[k] != "@state" and _asks(s, h):
            why = String("its '") + s[].fnn.plans[pi].array_keys[k] + "' requires a gradient: the weights and the pairs it makes are held"
            return 0
    if y == 0 or s[].int_words[s[]._slot(y)]:
        why = String("its outcomes are no tensor of numbers")
        return 0
    var line: List[Int] = [0, s[].shapes[s[]._slot(y)].count()]
    return _session(s, OPS_RESHAPE_N, [y], line, made)


def _weighted_outcomes[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, hs: List[Int], pi: Int, first: Int, mut made: List[Int],
    mut why: String
) raises -> Int:
    """`path` the attribute that shows the weights: causal/ipw.mojo's estimate as a sum over the outcomes: with w the weights the call left and T the treatment,
    sum T w y / sum T w - sum (1 - T) w y / sum (1 - T) w, or (horvitz_thompson) sum (2 T - 1) w y / m, m the rows kept (of the
    effect on the treated, the treated ones kept). A trimmed row weighs 0."""
    var none = List[Int]()
    var y = _outcomes_of(s, hs, pi, made, why)
    if y == 0:
        return 0
    var state = _output_named(s, first, String("@state"), made)
    var marks = _marks(s, hs, pi, made)
    if state == 0 or marks == 0:
        why = String("the state or the treatment of the call is not told")
        return 0
    var slot = s[]._slot(first)
    var kept = s[].fnn.records[s[].fnn.record_of(slot, s[].generation[slot])].member.state
    var shown = _node(s, path, [state], _STATE_ONLY, made)
    var weights = _session(s, OPS_DETACH, [shown], none, made)
    var treated = _session(s, OPS_MUL, [weights, marks], none, made)
    var control = _session(s, OPS_SUB, [weights, treated], none, made)
    var share: Int
    if verify_c_param_value(kept, String("weighting")).text == "horvitz_thompson":
        var zero = _of_value(s, [1], Float32(0), made)
        var on_treated = verify_c_param_value(kept, String("estimand")).text == "att"
        var stays = _session(s, OPS_COMPARE, [treated if on_treated else weights, zero], [1], made)
        var many = _summed(s, stays, made)
        var signed = _session(s, OPS_SUB, [treated, control], none, made)
        share = _session(s, OPS_DIV, [signed, many], none, made)
    else:
        var of_treated = _summed(s, treated, made)
        var of_control = _summed(s, control, made)
        var one = _session(s, OPS_DIV, [treated, of_treated], none, made)
        var other = _session(s, OPS_DIV, [control, of_control], none, made)
        share = _session(s, OPS_SUB, [one, other], none, made)
    var parts = _session(s, OPS_MUL, [y, share], none, made)
    return _summed(s, parts, made)


def _paired_outcomes[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, hs: List[Int], pi: Int, mut made: List[Int], mut why: String
) raises -> Int:
    """The mean over the matched treated rows of y less the mean y of its controls: over the pairs (t, c) that method `path` answers for the
    same score and treatment, (y_t - y_c) / (the pairs of t) / (the treated rows matched)."""
    var none = List[Int]()
    var y = _outcomes_of(s, hs, pi, made, why)
    if y == 0:
        return 0
    var given = List[Int]()
    var text = String("{")
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        if s[].fnn.plans[pi].array_keys[k] == "y":
            continue
        var h = _array_at(s, hs, pi, k)
        if h == 0:
            why = String("its '") + s[].fnn.plans[pi].array_keys[k] + "' is no tensor of the session"
            return 0
        text += (String(", \"") if len(given) > 0 else String("\"")) + s[].fnn.plans[pi].array_keys[k] + "\": {\"@input\": " + String(len(given)) + "}"
        given.append(h)
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(the call's named values)
        var fine = True
        text += String(", \"") + s[].fnn.plans[pi].keys[k] + "\": " + _value_text(s[].fnn.plans[pi].values[k], fine)
        if not fine:
            why = String("its '") + s[].fnn.plans[pi].keys[k] + "' is not told"
            return 0
    var no_fs = List[Float32]()
    var rows = s[].op(OPS_FUNCTION, given, fn_node_words(path, text + "}"), no_fs)
    made.append(rows)
    var others = _output_named(s, rows, String("control_index"), made)
    var many = s[].shapes[s[]._slot(rows)].count()
    if others == 0 or many < 1:
        why = String("no treated row is matched")
        return 0
    var axis: List[Int] = [0]
    var of_treated = _session(s, OPS_TAKE, [y, rows], axis, made)
    var of_control = _session(s, OPS_TAKE, [y, others], axis, made)
    var apart = _session(s, OPS_SUB, [of_treated, of_control], none, made)
    # how many pairs each pair's treated row has
    var n = s[].shapes[s[]._slot(y)].count()
    var ones = _of_value(s, [many, 1], Float32(1), made)
    var counts = _session(s, OPS_SEGMENT_SUM, [ones, rows], [n], made)
    var line: List[Int] = [0, n]
    var wide = _session(s, OPS_RESHAPE_N, [counts], line, made)
    var each = _session(s, OPS_TAKE, [wide, rows], axis, made)
    var one = _of_value(s, [1], Float32(1), made)
    var share = _session(s, OPS_DIV, [one, each], none, made)
    var weighed = _session(s, OPS_MUL, [apart, share], none, made)
    var top = _summed(s, weighed, made)
    var matched = _summed(s, share, made)  # (a treated row's pairs add up to 1)
    return _session(s, OPS_DIV, [top, matched], none, made)


def _effects_run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, columns: List[String], hs: List[Int], pi: Int,
    mut made: List[Int], mut why: String
) raises -> Int:
    """The effect of T1 over T0 for each row of X, or its mean, from the answers of the models the learner fitted: with c_a 1 at the
    treatment T1 is, -1 at T0's and 0 elsewhere, the sum over the treatments a of c_a times, by the last word of the class's line
      beside   f(x, a), the one model's answer beside a's row of 0 and 1;  each  mu_a(x), a model a treatment
      crossed  g(x) t0(x) + (1 - g(x)) t1(x) of a's three models, 0 for the control
      final    theta_a(phi(x)), 0 for the control; without a model_final phi(x) times a's row of coef_
    A learner over linear models that reads X itself is left to the rule its coefficients have."""
    var path = owner + "."
    var state = 0
    var x = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays)
        if s[].fnn.plans[pi].array_keys[k] == "@state":
            state = _array_at(s, hs, pi, k)
        elif s[].fnn.plans[pi].array_keys[k] == "X":
            x = _array_at(s, hs, pi, k)
        else:
            why = String("it was given its '") + s[].fnn.plans[pi].array_keys[k] + "' as a tensor"
            return 0
    if state == 0 or x == 0 or not _asks(s, x):
        return 0
    var kept = _state_of(s, state)
    if kept == 0:
        why = _elsewhere(owner)
        return 0
    var dr = columns[4] == "final"
    var final = dr and not _is_none(kept, String("model_final"))
    var featured = dr and not _is_none(kept, String("featurizer"))
    if dr and not final and not featured or not dr and _attribute_length(kept, String("models_coef_")).integer != 0:
        return 0  # (linear models: causal/rules_effects.mojo has the rule of the call's own node)
    if s[].shapes[s[]._slot(x)].ndim != 2:
        why = String("its X is no matrix")
        return 0
    var n = s[].shapes[s[]._slot(x)].d[0]
    var none = List[Int]()
    # the treatments' signs, (1, K)
    var categories = _node(s, owner + ".categories_", [state], _STATE_ONLY, made)
    var arms = s[].shapes[s[]._slot(categories)].count()
    var first = Float32(0)
    var second = Float32(1)
    for k in range(len(s[].fnn.plans[pi].keys)):  # small-loop(T0 and T1)
        if s[].fnn.plans[pi].keys[k] == "T0":
            first = Float32(s[].fnn.plans[pi].values[k].number)
        elif s[].fnn.plans[pi].keys[k] == "T1":
            second = Float32(s[].fnn.plans[pi].values[k].number)
    var ends = List[Int]()  # (1, K) each: 1 at T1, then 1 at T0
    for side in range(2):  # small-loop(the two treatments)
        if method == "predict":  # (the second over the first)
            var cells = List[Int]()
            for a in range(arms):  # small-loop(the treatments)
                cells.append(_of_value(s, [1, 1], Float32(1.0 if a == 1 - side else 0.0), made))
            ends.append(_session(s, OPS_CONCAT, cells, [1], made))
        else:
            var line: List[Int] = [0, 1, arms]
            var values = _session(s, OPS_RESHAPE_N, [categories], line, made)
            var wanted = _of_value(s, [1, 1], second if side == 0 else first, made)
            ends.append(_session(s, OPS_COMPARE, [values, wanted], [0], made))
    var signs = _session(s, OPS_SUB, [ends[0], ends[1]], none, made)
    var last_axis: List[Int] = [1]
    var classes = List[String]()
    var answers = List[Int]()  # one column a treatment
    if columns[4] == "beside":
        var models = _members(s, path + columns[1], state, classes, made)
        if len(models) != 1:
            why = "'" + path + columns[1] + "' shows no fitted model"
            return 0
        for side in range(2):  # driver-loop: over the two treatments
            var zeros = _of_value(s, [n, arms], Float32(0), made)
            var mark = _session(s, OPS_ADD, [zeros, ends[side]], none, made)
            var design = _session(s, OPS_CONCAT, [x, mark], last_axis, made)
            var one = _member_run(s, classes[0], String("predict"), models[0], design, made, why)
            if one == 0:
                return 0
            answers.append(_column(s, one, made))
        var apart = _session(s, OPS_SUB, [answers[0], answers[1]], none, made)
        return _mean_if(s, apart, method, made)
    if columns[4] == "each":
        var models = _members(s, path + columns[1], state, classes, made)
        for a in range(len(models)):  # driver-loop: over the treatments' models
            var one = _member_run(s, classes[a], String("predict"), models[a], x, made, why)
            if one == 0:
                return 0
            answers.append(_column(s, one, made))
    elif columns[4] == "crossed":
        var models = _members(s, path + columns[1], state, classes, made)
        answers.append(_of_value(s, [n, 1], Float32(0), made))
        for j in range(len(models) // 3):  # driver-loop: over the treatments but the control
            var parts = List[Int]()
            for m in range(3):  # driver-loop: over its three models
                var one = _member_run(s, classes[3 * j + m], String("predict_proba") if m == 2 else String("predict"),
                                      models[3 * j + m], x, made, why)
                if one == 0:
                    return 0
                parts.append(_column(s, one, made))
            var of_other: List[Int] = [1, 0, 0, 1, 1]
            var of_own: List[Int] = [1, 1, 0, 1, 1]
            var g = _session(s, OPS_NARROW, [parts[2]], of_own, made)
            var rest = _session(s, OPS_NARROW, [parts[2]], of_other, made)
            var one = _session(s, OPS_MUL, [g, parts[0]], none, made)
            var two = _session(s, OPS_MUL, [rest, parts[1]], none, made)
            answers.append(_session(s, OPS_ADD, [one, two], none, made))
    else:
        var rows = x
        if featured:
            var by = List[String]()
            var turn = _members(s, path + "featurizer_", state, by, made)
            if len(turn) != 1:
                why = "'" + path + "featurizer_' shows no fitted transformer"
                return 0
            rows = _member_run(s, by[0], String("transform"), turn[0], x, made, why)
            if rows == 0:
                return 0
        answers.append(_of_value(s, [n, 1], Float32(0), made))
        if final:
            var models = _members(s, path + columns[1], state, classes, made)
            for j in range(len(models)):  # driver-loop: over the treatments but the control
                var one = _member_run(s, classes[j], String("predict"), models[j], rows, made, why)
                if one == 0:
                    return 0
                answers.append(_column(s, one, made))
        else:
            var shown = _node(s, path + "coef_", [state], _STATE_ONLY, made)
            var features = s[].shapes[s[]._slot(rows)].d[1]
            var table: List[Int] = [0, arms - 1, features]
            var slopes = _session(s, OPS_RESHAPE_N, [shown], table, made)
            for j in range(arms - 1):  # driver-loop: over the treatments but the control
                var picked = List[Int]()
                for a in range(arms - 1):  # small-loop(as above)
                    picked.append(_of_value(s, [1, 1], Float32(1.0 if a == j else 0.0), made))
                var mark = _session(s, OPS_CONCAT, picked, last_axis, made) if arms > 2 else picked[0]
                var row = _session(s, OPS_MATMUL, [mark, slopes], none, made)
                var turned: List[Int] = [0, features, 1]
                var slope = _session(s, OPS_RESHAPE_N, [row], turned, made)
                answers.append(_session(s, OPS_MATMUL, [rows, slope], none, made))
    if len(answers) != arms:
        why = "'" + owner + "' shows other models than one for each treatment"
        return 0
    var every = _session(s, OPS_CONCAT, answers, last_axis, made)
    var signed = _session(s, OPS_MUL, [every, signs], none, made)
    var across: List[Int] = [1, 1]
    var effects = _session(s, OPS_SUM_N, [signed], across, made)
    return _mean_if(s, effects, method, made)


def _mean_if[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], effects: Int, method: String, mut made: List[Int]
) raises -> Int:
    """The effects (n, 1), or for .ate their mean."""
    if method != "ate":
        return effects
    var ints: List[Int] = [1, 0]
    return _session(s, OPS_MEAN_N, [effects], ints, made)
