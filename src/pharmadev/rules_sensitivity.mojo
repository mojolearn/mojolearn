# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DOSING ENGINES' AMOUNTS IN THEIR PARAMETERS (lane w1120, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions, answered by pharmadev/rule_rows_pharma.mojo), over autograd/function_rule_state.mojo.

  pharmacometrics.simulate    the amounts in params, rate_matrix, the terms' values, initial, bioavailability, lag,
                              modeled_rate and modeled_duration
  pharmadev.pbpk_simulate     the amounts and the concentrations in volumes, flows, partition_coefficients,
                              blood_to_plasma, fraction_unbound, hepatic_clint, renal_clearance, ka, vmax, km,
                              bioavailability, lag and initial

THE RULE IS THE ENGINE'S OWN FORWARD SENSITIVITIES (lane w1116 wrote them: pkpd/tangent_bodies.mojo,
pharmadev/tangent_run.mojo). With A the answer (records, states), theta the named input (one row a subject, or one row
shared by every subject) and S = `sensitivities`, the engine answers dA[r, j] / dtheta[subject(r), p] = S[r, j, p]
exactly (method 'RK45' and the linear models' exponential: the derivative of the steps taken; 'BDF': to the call's own
tolerances, said in the output's doc). The statement here is the engine's answer plus that first order,

    A(theta) = A + sum_p S[., ., p] (theta[subject(.), p] - theta_0[subject(.), p])       (theta_0 held)

which is the answer itself at the point and has the engine's derivative there, so `rule_pull` writes the
vector-Jacobian product bar_theta[i, p] = sum over subject i's records r and states j of G[r, j] S[r, j, p] (a shared
row: the sum over every record) and the tangent d A[r, j] = sum_p S[r, j, p] d theta[subject(r), p]. ONE CALL OF THE
ENGINE PER DIFFERENTIATED INPUT, with `sensitivity` set to that input's group and every other argument as the node gave
it: the amounts it answers are the node's own, which the guard compares (`stated_checked`).

WHICH RECORDS BELONG TO A SUBJECT, exactly, from the engine's own record and never from a tolerance: simulate's
`subject_starts` (the first record of each subject) and, for pbpk_simulate, which has no starts, its `subject` (each
subject's identifier) against the `id` column, with a refusal in words where two subjects carry the same identifier
(a value that repeats after a break starts a new subject, which equality cannot tell apart).

REFUSED IN WORDS (the engine has the derivative; the layout does not say which it is): a parameter array of ONE axis
where the records hold several subjects and its length could be either a shared row or one value a subject. Refused by
name (no gradient is written for them): time, amt, rate, ii, ss, addl, and `amt` in particular, which is a record's own
column and not a parameter of the model.

IDENTITY: the engine's own call and session operations in one order, float32: the same bits on every column.
THE COST: paid by a recorded call whose parameters require a gradient and by no other. Such a call runs the engine once
more per differentiated group when the node is recorded (the guard) and once more in the backward; the loops here are
over the node's arguments and the subjects, when the rule is bound. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, rule_mark, RULE_EQ, RULE_GE, RULE_LT
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_value_text as _value_text

#: the rule of both engines' sensitivities (the pharma family's own range: pharmadev/rule_rows_pharma.mojo)
comptime SENSITIVITY_FIRST = 21799

#: the output that says where each subject's records begin (simulate), and the one that names each subject (pbpk)
comptime _STARTS_OUTPUT = 1
comptime _SUBJECT_OUTPUT = 6
#: the outputs that hold the sensitivities: simulate's one, pbpk's two (the amounts' and the concentrations')
comptime _SIMULATE_SENSITIVITIES = 6
comptime _PBPK_SENSITIVITIES = 7
#: the compartments of the whole-body model, whose amounts are pbpk_simulate's FIRST output (its concentrations, the
#: second, hold one more: the venous plasma)
comptime _PBPK_STATES = 15


def sensitivity_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "pharmacometrics.simulate" or name == "pharmadev.pbpk_simulate":
        return SENSITIVITY_FIRST
    return -1


def sensitivity_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "pharmacometrics.simulate":
        return String(". Its rule serves the amounts in params, rate_matrix, the terms' values, initial, "
                      + "bioavailability, lag, modeled_rate and modeled_duration, by the engine's own sensitivities; "
                      + "the records' own columns (time, amt, rate, ii, ss, addl) are not parameters of the model and "
                      + "have none. A parameter array of one axis is served where every record is one subject (no id "
                      + "column) or its length is not the subject count; with several subjects give it as (subjects, "
                      + "width)")
    if name == "pharmadev.pbpk_simulate":
        return String(". Its rule serves the amounts and the concentrations in volumes, flows, "
                      + "partition_coefficients, blood_to_plasma, fraction_unbound, hepatic_clint, renal_clearance, "
                      + "ka, vmax, km, bioavailability, lag and initial, by the engine's own sensitivities; the "
                      + "records' own columns have none, and two subjects of one identifier are refused")
    return String("")


def _groups(name: String) -> List[String]:
    """The array arguments that have a sensitivity group, named as `sensitivity` names them."""
    if name == "pharmacometrics.simulate":
        return [String("params"), String("rate_matrix"), String("term_values"), String("initial"),
                String("bioavailability"), String("lag"), String("modeled_rate"), String("modeled_duration")]
    return [String("volumes"), String("flows"), String("partition_coefficients"), String("blood_to_plasma"),
            String("fraction_unbound"), String("hepatic_clint"), String("renal_clearance"), String("ka"),
            String("vmax"), String("km"), String("bioavailability"), String("lag"), String("initial")]


def _group_word(key: String) -> String:
    """The word `sensitivity` takes for the array argument `key` (the terms' values are the group 'terms')."""
    return String("terms") if key == "term_values" else key.copy()


def _matrix_group(key: String) -> Bool:
    """Whether the group's array holds a matrix per subject (rate_matrix: (n, n) shared, (subjects, n, n) each)."""
    return key == "rate_matrix"


def _subjects_of(call: RuleCall) -> Int:
    """The subject count, read from a parameter array given one row a subject; -1 where no argument gives one, 0 where
    two of them disagree (no rule). A few compares, once per binding."""
    var found = -1
    var names = _groups(call.name)
    for k in range(len(names)):  # small-loop(the groups: at most thirteen)
        var at = call.array(names[k])
        if at < 0:
            continue
        var rank = call.in_shapes[at].ndim
        var each = rank == 3 if _matrix_group(names[k]) else rank == 2
        if not each:
            continue
        var subjects = call.in_shapes[at].d[0]
        if found >= 0 and found != subjects:
            return 0
        found = subjects
    return found


def _width_of(call: RuleCall, key: String, at: Int) -> Int:
    """The parameter count P of the group `key` (the last extent of its sensitivities), and whether its array gives one
    row a subject, by the door's own shape rule (pmx/pmx_fn_entry.mojo `_rows_rule`)."""
    var shape = call.in_shapes[at]
    if _matrix_group(key):
        return shape.d[1] * shape.d[2] if shape.ndim == 3 else shape.d[0] * shape.d[1]
    return shape.d[shape.ndim - 1]


def _each_subject(call: RuleCall, key: String, at: Int) -> Bool:
    """Whether the group's array gives one row a subject."""
    var rank = call.in_shapes[at].ndim
    return rank == 3 if _matrix_group(key) else rank == 2


def _settled(call: RuleCall, key: String, at: Int, subjects: Int) -> Bool:
    """Whether the layout of the group's array says what it is (module note REFUSED IN WORDS): a row a subject always;
    one axis where every record is one subject, or where its length is no subject count. False: the rule answers none
    for this call, and the backward is refused in the words `sensitivity_words` adds."""
    if _each_subject(call, key, at):
        return True
    var rank = call.in_shapes[at].ndim
    if _matrix_group(key) and rank != 2:
        return False
    if not _matrix_group(key) and rank != 1:
        return False
    if call.array("id") < 0:
        return True  # (every record is one subject: a shared row and a row a subject are the same row)
    # (its length is no subject count: a shared row of that many parameters, and nothing else)
    return subjects > 0 and _width_of(call, key, at) != subjects


def sensitivity_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads: which records belong to each subject, where a parameter array
    gives one row a subject."""
    var subjects = _subjects_of(call)
    if subjects <= 0:
        return
    var whole = _SUBJECT_OUTPUT if call.name == "pharmadev.pbpk_simulate" else _STARTS_OUTPUT
    outputs.append(STATED_WHOLE + whole)
    dims.append([subjects])


def sensitivity_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The statement for the output asked for, -1 where these arguments have none here (module note)."""
    var pbpk = call.name == "pharmadev.pbpk_simulate"
    if call.complex or call.out_shape.ndim != 2 or call.output > (1 if pbpk else 0):
        return -1
    var records = call.out_shape.d[0]
    var states = call.out_shape.d[1]
    var first_states = states if call.output == 0 else _PBPK_STATES
    if records < 1 or states < 1:
        return -1
    var subjects = _subjects_of(call)
    if subjects == 0:
        return -1
    var names = _groups(call.name)
    var map_of = -1  # (subjects, records): 1.0 where the record is the subject's
    var made = s.p.reshape(s.answer, [records, states])
    var checked = False
    for k in range(len(names)):  # small-loop(the groups: at most thirteen)
        if not s.wants(names[k]):
            continue
        var at = call.array(names[k])
        if at < 0:
            return -1
        if not _settled(call, names[k], at, subjects):
            return -1
        var width = _width_of(call, names[k], at)
        if width < 1:
            return -1
        var again = _again(call, s, _group_word(names[k]), records, first_states)
        if again < 0:
            return -1
        if not checked:
            # the engine's amounts under a sensitivity are the node's own: a call the rule built wrongly is refused
            var mirror = again if call.output == 0 else s.p.output(again, call.output, [records, states])
            stated_checked(s, mirror, s.answer, "0.0001")
            checked = True
        var which = _PBPK_SENSITIVITIES + call.output if pbpk else _SIMULATE_SENSITIVITIES
        var sens = s.p.output(again, which, [records, states, width])
        var theta = s.arg(names[k])
        var still = s.hold(theta)
        var step = s.p.sub(theta, still)
        var rows = -1
        if _each_subject(call, names[k], at):
            if subjects < 1:
                return -1
            if map_of < 0:
                map_of = _records_of(call, s, subjects, records, pbpk)
                if map_of < 0:
                    return -1
            var each = s.p.reshape(step, [subjects, width])
            rows = s.p.matmul(s.p.transpose(map_of), each)
        else:
            rows = s.p.reshape(step, [1, width])
        var wide = s.p.reshape(rows, [s.p.dim(rows, 0), 1, width])
        var parts = s.p.mul(sens, wide)
        var total = s.p.sum(parts, [2])
        made = s.p.add(made, s.p.reshape(total, [records, states]))
    return made


def _records_of(call: RuleCall, mut s: RuleStatement, subjects: Int, records: Int, pbpk: Bool) raises -> Int:
    """(subjects, records): 1.0 where the record belongs to the subject, from the engine's own record (module note
    WHICH RECORDS BELONG TO A SUBJECT). -1: the call does not say."""
    if len(s.others) != 1:
        return -1
    var told = s.others[0]
    var places = s.p.reshape(_counting(s.p, records), [1, records])
    if not pbpk:
        var starts = s.p.reshape(told, [subjects, 1])
        var after = s.p.narrow(starts, 0, 1, subjects - 1) if subjects > 1 else -1
        var last = s.p.full([1, 1], Float32(records))
        var nexts = last if after < 0 else s.p.join([after, last], 0)
        var at_least = s.p.compare(RULE_GE, places, starts)
        var below = s.p.compare(RULE_LT, places, nexts)
        return s.p.mul(at_least, below)
    var who = s.arg(String("id"))
    if who < 0:
        return -1
    var marks = s.p.reshape(told, [subjects, 1])
    if subjects > 1:
        # two subjects of one identifier: equality cannot tell their records apart (a value that repeats after a break
        # starts a new subject), so the rule refuses in words rather than share a gradient between them
        var across = s.p.reshape(told, [1, subjects])
        var same = s.p.compare(RULE_EQ, marks, across)
        var off = s.p.sub(same, s.p.pattern(subjects, RULE_EQ))
        s.refuse(off, String("two subjects carry the same identifier in 'id', and which records are whose cannot be "
                             + "told from it: number the subjects apart"))
    return s.p.compare(RULE_EQ, s.p.reshape(who, [1, records]), marks)


def _again(call: RuleCall, mut s: RuleStatement, group: String, records: Int, states: Int) raises -> Int:
    """The engine called once more with `sensitivity` set to `group` and every other argument as the node gave it, its
    values held so that no gradient passes through it; -1 where a named value has no JSON form here. The value is its
    first output (the amounts), whose other outputs `sensitivity_state` reads."""
    var args = List[Int]()
    var members = String("")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var i = call.array_inputs[k]
        var v = s.raw[k] if call.in_ids[i] else s.hold(s.given[k])
        if len(args) > 0:
            members += ", "
        members += rule_mark(call.array_keys[k], len(args))
        args.append(v)
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k] == "sensitivity" or call.keys[k] == "device":
            continue  # (the device is the node's own, which `RuleProgram.call` adds)
        var fine = True
        var text = _value_text(call.values[k], fine)
        if not fine:
            return -1
        members += String(", \"") + call.keys[k] + "\": " + text
    members += String(", \"sensitivity\": \"") + group + "\""
    return s.p.call(call.name, args, members, [records, states])
