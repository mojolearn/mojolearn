# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COUNTS OF A LIFE TABLE IN THE SUBJECTS' WEIGHTS (survival/km.mojo, survx/aj.mojo, survival/logrank.mojo), over
autograd/function_rule_state.mojo: the log-rank tests (answered by survival/rule_rows_survival.mojo) and the Kaplan-Meier and
Aalen-Johansen curves through their fit (survival/rule_rows_hazards.mojo).

THE TABLE. The subjects are sorted by their times; the runs of equal times are numbered 0, 1, ..; at run j, d_j is the weight of its
events, r_j of its subjects and n_j = r_j + r_(j+1) + .. the weight at risk. A table has as many places as there are subjects: the
places past the last run hold 0 and add nothing. Every one of the three is linear in the weights.

  Kaplan-Meier     S(t) = prod over the times u <= t of (1 - d_u / n_u); its density is 1 - S
  Aalen-Johansen   F(t) = sum over u <= t of S(u-) k_u / n_u, k the events of the cause, S the curve of every cause's
  log-rank         Z_g = sum_j w_j (d_gj - n_gj D_j / N_j), V_ab as survival/logrank.mojo states it; Z' V^- Z over the groups but one,
                   and its chi-square tail. The weightings are functions of N and D; Fleming-Harrington's counts subjects, not weights

WHAT MOVES THEM: the weights. The times and the flags decide who is at risk and who has the event: between two orders they move
nothing, and their gradient is said to be 0.

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words. Entry
times (a subject joins the risk set after its own) are read in a pair table of at most 67,108,864 numbers, as the times asked for are.

CARE: once per node, output and set of shapes; one sort, sums by run and running sums. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FnOut
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, RULE_LE, RULE_NE
from autograd.function_rule_rows import _column, _least, _row, _running
from autograd.function_rule_state import (
    RuleStatement, STATED_NO_RULE, stated_beside, stated_checked, stated_close, stated_open, stated_reads_all,
)
from autograd.function_rule_steps import _add_at
from autograd.member_rule_kit import member_fit_value
from core.result_store import result_at

comptime _MOST_VALUES = 67108864
#: the most groups of a log-rank test (their covariance is a dense matrix)
comptime MOST_GROUPS = 256


struct TimeRuns(Copyable, Movable):
    """The runs of equal times of n subjects: the subjects in the order of their times (1, n), each one's run (n), each run's time (n;
    0 past the last) and which places are runs (n)."""
    var n: Int
    var order: Int
    var run: Int
    var time: Int
    var used: Int

    def __init__(out self, mut s: RuleStatement, times: Int) raises:
        self.n = s.p.shapes[times].count()
        var row = s.hold(_row(s, times))
        self.order = s.places(row, False)
        var ordered = s.p.line(s.picked(row, self.order))
        var first = s.p.full([1], Float32(1))
        if self.n > 1:
            var changes = s.p.compare(RULE_NE, s.p.narrow(ordered, 0, 1, self.n - 1), s.p.narrow(ordered, 0, 0, self.n - 1))
            first = s.p.join([first, changes], 0)
        self.run = s.hold(s.p.sub(_running(s, first, 0, False), s.p.full([1], Float32(1))))
        self.used = s.hold(_add_at(s.p, [self.n], [self.run], [self.n], first))
        self.time = s.hold(_add_at(s.p, [self.n], [self.run], [self.n], s.p.mul(ordered, first)))

    def sums(self, mut s: RuleStatement, values: Int) raises -> Int:
        """(n): the sums of `values`, one a subject, over each run."""
        var ordered = s.p.line(s.picked(_row(s, values), self.order))
        return _add_at(s.p, [self.n], [self.run], [self.n], ordered)

    def from_here(self, mut s: RuleStatement, values: Int) raises -> Int:
        """(n): the sum of `values` (n), one a run, from each run to the last."""
        var shape = s.p.shapes[values]
        return s.p.node(75, [values], [0, 0, 1], List[Float32](), shape)  # (75: the session's cumsum, from the end)


# ================================================================================================ the curves
def curve_has_fit(name: String) -> Bool:
    """Whether the method or attribute `name` is a curve of the Kaplan-Meier or the Aalen-Johansen fitter."""
    return name.startswith("KaplanMeierFitter.") or name.startswith("AalenJohansenFitter.")


def curves_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """An attribute is read at the estimate's own times; a method at the times it is given."""
    if call.array("X") < 0:
        names.append(String("timeline_"))
        dims.append([call.out_shape.count()])
    return True


def curves_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The curve at its times, in the weights of the fit; -1: a fit whose flags or weights are no tensors of the session."""
    var life = s.arg(String("@fit:y"))
    var weight = s.arg(String("@fit:weights"))
    if life < 0 or weight < 0 or s.p.shapes[weight].count() != s.p.shapes[life].count():
        return -1
    var competing = call.name.startswith("AalenJohansenFitter.")
    var asked = s.arg(String("X"))
    if asked < 0:
        asked = s.others[0]
    var points = s.p.shapes[asked].count()
    var runs = TimeRuns(s, life)
    var n = runs.n
    if points * n > _MOST_VALUES or n >= 16777216:
        return -1
    var w = _row(s, weight)
    var flag = s.arg(String("@fit:event_observed"))
    if member_fit_value(call, String("event_observed")) >= 0 or member_fit_value(call, String("entry")) >= 0:
        return -1  # (numbers of the call: the rule reads tensors)
    var happened = s.p.full([1, 1], Float32(1))
    if flag >= 0:
        # (lifelines reads the flag's whole part)
        happened = s.hold(s.formula(String("ge(abs(e),1)"), [String("e")], [_row(s, flag)]))
    var events = runs.sums(s, s.p.mul(w, happened))
    var risk: Int
    var entry = s.arg(String("@fit:entry"))
    if entry >= 0:
        if n * n > _MOST_VALUES or s.p.shapes[entry].count() != n:
            return -1
        # at risk at a time u: who stays to u or later and joined before it; at the table's first time, who joins there too
        var first = _least(s, s.p.join([_row(s, life), _row(s, entry)], 1), [1])
        var names: List[String] = [String("d"), String("e"), String("u"), String("f")]
        var given: List[Int] = [_row(s, life), _row(s, entry), _column(s, runs.time), first]
        var there = s.hold(s.formula(String("ge(d,u)*(lt(e,u)+eq(u,f)*eq(e,u))"), names, given))
        risk = s.p.line(s.p.matmul(there, s.p.transpose(w)))
    else:
        risk = runs.from_here(s, runs.sums(s, w))
    var used = runs.used
    # the logarithm of each time's factor; a factor of 0 ends the curve
    var share = s.formula(String("F=1-d/where(gt(n,0),n,1); where(u*gt(n,0)*gt(d,0),where(gt(F,0),log(where(gt(F,0),F,1)),-1e9),0)"),
                          [String("d"), String("n"), String("u")], [events, risk, used])
    var before = s.hold(s.p.mul(s.p.compare(RULE_LE, _row(s, runs.time), _column(s, asked)), _row(s, used)))  # (points, n)
    var made: Int
    if competing:
        var cause = member_fit_value(call, String("event_of_interest"))
        if cause < 0 or flag < 0:
            return -1
        var of_cause = s.p.compare(RULE_EQ, _row(s, flag), s.p.full([1, 1], Float32(call.values[cause].number)))
        var wanted = runs.sums(s, s.p.mul(w, s.hold(of_cause)))
        var ahead = s.exp(_running(s, share, 0, True))  # S just before each time
        var steps = s.formula(String("where(u*gt(n,0),q*k/where(gt(n,0),n,1),0)"),
                              [String("u"), String("n"), String("q"), String("k")], [used, risk, ahead, wanted])
        made = s.p.matmul(before, _column(s, steps))
    else:
        made = s.exp(s.p.matmul(before, _column(s, share)))
        if call.name.find("density") >= 0:
            made = s.p.sub(s.p.full([1, 1], Float32(1)), made)
    made = s.p.line(made)
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


def curves_words(name: String) -> String:
    """What the refusal of a gradient through a curve's fit adds. Error path only."""
    if name.startswith("KaplanMeierFitter."):
        return String(". Its rule serves the fit's weights, given with the durations and the flags as tensors: the survival function and "
                      + "the cumulative density at the times asked for; the times count who is at risk, a percentile is one of them, and "
                      + "the band reads whole numbers of subjects")
    if name.startswith("AalenJohansenFitter."):
        return String(". Its rule serves the fit's weights, given with the durations and the events as tensors: the cumulative incidence "
                      + "at the times asked for; the times count who is at risk")
    return String("")


# ================================================================================================ the log-rank tests
def logrank_has(name: String) -> Bool:
    return name == "logrank_test" or name == "multivariate_logrank_test"


def logrank_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "logrank_test":
        return String(". Its rule serves weights_A and weights_B, each given with the other; the durations and the flags count who is at "
                      + "risk, and a change of them that moves nobody past another moves nothing")
    if name == "multivariate_logrank_test":
        return String(". Its rule serves weights; the durations and the flags count who is at risk, and a change of them that moves "
                      + "nobody past another moves nothing")
    return String("")


def logrank_groups(out_names: List[String], outs: List[FnOut]) raises -> Int:
    """How many groups the call told apart: its own output n_groups, one int64 host word of the session's record of the call, read
    in place (autograd/rule_door.mojo RULE_OP_EXTENT). No shape holds it. 0 where the call does not say."""
    for k in range(len(out_names)):  # small-loop(the call's outputs: name compares only)
        if out_names[k] != "n_groups" or k >= len(outs) or outs[k].result == 0:
            continue
        ref field = result_at(outs[k].result)[].arrays[outs[k].field]
        if field.on_device() or len(field.data) < 8:
            return 0
        var count = 0
        for b in range(4):  # small-loop(the low bytes of one word)
            count |= Int(field.data[b]) << (8 * b)
        return count
    return 0


def logrank_rule(call: RuleCall, mut r: RuleBuild, groups: Int) raises -> Bool:
    """The programs of a log-rank test of `groups` groups: the statement's frame (autograd/rule_family.mojo `family_stated`) with
    the one number no shape holds."""
    if not stated_reads_all(call, False):
        return False
    var outputs = List[Int]()
    var dims = List[List[Int]]()
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var y = logrank_state(call, groups, s)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def logrank_state(call: RuleCall, groups: Int, mut s: RuleStatement) raises -> Int:
    """The statistic (output 0) or its tail (1) of `groups` groups, -1 where these arguments have none here."""
    if call.output > 1 or groups < 2 or groups > MOST_GROUPS:
        return -1
    var life: Int
    var weight: Int
    var member: Int  # (groups, n)
    var flag: Int
    if call.name == "logrank_test":
        var first = s.arg(String("durations_A"))
        var second = s.arg(String("durations_B"))
        var wa = s.arg(String("weights_A"))
        var wb = s.arg(String("weights_B"))
        if first < 0 or second < 0 or wa < 0 or wb < 0:
            return -1
        life = s.p.join([s.p.line(first), s.p.line(second)], 0)
        weight = s.p.join([s.p.line(wa), s.p.line(wb)], 0)
        var na = s.p.shapes[first].count()
        var nb = s.p.shapes[second].count()
        if s.p.shapes[wa].count() != na or s.p.shapes[wb].count() != nb:
            return -1
        var ones = s.p.full([1, na], Float32(1))
        var others = s.p.full([1, nb], Float32(1))
        member = s.p.join([s.p.pad(ones, 1, 0, nb), s.p.pad(others, 1, na, 0)], 0)
        var ea = s.arg(String("event_observed_A"))
        var eb = s.arg(String("event_observed_B"))
        ea = s.p.line(ea) if ea >= 0 else s.p.full([na], Float32(1))
        eb = s.p.line(eb) if eb >= 0 else s.p.full([nb], Float32(1))
        flag = s.p.join([ea, eb], 0)
    else:
        var times = s.arg(String("event_durations"))
        var codes = s.arg(String("groups"))
        var w = s.arg(String("weights"))
        if times < 0 or codes < 0 or w < 0:
            return -1
        life = s.p.line(times)
        weight = s.p.line(w)
        var n = s.p.dim(life, 0)
        if s.p.shapes[codes].count() != n or s.p.dim(weight, 0) != n or groups > n:
            return -1
        # the groups are numbered in the order of their codes
        var named = TimeRuns(s, codes)
        var level = s.p.narrow(named.time, 0, 0, groups)
        member = s.p.compare(RULE_EQ, _column(s, level), _row(s, codes))
        flag = s.arg(String("event_observed"))
        flag = s.p.line(flag) if flag >= 0 else s.p.full([n], Float32(1))
    member = s.hold(member)
    var n = s.p.dim(life, 0)
    if n >= 16777216 or groups * n > _MOST_VALUES:
        return -1
    life = s.hold(life)
    var happened = s.hold(s.formula(String("where(eq(e,0),0,1)"), [String("e")], [flag]))
    var plain = flag
    var limit = call.real("t_0", -1.0)
    if limit >= 0.0:  # (a time past t_0 is censored there)
        var names: List[String] = [String("t"), String("m"), String("e")]
        happened = s.hold(s.formula(String("where(gt(t,m),0,e)"), names, [life, s.constant(limit), happened]))
        life = s.hold(s.formula(String("where(gt(t,m),m,t)"), [String("t"), String("m")], [life, s.constant(limit)]))
    var runs = TimeRuns(s, life)
    # by group and time: the events and who is at risk (groups, n)
    var each_event = List[Int]()
    var each_risk = List[Int]()
    var died = s.p.mul(weight, happened)
    for g in range(groups):  # small-loop(the groups: at most MOST_GROUPS, once per binding)
        var mine = s.p.line(s.p.narrow(member, 0, g, 1))
        each_event.append(_row(s, runs.sums(s, s.p.mul(died, mine))))
        each_risk.append(_row(s, runs.from_here(s, runs.sums(s, s.p.mul(weight, mine)))))
    var d = s.p.join(each_event, 0)
    var a = s.p.join(each_risk, 0)
    var total = s.p.sum(a, [0])  # (1, n)
    var events = s.p.sum(d, [0])
    var counts = s.hold(s.formula(String("gt(n,0)*gt(d,0)"), [String("n"), String("d")], [total, events]))
    var factor = _weighting(call, s, runs, total, events, plain, happened)
    if factor < 0:
        return -1
    var names: List[String] = [String("w"), String("d"), String("a"), String("n"), String("e"), String("c")]
    var excess = s.formula(String("where(c,w*(d-a*e/where(c,n,1)),0)"), names, [factor, d, a, total, events, counts])
    var z = s.p.sum(excess, [1])  # (groups, 1)
    # the variance's factor of each time: a time with less than one at risk adds nothing, and at exactly one the ratio is 1
    var spread = s.formula(String("O=c*ge(n,1); M=where(gt(n,1),n-1,1); where(O,w*w*where(gt(n,1),(n-e)/M,1)*e/(where(O,n,1)*where(O,n,1)),0)"),
                           [String("w"), String("n"), String("e"), String("c")], [factor, total, events, counts])
    var weighed = s.p.mul(a, spread)
    var own = s.p.sum(s.p.mul(weighed, total), [1])  # (groups, 1)
    var cross = s.p.matmul(weighed, s.p.transpose(a))
    var kept = groups - 1
    var v = s.p.sub(s.p.mul(s.p.pattern(groups, RULE_EQ), own), cross)
    var system = s.p.narrow(s.p.narrow(v, 0, 0, kept), 1, 0, kept)
    var right = s.p.narrow(z, 0, 0, kept)
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, right], [kept, 1])
    var made = s.total(s.p.mul(right, solved))
    if call.output == 1:
        made = s.special(String("chdtrc"), [s.p.full([1], Float32(kept)), made])
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)


def _weighting(call: RuleCall, mut s: RuleStatement, runs: TimeRuns, total: Int, events: Int, flag: Int, happened: Int) raises -> Int:
    """(1, n): each time's weight w_j by the test's `weightings` (survival/logrank.mojo), -1 for a word that is none."""
    var word = call.text("weightings", String(""))
    if word.byte_length() == 0:
        return s.p.full([1, 1], Float32(1))
    if word == "wilcoxon":
        return total
    var some = s.hold(s.formula(String("gt(n,0)"), [String("n")], [total]))
    if word == "tarone-ware":
        return s.formula(String("where(c,sqrt(where(c,n,1)),0)"), [String("n"), String("c")], [total, some])
    if word == "peto":
        var step = s.formula(String("F=1-e/(n+1); where(c,log(where(gt(F,0),F,1))+where(gt(F,0),0,-1e9),0)"),
                             [String("n"), String("e"), String("c")], [total, events, some])
        return s.exp(_running(s, step, 1, False))
    if word != "fleming-harrington":
        return -1
    # the pooled curve just before each time, over the subjects as they are (no weight: a constant of the answer)
    var n = runs.n
    var here = runs.sums(s, s.p.full([n], Float32(1)))
    var dead = runs.sums(s, s.p.mul(happened, s.formula(String("ge(abs(e),1)"), [String("e")], [flag])))
    var left = runs.from_here(s, here)
    var share = s.formula(String("F=1-d/where(gt(n,0),n,1); where(gt(n,0)*gt(d,0),where(gt(F,0),log(where(gt(F,0),F,1)),-1e9),0)"),
                          [String("d"), String("n")], [dead, left])
    var ahead = _row(s, s.exp(_running(s, share, 0, True)))
    var names: List[String] = [String("s"), String("p"), String("q")]
    var given: List[Int] = [ahead, s.constant(call.real("p", 0.0)), s.constant(call.real("q", 0.0))]
    return s.hold(s.formula(String("where(eq(p,0),1,where(gt(s,0),exp(p*log(where(gt(s,0),s,1))),0))*")
                            + "where(eq(q,0),1,where(lt(s,1),exp(q*log(where(lt(s,1),1-s,1))),0))", names, given))
